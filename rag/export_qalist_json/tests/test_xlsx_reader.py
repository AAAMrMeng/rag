from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

from export_qalist_json.xlsx_reader import QalistWorkbookReader


def _write_minimal_xlsx(path: Path) -> None:
    workbook = """<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
 <sheets><sheet name="QA" sheetId="1" r:id="rId1"/></sheets>
</workbook>"""
    workbook_rels = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
</Relationships>"""
    sheet = """<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
 <sheetData>
  <row r="1">
   <c r="A1" t="inlineStr"><is><t>子分类</t></is></c>
   <c r="C1" t="inlineStr"><is><t>问题描述</t></is></c>
   <c r="F1" t="inlineStr"><is><t>回复内容</t></is></c>
  </row>
  <row r="2">
   <c r="A2" t="inlineStr"><is><t>测试</t></is></c>
   <c r="C2" t="inlineStr"><is><t>原始问题</t></is></c>
   <c r="F2" t="inlineStr"><is><t>原始回答</t></is></c>
  </row>
  <row r="3"><c r="C3"><f>_xlfn.DISPIMG(&quot;ID_TEST&quot;,1)</f></c></row>
 </sheetData>
</worksheet>"""
    cellimages = """<?xml version="1.0" encoding="UTF-8"?>
<etc:cellImages xmlns:etc="http://www.wps.cn/officeDocument/2017/etCustomData"
 xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing"
 xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
 <etc:cellImage><xdr:pic><xdr:nvPicPr><xdr:cNvPr id="1" name="ID_TEST"/></xdr:nvPicPr>
 <xdr:blipFill><a:blip r:embed="rId1"/></xdr:blipFill></xdr:pic></etc:cellImage>
</etc:cellImages>"""
    cellimage_rels = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/test.png"/>
</Relationships>"""
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/workbook.xml", workbook)
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels)
        zf.writestr("xl/worksheets/sheet1.xml", sheet)
        zf.writestr("xl/cellimages.xml", cellimages)
        zf.writestr("xl/_rels/cellimages.xml.rels", cellimage_rels)
        zf.writestr("xl/media/test.png", b"fake-png-data")


class WorkbookReaderTests(unittest.TestCase):
    def test_wps_image_only_continuation_is_attached_to_previous_case(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workbook = root / "sample.xlsx"
            _write_minimal_xlsx(workbook)

            cases = QalistWorkbookReader(workbook, root / "images").extract()

            self.assertEqual(len(cases), 1)
            case = cases[0]
            self.assertEqual(case.case_uid, "QA_r2_3")
            self.assertEqual(case.row_start, 2)
            self.assertEqual(case.row_end, 3)
            self.assertEqual(case.fields["问题描述"][0], "原始问题")
            self.assertIn('image_id="img_001"', case.fields["问题描述"][1])
            self.assertEqual(case.images[0].source_cell, "C3")
            self.assertTrue(case.images[0].path.is_file())


if __name__ == "__main__":
    unittest.main()
