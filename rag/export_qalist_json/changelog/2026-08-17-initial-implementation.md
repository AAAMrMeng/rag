# 2026-08-17 初始实现

## 摘要

建立 `qalist.xlsx` 大模型清洗导出模块 1.0.0。新增成对 QA schema、OOXML/图片提取、OpenAI 兼容模型调用、视觉概要、结构修复、原子断点续接、CLI 和独立测试。

## 涉及文件

- `__init__.py`、`__main__.py`、`cli.py`
- `models.py`、`xlsx_reader.py`
- `prompts.py`、`llm_client.py`、`validation.py`
- `checkpoint.py`、`pipeline.py`
- `schema.json`
- `tests/`
- `README.md`、`ARCHITECTURE.md`、`changelog/`

## 行为与兼容性

- 输出 schema 首版为 `1.0`，使用 `cases[].qa_pairs[].question/answer`，不兼容旧版分离的 `questions`/`answers` 结构。
- 提示词版本首版为 `1.0`。
- 断点格式首版为 `1`；每条 case 和图片概要均可续接。
- 默认只处理编号的当前 QA 页，避免与历史备份重复；可用参数扩大范围。
- 图片概要不会进入最终 JSON，最终仅保存模型所分配位置上的图片路径。

## 验证

执行：

```bash
python3 -m unittest discover -s export_qalist_json/tests -v
python3 -m compileall -q export_qalist_json
```

并使用真实 `qalist.xlsx` 完成离线解析，确认当前 10 个 QA 页、WPS 单元格图片、普通 drawing 图片和跨行图片 case 均可提取。未在本次变更中调用真实外部模型。

## 回退

这是模块首版。完整回退可移除 `export_qalist_json/`。若只需回到旧数据链路，保留本目录但继续使用仓库根目录旧版 `qalist.cleaned.json`，不要让依赖旧 `questions`/`answers` 格式的消费者直接读取新版输出。
