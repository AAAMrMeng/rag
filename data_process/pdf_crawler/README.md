# pdf_crawler

Qualcomm CreatePoint PDF 爬虫按职责拆分，同时保留原脚本入口：

- `config.py`：CLI 参数及校验。
- `models.py`：常量、缓存和查看器文档类型。
- `browser.py`：Chrome/ChromeDriver 初始化与窗口辅助操作。
- `session.py`：跨 CreatePoint 与文档查看器域名的 Cookie 管理。
- `storage.py`：PDF 身份匹配、有效性检查和断点缓存。
- `navigation.py`：搜索结果发现、滚动和分页。
- `direct_download.py`：直接 PDF 链接下载。
- `viewer_download.py`：查看器导出下载。
- `downloads.py`：两套下载策略的兼容导出层。
- `workflow.py`：登录、爬取编排、模式选择和生命周期管理。
- `qualcomm_pdf_crawler.py`：原有脚本兼容入口。

原命令仍可使用：

```bash
python data_process/pdf_crawler/qualcomm_pdf_crawler.py --help
```
