# markdown_cleaner

用于对 MinerU 导出的 Markdown 目录做保守清洗，并把清洗后的 Markdown 与仍被
引用的本地依赖导出到独立目录。源目录不会被修改。

## 默认路径

- 输入：`/data/zirui/Kbase/md`
- 输出：`/data/zirui/Kbase/md_cleaned`

输出保持输入根目录下的完整相对路径。例如：

```text
md/document/hybrid_auto/document.md
md/document/hybrid_auto/images/figure.jpg

md_cleaned/document/hybrid_auto/document.md
md_cleaned/document/hybrid_auto/images/figure.jpg
```

默认只复制清洗后仍被 Markdown 图片或 HTML 渲染标签实际引用、并且在本地存在的
文件，因此不会复制普通超链接指向的附件、未引用的 MinerU 中间 JSON、
`_origin.pdf`、`_layout.pdf` 或多余图片。远程资源和不存在的本地路径保持原文，
不会复制，也不会阻止其他文档导出。存在缺失的本地渲染依赖时，输出目录会生成
`missing_render_assets.json`，记录来源 Markdown、规范化后的本地引用路径和解析后的
绝对路径；命令行摘要同时显示缺失引用数量。如果默认报告文件名已经被正常渲染
依赖占用，将自动使用 `missing_render_assets_1.json` 等未被占用的名称。

渲染依赖的绝对路径或指向输入目录外的相对路径会在导出时自动改写：输入目录
内部的文件沿用其原相对位置；输入目录外部的文件统一复制到
`_external_assets/<路径哈希>/`，再改写为从当前 Markdown 指向该文件的相对路径。
同名但来源不同的文件不会互相覆盖。

## 清洗范围

- Qualcomm 标准保密、版权、商标、出口管制和免责声明块。
- 从 `LEGAL INFORMATION` 等明确法律声明起始标记至文件结尾的法律附录。
- `Page 1`、`1/20` 等明确格式的页码；独立裸数字仅在至少连续递增 5 次、
  相邻项间隔至少 8 行时按页码删除，短序列和紧密排列的正文数字会保留。
- 重复出现的文档编号和 revision 页眉/页脚，只保留首次出现。
- 仅由分隔符组成的装饰行和空 HTML 注释。
- BOM、零宽字符、行尾冗余空白和连续空行。

围栏代码块和 YAML front matter 会受到保护，包括其中的不可见字符和不换行空格。
普通正文、标题、revision history、
目录、图注、表格、技术性 HTML 注释以及普通 Markdown 超链接不会被当作噪声或
文件依赖删除。

## 使用方法

在项目根目录执行：

```bash
cd /data/zirui/Kbase
python -m data_process.markdown_cleaner
```

如果输出目录已经存在，必须明确允许替换：

```bash
python -m data_process.markdown_cleaner --overwrite
```

若执行因异常或进程中断而停止，最终输出目录不会出现半成品；已完成内容会保存在
输出目录旁的隐藏工作目录和 checkpoint 文件中。修复问题后继续执行：

```bash
python -m data_process.markdown_cleaner --resume
```

恢复时会校验每个源 Markdown 的 SHA-256。没有变化且已经完成的文件会直接复用；
发生变化、输出缺失或状态不完整的文件会重新清洗。已经复制且大小、修改时间均与
源文件一致的依赖也会跳过。missing 记录同样保存在 checkpoint 中；如果原来缺失
的文件在恢复前出现，对应 Markdown 会自动重新处理。若不希望复用原进度：

```bash
python -m data_process.markdown_cleaner --restart
```

`--input-dir`、`--output-dir` 支持绝对路径。Markdown 图片、被图片实际使用的引用
式定义，以及 HTML 的图片、媒体、内嵌对象、脚本和样式表渲染依赖会参与处理；
普通 Markdown 链接、HTML 的 `<a href>`、非样式表 `<link>`、围栏代码块和行内
代码中的路径保持不变。

也可以覆盖目录：

```bash
python -m data_process.markdown_cleaner \
  --input-dir /path/to/md \
  --output-dir /path/to/md_cleaned
```
