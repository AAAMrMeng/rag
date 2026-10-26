# issue 记录核对与交叉重判（2026-10-21）

- 维度分支只校验十二项分值结构、范围和理由；issue 分支独立校验证据定位，逐条做完整语境复核。各分支只对自身错误重试，受现有 `semantic_retries` 预算限制。
- issue 重判后保留已获支持记录，先按八字段一对一精确匹配；仅摘录不同且六个分类定位字段一致时，另行判断是否为同一缺陷的等价摘录。未匹配旧项须独立判定正确撤销或错误删除；新获支持项加入记录。重复 issue 不再被集合式比较静默合并。
- 两条独立判断完成后才做硬维度与严重 issue 一致性检查。首次冲突时两条分支从原始输入完整重判一次；再次冲突则留存两轮判断于断点，case 评估失败、待人工复核。不自动改分或增删 issue。
- 断点新增 `cross_check_history`、`issue_excerpt_history`、`supported_issue_ledger`；原有 issue 复核与删除核对历史增加交叉轮次。导出结构仍为 2.2，评分公式仍为 1.0；提示词版本升至 3.1，旧评估完成结果不会按新口径复用。

涉及文件：`evaluation.py`、`evaluation_prompts.py`、`tests/test_evaluation.py`、`README.md`、`ARCHITECTURE.md` 及本记录。

验证：`python3 -m unittest discover -s export_qalist_json/tests -q`（95 项通过）；`python3 -m compileall -q export_qalist_json`；`git diff --check`。尚未运行真实远端模型评估。

回退：恢复上述代码、测试及文档至 3.0 版流程，使用与回退后提示词版本匹配的评估断点；不要把 3.1 断点结果当作 3.0 结果复用。
