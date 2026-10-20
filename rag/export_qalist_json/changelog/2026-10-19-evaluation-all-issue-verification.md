# 所有评估 issue 均经完整语境复核（2026-10-19）

- `evaluation.py`：通过结构校验后，将当前 case 的全部 issue（含 `minor`）一次提交完整语境复核；不再仅筛选 `major/critical`。复核不支持则按既有语义重试预算要求评估模型重判，复核不确定或响应无效则将 case 标为评估失败。无 issue 的 case 不增加调用。
- `evaluation_prompts.py`：复核提示词由“严重 issue”改为“每条 issue”，评估提示词版本由 2.3 升为 2.4，触发处理签名变化。评估输出 Schema 仍为 2.2，评分公式不变。
- `tests/test_evaluation.py`：新增 `minor missing_valid_qa` 把提单编号误判为回答时由完整语境复核拒绝并重评的回归测试，以及 `minor` issue 获支持后才导出的测试。
- `README.md`、`ARCHITECTURE.md`：同步复核范围、额外模型调用与失败处理说明。清洗阶段的覆盖审计未改变。

验证：`python3 -m unittest discover -s export_qalist_json/tests -q`；`python3 -m compileall -q export_qalist_json`；`git diff --check`。

回退：恢复本次修改前的复核筛选、提示词及测试；重评时使用与恢复后处理签名匹配的新断点路径，保留旧结果作对照。
