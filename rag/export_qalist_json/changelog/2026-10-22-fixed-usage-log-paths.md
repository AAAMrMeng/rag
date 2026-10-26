# 2026-10-22 固定且分离的用量日志默认路径

- 清洗默认记录到仓库根目录的 `model_usage_logs/cleaning/requests.jsonl`，评估默认记录到 `model_usage_logs/evaluation/requests.jsonl`；不再根据各自的 `--output` 推导日志路径。
- 保留 `--usage-log PATH` 覆盖默认路径、日志目标冲突检查、逐请求追加记录和每轮 `run_id` 区分。
- 更新 CLI 帮助、README、架构说明、忽略规则和离线测试。旧输出同名日志不会被移动或删除；如需续写旧日志，可显式指定 `--usage-log`。
- 验证：运行 `python3 -m unittest discover -s export_qalist_json/tests`，检查两侧自定义输出和 `--usage-log` 覆盖行为。
- 回退：恢复两侧 CLI 的旧默认路径计算逻辑，并同步回退帮助、文档和测试；日志数据无需转换。
