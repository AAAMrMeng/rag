# 记录请求结束原因并移除 token 上限的续传影响

## 变更摘要

- 清洗与评估的文本、视觉请求均从 Chat Completions 首个 choice 记录 `finish_reason` 到逐请求 JSONL；服务端未返回或请求失败时记录 `null`。
- 文本及视觉 `max_tokens` 不再参与清洗、评估的 case 处理签名，改变请求上限不重跑已有相同源内容的已完成 case。
- 图片概要缓存键仍区分视觉请求的最大输出 token 数；因失败或人工重试而重新生成图片概要时，会按新上限生成新缓存项。
- 对旧版含 token 上限的处理签名，仅在重算完全匹配时迁移已有 case 签名。默认上限和未变更的自定义上限自动尝试；旧自定义上限已更改时，通过 `--previous-max-tokens` 指定旧值。

## 涉及文件与兼容性

涉及 `llm_client.py`、`pipeline.py`、`evaluation.py`、两个 CLI、README、架构说明和对应测试。最终 QA/评估 JSON schema、清洗/评估提示词和评分公式不变。旧逐请求日志没有保存的 `finish_reason` 无法补录；旧断点签名无法验证时仍按原逻辑重新处理，不会猜测复用。

## 验证

`python3 -m unittest discover -s export_qalist_json/tests -q`：117 项通过；`git diff --check` 通过。测试覆盖文本与视觉 `finish_reason`、token 上限不影响新签名、旧签名迁移及续传。

## 回退

恢复本次涉及的代码、文档和测试。若已将旧断点迁移成不含 token 上限的新签名，回退后应使用迁移前的断点备份或重新运行；不要手工篡改签名来强行复用结果。
