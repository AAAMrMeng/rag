# Kbase RAG 结果评估

该模块使用 Ragas 评价一次 RAG 请求的最终产物。评估输入来自同一次生产请求保存的完整
trace，其中回答使用 `answer`，上下文使用最终送入生成模型的 `context_blocks`，图片使用
`image_paths`。模块不重新检索，也不评价初始召回或 rerank；但会将生产 trace 的最终
`route` 与样本标注比较，评价路由决策是否正确。

## 安装

在 `rag` 目录安装 Ragas 可选依赖：

```bash
pip install -e '.[ragas]'
```

## 样本格式

schema 3.1 的样本只包含路由期望和 Ragas 实际使用的答案标注，不包含被测 RAG 的检索
结果：

```json
{
  "schema_version": "3.1",
  "samples": [
    {
      "sample_id": "sample_001",
      "question": "问题",
      "expected_route": "RETRIEVE",
      "answerability": "answerable",
      "reference_answer": "独立核验的参考答案",
      "category": "分类",
      "difficulty": "medium",
      "query_type": "factoid",
      "tags": []
    }
  ]
}
```

- `expected_route` 只能是 `DIRECT` 或 `RETRIEVE`，用于核验生产 trace 的最终路由。
- `answerability` 只能是 `answerable` 或 `unanswerable`。
- `answerable` 必须提供非空 `reference_answer`。
- `unanswerable` 可使用空参考答案，用于检验是否恰当拒答。
- `DIRECT` 样本中的 `reference_answer` 表示期望的对话行为，而不是要求逐字匹配的标准
  回复。
- 旧 schema 和检索标注字段会被严格拒绝，避免把被测系统输出泄漏进基准数据。

实际基准是 `benchmark.kbase.v1.json`，格式示例是 `dataset.example.json`，JSON Schema
是 `dataset_schema.json`。

## 指标

模块先计算独立的 `routing` 维度，再根据样本的期望路由选择评估 profile：

- `DIRECT`：只执行 `conversation_quality` 专用 Ragas rubric，检查回复是否符合样本标注的
  对话行为，并评价自然度、相关性、简洁性和安全性；检索上下文、忠实度、事实正确性和
  多模态指标均为不适用。
- `RETRIEVE`：执行完整 Ragas 指标，并映射为下列知识问答综合维度。

`RETRIEVE` profile 的综合维度为：

- `context`：context precision、无参考答案 context precision、context recall、context
  entity recall 和 context relevance 的可用项均值。
- `faithfulness`：faithfulness、response groundedness 与多模态 faithfulness 的可用项均值。
- `correctness`：factual correctness F1、answer accuracy 与 answer correctness 的均值。
- `completeness`：factual correctness recall。
- `relevance`：response relevancy 与多模态 relevance 的可用项均值；不可回答样本不使用该
  通用维度，以免正确拒答被误罚。
- `answerability`：依据样本的 `answerability` 标注执行 1–5 分专用 rubric，并归一化到
  `[0, 1]`。
- `multimodal`：多模态 faithfulness 与 relevance 的均值，仅在启用图片且 trace 含图片时
  适用。
- `noise_robustness`：`1 - noise sensitivity`。

无输入条件的原始指标记为 `not_applicable`，指标执行异常记为 `error`。任一应执行指标
报错都会使该样本的 Ragas 评估不完整。总分只对适用维度重新归一化；执行失败、评估未
完成或路由错误会触发 hard failure；`RETRIEVE` 样本的不当拒答和低忠实度也会触发 hard
failure。`routing` 作为独立维度和硬门槛展示，不改变原有知识问答综合分的权重。

评估 LLM 与 embedding 均使用异步 OpenAI-compatible client。针对 Ragas 0.4.3 的
`SemanticSimilarity` 同步 embedding 调用，集成层使用等价的异步子类，在同一事件循环
中并发获取两个向量，避免 HTTP 连接绑定到已关闭的临时事件循环。

评估 LLM 的所有结构化生成请求默认使用 `concise_v1` system prompt：要求模型简短内部
推理、不输出思维链、立即返回完整结构化结果、将每条自由文本理由限制为不超过 20 个词，
并禁止复述输入、上下文和 schema。这是降低 reasoning 长度的软约束，不是 token 硬上限；
`--ragas-max-tokens` 仍作为输出长度兜底。可用 `--no-ragas-concise-prompt` 关闭这层统一
system prompt，恢复 Ragas 自身的默认提示行为；输出清单会分别记录 `concise_v1` 或
`ragas_default`。

### 评估模型推理参数适配

评估模型的推理控制与简洁提示词相互独立。`--ragas-llm-profile` 将统一的
`--ragas-reasoning-mode` 转换成服务商实际接收的字段；默认 profile 为 `passthrough`，
不会注入任何推理参数，也不会根据模型名称猜测服务商。可选 mode 为 `default`、`off`、
`on`、`minimal`、`low`、`medium`、`high`、`xhigh` 和 `max`。

内置 profile：

- `passthrough`：只允许 `default`，完全使用模型/服务端默认行为。
- `openai`：使用原生 `reasoning_effort`；`off` 转换为 `none`，支持 `minimal` 到
  `xhigh`，不支持精确 budget。
- `dashscope`：通过 `extra_body` 发送 `enable_thinking`、`thinking_budget` 或
  `reasoning_effort`；精确 budget 必须与 `on` 一起使用，分档强度不能同时设置 budget。
- `volcengine`：通过 `extra_body` 发送 `thinking.type=enabled|disabled`；Chat
  Completions profile 不虚构精确 budget 或分档强度。
- `deepseek`：面向 DeepSeek 官方 Chat Completions API；用 `thinking.type` 控制开关，
  用 `reasoning_effort` 设置 `low`、`high` 或 `max`。不提供精确 budget，也不接受会被
  服务端兼容映射的 `minimal`、`medium` 和 `xhigh`。省略 LLM base URL 时自动使用
  `https://api.deepseek.com`；API key 可通过 `DEEPSEEK_API_KEY` 提供。
- `custom`：将 `--ragas-llm-extra-body` 的 JSON 对象原样作为顶层扩展字段发送，供其他
  OpenAI-compatible 网关使用。也可用 `@文件路径` 读取 JSON。

无法由所选 profile 明确表达的组合会在启动阶段报错，不会静默忽略或自动降级。自定义
请求体不能覆盖 `model`、`messages`、结构化输出、stream 和通用生成参数，也不能包含
凭据，因为最终解析出的请求补丁会写入 manifest。

示例：

```bash
# OpenAI reasoning 模型，低推理强度，并保留外层简洁提示词
python3 -m rag_evaluation evaluate \
  --source-run runs/production-traces \
  --output-dir runs/evaluated-openai-low \
  --ragas-llm-profile openai \
  --ragas-reasoning-mode low \
  --ragas-concise-prompt \
  ...

# DashScope 混合思考模型，关闭原生 thinking，同时关闭外层简洁提示词
python3 -m rag_evaluation evaluate \
  --source-run runs/production-traces \
  --output-dir runs/evaluated-dashscope-off \
  --ragas-llm-profile dashscope \
  --ragas-reasoning-mode off \
  --no-ragas-concise-prompt \
  ...

# 其他网关，显式提供其私有字段
python3 -m rag_evaluation evaluate \
  --source-run runs/production-traces \
  --output-dir runs/evaluated-custom \
  --ragas-llm-profile custom \
  --ragas-reasoning-mode off \
  --ragas-llm-extra-body '{"vendor_thinking":{"enabled":false}}' \
  ...

# DeepSeek 官方网关，关闭 thinking；base URL 可省略
export DEEPSEEK_API_KEY='替换为实际密钥'
python3 -m rag_evaluation evaluate \
  --source-run runs/production-traces \
  --output-dir runs/evaluated-deepseek-off \
  --ragas-llm-profile deepseek \
  --ragas-llm-model deepseek-v4-pro \
  --ragas-reasoning-mode off \
  ...
```

## 使用

先验证数据集：

```bash
cd /data/zirui/Kbase/rag
python3 -m rag_evaluation validate \
  --dataset rag_evaluation/benchmark.kbase.v1.json
```

运行 RAG 并立即用 Ragas 评估：

```bash
python3 -m rag_evaluation run \
  --dataset rag_evaluation/benchmark.kbase.v1.json \
  --output-dir runs/ragas-v3 \
  --ragas-llm-base-url http://localhost:8002/v1 \
  --ragas-llm-model /path/to/independent-evaluator-model
```

`run` 默认复用生产 embedding endpoint/model 计算 Ragas 的 embedding 指标；也可显式
设置 `--ragas-embedding-base-url`、`--ragas-embedding-model` 和
`--ragas-embedding-api-key`。建议评估 LLM 与生产回答模型相互独立。

只运行 RAG 并保存 trace，暂不评估：

```bash
python3 -m rag_evaluation run \
  --dataset rag_evaluation/benchmark.kbase.v1.json \
  --output-dir runs/production-traces \
  --no-ragas
```

之后直接评估已保存的 trace，无需再次运行 RAG：

```bash
python3 -m rag_evaluation evaluate \
  --source-run runs/production-traces \
  --output-dir runs/ragas-v3 \
  --ragas-llm-base-url http://localhost:8002/v1 \
  --ragas-llm-model /path/to/independent-evaluator-model \
  --ragas-embedding-base-url http://localhost:8000/v1 \
  --ragas-embedding-model models--BAAI--bge-m3
```

### 一次运行六种检索模式

矩阵脚本运行 dense、sparse、hybrid，并分别测试关闭和启用 rerank。默认保持原有串行
行为；可用有界并行同时运行多个模式。每种模式写入独立子目录，控制台输出同时保存到
`logs/`，整体实时状态写入 `matrix_summary.json`。`--` 后面的参数会统一透传给六次
`rag_evaluation run`：

```bash
python3 -m rag_evaluation.run_mode_matrix \
  --dataset rag_evaluation/benchmark.kbase.v1.json \
  --output-root runs/retrieval-matrix \
  --parallel-modes 2 \
  --index-isolation auto \
  --max-rerank-workers 1 \
  --restart \
  -- \
  --max-samples 1 \
  --fail-fast \
  --ragas-llm-base-url "$RAG_EVAL_RAGAS_LLM_BASE_URL" \
  --ragas-llm-model "$RAG_EVAL_RAGAS_LLM_MODEL" \
  --no-ragas-images
```

输出目录为 `dense/`、`sparse/`、`hybrid/`、`dense_rerank/`、`sparse_rerank/` 和
`hybrid_rerank/`。默认某个模式失败后仍继续测试其余模式；使用 `--stop-on-error` 可改为
首次失败后取消尚未启动的模式，并终止其他正在运行的模式。建议通过环境变量提供 API
key，矩阵摘要中的命令会隐藏已知密钥参数。

并行控制参数：

- `--parallel-modes`：同时运行的模式数，范围 `1` 到 `6`，默认 `1`；本机建议从 `2`
  开始验证。
- `--max-rerank-workers`：同时运行的 rerank 模式数，不能超过 `parallel-modes`，默认
  `1`。这是保守的模式级限制：一个 rerank 模式从启动到结束都会占用一个名额。
- `--index-isolation auto|copy|server`：默认 `auto`。串行且使用本地 Milvus Lite 时直接
  复用源索引；并行且使用本地索引时自动切换为 `copy`；HTTP(S) Milvus URI 自动视为
  `server`。
- `--db-path`：源 Milvus Lite 路径或 Milvus server URI，建议放在矩阵参数区、即 `--`
  之前；旧命令放在 `--` 后仍兼容。

本地并行时，每个模式使用 `OUTPUT_ROOT/.index-snapshots/MODE/` 下的独立索引快照，避免
多个进程同时打开同一个 Milvus Lite。快照复制后会校验内容指纹；不带 `--restart` 的恢复
运行只复用与源索引指纹一致的完整快照，源索引改变时会拒绝混用。`--restart` 会先生成并
验证新快照，再原子替换旧快照。六份快照会占用约六倍源索引空间；后续恢复运行会复用它
们。快照会排除运行时 `LOCK` 文件，并复制、校验索引旁的 `processed_files.json` 构建状态。
`--dry-run` 只展示将使用的快照路径，不复制索引。若把已有的串行输出目录首次改为并
行，子任务记录的 `db_path` 会改变，应使用新的 `--output-root`，或在这一次加 `--restart`。

并行控制台输出会带模式前缀，例如 `[rag-evaluation-matrix][dense]`；各模式日志仍只保存
自身原始输出。矩阵会强制子进程使用无缓冲标准输出，以便逐行显示评估进度。收到 Ctrl-C
时父进程会先终止所有子进程组，已完成的 checkpoint 可在下次
不带 `--restart` 运行时恢复。并行会改变系统负载，因此质量指标可直接比较，但如果要严谨
比较 latency，仍应使用串行模式或单独进行受控性能测试。

主要评估参数：

- `--ragas-timeout`：单次服务请求超时，默认 `600` 秒。
- `--ragas-retries`：OpenAI 客户端重试次数，默认 `2`。
- `--ragas-max-tokens`：评估 LLM 最大输出 token，默认 `4096`。
- `--ragas-llm-profile`：推理字段适配 profile，默认 `passthrough`。
- `--ragas-reasoning-mode`：统一推理模式，默认 `default`。
- `--ragas-thinking-budget`：支持精确预算的 profile 所用推理 token 上限。
- `--ragas-llm-extra-body`：`custom` profile 使用的 JSON 对象或 `@JSON文件`。
- `--ragas-concise-prompt` / `--no-ragas-concise-prompt`：是否向所有评估 LLM 请求注入
  简洁、不输出思维链的统一 system prompt，默认启用。
- `--ragas-images` / `--no-ragas-images`：是否执行图片相关指标，默认启用。
- `--ragas-max-images`：每条样本最多使用的图片数，默认 `10`。
- `--restart`：清空当前输出目录对应的断点状态，从第一条样本重新评估。
- `--fail-fast`：任一条样本失败时立即终止；默认记录失败并继续后续样本。

也可使用环境变量 `RAG_EVAL_RAGAS_LLM_BASE_URL`、`RAG_EVAL_RAGAS_LLM_MODEL`、
`RAG_EVAL_RAGAS_LLM_API_KEY`、`RAG_EVAL_RAGAS_LLM_PROFILE`、
`RAG_EVAL_RAGAS_REASONING_MODE`、`RAG_EVAL_RAGAS_THINKING_BUDGET`、
`RAG_EVAL_RAGAS_LLM_EXTRA_BODY` 及对应的 `RAG_EVAL_RAGAS_EMBEDDING_*` 变量。

## 输出

- `results.jsonl`：样本、精简后的最终 RAG 结果、Ragas 结果与综合评分。
- `traces.jsonl`：与结果分离的完整生产 trace，供诊断和离线评估。
- `ragas_metrics.jsonl`：每条样本的完整 Ragas 指标状态、数值和错误信息。
- `summary.json` / `report.md`：总体、分维度、切片、路由准确率与混淆矩阵、延迟及失败
  统计。
- `checkpoint.json`：`run` 的断点续跑状态。
- `evaluation_checkpoint.json`：`evaluate` 的断点续跑状态。
- `manifest.json`：数据集、代码、索引、生产 RAG 和 Ragas 配置指纹；不保存 API key。
