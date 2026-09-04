# 飞书长连接 RAG 机器人

## 目录职责

- `config.py`：读取并校验飞书 TOML 配置。
- `preflight.py`：检查飞书凭据、模型服务、tokenizer 和 Milvus。
- `utils.py`：消息清洗、回复分段和重复消息抑制。
- `bot.py`：长连接生命周期、事件分发和 RAG 回复。
- `cli.py` / `__main__.py`：独立模块入口。
- `config.toml`：本机飞书应用配置。

## 飞书开放平台配置

1. 启用机器人能力。
2. 添加接收消息和 `im:message:send_as_bot` 权限。
3. 在“事件与回调”中选择“使用长连接接收事件”。
4. 订阅 `im.message.receive_v1`。
5. 发布应用版本，并将机器人加入目标群聊。

## 安装依赖

```bash
cd /data/zirui/Kbase/rag
python -m pip install -r feishu_longconn_bot/requirements.txt
```

## 配置应用

`config.toml` 已加入 `.gitignore`，用于保存本机凭据。编辑
`feishu_longconn_bot/config.toml`：

```toml
[feishu]
app_id = "cli_xxx"
app_secret = "xxx"
bot_name = "8650 CE Robot"
base_url = "https://open.feishu.cn"
require_mention = true
debug_full_message = false
reply_chunk_size = 3500
dedup_ttl_seconds = 600
max_concurrent_requests = 2
send_retries = 3
```

填写凭据后建议限制文件权限：

```bash
chmod 600 /data/zirui/Kbase/rag/feishu_longconn_bot/config.toml
```

`FEISHU_APP_ID`、`FEISHU_APP_SECRET`、`FEISHU_BOT_NAME`、`FEISHU_BASE_URL`、
`FEISHU_REQUIRE_MENTION`、`FEISHU_DEBUG_FULL_MESSAGE`、
`FEISHU_REPLY_CHUNK_SIZE` 和
`FEISHU_DEDUP_TTL_SECONDS`、`FEISHU_MAX_CONCURRENT_REQUESTS` 和
`FEISHU_SEND_RETRIES` 环境变量可以覆盖对应 TOML 配置。

Embedding API 使用 served model name `models--BAAI--bge-m3`；本地 tokenizer
仍由 `RAG_EMBEDDING_TOKENIZER=/data/zirui/models--BAAI--bge-m3` 指定。

默认使用 `RAG_PRELOAD_INDEX=true` 在启动时预热索引。设置为 `false` 后，索引只在
首个技术查询到来时加载，普通闲聊不依赖 Milvus。

## 检查与启动

```bash
cd /data/zirui/Kbase/rag

python -m feishu_longconn_bot --check
python -m feishu_longconn_bot
```

也可以使用 RAG 目录中的启动脚本：

```bash
bash /data/zirui/Kbase/rag/start_feishu_longconn_bot.sh --check
bash /data/zirui/Kbase/rag/start_feishu_longconn_bot.sh
```

自定义配置文件：

```bash
python -m feishu_longconn_bot --config /path/to/config.toml
```
