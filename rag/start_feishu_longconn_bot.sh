#!/usr/bin/env bash
set -euo pipefail

feishu_rag_dir="/data/zirui/Kbase/rag"

cd "${feishu_rag_dir}"
exec python -u -m feishu_longconn_bot "$@"
