"""Long-connection event loop and RAG message handling."""

import asyncio
from typing import Any

from rag_runtime import RAGService, ServiceConfig

from .config import FeishuAppConfig
from .preflight import import_channel_class
from .utils import (
    MessageDeduplicator,
    format_message_debug,
    get_message_text,
    should_answer_message,
    split_reply,
)


async def run_bot(
    feishu_config: FeishuAppConfig,
    rag_config: ServiceConfig,
) -> None:
    """Connect to Feishu and dispatch inbound messages to the RAG service."""
    channel_class = import_channel_class()
    channel = channel_class(
        app_id=feishu_config.app_id,
        app_secret=feishu_config.app_secret,
    )
    rag = RAGService(rag_config)
    deduplicator = MessageDeduplicator(feishu_config.dedup_ttl_seconds)
    rag_semaphore = asyncio.Semaphore(feishu_config.max_concurrent_requests)
    background_tasks: set[asyncio.Task[Any]] = set()

    if rag_config.preload_index:
        print("[feishu-longconn] loading Milvus index...")
        await asyncio.to_thread(rag.get_index)
    print(
        "[feishu-longconn] RAG ready:",
        f"mode={rag_config.retrieval_mode}",
        f"rerank={rag_config.rerank_enabled}",
        f"top_k={rag_config.retrieval_top_k}",
        f"candidate_top_k={rag_config.hybrid_top_k}",
        f"preload_index={rag_config.preload_index}",
    )

    async def process_message(message: Any, message_id: str) -> None:
        if not should_answer_message(message, feishu_config.require_mention):
            return

        text = get_message_text(message, bot_name=feishu_config.bot_name)
        chat_id = str(getattr(message, "chat_id", "") or "")
        if not chat_id:
            return

        print(
            "[feishu-longconn] inbound:",
            f"chat_type={getattr(message, 'chat_type', '')!r}",
            f"message_id={message_id!r}",
            f"text={text!r}",
        )
        try:
            async with rag_semaphore:
                answer = await asyncio.to_thread(rag.ask, text)
        except Exception as exc:
            print(f"[feishu-longconn][rag-error] {type(exc).__name__}: {exc}")
            error_id = message_id[-12:] if message_id else "unknown"
            answer = f"查询服务暂时不可用，请稍后重试。错误编号：{error_id}"

        chunks = list(split_reply(answer, feishu_config.reply_chunk_size))
        for position, chunk in enumerate(chunks, start=1):
            send_options = {"reply_to": message_id} if message_id else None
            send_result = None
            for attempt in range(feishu_config.send_retries):
                try:
                    send_result = await channel.send(
                        chat_id,
                        {"text": chunk},
                        send_options,
                    )
                    if bool(getattr(send_result, "success", False)):
                        break
                except Exception as exc:
                    print(
                        "[feishu-longconn][send-error]",
                        f"part={position}/{len(chunks)}",
                        f"attempt={attempt + 1}/{feishu_config.send_retries}",
                        f"error={type(exc).__name__}: {exc}",
                    )
                if attempt < feishu_config.send_retries - 1:
                    await asyncio.sleep(min(2**attempt, 4))
            if not bool(getattr(send_result, "success", False)):
                raise RuntimeError(
                    f"Failed to send reply part {position}/{len(chunks)} "
                    f"after {feishu_config.send_retries} attempts."
                )
            print(
                "[feishu-longconn] outbound:",
                f"part={position}/{len(chunks)}",
                f"chars={len(chunk)}",
                f"result={send_result!r}",
            )

    async def on_message(message: Any) -> None:
        """Acknowledge delivery quickly and process the RAG request in background."""
        if feishu_config.debug_full_message:
            print("[feishu-longconn] full inbound message:")
            print(format_message_debug(message))
        message_id = str(
            getattr(message, "message_id", "")
            or getattr(message, "id", "")
            or ""
        )
        if not deduplicator.accept(message_id):
            print(f"[feishu-longconn] duplicate ignored: {message_id}")
            return
        task = asyncio.create_task(process_message(message, message_id))
        background_tasks.add(task)

        def finish_task(done_task: asyncio.Task[Any]) -> None:
            background_tasks.discard(done_task)
            if done_task.cancelled():
                return
            error = done_task.exception()
            if error is not None:
                print(
                    "[feishu-longconn][background-error] "
                    f"{type(error).__name__}: {error}"
                )

        task.add_done_callback(finish_task)

    async def on_error(error: Any) -> None:
        print(f"[feishu-longconn][channel-error] {error!r}")

    channel.on("message", on_message)
    channel.on("error", on_error)

    print("[feishu-longconn] connecting...")
    await channel.connect()
