"""Constants shared by the retrieval pipeline."""

from rag_common.defaults import (
    DEFAULT_CANDIDATE_TOP_K,
    DEFAULT_RERANK_ENDPOINT,
    DEFAULT_RERANK_MODEL,
    DEFAULT_RETRIEVAL_MODE,
)

DEFAULT_HYBRID_TOP_K = DEFAULT_CANDIDATE_TOP_K

RETRIEVAL_QUERY_MODES = {
    "dense": "default",
    "sparse": "sparse",
    "hybrid": "hybrid",
}

QUERY_ROUTER_SYSTEM_PROMPT = """You are a query-routing classifier for a technical
knowledge-base assistant.
Decide whether the user's message should use technical document retrieval.

Return RETRIEVE for questions about technology, engineering, hardware, software, code,
debugging, configuration, products, specifications, standards, technical terminology,
or follow-up questions that may depend on technical context.

Return DIRECT for greetings, thanks, casual conversation, social chat, emotions, and
clearly non-technical requests that do not need the technical knowledge base.

When the intent is ambiguous, return RETRIEVE. Output exactly one word: RETRIEVE or DIRECT."""

DIRECT_CHAT_SYSTEM_PROMPT = """You are a friendly conversational assistant.
The user's message does not require the technical knowledge base. Reply directly,
naturally, and concisely in the user's language. Do not mention retrieval, routing,
classifiers, or the knowledge base."""

RAG_ANSWER_SYSTEM_PROMPT = """You are a technical retrieval-augmented assistant.
Use only the supplied evidence to answer the user's question. If the evidence is
insufficient, say so explicitly. Give each conclusion once, avoid restating the
question or repeating earlier passages, and stop as soon as the answer is complete.
Reply clearly and concisely in the user's language."""

RAG_MULTIMODAL_SYSTEM_PROMPT = """You are a technical multimodal
retrieval-augmented assistant. Use only the supplied text and visual evidence to
answer the user's question. If the evidence is insufficient, say so explicitly.
Give each conclusion once, avoid restating the question or repeating earlier
passages, and stop as soon as the answer is complete. Reply clearly and concisely
in the user's language."""
