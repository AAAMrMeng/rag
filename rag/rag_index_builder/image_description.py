"""Multimodal image-description client used during indexing."""

from typing import Any, Dict

from rag_common import (
    api_headers,
    api_url,
    apply_generation_config,
    chat_response_text,
    configured_timeout,
    encode_image_data_url,
    log_message,
    post_json,
    preview_text,
)
from rag_common.defaults import DEFAULT_IMAGE_DESCRIPTION_TIMEOUT

IMAGE_DESCRIPTION_PROMPT_VERSION = "v2-short-summary"
IMAGE_DESCRIPTION_PROMPT = (
    "Describe this image in one short sentence of no more than 20 words. "
    "Give only a high-level summary. Do not enumerate labels, arrows, boxes, or text."
)


def generate_image_description(
    image_path: str,
    api_endpoint: str,
    model_name: str,
    generation_config: Dict[str, Any],
    retries: int = 3,
    vllm_api_key: str = "EMPTY",
) -> str:
    """Call the multimodal service to generate a short image description."""
    if retries <= 0:
        raise ValueError("retries must be greater than zero.")
    payload = apply_generation_config(
        {
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": encode_image_data_url(image_path)},
                        },
                        {
                            "type": "text",
                            "text": IMAGE_DESCRIPTION_PROMPT,
                        },
                    ],
                }
            ],
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        generation_config,
        include_thinking_budget=False,
    )

    response = post_json(
        api_url(api_endpoint, "chat/completions"),
        payload,
        api_headers(vllm_api_key),
        read_timeout=configured_timeout(
            "RAG_IMAGE_DESCRIPTION_TIMEOUT",
            DEFAULT_IMAGE_DESCRIPTION_TIMEOUT,
        ),
        retries=retries,
    )
    if response.status_code == 200:
        return chat_response_text(response.json(), "Image description")
    log_message(
        "WARN",
        f"Image description failed with status {response.status_code}: "
        f"{preview_text(response.text, 240)}",
    )
    raise RuntimeError(
        f"Image description failed: {response.status_code} "
        f"{preview_text(response.text, 240)}"
    )
