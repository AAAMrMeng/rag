"""Multimodal image-description client used during indexing."""

from typing import Any, Dict

import requests

from rag_common import (
    api_headers,
    api_url,
    apply_generation_config,
    chat_response_text,
    encode_image_data_url,
    log_message,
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
                            "text": (
                                "Describe this image in one short sentence of no more "
                                "than 20 words. Give only a high-level summary. Do not "
                                "enumerate labels, arrows, boxes, or text."
                            ),
                        },
                    ],
                }
            ],
            "max_tokens": 102400,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        generation_config,
        include_thinking_budget=False,
    )

    for attempt in range(retries):
        try:
            response = requests.post(
                api_url(api_endpoint, "chat/completions"),
                json=payload,
                headers=api_headers(vllm_api_key),
                timeout=None,
            )
            if response.status_code == 200:
                return chat_response_text(response.json(), "Image description")
            log_message(
                "WARN",
                f"Image description attempt {attempt + 1}/{retries} failed "
                f"with status {response.status_code}: {response.text}",
            )
            if attempt == retries - 1:
                raise RuntimeError(
                    f"Image description failed after {retries} attempts: "
                    f"{response.text}"
                )
        except requests.exceptions.RequestException as exc:
            log_message(
                "WARN",
                f"Image description attempt {attempt + 1}/{retries} "
                f"request error: {exc}",
            )
            if attempt == retries - 1:
                raise
        except (ValueError, TypeError) as exc:
            log_message(
                "WARN",
                f"Image description attempt {attempt + 1}/{retries} "
                f"malformed response: {exc}",
            )
            if attempt == retries - 1:
                raise
    raise RuntimeError("Unexpected end of retry loop")
