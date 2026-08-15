"""OpenAI wire-format helpers: request model, chunk framing, error bodies."""

from __future__ import annotations

import json
import time
from typing import Any
import uuid

from pydantic import BaseModel, ConfigDict, Field


class ChatCompletionRequest(BaseModel):
    """Deliberately permissive.

    Clients unconditionally send ``temperature``, ``top_p``, ``stop``, sometimes
    ``tools``. DeepTutor picks its own model parameters from the partner's
    ``llm_selection``, so these are accepted and ignored. A strict model with
    ``extra="forbid"`` would 422 every client on its very first request.
    """

    model_config = ConfigDict(extra="allow")

    model: str = ""
    messages: list[dict[str, Any]] = Field(default_factory=list)
    stream: bool = False
    user: str = ""


def completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def chunk(
    completion: str,
    model: str,
    *,
    delta: dict[str, Any] | None = None,
    finish_reason: str | None = None,
    created: int | None = None,
) -> str:
    """One ``data:`` line of a streaming response."""
    body = {
        "id": completion,
        "object": "chat.completion.chunk",
        "created": created or int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta if delta is not None else {},
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(body, ensure_ascii=False)}\n\n"


def completion(
    completion_ref: str, model: str, text: str, *, created: int | None = None
) -> dict[str, Any]:
    """A non-streaming ``chat.completion`` response body."""
    return {
        "id": completion_ref,
        "object": "chat.completion",
        "created": created or int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def error_body(message: str, *, err_type: str = "invalid_request_error", code: str = "") -> dict:
    """OpenAI's error envelope. Clients display ``message`` verbatim, so it
    doubles as the place to explain what went wrong."""
    return {"error": {"message": message, "type": err_type, "param": None, "code": code or None}}


DONE = "data: [DONE]\n\n"
# SSE comment. Keeps a phone (and any proxy in between) from timing out a long
# turn; clients ignore comment lines.
KEEPALIVE = ": ping\n\n"
