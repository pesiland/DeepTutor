"""Recorded-shape DeepTutor frames.

These mirror what `WS /api/v1/partners/{id}/ws` emits — every chat-loop
StreamEvent wrapped as ``{"type": "stream_event", "event": {...}}``, then a
terminal ``content`` and ``done``. Keeping them in one place makes this the
canary: if a DeepTutor upgrade changes the metadata contract, these fixtures are
what to re-record.
"""

from __future__ import annotations

from typing import Any


def event(event_type: str, content: str = "", **metadata: Any) -> dict[str, Any]:
    return {
        "type": "stream_event",
        "event": {
            "type": event_type,
            "source": "chat",
            "stage": "",
            "content": content,
            "metadata": metadata,
        },
    }


def final_delta(text: str, call_id: str = "final") -> dict[str, Any]:
    """A token of the finish round — the answer's tail."""
    return event("content", text, call_id=call_id, call_kind="llm_final_response")


def narration_delta(text: str, call_id: str) -> dict[str, Any]:
    """A token of a narration round, whose fate the closing PROGRESS decides."""
    return event("content", text, call_id=call_id)


def narration_end(call_id: str, *, answer_visible: bool) -> dict[str, Any]:
    return event(
        "progress",
        "",
        call_id=call_id,
        trace_kind="call_status",
        call_state="complete",
        call_role="narration",
        answer_visible=answer_visible,
    )


def tool_result_with_artifact(
    path: str, filename: str, mime_type: str = "image/png", size_bytes: int = 2048
) -> dict[str, Any]:
    return event(
        "tool_result",
        "",
        tool_metadata={
            "artifacts": [
                {
                    "filename": filename,
                    "path": path,
                    "relative_path": filename,
                    "url": f"/api/outputs/{filename}",
                    "size_bytes": size_bytes,
                    "mime_type": mime_type,
                }
            ]
        },
    )


def terminal(content: str) -> list[dict[str, Any]]:
    return [{"type": "content", "content": content}, {"type": "done"}]
