"""Translation between DeepTutor's partner protocol and the OpenAI wire format.

This module is deliberately **pure**: no I/O, no network, no clock beyond what
is passed in. It is the part most exposed to upstream drift, so it must stay
testable from recorded frame fixtures alone.

Two directions:

* :class:`ReplyAssembler` — DeepTutor ``stream_event`` frames to OpenAI
  ``chat.completion.chunk`` deltas.
* :func:`parse_content_parts` — OpenAI multimodal message content to the
  ``attachments`` array the partner WebSocket accepts.

## Which DeepTutor text is "the answer"

Mirrors ``deeptutor/services/partners/runtime.py:296-372``, which is where the
canonical reply is assembled:

* ``CONTENT`` events carry a ``call_id``. The round whose
  ``call_kind == "llm_final_response"`` is the finish round — its text is the
  answer's tail.
* Other rounds are narration. A narration round becomes part of the answer only
  when its closing ``PROGRESS`` event (``trace_kind == "call_status"``,
  ``call_state == "complete"``, ``call_role == "narration"``) carries
  ``answer_visible is True``. Otherwise it is progress chatter and is dropped.
* The terminal ``{"type": "content"}`` frame carries the canonical text, which
  is what gets persisted to session history.

We stream optimistically and reconcile against that canonical text at the end,
because the canonical assembly does its own stripping and ``\\n\\n`` joining that
we cannot perfectly predict. See :meth:`ReplyAssembler.finish`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Literal

# Frames whose `metadata.call_kind` marks the round that produces the answer tail.
FINAL_RESPONSE_CALL_KIND = "llm_final_response"

_WS_RE = re.compile(r"\s+")

StreamingMode = Literal["live", "buffered"]


def _norm(text: str) -> str:
    """Whitespace-insensitive form, for comparing streamed vs canonical text."""
    return _WS_RE.sub(" ", text).strip()


@dataclass
class Artifact:
    """A file a tool produced during the turn."""

    filename: str
    path: str
    mime_type: str = ""
    size_bytes: int = 0
    url: str = ""

    @property
    def is_image(self) -> bool:
        return self.mime_type.startswith("image/")


@dataclass
class ReplyAssembler:
    """Turns a stream of partner WS frames into OpenAI content deltas.

    Feed every frame to :meth:`feed`, which returns the text to emit right now
    (possibly empty). When the terminal ``content`` frame arrives, call
    :meth:`finish` for the reconciled tail.

    In ``buffered`` mode nothing is emitted until the end, and the canonical
    text is returned verbatim. That is the guaranteed-correct fallback if the
    heuristics above ever stop matching a future DeepTutor release.
    """

    mode: StreamingMode = "live"
    expose_reasoning: bool = False

    # What the client has actually received (live mode only).
    streamed: str = ""
    canonical: str = ""
    reasoning: str = ""
    artifacts: list[Artifact] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    saw_final_round: bool = False

    # What we would have sent, in both modes — the fallback when no terminal
    # frame arrives.
    _assembled: str = ""
    _final_started: bool = False
    _round_buffers: dict[str, str] = field(default_factory=dict)
    _seen_artifact_keys: set[str] = field(default_factory=set)

    # ── inbound frames ────────────────────────────────────────────────

    def feed(self, frame: dict[str, Any]) -> str:
        """Consume one partner WS frame; return content text to emit now."""
        kind = frame.get("type")
        if kind == "stream_event":
            event = frame.get("event")
            return self._feed_event(event) if isinstance(event, dict) else ""
        if kind == "content":
            self.canonical = str(frame.get("content") or "")
            return ""
        if kind == "error":
            message = str(frame.get("content") or frame.get("detail") or "").strip()
            if message:
                self.errors.append(message)
            return ""
        # done / stopped / proactive / resuming / user_echo carry no answer text.
        return ""

    def _feed_event(self, event: dict[str, Any]) -> str:
        event_type = event.get("type")
        meta = event.get("metadata") or {}
        if not isinstance(meta, dict):
            meta = {}

        if event_type == "content":
            return self._on_content(event, meta)
        if event_type == "progress":
            return self._on_progress(meta)
        if event_type in ("tool_result", "sources"):
            self._harvest_artifacts(meta)
            return ""
        if event_type in ("thinking", "tool_call"):
            if self.expose_reasoning:
                self.reasoning += str(event.get("content") or "")
            return ""
        if event_type == "error":
            message = str(event.get("content") or "").strip()
            if message:
                self.errors.append(message)
        return ""

    def _on_content(self, event: dict[str, Any], meta: dict[str, Any]) -> str:
        text = str(event.get("content") or "")
        if not text:
            return ""
        call_id = str(meta.get("call_id") or "")

        if meta.get("call_kind") == FINAL_RESPONSE_CALL_KIND:
            # The finish round is the answer's tail — safe to stream immediately.
            self.saw_final_round = True
            if not self._final_started:
                self._final_started = True
                # runtime.py joins visible narration to the finish round with a
                # blank line; without it the two run together.
                return self._emit_segment(text)
            return self._emit(text)

        # Narration: hold it until its closing PROGRESS says whether it is part
        # of the answer. Emitting early would leak progress chatter into the reply.
        self._round_buffers[call_id] = self._round_buffers.get(call_id, "") + text
        return ""

    def _on_progress(self, meta: dict[str, Any]) -> str:
        if not (
            meta.get("trace_kind") == "call_status"
            and meta.get("call_state") == "complete"
            and meta.get("call_role") == "narration"
        ):
            return ""
        call_id = str(meta.get("call_id") or "")
        buffered = self._round_buffers.pop(call_id, "")
        if not buffered:
            return ""
        if meta.get("answer_visible") is True:
            return self._emit_segment(buffered)
        if self.expose_reasoning:
            self.reasoning += buffered
        return ""

    def _emit_segment(self, text: str) -> str:
        """Emit text that starts a new visible segment, separated by a blank line."""
        if self._assembled and not self._assembled.endswith(("\n", " ")):
            text = "\n\n" + text
        return self._emit(text)

    def _emit(self, text: str) -> str:
        self._assembled += text
        if self.mode == "buffered":
            return ""
        self.streamed += text
        return text

    def _harvest_artifacts(self, meta: dict[str, Any]) -> None:
        for row in _artifact_rows(meta):
            path = str(row.get("path") or "")
            if not path:
                continue
            key = str(row.get("url") or path)
            if key in self._seen_artifact_keys:
                continue
            self._seen_artifact_keys.add(key)
            self.artifacts.append(
                Artifact(
                    filename=str(row.get("filename") or path.rsplit("/", 1)[-1]),
                    path=path,
                    mime_type=str(row.get("mime_type") or ""),
                    size_bytes=int(row.get("size_bytes") or 0),
                    url=str(row.get("url") or ""),
                )
            )

    # ── terminal reconciliation ───────────────────────────────────────

    def finish(self) -> str:
        """Return the remaining text to emit once the turn is done.

        The canonical terminal frame is authoritative. Three cases:

        * nothing streamed — emit all of it (this is also the ``buffered`` path,
          and the graceful-degradation path when no round was recognised);
        * canonical continues what we streamed — emit only the tail;
        * they diverged — keep what the user already saw and log nothing extra,
          because re-emitting the whole answer would show it twice.
        """
        canonical = self.canonical.strip()
        if not canonical:
            # No terminal frame: a crash, or an error-only turn. Fall back to
            # whatever we assembled but have not yet sent.
            if self.streamed:
                return ""
            return self._assembled.strip() or "\n".join(self.errors)
        if not self.streamed:
            # Nothing sent yet — buffered mode, or no round was recognised.
            return canonical

        streamed_norm = _norm(self.streamed)
        canonical_norm = _norm(canonical)
        if canonical_norm == streamed_norm:
            return ""
        if canonical_norm.startswith(streamed_norm):
            return _tail_after_prefix(canonical, self.streamed)
        return ""

    @property
    def diverged(self) -> bool:
        """True when the streamed text is not a prefix of the canonical text.

        Callers log this: it is the signal that the ``metadata`` heuristics have
        drifted against a new DeepTutor release and ``buffered`` mode is safer.
        """
        canonical = self.canonical.strip()
        if not canonical or not self.streamed:
            return False
        return not _norm(canonical).startswith(_norm(self.streamed))


def _tail_after_prefix(canonical: str, streamed: str) -> str:
    """Return the part of *canonical* following the *streamed* prefix.

    Compares whitespace-insensitively, because the canonical assembly strips and
    re-joins rounds, then walks the raw string so the emitted tail keeps its
    original formatting.
    """
    target = len(_norm(streamed))
    if target == 0:
        return canonical
    seen = 0
    prev_space = True
    for index, char in enumerate(canonical):
        if char.isspace():
            if not prev_space and seen > 0:
                seen += 1  # the single space a run collapses to
            prev_space = True
            continue
        prev_space = False
        seen += 1
        if seen >= target:
            # Keep the raw remainder, separator included: the client concatenates
            # deltas, so stripping the leading space would run two words together.
            return canonical[index + 1 :]
    return ""


def _artifact_rows(meta: dict[str, Any]) -> list[dict[str, Any]]:
    """Pull artifact dicts out of a tool_result or sources event's metadata.

    Two shapes, both produced by DeepTutor: ``tool_metadata.artifacts`` on a
    ``tool_result`` event, and ``sources`` entries tagged ``type == "artifact"``.
    """
    rows: list[dict[str, Any]] = []

    tool_meta = meta.get("tool_metadata")
    if isinstance(tool_meta, dict):
        candidates = tool_meta.get("artifacts")
        if isinstance(candidates, list):
            rows.extend(row for row in candidates if isinstance(row, dict))

    for key in ("artifacts", "sources"):
        candidates = meta.get(key)
        if not isinstance(candidates, list):
            continue
        for row in candidates:
            if not isinstance(row, dict):
                continue
            if key == "sources" and row.get("type") != "artifact":
                continue
            rows.append(row)

    return rows


# ── OpenAI request parsing ────────────────────────────────────────────


@dataclass
class ParsedInput:
    """The last user message, flattened into what the partner WS wants."""

    text: str = ""
    attachments: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    remote_urls: list[str] = field(default_factory=list)


# DeepTutor's runtime silently drops media above these sizes
# (services/partners/runtime.py:48-49) — below the 20MB the endpoint accepts.
RUNTIME_MAX_IMAGE_BYTES = 8 * 1024 * 1024
RUNTIME_MAX_MEDIA_BYTES = 10 * 1024 * 1024


def parse_content_parts(content: Any, *, allow_remote: bool = False) -> ParsedInput:
    """Flatten an OpenAI message ``content`` into text plus attachments.

    Accepts both the plain-string form and the multimodal parts array. Unknown
    part types are ignored rather than rejected — clients add new ones, and a
    hard failure here would break the whole conversation.
    """
    parsed = ParsedInput()
    if isinstance(content, str):
        parsed.text = content
        return parsed
    if not isinstance(content, list):
        return parsed

    texts: list[str] = []
    for index, part in enumerate(content):
        if isinstance(part, str):
            texts.append(part)
            continue
        if not isinstance(part, dict):
            continue
        part_type = part.get("type")

        if part_type == "text":
            texts.append(str(part.get("text") or ""))
        elif part_type == "image_url":
            _parse_image_part(part, index, parsed, allow_remote=allow_remote)
        elif part_type in ("file", "input_file"):
            _parse_file_part(part, index, parsed)
        elif part_type == "input_audio":
            parsed.notes.append("[audio omitted: not supported]")

    parsed.text = "\n\n".join(t for t in texts if t).strip()
    return parsed


def _parse_image_part(
    part: dict[str, Any], index: int, parsed: ParsedInput, *, allow_remote: bool
) -> None:
    holder = part.get("image_url")
    url = holder.get("url") if isinstance(holder, dict) else holder
    if not isinstance(url, str) or not url:
        return

    if url.startswith("data:"):
        mime_type, payload = _split_data_uri(url)
        if not payload:
            return
        size = _b64_bytes(payload)
        if size > RUNTIME_MAX_IMAGE_BYTES:
            # Accepted by the upload endpoint, then silently dropped by the
            # runtime. Say so rather than letting it vanish.
            parsed.notes.append(
                f"[image too large to send: {size // (1024 * 1024)}MB, limit "
                f"{RUNTIME_MAX_IMAGE_BYTES // (1024 * 1024)}MB]"
            )
            return
        parsed.attachments.append(
            {
                "type": "image",
                "filename": f"image_{index}{_ext_for(mime_type, '.png')}",
                "mime_type": mime_type or "image/png",
                "base64": payload,
            }
        )
        return

    if allow_remote:
        parsed.remote_urls.append(url)
    else:
        parsed.notes.append("[image URL omitted: remote fetch disabled]")


def _parse_file_part(part: dict[str, Any], index: int, parsed: ParsedInput) -> None:
    holder = part.get("file") if isinstance(part.get("file"), dict) else part
    data = holder.get("file_data") or holder.get("data")
    if not isinstance(data, str) or not data:
        return
    mime_type, payload = _split_data_uri(data) if data.startswith("data:") else ("", data)
    if not payload:
        return
    size = _b64_bytes(payload)
    if size > RUNTIME_MAX_MEDIA_BYTES:
        parsed.notes.append(
            f"[file too large to send: {size // (1024 * 1024)}MB, limit "
            f"{RUNTIME_MAX_MEDIA_BYTES // (1024 * 1024)}MB]"
        )
        return
    filename = str(holder.get("filename") or f"file_{index}{_ext_for(mime_type, '.bin')}")
    parsed.attachments.append(
        {
            "type": "file",
            "filename": filename,
            "mime_type": mime_type or "application/octet-stream",
            "base64": payload,
        }
    )


def _split_data_uri(uri: str) -> tuple[str, str]:
    """``data:image/png;base64,AAAA`` -> ``("image/png", "AAAA")``."""
    try:
        header, payload = uri.split(",", 1)
    except ValueError:
        return "", ""
    mime_type = header[5:].split(";", 1)[0] if header.startswith("data:") else ""
    return mime_type, payload


def _b64_bytes(payload: str) -> int:
    """Decoded size of a base64 payload, without decoding it."""
    stripped = payload.rstrip("=")
    return len(stripped) * 3 // 4


def _ext_for(mime_type: str, fallback: str) -> str:
    import mimetypes

    if not mime_type:
        return fallback
    return mimetypes.guess_extension(mime_type) or fallback


def default_attachment_prompt(attachments: list[dict[str, Any]]) -> str:
    """Prompt used when a client sends files with no accompanying text."""
    if not attachments:
        return ""
    names = ", ".join(str(a.get("filename") or "file") for a in attachments)
    if all(str(a.get("type")) == "image" for a in attachments):
        return f"Please look at the attached image(s): {names}"
    return f"Please review the attached file(s): {names}"


def render_artifact_block(artifacts: list[Artifact], url_for: Any) -> str:
    """Render the trailing attachment block appended to a reply.

    ``url_for`` maps an :class:`Artifact` to an absolute, fetchable URL. Images
    are embedded so the client's markdown renderer displays them; anything else
    becomes a link.
    """
    if not artifacts:
        return ""
    lines = ["", "---", "**Attachments**", ""]
    for artifact in artifacts:
        url = url_for(artifact)
        if not url:
            continue
        if artifact.is_image:
            lines.append(f"![{artifact.filename}]({url})")
        else:
            size = f" · {artifact.size_bytes // 1024} KB" if artifact.size_bytes else ""
            lines.append(f"[{artifact.filename}]({url}){size}")
        lines.append("")
    if len(lines) <= 4:
        return ""
    return "\n".join(lines)
