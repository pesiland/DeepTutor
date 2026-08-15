"""Mapping stateless OpenAI conversations onto stateful DeepTutor sessions.

An OpenAI client resends the whole ``messages`` array every turn and carries no
session id. A DeepTutor partner keeps server-side sessions keyed by
``web_session_key``. Bridging them is the central design problem here.

Resolution order:

1. **Explicit pin** — ``model`` of the form ``partner@name``, or an
   ``X-DeepTutor-Session`` header.
2. **Continuation** — hash the *last assistant message* in the array and look it
   up. A hit means "this is the conversation whose last reply I produced".
3. **New** — mint ``oai-<hex>``.

The anchor is the last assistant reply rather than the first user message
because a reply is a paragraph of generated prose (so collisions are
implausible), the client stores and resends it verbatim, and it survives the
client trimming old messages off the head of the array for context. Hashing the
first message would collide every conversation that opens with "hi".

**Only the last user message is ever sent to the partner.** DeepTutor's
``PartnerSessionStore`` already owns history; the client's array is used for
*routing*, never for *context*. That is what makes double-counting impossible.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any
import uuid

MAX_INDEX_ENTRIES = 500


def hash_reply(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def split_model(model: str) -> tuple[str, str]:
    """``"ada@homework"`` -> ``("ada", "homework")``; no suffix -> ``("ada", "")``."""
    if "@" in model:
        partner, _, session = model.rpartition("@")
        return partner, session
    return model, ""


def last_assistant_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "assistant":
            content = message.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = [
                    str(p.get("text") or "")
                    for p in content
                    if isinstance(p, dict) and p.get("type") == "text"
                ]
                return "\n\n".join(parts)
    return ""


def last_user_message(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    for message in reversed(messages):
        if message.get("role") == "user":
            return message
    return None


def new_session_id() -> str:
    return f"oai-{uuid.uuid4().hex[:12]}"


@dataclass
class Resolution:
    """Where a request's turn should run."""

    session_id: str
    is_new: bool
    # Prior turns from the client's array, present only when the index missed
    # but the client clearly has history. Replayed into the fresh session so the
    # model does not lose a thread the user can still see.
    rehydrate: list[dict[str, str]]


class SessionIndex:
    """Persistent ``reply-hash -> session id`` map, LRU-capped.

    Lives in the gateway's own state dir. Nothing is written into DeepTutor's
    tree.
    """

    def __init__(self, path: Path, max_entries: int = MAX_INDEX_ENTRIES):
        self.path = Path(path)
        self.max_entries = max_entries
        self._entries: OrderedDict[str, str] = OrderedDict()
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        if isinstance(raw, dict):
            for key, value in raw.items():
                if isinstance(key, str) and isinstance(value, str):
                    self._entries[key] = value

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(dict(self._entries)), encoding="utf-8")
        tmp.replace(self.path)

    def get(self, reply_hash: str) -> str | None:
        session = self._entries.get(reply_hash)
        if session is not None:
            self._entries.move_to_end(reply_hash)
        return session

    def put(self, reply_hash: str, session_id: str) -> None:
        self._entries[reply_hash] = session_id
        self._entries.move_to_end(reply_hash)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        self._save()


def resolve_session(
    messages: list[dict[str, Any]],
    index: SessionIndex,
    *,
    pinned: str = "",
) -> Resolution:
    """Decide which DeepTutor session this request continues."""
    if pinned:
        return Resolution(session_id=pinned, is_new=False, rehydrate=[])

    reply = last_assistant_text(messages)
    if reply.strip():
        existing = index.get(hash_reply(reply))
        if existing:
            return Resolution(session_id=existing, is_new=False, rehydrate=[])
        # The client has history but we do not recognise it — index lost, or the
        # user edited an earlier message (which should fork). Mint a fresh
        # session and seed it, which cannot double-count because the key is new.
        return Resolution(
            session_id=new_session_id(),
            is_new=True,
            rehydrate=_prior_turns(messages),
        )

    return Resolution(session_id=new_session_id(), is_new=True, rehydrate=[])


def _prior_turns(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Every message before the final user turn, flattened to plain text."""
    turns: list[dict[str, str]] = []
    trailing_user_seen = False
    for message in reversed(messages):
        role = message.get("role")
        if not trailing_user_seen:
            if role == "user":
                trailing_user_seen = True
            continue
        if role not in ("user", "assistant"):
            continue
        content = message.get("content")
        text = content if isinstance(content, str) else _text_of_parts(content)
        if text.strip():
            turns.append({"role": str(role), "content": text})
    turns.reverse()
    return turns


def _text_of_parts(content: Any) -> str:
    if not isinstance(content, list):
        return ""
    return "\n\n".join(
        str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text"
    )
