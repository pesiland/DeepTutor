"""The gateway's HTTP surface: an OpenAI-compatible API over a DeepTutor partner.

Point a native iOS LLM client at ``http://<host>:8100/v1`` with the gateway's
API key, and each DeepTutor partner appears as a model.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import time
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from gateway import openai_api
from gateway.artifacts import (
    ArtifactTokenError,
    artifact_url,
    mint_token,
    resolve_artifact_path,
    verify_token,
)
from gateway.config import Settings, load_settings, verify_key
from gateway.deeptutor import DeepTutorClient, DeepTutorError
from gateway.sessions import (
    SessionIndex,
    hash_reply,
    last_user_message,
    resolve_session,
    split_model,
)
from gateway.translate import (
    Artifact,
    ReplyAssembler,
    default_attachment_prompt,
    parse_content_parts,
    render_artifact_block,
)

logger = logging.getLogger("gateway")

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}
KEEPALIVE_INTERVAL_S = 10.0


class State:
    """Process-wide singletons, assembled at startup."""

    settings: Settings
    client: DeepTutorClient
    index: SessionIndex


state = State()


def configure(state_dir: Path | None = None) -> None:
    """Load settings and build the singletons. Also the seam tests patch."""
    directory = state_dir or Path(os.environ.get("GATEWAY_STATE_DIR", "state"))
    state.settings = load_settings(directory)
    state.client = DeepTutorClient(
        state.settings.deeptutor_base_url,
        username=state.settings.deeptutor_username,
        password=state.settings.deeptutor_password,
    )
    state.index = SessionIndex(directory / "sessions.json")
    if not state.settings.api_key_hash:
        logger.warning(
            "gateway: no API key configured — every request will be refused. "
            "Run `deeptutor-gateway keygen` or set GATEWAY_API_KEY."
        )


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    configure()
    yield


app = FastAPI(
    title="DeepTutor OpenAI Gateway",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)


def _error(status: int, message: str, *, code: str = "") -> HTTPException:
    return HTTPException(status_code=status, detail=openai_api.error_body(message, code=code))


async def require_key(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    """Authenticate the phone.

    Always required, regardless of how DeepTutor itself is configured — this is a
    network-reachable surface and must not depend on someone else's flag being
    on. With no key configured the gateway refuses everything rather than
    serving open.
    """
    presented = ""
    if authorization and authorization.lower().startswith("bearer "):
        presented = authorization[7:].strip()
    elif x_api_key:
        presented = x_api_key.strip()

    if not verify_key(presented, state.settings.api_key_hash):
        raise _error(401, "Invalid API key.", code="invalid_api_key")


@app.exception_handler(HTTPException)
async def _http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
    """Always answer in OpenAI's error shape so clients render something useful."""
    detail = exc.detail
    if isinstance(detail, dict) and "error" in detail:
        return JSONResponse(status_code=exc.status_code, content=detail)
    return JSONResponse(status_code=exc.status_code, content=openai_api.error_body(str(detail)))


# ── models ────────────────────────────────────────────────────────────


def _partner_id_of(record: dict[str, Any]) -> str:
    for key in ("partner_id", "id", "name"):
        value = record.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


@app.get("/v1/models", dependencies=[Depends(require_key)])
async def list_models() -> dict[str, Any]:
    try:
        partners = await state.client.list_partners()
    except DeepTutorError as exc:
        raise _error(502, str(exc)) from exc
    created = int(time.time())
    data = [
        {"id": pid, "object": "model", "created": created, "owned_by": "deeptutor"}
        for pid in filter(None, (_partner_id_of(p) for p in partners))
    ]
    return {"object": "list", "data": data}


@app.get("/v1/models/{model}", dependencies=[Depends(require_key)])
async def get_model(model: str) -> dict[str, Any]:
    partner_id, _ = split_model(model)
    known = await _known_partner_ids()
    if partner_id not in known:
        raise _error(404, _unknown_model_message(model, known), code="model_not_found")
    return {"id": model, "object": "model", "created": int(time.time()), "owned_by": "deeptutor"}


async def _known_partner_ids() -> list[str]:
    try:
        partners = await state.client.list_partners()
    except DeepTutorError:
        return []
    return [pid for pid in (_partner_id_of(p) for p in partners) if pid]


def _unknown_model_message(model: str, known: list[str]) -> str:
    available = ", ".join(known) if known else "none configured"
    return f"Unknown model {model!r}. Available: {available}"


# ── chat completions ──────────────────────────────────────────────────


async def _resolve_partner(model: str) -> tuple[str, str]:
    """Map a request's ``model`` to ``(partner_id, pinned_session)``."""
    partner_id, pinned = split_model(model)
    known = await _known_partner_ids()
    if partner_id in known:
        return partner_id, pinned
    # A client's stale default (``gpt-4o``) should just work if a default
    # partner is configured, rather than making the user fix settings first.
    if state.settings.default_partner:
        return state.settings.default_partner, pinned
    raise _error(404, _unknown_model_message(model, known), code="model_not_found")


def _build_turn(request: openai_api.ChatCompletionRequest) -> tuple[str, list[dict[str, Any]]]:
    """Flatten the final user message into prompt text plus attachments."""
    message = last_user_message(request.messages)
    if message is None:
        raise _error(400, "No user message in `messages`.")
    parsed = parse_content_parts(
        message.get("content"), allow_remote=state.settings.allow_remote_image_fetch
    )
    text = parsed.text
    if not text and parsed.attachments:
        text = default_attachment_prompt(parsed.attachments)
    if parsed.notes:
        # Surface dropped media instead of letting it vanish silently.
        text = f"{text}\n\n{' '.join(parsed.notes)}".strip()
    if not text:
        raise _error(400, "Empty message.")
    return text, parsed.attachments


# Bounds on the recap prepended after an index miss. Rehydration costs tokens on
# a real LLM call, so it stays small — enough to recover the thread, not a full
# transcript replay.
REHYDRATE_MAX_TURNS = 6
REHYDRATE_MAX_CHARS = 4000


def _rehydration_preamble(turns: list[dict[str, str]]) -> str:
    """Recap prior turns the server has no record of.

    Only ever used when the continuation index missed but the client clearly has
    history — index lost, gateway restarted, or the user edited an earlier
    message (which correctly forks a new session). DeepTutor exposes no
    "seed history" API, so the only way in without forking DeepTutor is to put
    the recap in the prompt.
    """
    if not turns:
        return ""
    recent = turns[-REHYDRATE_MAX_TURNS:]
    lines: list[str] = []
    budget = REHYDRATE_MAX_CHARS
    for turn in reversed(recent):
        speaker = "User" if turn["role"] == "user" else "You"
        line = f"{speaker}: {turn['content'].strip()}"
        if len(line) > budget:
            break
        budget -= len(line)
        lines.append(line)
    if not lines:
        return ""
    lines.reverse()
    body = "\n".join(lines)
    return f"[Earlier in this conversation, which you may not have on record:\n{body}\n]\n\n"


def _artifact_url_for(base_url: str) -> Any:
    def url_for(artifact: Artifact) -> str:
        token = mint_token(
            artifact.path,
            state.settings.signing_secret,
            ttl_hours=state.settings.artifact_ttl_hours,
        )
        return artifact_url(base_url, token)

    return url_for


def _public_base(request: Request) -> str:
    return state.settings.public_base_url or str(request.base_url).rstrip("/")


@app.post("/v1/chat/completions", dependencies=[Depends(require_key)])
async def chat_completions(
    request: Request,
    body: openai_api.ChatCompletionRequest,
    x_deeptutor_session: str | None = Header(default=None, alias="X-DeepTutor-Session"),
) -> Any:
    partner_id, pinned = await _resolve_partner(body.model)
    text, attachments = _build_turn(body)

    resolution = resolve_session(
        body.messages, state.index, pinned=x_deeptutor_session or pinned or body.user
    )
    if resolution.rehydrate:
        # Safe against double-counting: this only ever runs against a freshly
        # minted, empty session key.
        logger.info(
            "gateway: seeding new session %s with %d recovered turn(s)",
            resolution.session_id,
            len(resolution.rehydrate),
        )
        text = _rehydration_preamble(resolution.rehydrate) + text

    assembler = ReplyAssembler(
        mode=state.settings.streaming_mode,  # type: ignore[arg-type]
        expose_reasoning=state.settings.expose_reasoning,
    )
    url_for = _artifact_url_for(_public_base(request))

    if body.stream:
        return StreamingResponse(
            _stream(partner_id, text, attachments, resolution.session_id, body, assembler, url_for),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )
    return await _complete(
        partner_id, text, attachments, resolution.session_id, body, assembler, url_for
    )


def _remember(assembler: ReplyAssembler, session_id: str) -> None:
    """Index this turn's reply so the next request recognises the conversation."""
    reply = (assembler.canonical or assembler.streamed).strip()
    if reply:
        state.index.put(hash_reply(reply), session_id)


async def _complete(
    partner_id: str,
    text: str,
    attachments: list[dict[str, Any]],
    session_id: str,
    body: openai_api.ChatCompletionRequest,
    assembler: ReplyAssembler,
    url_for: Any,
) -> dict[str, Any]:
    try:
        async for frame in state.client.run_turn(
            partner_id, content=text, session_id=session_id, attachments=attachments
        ):
            assembler.feed(frame)
    except DeepTutorError as exc:
        raise _error(502, str(exc)) from exc

    reply = (assembler.canonical or assembler.streamed).strip()
    if not reply and assembler.errors:
        reply = "\n".join(assembler.errors)
    reply += render_artifact_block(assembler.artifacts, url_for)
    _remember(assembler, session_id)
    return openai_api.completion(openai_api.completion_id(), body.model, reply)


async def _stream(
    partner_id: str,
    text: str,
    attachments: list[dict[str, Any]],
    session_id: str,
    body: openai_api.ChatCompletionRequest,
    assembler: ReplyAssembler,
    url_for: Any,
) -> AsyncIterator[str]:
    completion_ref = openai_api.completion_id()
    created = int(time.time())

    def _chunk(**kwargs: Any) -> str:
        return openai_api.chunk(completion_ref, body.model, created=created, **kwargs)

    # Several clients drop a response whose first delta has no role.
    yield _chunk(delta={"role": "assistant"})

    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    failure: dict[str, str] = {}

    async def pump() -> None:
        try:
            async for frame in state.client.run_turn(
                partner_id, content=text, session_id=session_id, attachments=attachments
            ):
                await queue.put(frame)
        except DeepTutorError as exc:
            failure["message"] = str(exc)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("gateway: turn failed")
            failure["message"] = f"{type(exc).__name__}: {exc}"
        finally:
            await queue.put(None)

    task = asyncio.create_task(pump())
    try:
        while True:
            try:
                frame = await asyncio.wait_for(queue.get(), timeout=KEEPALIVE_INTERVAL_S)
            except asyncio.TimeoutError:
                # A turn running exec/imagegen takes minutes; without this the
                # phone or an intervening proxy drops the connection.
                yield openai_api.KEEPALIVE
                continue
            if frame is None:
                break
            emit = assembler.feed(frame)
            if emit:
                yield _chunk(delta={"content": emit})
            if assembler.reasoning and state.settings.expose_reasoning:
                pending, assembler.reasoning = assembler.reasoning, ""
                yield _chunk(delta={"reasoning_content": pending})
    finally:
        task.cancel()

    if failure:
        yield _chunk(delta={"content": failure["message"]})
    else:
        tail = assembler.finish()
        if tail:
            yield _chunk(delta={"content": tail})
        if assembler.diverged:
            # The metadata heuristics no longer match this DeepTutor build.
            logger.warning(
                "gateway: streamed text diverged from canonical reply; "
                "consider streaming_mode=buffered"
            )
        block = render_artifact_block(assembler.artifacts, url_for)
        if block:
            yield _chunk(delta={"content": block})
        _remember(assembler, session_id)

    yield _chunk(delta={}, finish_reason="stop")
    yield openai_api.DONE


# ── artifacts ─────────────────────────────────────────────────────────


@app.get("/v1/artifacts/{token}")
async def get_artifact(token: str) -> FileResponse:
    """Serve a generated file.

    Intentionally **not** behind the API key: a markdown renderer fetches image
    URLs with no ``Authorization`` header. The signed token is the credential,
    and ``resolve_artifact_path`` is the boundary that a forged token still
    cannot cross.
    """
    try:
        path = verify_token(token, state.settings.signing_secret)
    except ArtifactTokenError:
        raise _error(404, "Not found.") from None

    resolved = resolve_artifact_path(path, state.settings.artifact_roots)
    if resolved is None:
        raise _error(404, "Not found.") from None

    return FileResponse(
        resolved,
        headers={"Cache-Control": "private, max-age=3600"},
    )


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}
