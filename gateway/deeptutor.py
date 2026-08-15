"""Client for DeepTutor's existing partner API. Nothing here modifies DeepTutor.

Two surfaces are used, both already public:

* ``GET /api/v1/partners`` — the partner list, for ``/v1/models``.
* ``WS /api/v1/partners/{id}/ws`` — the full-fidelity turn. Its handler
  docstring is the contract: client sends
  ``{"content", "session_id"?, "attachments"?}``; server sends
  ``{"type": "stream_event", "event": {...}}`` frames, then a terminal
  ``{"type": "content"}`` and ``{"type": "done"}``.

The SSE endpoint at ``/chat/execute-stream`` is deliberately *not* used — it
forwards only THINKING plus the final content, so it cannot see the artifacts or
the per-round metadata this gateway needs.

Auth: DeepTutor's ``auth.enabled`` defaults to ``false``, in which case nothing
is needed. When it is on, the partners router is admin-gated and that gate
applies to the WebSocket too, so the ``dt_token`` cookie must be present on the
upgrade request (the router dependency does not read ``?token=``).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
import json
import logging
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
import websockets

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = httpx.Timeout(30.0)
# A partner turn running exec + imagegen legitimately takes minutes. This is the
# gap between *frames*, not the turn length.
FRAME_IDLE_TIMEOUT_S = 600.0
WS_MAX_MESSAGE_BYTES = 16 * 1024 * 1024


class DeepTutorError(RuntimeError):
    """DeepTutor refused the request or the connection failed."""


def _ws_url(base_url: str, path: str) -> str:
    parts = urlsplit(base_url)
    scheme = "wss" if parts.scheme == "https" else "ws"
    return urlunsplit((scheme, parts.netloc, path, "", ""))


class DeepTutorClient:
    """Talks to one DeepTutor instance, holding a session cookie if needed."""

    def __init__(self, base_url: str, *, username: str = "", password: str = ""):
        self.base_url = base_url.rstrip("/")
        self._username = username
        self._password = password
        self._cookie: str = ""

    # ── auth ──────────────────────────────────────────────────────────

    async def _login(self, client: httpx.AsyncClient) -> None:
        """Exchange credentials for a dt_token cookie.

        DeepTutor returns the JWT only in ``Set-Cookie``, never in the body, and
        offers no refresh endpoint — so re-login on 401 is the whole strategy.
        """
        if not self._username:
            return
        response = await client.post(
            f"{self.base_url}/api/v1/auth/login",
            json={"username": self._username, "password": self._password},
        )
        if response.status_code >= 400:
            raise DeepTutorError(f"DeepTutor login failed: HTTP {response.status_code}")
        token = response.cookies.get("dt_token")
        if token:
            self._cookie = f"dt_token={token}"

    def _headers(self) -> dict[str, str]:
        return {"Cookie": self._cookie} if self._cookie else {}

    # ── partners ──────────────────────────────────────────────────────

    async def list_partners(self) -> list[dict[str, Any]]:
        """Return the partner records backing ``/v1/models``."""
        async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT) as client:
            response = await client.get(f"{self.base_url}/api/v1/partners", headers=self._headers())
            if response.status_code == 401:
                await self._login(client)
                response = await client.get(
                    f"{self.base_url}/api/v1/partners", headers=self._headers()
                )
            if response.status_code >= 400:
                raise DeepTutorError(f"partner list failed: HTTP {response.status_code}")
            payload = response.json()

        if isinstance(payload, list):
            return [p for p in payload if isinstance(p, dict)]
        if isinstance(payload, dict):
            for key in ("partners", "items", "data"):
                value = payload.get(key)
                if isinstance(value, list):
                    return [p for p in value if isinstance(p, dict)]
        return []

    async def ensure_authenticated(self) -> None:
        if self._username and not self._cookie:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT) as client:
                await self._login(client)

    # ── the turn ──────────────────────────────────────────────────────

    async def run_turn(
        self,
        partner_id: str,
        *,
        content: str,
        session_id: str,
        attachments: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Run one partner turn, yielding every frame until ``done``.

        Frames are yielded verbatim; interpretation lives in ``translate.py``.
        """
        await self.ensure_authenticated()
        url = _ws_url(self.base_url, f"/api/v1/partners/{partner_id}/ws")

        try:
            connection = websockets.connect(
                url,
                additional_headers=list(self._headers().items()),
                max_size=WS_MAX_MESSAGE_BYTES,
                open_timeout=30,
            )
        except Exception as exc:  # pragma: no cover - defensive
            raise DeepTutorError(f"cannot reach DeepTutor: {exc}") from exc

        async with connection as ws:
            payload: dict[str, Any] = {"content": content, "session_id": session_id}
            if attachments:
                payload["attachments"] = attachments
            await ws.send(json.dumps(payload))

            async for raw in ws:
                try:
                    frame = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    logger.debug("gateway: dropping non-JSON frame from DeepTutor")
                    continue
                if not isinstance(frame, dict):
                    continue
                yield frame
                if frame.get("type") in ("done", "stopped"):
                    return
