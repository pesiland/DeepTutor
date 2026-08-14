"""SimpleX Chat channel — drives a local ``simplex-chat`` CLI over WebSocket.

SimpleX is unlike every other channel here: there is no cloud API, no webhook
and no bot token. A SimpleX bot is a process that connects to a *locally
running* SimpleX Chat CLI started as a WebSocket server::

    simplex-chat -p 5225

That CLI owns the encrypted chat database, the cryptographic identity, and all
network connections; this channel is just a client of it. The wire protocol is
JSON over WebSocket with a correlation-id request/response pattern plus
unsolicited events — see https://github.com/simplex-chat/simplex-chat/blob/stable/bots/README.md

Operator setup (one time)::

    # 1. create the bot profile in the CLI's own database
    simplex-chat --create-bot-display-name DeepTutor
    # 2. run the CLI as a WebSocket server, on the same host as DeepTutor
    simplex-chat -p 5225

Then enable this channel with ``wsUrl: ws://127.0.0.1:5225``. On start the
channel creates (or reuses) the bot's SimpleX address, turns on auto-accept,
and logs the address link — that link is how users reach the tutor. It is also
mirrored to ``data/partners/simplex/address.txt``.

**Security**: the CLI's WebSocket API has *no authentication* and its messages
are not encrypted, so the CLI binds localhost only. Run the bot on the same
machine. If you must cross a network, front the CLI with a TLS-terminating
proxy that enforces HTTP basic auth and set ``basicAuthUser`` /
``basicAuthPassword`` here.

Requires simplex-chat >= 6.4.3 for the bot profile (``peerType``) and bot
command menu support; older builds still work, those two steps just no-op.

v1 handles **direct messages, text only** — groups, file transfer and
streaming edits are deliberately out of scope (see the channel docstring).
"""

from __future__ import annotations

import asyncio
import base64
from collections import deque
from collections.abc import Sequence
from contextlib import suppress
import json
from typing import Any
import uuid

from loguru import logger
from pydantic import Field
from websockets.asyncio.client import connect as ws_connect

from deeptutor.partners.bus.events import OutboundMessage
from deeptutor.partners.bus.queue import MessageBus
from deeptutor.partners.channels.base import BaseChannel
from deeptutor.partners.config.paths import get_runtime_subdir
from deeptutor.partners.config.schema import DeliveryOverrides
from deeptutor.partners.helpers import split_message

# Chat items are bounded text, but bump the frame cap above the 1MB default —
# `/_get chats` style responses can be large.
WS_MAX_MESSAGE_BYTES = 8 * 1024 * 1024
# Reconnect backoff, then 30s forever. Mirrors the napcat channel.
_RECONNECT_DELAYS = (5, 10)
_RECONNECT_DELAY_MAX = 30
# How long `send` waits for an in-flight reconnect before giving up. The live
# outbound router does not retry, so a blipped socket would otherwise drop a
# reply outright.
_SEND_CONNECT_GRACE_S = 10.0
_SEND_CONNECT_POLL_S = 0.25
# Replies longer than this many chunks get truncated rather than flooding the
# recipient's message queue.
_MAX_CHUNKS = 20
# Address URIs SimpleX hands out. Used to find the link in responses whose
# exact shape moves between CLI releases.
_ADDRESS_PREFIXES = ("https://simplex.chat/", "simplex:/")


class SimplexConfig(DeliveryOverrides):
    """SimpleX Chat channel configuration."""

    enabled: bool = False
    # The `simplex-chat -p <port>` endpoint. Must be reachable from this
    # process; the CLI binds localhost unless proxied.
    ws_url: str = "ws://127.0.0.1:5225"
    # Only for the TLS-proxy case described in the module docstring.
    basic_auth_user: str = ""
    basic_auth_password: str = Field(default="", repr=False)
    # Anyone holding the bot's address link can talk to it — that link *is* the
    # capability, and a contact id only exists after someone connects, so a
    # deny-by-default here would reject every first-time user. Narrow this to
    # specific contact ids (logged on each message) once you know them.
    allow_from: list[str] = Field(
        default_factory=lambda: ["*"],
        description=(
            'Contact ids permitted to talk to the bot. ["*"] allows anyone holding '
            "the bot's address link. An empty list denies everyone and aborts "
            "partner start."
        ),
    )
    # Accept incoming contact requests to the bot's address without approval.
    auto_accept: bool = True
    # Sent automatically when a new contact connects. Empty disables it.
    welcome_message: str = ""
    # Mark the profile as a bot (peerType) so apps render bot affordances.
    bot_profile: bool = True
    # Optional profile display-name override; empty leaves the CLI profile alone.
    bot_display_name: str = ""
    # Raw `/set bot commands` syntax for the in-app command menu, e.g.
    # "'How to use':/help,'Start over':/reset".
    bot_commands: str = ""
    # SimpleX caps a message at ~13KB compressed. `split_message` counts
    # characters, and CJK text is 3 bytes per character in UTF-8 — 4000 chars
    # stays under the limit even for all-Chinese replies. Do not raise this to
    # "12000 because the byte limit says so".
    max_message_chars: int = Field(default=4000, ge=1)
    command_timeout: float = Field(default=30.0, gt=0)


# ── Command builders (pure — these are the version-sensitive bits) ─────────


def build_send_command(send_ref: str, texts: Sequence[str]) -> str:
    """Build an ``APISendMessages`` command for one or more text messages."""
    composed = [{"msgContent": {"type": "text", "text": text}} for text in texts]
    return f"/_send {send_ref} json {json.dumps(composed, ensure_ascii=False)}"


def build_profile_update(user_id: int, profile: dict[str, Any]) -> str:
    """Build an ``APIUpdateProfile`` command."""
    return f"/_profile {user_id} {json.dumps(profile, ensure_ascii=False)}"


def build_address_settings(user_id: int, *, auto_accept: bool, welcome: str) -> str:
    """Build an ``APISetAddressSettings`` command.

    The settings record gained fields over time; unknown ones are ignored by
    the CLI and a rejected command is tolerated by the caller.
    """
    settings: dict[str, Any] = {"businessAddress": False}
    if auto_accept:
        settings["autoAccept"] = {"acceptIncognito": False}
        if welcome:
            settings["autoReply"] = {"type": "text", "text": welcome}
    return f"/_address_settings {user_id} {json.dumps(settings, ensure_ascii=False)}"


def find_address_link(payload: Any) -> str:
    """Depth-first search for a SimpleX address URI anywhere in *payload*.

    The nesting around ``connFullLink`` has changed shape across CLI releases,
    so match on the URI itself rather than on a fixed path.
    """
    if isinstance(payload, str):
        return payload if payload.startswith(_ADDRESS_PREFIXES) else ""
    if isinstance(payload, dict):
        for value in payload.values():
            if found := find_address_link(value):
                return found
    elif isinstance(payload, list):
        for value in payload:
            if found := find_address_link(value):
                return found
    return ""


# ── Event parsing (pure) ──────────────────────────────────────────────────


def is_inbound_direct(a_chat_item: dict[str, Any]) -> bool:
    """True for a message *received* in a direct chat.

    The direction check is the echo-loop guard: messages this bot sends come
    back through the same ``newChatItems`` event tagged ``directSnd``.
    """
    chat_info = a_chat_item.get("chatInfo")
    if not isinstance(chat_info, dict) or chat_info.get("type") != "direct":
        return False
    chat_item = a_chat_item.get("chatItem")
    if not isinstance(chat_item, dict):
        return False
    chat_dir = chat_item.get("chatDir")
    return isinstance(chat_dir, dict) and chat_dir.get("type") == "directRcv"


def extract_text(chat_item: dict[str, Any]) -> str:
    """Return the user-authored text of a chat item, or ``""``.

    Only ``rcvMsgContent`` counts. The other ~30 ``CIContent`` variants are
    system records (group events, feature negotiation, decryption errors) that
    render into ``meta.itemText`` but are not something a user typed.
    """
    content = chat_item.get("content")
    if not isinstance(content, dict) or content.get("type") != "rcvMsgContent":
        return ""
    msg_content = content.get("msgContent")
    if isinstance(msg_content, dict):
        text = msg_content.get("text")
        if isinstance(text, str) and text:
            return text
    # An image or file with no caption has empty msgContent.text; itemText
    # still carries the app's rendering of it.
    meta = chat_item.get("meta")
    if isinstance(meta, dict) and isinstance(meta.get("itemText"), str):
        return meta["itemText"]
    return ""


class SimplexChannel(BaseChannel):
    """SimpleX Chat channel, speaking the CLI's WebSocket bot API."""

    name = "simplex"
    display_name = "SimpleX Chat"

    @classmethod
    def default_config(cls) -> dict[str, Any]:
        return SimplexConfig().model_dump(by_alias=True)

    def __init__(self, config: Any, bus: MessageBus):
        if isinstance(config, dict):
            config = SimplexConfig.model_validate(config)
        super().__init__(config, bus)
        self.config: SimplexConfig = config

        self._ws: Any = None
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._user_id: int | None = None
        self._address: str = ""
        self._processed_ids: deque[int] = deque(maxlen=2000)
        self._background_tasks: set[asyncio.Task[None]] = set()

    # ── Lifecycle ─────────────────────────────────────────────────────

    async def start(self) -> None:
        """Connect to the CLI, reconnecting with backoff until stopped."""
        if not self.config.ws_url:
            logger.error("simplex: wsUrl not configured")
            return

        self._running = True
        backoff = iter(_RECONNECT_DELAYS)
        while self._running:
            try:
                await self._run_once()
                backoff = iter(_RECONNECT_DELAYS)  # reset after a clean session
            except asyncio.CancelledError:
                raise
            except Exception as e:
                # Covers both a dropped socket and a refused handshake — the
                # latter carries its own actionable text.
                logger.warning("simplex: session ended: {}", e)
            if self._running:
                await asyncio.sleep(next(backoff, _RECONNECT_DELAY_MAX))

    async def _run_once(self) -> None:
        """One connection lifetime: connect, hand-shake, then read until close."""
        logger.info("simplex: connecting to {}", self.config.ws_url)
        async with ws_connect(
            self.config.ws_url,
            additional_headers=self._auth_headers(),
            max_size=WS_MAX_MESSAGE_BYTES,
        ) as ws:
            self._ws = ws
            reader = asyncio.create_task(self._reader_loop(ws))
            try:
                await self._handshake()
                await reader
            finally:
                reader.cancel()
                with suppress(asyncio.CancelledError):
                    await reader
                self._ws = None
                self._fail_pending(RuntimeError("simplex: websocket disconnected"))

    async def stop(self) -> None:
        """Stop the channel and release the socket."""
        self._running = False
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception as e:
                logger.warning("simplex: websocket close failed: {}", e)
            self._ws = None
        self._fail_pending(RuntimeError("simplex: stopped"))
        tasks = list(self._background_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._background_tasks.clear()

    def _auth_headers(self) -> list[tuple[str, str]]:
        """Basic-auth header for the TLS-proxy deployment, or nothing."""
        if not self.config.basic_auth_user and not self.config.basic_auth_password:
            return []
        raw = f"{self.config.basic_auth_user}:{self.config.basic_auth_password}"
        encoded = base64.b64encode(raw.encode("utf-8")).decode("ascii")
        return [("Authorization", f"Basic {encoded}")]

    def _fail_pending(self, err: BaseException) -> None:
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(err)
        self._pending.clear()

    # ── RPC ───────────────────────────────────────────────────────────

    async def _rpc(self, cmd: str, *, timeout: float | None = None) -> dict[str, Any]:
        """Send *cmd* and await its correlated response record.

        Returns the raw ``resp`` record — including error records. Callers
        decide what counts as failure, because most handshake steps are
        best-effort.

        Never call this from inside the reader loop: the response arrives *on*
        that loop, so an inline await would deadlock. Event handlers that need
        to issue commands must run as background tasks.
        """
        if self._ws is None:
            raise RuntimeError("simplex: not connected")
        corr_id = uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[corr_id] = fut
        try:
            await self._ws.send(json.dumps({"corrId": corr_id, "cmd": cmd}, ensure_ascii=False))
            return await asyncio.wait_for(fut, timeout=timeout or self.config.command_timeout)
        finally:
            self._pending.pop(corr_id, None)

    # ── Frame handling ────────────────────────────────────────────────

    async def _reader_loop(self, ws: Any) -> None:
        async for raw in ws:
            await self._dispatch_frame(raw)

    async def _dispatch_frame(self, raw: str | bytes) -> None:
        """Demux one frame into either a pending response or an event."""
        try:
            payload = json.loads(raw)
        except (json.JSONDecodeError, TypeError, ValueError):
            logger.debug("simplex: dropping non-JSON frame")
            return
        if not isinstance(payload, dict):
            return

        resp = payload.get("resp")
        if not isinstance(resp, dict):
            return

        # A frame is a *response* only when its corrId matches a command we
        # are waiting on. This matters because `newChatItems` arrives both as
        # the reply to our own `/_send` and as the inbound-message event —
        # corrId is the only thing telling them apart.
        corr_id = payload.get("corrId")
        if isinstance(corr_id, str):
            fut = self._pending.pop(corr_id, None)
            if fut is not None:
                if not fut.done():
                    fut.set_result(resp)
                return

        await self._dispatch_event(resp)

    async def _dispatch_event(self, resp: dict[str, Any]) -> None:
        """Route a chat event. Unknown types are ignored, never fatal."""
        event_type = resp.get("type")
        if event_type == "newChatItems":
            # Safe to await inline: this path only publishes to the bus and
            # never issues a command, so it cannot deadlock the reader.
            await self._on_new_chat_items(resp)
        elif event_type == "contactConnected":
            # Issues a command — must not block the reader loop.
            self._spawn(self._on_contact_connected(resp), "contactConnected")
        else:
            logger.debug("simplex: ignoring event {}", event_type)

    def _spawn(self, coro: Any, kind: str) -> None:
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)

        def _done(done: asyncio.Task[None]) -> None:
            self._background_tasks.discard(done)
            try:
                done.result()
            except asyncio.CancelledError:
                pass
            except Exception as e:
                logger.warning("simplex: {} handler failed: {}", kind, e)

        task.add_done_callback(_done)

    # ── Startup handshake ─────────────────────────────────────────────

    async def _handshake(self) -> None:
        """Resolve identity, apply the bot profile, publish the address."""
        self._user_id = await self._resolve_user_id()
        if self._user_id is None:
            raise RuntimeError(
                "simplex: no active user in the CLI database. Create the bot "
                "profile once with `simplex-chat --create-bot-display-name DeepTutor`, "
                "then restart `simplex-chat -p <port>`."
            )
        await self._apply_bot_profile()
        await self._ensure_address()
        await self._apply_address_settings()
        logger.info("simplex: ready (userId={})", self._user_id)

    async def _resolve_user_id(self) -> int | None:
        resp = await self._rpc("/user")
        user = resp.get("user")
        if isinstance(user, dict):
            user_id = user.get("userId")
            if isinstance(user_id, int):
                return user_id
        logger.error("simplex: unexpected /user response: {}", resp.get("type"))
        return None

    async def _apply_bot_profile(self) -> None:
        """Best-effort: mark the profile as a bot and set its command menu.

        Older CLI builds reject ``peerType``; that must not stop the channel.
        """
        if self._user_id is None:
            return
        profile: dict[str, Any] = {}
        if self.config.bot_profile:
            profile["peerType"] = "bot"
        if self.config.bot_display_name:
            profile["displayName"] = self.config.bot_display_name
            profile["fullName"] = ""
        if profile:
            try:
                await self._rpc(build_profile_update(self._user_id, profile))
            except Exception as e:
                logger.warning("simplex: could not update bot profile: {}", e)

        if self.config.bot_commands:
            try:
                await self._rpc(f"/set bot commands {self.config.bot_commands}")
            except Exception as e:
                logger.warning("simplex: could not set bot commands: {}", e)

    async def _ensure_address(self) -> None:
        """Show the bot's address, creating one if it has none, and publish it."""
        if self._user_id is None:
            return
        link = ""
        try:
            link = find_address_link(await self._rpc(f"/_show_address {self._user_id}"))
        except Exception as e:
            logger.debug("simplex: /_show_address failed: {}", e)
        if not link:
            try:
                link = find_address_link(await self._rpc(f"/_address {self._user_id}"))
            except Exception as e:
                logger.warning("simplex: could not create bot address: {}", e)
                return

        if not link:
            logger.warning("simplex: connected, but no address link found in the CLI response")
            return

        self._address = link
        logger.info("simplex: bot address — share this link to reach the tutor: {}", link)
        try:
            path = get_runtime_subdir("simplex") / "address.txt"
            path.write_text(link + "\n", encoding="utf-8")
        except OSError as e:
            logger.warning("simplex: could not write address.txt: {}", e)

    async def _apply_address_settings(self) -> None:
        """Best-effort auto-accept + welcome auto-reply on the bot address."""
        if self._user_id is None or not self.config.auto_accept:
            return
        cmd = build_address_settings(
            self._user_id,
            auto_accept=self.config.auto_accept,
            welcome=self.config.welcome_message,
        )
        try:
            await self._rpc(cmd)
        except Exception as e:
            logger.warning("simplex: could not apply address settings: {}", e)

    # ── Inbound ───────────────────────────────────────────────────────

    async def _on_new_chat_items(self, resp: dict[str, Any]) -> None:
        items = resp.get("chatItems")
        if not isinstance(items, list):
            return
        for item in items:
            if isinstance(item, dict):
                await self._on_chat_item(item)

    async def _on_chat_item(self, a_chat_item: dict[str, Any]) -> None:
        if not is_inbound_direct(a_chat_item):
            return
        chat_item = a_chat_item["chatItem"]
        contact = a_chat_item["chatInfo"].get("contact")
        if not isinstance(contact, dict):
            return
        contact_id = contact.get("contactId")
        if not isinstance(contact_id, int):
            return

        meta = chat_item.get("meta")
        item_id = meta.get("itemId") if isinstance(meta, dict) else None
        if isinstance(item_id, int):
            # Reconnects can replay recent items.
            if item_id in self._processed_ids:
                return
            self._processed_ids.append(item_id)

        text = extract_text(chat_item)
        file_name = ""
        ci_file = chat_item.get("file")
        if isinstance(ci_file, dict) and isinstance(ci_file.get("fileName"), str):
            file_name = ci_file["fileName"]
            # v1 does not receive files. Surface the attachment to the tutor so
            # it can say so, rather than silently dropping the whole turn.
            marker = f"[attachment: {file_name} — file transfer is not supported yet]"
            text = f"{text}\n\n{marker}" if text else marker

        if not text:
            return

        await self._handle_message(
            sender_id=str(contact_id),
            chat_id=str(contact_id),
            content=text,
            metadata={
                "simplex": {
                    "item_id": item_id,
                    "local_display_name": contact.get("localDisplayName"),
                    "file_name": file_name,
                }
            },
        )

    async def _on_contact_connected(self, resp: dict[str, Any]) -> None:
        """Greet a newly connected contact, when a welcome message is set."""
        if not self.config.welcome_message:
            return
        contact = resp.get("contact")
        if not isinstance(contact, dict):
            return
        contact_id = contact.get("contactId")
        if not isinstance(contact_id, int):
            return
        if not self.is_allowed(str(contact_id)):
            return
        logger.info("simplex: contact {} connected", contact_id)
        await self._rpc(build_send_command(f"@{contact_id}", [self.config.welcome_message]))

    # ── Outbound ──────────────────────────────────────────────────────

    async def send(self, msg: OutboundMessage) -> None:
        """Send a reply as one or more text messages in a direct chat.

        Raises on failure so the documented channel contract holds.
        """
        chunks = split_message(msg.content or "", self.config.max_message_chars)
        if not chunks:
            return
        if len(chunks) > _MAX_CHUNKS:
            dropped = len(chunks) - _MAX_CHUNKS
            logger.warning("simplex: reply too long, dropping {} trailing chunk(s)", dropped)
            chunks = chunks[:_MAX_CHUNKS]
            chunks[-1] += "\n\n[reply truncated]"

        await self._await_connection()
        resp = await self._rpc(build_send_command(f"@{msg.chat_id}", chunks))
        # Treat success as an allow-list rather than matching error tags, whose
        # names move between CLI releases.
        if resp.get("type") != "newChatItems":
            raise RuntimeError(f"simplex: send failed with response {resp.get('type')!r}")

    async def _await_connection(self) -> None:
        """Wait briefly for an in-flight reconnect before failing a send.

        The live outbound router logs and drops on exception without retrying,
        so failing instantly on a blipped socket would lose the reply.
        """
        if self._ws is not None:
            return
        deadline = asyncio.get_running_loop().time() + _SEND_CONNECT_GRACE_S
        while self._ws is None and self._running:
            if asyncio.get_running_loop().time() >= deadline:
                raise RuntimeError("simplex: not connected")
            await asyncio.sleep(_SEND_CONNECT_POLL_S)
        if self._ws is None:
            raise RuntimeError("simplex: not connected")
