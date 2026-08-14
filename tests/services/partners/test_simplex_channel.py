"""Unit tests for the SimpleX Chat channel implementation.

Everything here runs without a ``simplex-chat`` daemon: the WebSocket is a
hand-rolled double that records outgoing commands and can script responses.
"""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from deeptutor.partners.bus.events import OutboundMessage
from deeptutor.partners.bus.queue import MessageBus
from deeptutor.partners.channels.simplex import (
    SimplexChannel,
    SimplexConfig,
    build_address_settings,
    build_profile_update,
    build_send_command,
    extract_text,
    find_address_link,
    is_inbound_direct,
)


def _make_channel(**overrides) -> SimplexChannel:
    defaults = {
        "enabled": True,
        "ws_url": "ws://127.0.0.1:5225",
        "allow_from": ["*"],
        "command_timeout": 1.0,
    }
    defaults.update(overrides)
    config = SimplexConfig.model_validate(defaults)
    bus = MagicMock(spec=MessageBus)
    bus.publish_inbound = AsyncMock()
    return SimplexChannel(config, bus)


class FakeWS:
    """Minimal ``websockets`` client double.

    When given a *responder*, every command sent is answered synchronously by
    feeding a correlated response frame back through the channel's own frame
    dispatcher — which is exactly what the real reader loop does.
    """

    def __init__(self, channel: SimplexChannel | None = None, responder=None):
        self.sent: list[dict[str, Any]] = []
        self.closed = False
        self._channel = channel
        self._responder = responder

    async def send(self, raw: str) -> None:
        payload = json.loads(raw)
        self.sent.append(payload)
        if self._channel is None or self._responder is None:
            return
        resp = self._responder(payload["cmd"])
        if resp is not None:
            await self._channel._dispatch_frame(
                json.dumps({"corrId": payload["corrId"], "resp": resp})
            )

    async def close(self) -> None:
        self.closed = True

    @property
    def commands(self) -> list[str]:
        return [p["cmd"] for p in self.sent]


def _a_chat_item(
    *,
    contact_id: int = 5,
    item_id: int = 100,
    text: str = "hello",
    chat_type: str = "direct",
    dir_type: str = "directRcv",
    content_type: str = "rcvMsgContent",
    file: dict[str, Any] | None = None,
) -> dict[str, Any]:
    chat_item: dict[str, Any] = {
        "chatDir": {"type": dir_type},
        "meta": {"itemId": item_id, "itemText": text},
        "content": {"type": content_type, "msgContent": {"type": "text", "text": text}},
    }
    if file is not None:
        chat_item["file"] = file
    return {
        "chatInfo": {
            "type": chat_type,
            "contact": {"contactId": contact_id, "localDisplayName": "alice"},
        },
        "chatItem": chat_item,
    }


def _new_chat_items_frame(*items: dict[str, Any]) -> str:
    return json.dumps({"resp": {"type": "newChatItems", "chatItems": list(items)}})


class TestSimplexConfig:
    def test_defaults(self) -> None:
        cfg = SimplexConfig()
        assert cfg.enabled is False
        assert cfg.ws_url == "ws://127.0.0.1:5225"
        assert cfg.auto_accept is True
        assert cfg.bot_profile is True
        assert cfg.max_message_chars == 4000

    def test_allow_from_defaults_to_wildcard(self) -> None:
        # SimpleX contact ids only exist after someone connects, so a
        # deny-by-default would reject every first-time user.
        assert SimplexConfig().allow_from == ["*"]

    def test_password_not_in_repr(self) -> None:
        cfg = SimplexConfig(basic_auth_password="super-secret")
        assert "super-secret" not in repr(cfg)

    def test_camel_case_aliases_round_trip(self) -> None:
        cfg = SimplexConfig.model_validate(
            {"wsUrl": "ws://example:1234", "maxMessageChars": 999, "autoAccept": False}
        )
        assert cfg.ws_url == "ws://example:1234"
        assert cfg.max_message_chars == 999
        assert cfg.auto_accept is False
        assert cfg.model_dump(by_alias=True)["wsUrl"] == "ws://example:1234"


class TestDefaultConfig:
    def test_returns_camel_case_disabled_config(self) -> None:
        cfg = SimplexChannel.default_config()
        assert cfg["enabled"] is False
        assert cfg["wsUrl"] == "ws://127.0.0.1:5225"
        assert cfg["allowFrom"] == ["*"]
        assert "basicAuthPassword" in cfg


class TestIsAllowed:
    def test_wildcard_allows_everyone(self) -> None:
        assert _make_channel(allow_from=["*"]).is_allowed("42") is True

    def test_empty_list_denies_everyone(self) -> None:
        assert _make_channel(allow_from=[]).is_allowed("42") is False

    def test_specific_contact_id_matches(self) -> None:
        ch = _make_channel(allow_from=["42"])
        assert ch.is_allowed("42") is True
        assert ch.is_allowed("43") is False


class TestCommandBuilders:
    def test_send_command_single_message(self) -> None:
        cmd = build_send_command("@5", ["hello"])
        assert cmd == '/_send @5 json [{"msgContent": {"type": "text", "text": "hello"}}]'

    def test_send_command_multiple_messages(self) -> None:
        cmd = build_send_command("@5", ["a", "b"])
        payload = json.loads(cmd.split(" json ", 1)[1])
        assert [m["msgContent"]["text"] for m in payload] == ["a", "b"]

    def test_send_command_keeps_non_ascii_unescaped(self) -> None:
        assert "傅里叶" in build_send_command("@5", ["傅里叶"])

    def test_profile_update(self) -> None:
        cmd = build_profile_update(1, {"peerType": "bot"})
        assert cmd == '/_profile 1 {"peerType": "bot"}'

    def test_address_settings_with_welcome(self) -> None:
        cmd = build_address_settings(1, auto_accept=True, welcome="hi")
        settings = json.loads(cmd.split(" ", 2)[2])
        assert settings["businessAddress"] is False
        assert settings["autoAccept"] == {"acceptIncognito": False}
        assert settings["autoReply"] == {"type": "text", "text": "hi"}

    def test_address_settings_without_welcome_omits_auto_reply(self) -> None:
        settings = json.loads(
            build_address_settings(1, auto_accept=True, welcome="").split(" ", 2)[2]
        )
        assert "autoReply" not in settings

    def test_address_settings_without_auto_accept(self) -> None:
        settings = json.loads(
            build_address_settings(1, auto_accept=False, welcome="hi").split(" ", 2)[2]
        )
        assert "autoAccept" not in settings
        assert "autoReply" not in settings


class TestFindAddressLink:
    def test_finds_nested_https_link(self) -> None:
        resp = {"contactLink": {"connLinkContact": {"connFullLink": "https://simplex.chat/c#/x"}}}
        assert find_address_link(resp) == "https://simplex.chat/c#/x"

    def test_finds_link_inside_list(self) -> None:
        assert find_address_link({"a": [{"b": "simplex:/contact#/x"}]}) == "simplex:/contact#/x"

    def test_returns_empty_when_absent(self) -> None:
        assert find_address_link({"type": "chatCmdError", "chatError": {"x": 1}}) == ""

    def test_ignores_unrelated_urls(self) -> None:
        assert find_address_link({"url": "https://example.com/simplex.chat"}) == ""


class TestIsInboundDirect:
    def test_accepts_direct_received(self) -> None:
        assert is_inbound_direct(_a_chat_item()) is True

    def test_rejects_own_sent_message(self) -> None:
        # The echo-loop guard: our own /_send comes back as directSnd.
        assert is_inbound_direct(_a_chat_item(dir_type="directSnd")) is False

    def test_rejects_group_chat(self) -> None:
        assert is_inbound_direct(_a_chat_item(chat_type="group")) is False

    def test_rejects_malformed_item(self) -> None:
        assert is_inbound_direct({}) is False
        assert is_inbound_direct({"chatInfo": {"type": "direct"}}) is False


class TestExtractText:
    def test_reads_msg_content_text(self) -> None:
        assert extract_text(_a_chat_item(text="hi")["chatItem"]) == "hi"

    def test_falls_back_to_item_text_for_captionless_media(self) -> None:
        item = _a_chat_item()["chatItem"]
        item["content"]["msgContent"] = {"type": "image", "text": "", "image": "data:..."}
        item["meta"]["itemText"] = "image"
        assert extract_text(item) == "image"

    def test_system_records_yield_empty(self) -> None:
        # rcvGroupEvent & friends render into itemText but nobody typed them.
        item = _a_chat_item(content_type="rcvChatFeature")["chatItem"]
        assert extract_text(item) == ""

    def test_missing_fields_yield_empty_without_raising(self) -> None:
        assert extract_text({}) == ""
        assert extract_text({"content": None}) == ""
        assert extract_text({"content": {"type": "rcvMsgContent"}}) == ""


class TestInbound:
    @pytest.mark.asyncio
    async def test_direct_message_published(self) -> None:
        ch = _make_channel()
        await ch._dispatch_frame(_new_chat_items_frame(_a_chat_item(text="explain entropy")))

        ch.bus.publish_inbound.assert_awaited_once()
        msg = ch.bus.publish_inbound.call_args[0][0]
        assert msg.channel == "simplex"
        assert msg.sender_id == "5"
        assert msg.chat_id == "5"
        assert msg.content == "explain entropy"
        assert msg.metadata["simplex"]["item_id"] == 100
        assert msg.metadata["simplex"]["local_display_name"] == "alice"
        assert msg.session_key == "simplex:5"

    @pytest.mark.asyncio
    async def test_own_message_ignored(self) -> None:
        ch = _make_channel()
        await ch._dispatch_frame(_new_chat_items_frame(_a_chat_item(dir_type="directSnd")))
        ch.bus.publish_inbound.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_group_message_ignored(self) -> None:
        ch = _make_channel()
        await ch._dispatch_frame(_new_chat_items_frame(_a_chat_item(chat_type="group")))
        ch.bus.publish_inbound.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_duplicate_item_id_filtered(self) -> None:
        ch = _make_channel()
        await ch._dispatch_frame(_new_chat_items_frame(_a_chat_item(item_id=7)))
        ch.bus.publish_inbound.reset_mock()
        await ch._dispatch_frame(_new_chat_items_frame(_a_chat_item(item_id=7)))
        ch.bus.publish_inbound.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_disallowed_sender_dropped(self) -> None:
        ch = _make_channel(allow_from=["999"])
        await ch._dispatch_frame(_new_chat_items_frame(_a_chat_item(contact_id=5)))
        ch.bus.publish_inbound.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_batched_items_all_published(self) -> None:
        ch = _make_channel()
        await ch._dispatch_frame(
            _new_chat_items_frame(
                _a_chat_item(item_id=1, text="one"),
                _a_chat_item(item_id=2, text="two"),
            )
        )
        assert ch.bus.publish_inbound.await_count == 2

    @pytest.mark.asyncio
    async def test_attachment_surfaced_as_marker(self) -> None:
        ch = _make_channel()
        item = _a_chat_item(text="see this", file={"fileId": 3, "fileName": "notes.pdf"})
        await ch._dispatch_frame(_new_chat_items_frame(item))

        msg = ch.bus.publish_inbound.call_args[0][0]
        assert "see this" in msg.content
        assert "notes.pdf" in msg.content
        assert msg.metadata["simplex"]["file_name"] == "notes.pdf"

    @pytest.mark.asyncio
    async def test_attachment_only_message_still_published(self) -> None:
        ch = _make_channel()
        item = _a_chat_item(text="", file={"fileId": 3, "fileName": "notes.pdf"})
        item["chatItem"]["meta"]["itemText"] = ""
        await ch._dispatch_frame(_new_chat_items_frame(item))

        msg = ch.bus.publish_inbound.call_args[0][0]
        assert "notes.pdf" in msg.content

    @pytest.mark.asyncio
    async def test_unknown_event_type_ignored(self) -> None:
        ch = _make_channel()
        await ch._dispatch_frame(json.dumps({"resp": {"type": "somethingBrandNew", "x": 1}}))
        ch.bus.publish_inbound.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_non_json_frame_ignored(self) -> None:
        ch = _make_channel()
        await ch._dispatch_frame("not json at all")
        ch.bus.publish_inbound.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_frame_without_resp_ignored(self) -> None:
        ch = _make_channel()
        await ch._dispatch_frame(json.dumps({"corrId": "x"}))
        ch.bus.publish_inbound.assert_not_awaited()


class TestRpc:
    @pytest.mark.asyncio
    async def test_response_resolves_matching_corr_id(self) -> None:
        ch = _make_channel()
        ch._ws = FakeWS(ch, lambda cmd: {"type": "activeUser", "user": {"userId": 1}})
        resp = await ch._rpc("/user")
        assert resp["user"]["userId"] == 1
        assert ch._pending == {}

    @pytest.mark.asyncio
    async def test_times_out_without_response(self) -> None:
        ch = _make_channel(command_timeout=0.05)
        ch._ws = FakeWS(ch)  # no responder
        with pytest.raises(asyncio.TimeoutError):
            await ch._rpc("/user")
        assert ch._pending == {}

    @pytest.mark.asyncio
    async def test_raises_when_not_connected(self) -> None:
        ch = _make_channel()
        with pytest.raises(RuntimeError):
            await ch._rpc("/user")

    @pytest.mark.asyncio
    async def test_fail_pending_rejects_in_flight_futures(self) -> None:
        ch = _make_channel(command_timeout=5.0)
        ch._ws = FakeWS(ch)
        task = asyncio.create_task(ch._rpc("/user"))
        await asyncio.sleep(0)  # let the command register
        ch._fail_pending(RuntimeError("disconnected"))
        with pytest.raises(RuntimeError, match="disconnected"):
            await task

    @pytest.mark.asyncio
    async def test_uncorrelated_new_chat_items_treated_as_event(self) -> None:
        # `newChatItems` is both a /_send response and the inbound event; only
        # a matching corrId makes it a response.
        ch = _make_channel()
        await ch._dispatch_frame(
            json.dumps(
                {
                    "corrId": "not-pending",
                    "resp": {"type": "newChatItems", "chatItems": [_a_chat_item()]},
                }
            )
        )
        ch.bus.publish_inbound.assert_awaited_once()


class TestOutbound:
    @pytest.mark.asyncio
    async def test_sends_single_message(self) -> None:
        ch = _make_channel()
        ws = FakeWS(ch, lambda cmd: {"type": "newChatItems", "chatItems": []})
        ch._ws = ws
        await ch.send(OutboundMessage(channel="simplex", chat_id="5", content="hi"))

        assert ws.commands == ['/_send @5 json [{"msgContent": {"type": "text", "text": "hi"}}]']

    @pytest.mark.asyncio
    async def test_chunks_long_content(self) -> None:
        ch = _make_channel(max_message_chars=10)
        ws = FakeWS(ch, lambda cmd: {"type": "newChatItems", "chatItems": []})
        ch._ws = ws
        await ch.send(OutboundMessage(channel="simplex", chat_id="5", content="a" * 25))

        payload = json.loads(ws.commands[0].split(" json ", 1)[1])
        assert len(payload) == 3
        assert all(len(m["msgContent"]["text"]) <= 10 for m in payload)

    @pytest.mark.asyncio
    async def test_truncates_beyond_chunk_cap(self) -> None:
        ch = _make_channel(max_message_chars=1)
        ws = FakeWS(ch, lambda cmd: {"type": "newChatItems", "chatItems": []})
        ch._ws = ws
        await ch.send(OutboundMessage(channel="simplex", chat_id="5", content="x" * 100))

        payload = json.loads(ws.commands[0].split(" json ", 1)[1])
        assert len(payload) == 20
        assert "[reply truncated]" in payload[-1]["msgContent"]["text"]

    @pytest.mark.asyncio
    async def test_empty_content_is_noop(self) -> None:
        ch = _make_channel()
        ws = FakeWS(ch, lambda cmd: {"type": "newChatItems", "chatItems": []})
        ch._ws = ws
        await ch.send(OutboundMessage(channel="simplex", chat_id="5", content=""))
        assert ws.commands == []

    @pytest.mark.asyncio
    async def test_error_response_raises(self) -> None:
        ch = _make_channel()
        ch._ws = FakeWS(ch, lambda cmd: {"type": "chatCmdError", "chatError": {}})
        with pytest.raises(RuntimeError, match="send failed"):
            await ch.send(OutboundMessage(channel="simplex", chat_id="5", content="hi"))

    @pytest.mark.asyncio
    async def test_raises_when_never_connected(self) -> None:
        ch = _make_channel()
        ch._running = False
        with pytest.raises(RuntimeError, match="not connected"):
            await ch.send(OutboundMessage(channel="simplex", chat_id="5", content="hi"))


class TestContactConnected:
    @pytest.mark.asyncio
    async def test_welcome_sent_to_new_contact(self) -> None:
        ch = _make_channel(welcome_message="Welcome!")
        ws = FakeWS(ch, lambda cmd: {"type": "newChatItems", "chatItems": []})
        ch._ws = ws
        await ch._on_contact_connected({"type": "contactConnected", "contact": {"contactId": 9}})

        assert ws.commands == [
            '/_send @9 json [{"msgContent": {"type": "text", "text": "Welcome!"}}]'
        ]

    @pytest.mark.asyncio
    async def test_no_welcome_configured_sends_nothing(self) -> None:
        ch = _make_channel(welcome_message="")
        ws = FakeWS(ch, lambda cmd: {"type": "newChatItems", "chatItems": []})
        ch._ws = ws
        await ch._on_contact_connected({"type": "contactConnected", "contact": {"contactId": 9}})
        assert ws.commands == []

    @pytest.mark.asyncio
    async def test_disallowed_contact_gets_no_welcome(self) -> None:
        ch = _make_channel(welcome_message="Welcome!", allow_from=["1"])
        ws = FakeWS(ch, lambda cmd: {"type": "newChatItems", "chatItems": []})
        ch._ws = ws
        await ch._on_contact_connected({"type": "contactConnected", "contact": {"contactId": 9}})
        assert ws.commands == []

    @pytest.mark.asyncio
    async def test_event_dispatch_does_not_block_reader(self) -> None:
        # The handler issues a command whose response arrives on the reader
        # loop, so it must be spawned rather than awaited inline.
        ch = _make_channel(welcome_message="Welcome!")
        ws = FakeWS(ch, lambda cmd: {"type": "newChatItems", "chatItems": []})
        ch._ws = ws
        await ch._dispatch_frame(
            json.dumps({"resp": {"type": "contactConnected", "contact": {"contactId": 9}}})
        )
        assert ws.commands == []  # not yet — it runs as a background task
        await asyncio.gather(*ch._background_tasks)
        assert len(ws.commands) == 1


class TestHandshake:
    def _responder(self, *, has_address: bool):
        def respond(cmd: str) -> dict[str, Any]:
            if cmd == "/user":
                return {"type": "activeUser", "user": {"userId": 1}}
            if cmd.startswith("/_show_address"):
                if has_address:
                    return {"contactLink": {"connFullLink": "https://simplex.chat/c#/old"}}
                return {"type": "chatCmdError", "chatError": {"type": "errorStore"}}
            if cmd.startswith("/_address "):
                return {"contactLink": {"connFullLink": "https://simplex.chat/c#/new"}}
            return {"type": "cmdOk"}

        return respond

    @pytest.mark.asyncio
    async def test_command_sequence(self, partners_root) -> None:
        ch = _make_channel()
        ws = FakeWS(ch, self._responder(has_address=True))
        ch._ws = ws
        await ch._handshake()

        assert ch._user_id == 1
        assert ws.commands[0] == "/user"
        assert ws.commands[1] == '/_profile 1 {"peerType": "bot"}'
        assert ws.commands[2] == "/_show_address 1"
        assert ws.commands[3].startswith("/_address_settings 1 ")
        assert ch._address == "https://simplex.chat/c#/old"

    @pytest.mark.asyncio
    async def test_creates_address_when_absent(self, partners_root) -> None:
        ch = _make_channel()
        ws = FakeWS(ch, self._responder(has_address=False))
        ch._ws = ws
        await ch._handshake()

        assert "/_address 1" in ws.commands
        assert ch._address == "https://simplex.chat/c#/new"

    @pytest.mark.asyncio
    async def test_address_written_to_disk(self, partners_root) -> None:
        ch = _make_channel()
        ch._ws = FakeWS(ch, self._responder(has_address=True))
        await ch._handshake()

        written = (partners_root / "simplex" / "address.txt").read_text(encoding="utf-8")
        assert written.strip() == "https://simplex.chat/c#/old"

    @pytest.mark.asyncio
    async def test_missing_active_user_aborts_with_actionable_error(self) -> None:
        ch = _make_channel()
        ch._ws = FakeWS(ch, lambda cmd: {"type": "chatCmdError", "chatError": {}})
        with pytest.raises(RuntimeError, match="create-bot-display-name"):
            await ch._handshake()

    @pytest.mark.asyncio
    async def test_bot_commands_configured_when_set(self, partners_root) -> None:
        ch = _make_channel(bot_commands="'Help':/help")
        ws = FakeWS(ch, self._responder(has_address=True))
        ch._ws = ws
        await ch._handshake()
        assert "/set bot commands 'Help':/help" in ws.commands

    @pytest.mark.asyncio
    async def test_profile_skipped_when_disabled(self, partners_root) -> None:
        ch = _make_channel(bot_profile=False)
        ws = FakeWS(ch, self._responder(has_address=True))
        ch._ws = ws
        await ch._handshake()
        assert not any(c.startswith("/_profile") for c in ws.commands)

    @pytest.mark.asyncio
    async def test_display_name_included_when_set(self, partners_root) -> None:
        ch = _make_channel(bot_display_name="DeepTutor")
        ws = FakeWS(ch, self._responder(has_address=True))
        ch._ws = ws
        await ch._handshake()
        profile = json.loads(ws.commands[1].split(" ", 2)[2])
        assert profile == {"peerType": "bot", "displayName": "DeepTutor", "fullName": ""}


class TestAuthHeaders:
    def test_no_credentials_sends_no_header(self) -> None:
        assert _make_channel()._auth_headers() == []

    def test_basic_auth_header_encoded(self) -> None:
        ch = _make_channel(basic_auth_user="bot", basic_auth_password="pw")
        headers = ch._auth_headers()
        assert headers == [("Authorization", "Basic " + base64.b64encode(b"bot:pw").decode())]


class TestStreaming:
    def test_streaming_not_supported(self) -> None:
        # Each SimpleX edit is a real end-to-end network message to the peer,
        # so live token streaming is deliberately not implemented.
        assert _make_channel().supports_streaming is False


class TestStop:
    @pytest.mark.asyncio
    async def test_stop_closes_socket_and_fails_pending(self) -> None:
        ch = _make_channel(command_timeout=5.0)
        ws = FakeWS(ch)
        ch._ws = ws
        ch._running = True
        task = asyncio.create_task(ch._rpc("/user"))
        await asyncio.sleep(0)

        await ch.stop()

        assert ws.closed is True
        assert ch.is_running is False
        with pytest.raises(RuntimeError, match="stopped"):
            await task
