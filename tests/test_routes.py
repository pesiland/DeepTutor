"""End-to-end route tests with a fake DeepTutor.

No network and no LLM: ``state.client`` is replaced with a stub that replays
recorded frames, so these exercise the real routing, auth, SSE framing and
artifact serving.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
import json
from typing import Any

import httpx
import pytest

from gateway import main
from gateway.config import Settings, hash_key
from gateway.deeptutor import DeepTutorError
from gateway.sessions import SessionIndex
from tests import frames

API_KEY = "dt-sk-test-key"
SECRET = "c" * 64


class FakeDeepTutor:
    """Replays a scripted frame list and records what it was asked to run."""

    def __init__(self, partners: list[str], script: list[dict[str, Any]] | None = None):
        self.partners = partners
        self.script = script or ([frames.final_delta("Hello.")] + frames.terminal("Hello."))
        self.calls: list[dict[str, Any]] = []
        self.error: str = ""

    async def list_partners(self) -> list[dict[str, Any]]:
        return [{"partner_id": p, "name": p} for p in self.partners]

    async def run_turn(
        self,
        partner_id: str,
        *,
        content: str,
        session_id: str,
        attachments: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        self.calls.append(
            {
                "partner_id": partner_id,
                "content": content,
                "session_id": session_id,
                "attachments": attachments or [],
            }
        )
        if self.error:
            raise DeepTutorError(self.error)
        for frame in self.script:
            yield frame


@pytest.fixture
def fake(tmp_path, monkeypatch) -> FakeDeepTutor:
    client = FakeDeepTutor(["ada", "kim"])
    monkeypatch.setattr(
        main.state,
        "settings",
        Settings(
            api_key_hash=hash_key(API_KEY),
            api_key_prefix="dt-sk-test",
            signing_secret=SECRET,
            artifact_roots=(str(tmp_path),),
            public_base_url="http://gw:8100",
        ),
        raising=False,
    )
    monkeypatch.setattr(main.state, "client", client, raising=False)
    monkeypatch.setattr(main.state, "index", SessionIndex(tmp_path / "s.json"), raising=False)
    return client


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://gw:8100")


def _auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {API_KEY}"}


def _sse_texts(body: str) -> str:
    """Concatenate every content delta out of an SSE body."""
    out = []
    for line in body.splitlines():
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        payload = json.loads(line[6:])
        delta = payload["choices"][0].get("delta") or {}
        out.append(delta.get("content") or "")
    return "".join(out)


class TestAuth:
    @pytest.mark.asyncio
    async def test_missing_key_is_401(self, fake) -> None:
        async with _client() as c:
            response = await c.get("/v1/models")
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "invalid_api_key"

    @pytest.mark.asyncio
    async def test_wrong_key_is_401(self, fake) -> None:
        async with _client() as c:
            response = await c.get("/v1/models", headers={"Authorization": "Bearer nope"})
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_x_api_key_header_accepted(self, fake) -> None:
        async with _client() as c:
            response = await c.get("/v1/models", headers={"X-API-Key": API_KEY})
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_no_key_configured_refuses_everything(self, fake, monkeypatch) -> None:
        # Never serve open just because nothing is configured.
        monkeypatch.setattr(main.state, "settings", Settings(signing_secret=SECRET))
        async with _client() as c:
            response = await c.get("/v1/models", headers=_auth())
        assert response.status_code == 401


class TestModels:
    @pytest.mark.asyncio
    async def test_lists_partners_as_models(self, fake) -> None:
        async with _client() as c:
            response = await c.get("/v1/models", headers=_auth())
        assert [m["id"] for m in response.json()["data"]] == ["ada", "kim"]

    @pytest.mark.asyncio
    async def test_unknown_model_names_the_available_ones(self, fake) -> None:
        async with _client() as c:
            response = await c.get("/v1/models/nope", headers=_auth())
        assert response.status_code == 404
        assert "ada, kim" in response.json()["error"]["message"]


class TestCompletions:
    @pytest.mark.asyncio
    async def test_non_streaming(self, fake) -> None:
        async with _client() as c:
            response = await c.post(
                "/v1/chat/completions",
                headers=_auth(),
                json={"model": "ada", "messages": [{"role": "user", "content": "hi"}]},
            )
        body = response.json()
        assert body["object"] == "chat.completion"
        assert body["choices"][0]["message"]["content"] == "Hello."
        assert fake.calls[0]["content"] == "hi"

    @pytest.mark.asyncio
    async def test_earlier_user_messages_are_not_concatenated(self, fake) -> None:
        # The client array routes; it does not become context. (An index miss
        # with assistant history is the one exception — see TestRehydration —
        # and it cannot double-count because it only seeds a brand-new session.)
        async with _client() as c:
            await c.post(
                "/v1/chat/completions",
                headers=_auth(),
                json={
                    "model": "ada",
                    "messages": [
                        {"role": "user", "content": "old"},
                        {"role": "user", "content": "newest"},
                    ],
                },
            )
        assert fake.calls[0]["content"] == "newest"

    @pytest.mark.asyncio
    async def test_unknown_params_are_ignored(self, fake) -> None:
        async with _client() as c:
            response = await c.post(
                "/v1/chat/completions",
                headers=_auth(),
                json={
                    "model": "ada",
                    "messages": [{"role": "user", "content": "hi"}],
                    "temperature": 0.7,
                    "top_p": 1,
                    "tools": [{"type": "function"}],
                    "stop": ["\n"],
                },
            )
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_unknown_model_falls_back_to_default_partner(self, fake, monkeypatch) -> None:
        monkeypatch.setattr(
            main.state,
            "settings",
            Settings(
                api_key_hash=hash_key(API_KEY),
                signing_secret=SECRET,
                default_partner="ada",
            ),
        )
        async with _client() as c:
            response = await c.post(
                "/v1/chat/completions",
                headers=_auth(),
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
            )
        assert response.status_code == 200
        assert fake.calls[0]["partner_id"] == "ada"

    @pytest.mark.asyncio
    async def test_deeptutor_failure_becomes_openai_error(self, fake) -> None:
        fake.error = "partner is stopped"
        async with _client() as c:
            response = await c.post(
                "/v1/chat/completions",
                headers=_auth(),
                json={"model": "ada", "messages": [{"role": "user", "content": "hi"}]},
            )
        assert response.status_code == 502
        assert "stopped" in response.json()["error"]["message"]

    @pytest.mark.asyncio
    async def test_empty_messages_is_400(self, fake) -> None:
        async with _client() as c:
            response = await c.post(
                "/v1/chat/completions", headers=_auth(), json={"model": "ada", "messages": []}
            )
        assert response.status_code == 400


class TestStreaming:
    @pytest.mark.asyncio
    async def test_frames_and_terminator(self, fake) -> None:
        async with _client() as c:
            response = await c.post(
                "/v1/chat/completions",
                headers=_auth(),
                json={
                    "model": "ada",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
        body = response.text
        assert response.headers["content-type"].startswith("text/event-stream")
        # First chunk must carry the role or several clients drop the reply.
        first = json.loads(body.splitlines()[0][6:])
        assert first["choices"][0]["delta"]["role"] == "assistant"
        assert body.rstrip().endswith("data: [DONE]")
        assert '"finish_reason": "stop"' in body
        assert _sse_texts(body) == "Hello."

    @pytest.mark.asyncio
    async def test_narration_then_final_round(self, fake) -> None:
        fake.script = [
            frames.narration_delta("Step one.", "r1"),
            frames.narration_end("r1", answer_visible=True),
            frames.final_delta("Done."),
        ] + frames.terminal("Step one.\n\nDone.")
        async with _client() as c:
            response = await c.post(
                "/v1/chat/completions",
                headers=_auth(),
                json={
                    "model": "ada",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
        assert _sse_texts(response.text) == "Step one.\n\nDone."

    @pytest.mark.asyncio
    async def test_unrecognised_metadata_still_delivers_the_reply(self, fake) -> None:
        # Graceful degradation if DeepTutor renames its metadata keys.
        fake.script = [
            frames.event("content", "x", call_id="1", call_kind="renamed_in_a_future_release")
        ] + frames.terminal("The whole answer.")
        async with _client() as c:
            response = await c.post(
                "/v1/chat/completions",
                headers=_auth(),
                json={
                    "model": "ada",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
        assert _sse_texts(response.text) == "The whole answer."


class TestAttachments:
    @pytest.mark.asyncio
    async def test_data_uri_image_is_forwarded(self, fake) -> None:
        async with _client() as c:
            await c.post(
                "/v1/chat/completions",
                headers=_auth(),
                json={
                    "model": "ada",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "what is this?"},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": "data:image/png;base64,QUJD"},
                                },
                            ],
                        }
                    ],
                },
            )
        attachments = fake.calls[0]["attachments"]
        assert attachments[0]["base64"] == "QUJD"
        assert fake.calls[0]["content"] == "what is this?"

    @pytest.mark.asyncio
    async def test_attachment_only_message_gets_a_prompt(self, fake) -> None:
        async with _client() as c:
            await c.post(
                "/v1/chat/completions",
                headers=_auth(),
                json={
                    "model": "ada",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": "data:image/png;base64,QUJD"},
                                }
                            ],
                        }
                    ],
                },
            )
        assert "image" in fake.calls[0]["content"].lower()


class TestArtifacts:
    @pytest.mark.asyncio
    async def test_generated_image_appears_as_markdown(self, fake, tmp_path) -> None:
        target = tmp_path / "plot.png"
        target.write_bytes(b"\x89PNG")
        fake.script = [
            frames.tool_result_with_artifact(str(target), "plot.png"),
            frames.final_delta("Here you go."),
        ] + frames.terminal("Here you go.")

        async with _client() as c:
            response = await c.post(
                "/v1/chat/completions",
                headers=_auth(),
                json={"model": "ada", "messages": [{"role": "user", "content": "plot"}]},
            )
        content = response.json()["choices"][0]["message"]["content"]
        assert "![plot.png](http://gw:8100/v1/artifacts/" in content

    @pytest.mark.asyncio
    async def test_artifact_is_served_without_an_api_key(self, fake, tmp_path) -> None:
        # A markdown renderer sends no Authorization header, ever.
        target = tmp_path / "plot.png"
        target.write_bytes(b"\x89PNG")
        from gateway.artifacts import mint_token

        token = mint_token(str(target), SECRET)
        async with _client() as c:
            response = await c.get(f"/v1/artifacts/{token}")
        assert response.status_code == 200
        assert response.content == b"\x89PNG"

    @pytest.mark.asyncio
    async def test_tampered_token_is_404(self, fake, tmp_path) -> None:
        target = tmp_path / "plot.png"
        target.write_bytes(b"x")
        from gateway.artifacts import mint_token

        token = mint_token(str(target), SECRET)
        payload, signature = token.split(".", 1)
        async with _client() as c:
            response = await c.get(f"/v1/artifacts/{payload}.{signature[:-2]}xx")
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_valid_signature_cannot_escape_the_root(self, fake, tmp_path) -> None:
        # Signed with the real secret; the path allow-list is what stops it.
        outside = tmp_path.parent / "escape.png"
        outside.write_bytes(b"x")
        from gateway.artifacts import mint_token

        token = mint_token(str(outside), SECRET)
        async with _client() as c:
            response = await c.get(f"/v1/artifacts/{token}")
        assert response.status_code == 404


class TestSessionContinuity:
    @pytest.mark.asyncio
    async def test_second_turn_reuses_the_session(self, fake) -> None:
        async with _client() as c:
            await c.post(
                "/v1/chat/completions",
                headers=_auth(),
                json={"model": "ada", "messages": [{"role": "user", "content": "hi"}]},
            )
            await c.post(
                "/v1/chat/completions",
                headers=_auth(),
                json={
                    "model": "ada",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "Hello."},
                        {"role": "user", "content": "more"},
                    ],
                },
            )
        assert fake.calls[0]["session_id"] == fake.calls[1]["session_id"]

    @pytest.mark.asyncio
    async def test_model_suffix_pins_the_session(self, fake) -> None:
        async with _client() as c:
            await c.post(
                "/v1/chat/completions",
                headers=_auth(),
                json={"model": "ada@homework", "messages": [{"role": "user", "content": "hi"}]},
            )
        assert fake.calls[0]["partner_id"] == "ada"
        assert fake.calls[0]["session_id"] == "homework"

    @pytest.mark.asyncio
    async def test_session_header_pins_the_session(self, fake) -> None:
        async with _client() as c:
            await c.post(
                "/v1/chat/completions",
                headers={**_auth(), "X-DeepTutor-Session": "physics"},
                json={"model": "ada", "messages": [{"role": "user", "content": "hi"}]},
            )
        assert fake.calls[0]["session_id"] == "physics"


class TestRehydration:
    @pytest.mark.asyncio
    async def test_index_miss_with_history_recaps_prior_turns(self, fake) -> None:
        # The gateway has no record of this conversation (fresh index), but the
        # client clearly does. Recover the thread rather than losing it.
        async with _client() as c:
            await c.post(
                "/v1/chat/completions",
                headers=_auth(),
                json={
                    "model": "ada",
                    "messages": [
                        {"role": "user", "content": "what is entropy?"},
                        {"role": "assistant", "content": "A measure of uncertainty."},
                        {"role": "user", "content": "give an example"},
                    ],
                },
            )
        sent = fake.calls[0]["content"]
        assert "Earlier in this conversation" in sent
        assert "what is entropy?" in sent
        assert sent.endswith("give an example")

    @pytest.mark.asyncio
    async def test_no_recap_on_a_recognised_conversation(self, fake) -> None:
        async with _client() as c:
            await c.post(
                "/v1/chat/completions",
                headers=_auth(),
                json={"model": "ada", "messages": [{"role": "user", "content": "hi"}]},
            )
            await c.post(
                "/v1/chat/completions",
                headers=_auth(),
                json={
                    "model": "ada",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "Hello."},
                        {"role": "user", "content": "more"},
                    ],
                },
            )
        assert fake.calls[1]["content"] == "more"

    @pytest.mark.asyncio
    async def test_no_recap_on_a_first_turn(self, fake) -> None:
        async with _client() as c:
            await c.post(
                "/v1/chat/completions",
                headers=_auth(),
                json={"model": "ada", "messages": [{"role": "user", "content": "hi"}]},
            )
        assert fake.calls[0]["content"] == "hi"
