"""Tests for the pure translation layer — the drift canary."""

from __future__ import annotations

from gateway.translate import (
    Artifact,
    ReplyAssembler,
    default_attachment_prompt,
    parse_content_parts,
    render_artifact_block,
)
from tests import frames


def _run(assembler: ReplyAssembler, feed: list[dict]) -> str:
    """Feed frames, returning everything the client would have received."""
    out = "".join(assembler.feed(frame) for frame in feed)
    return out + assembler.finish()


class TestFinalRound:
    def test_final_round_streams_live(self) -> None:
        a = ReplyAssembler()
        feed = [frames.final_delta("Hello "), frames.final_delta("world")]
        feed += frames.terminal("Hello world")
        assert _run(a, feed) == "Hello world"

    def test_tail_only_emitted_once_when_canonical_extends_stream(self) -> None:
        a = ReplyAssembler()
        feed = [frames.final_delta("Hello world")] + frames.terminal("Hello world and more")
        assert _run(a, feed) == "Hello world and more"

    def test_whitespace_differences_do_not_duplicate(self) -> None:
        # The canonical assembly strips and re-joins, so exact equality fails
        # even when nothing new was added.
        a = ReplyAssembler()
        feed = [frames.final_delta("  Hello world\n\n")] + frames.terminal("Hello world")
        assert _run(a, feed).strip() == "Hello world"


class TestNarration:
    def test_answer_visible_narration_is_included(self) -> None:
        a = ReplyAssembler()
        feed = [
            frames.narration_delta("Step one.", "r1"),
            frames.narration_end("r1", answer_visible=True),
            frames.final_delta("Done."),
        ]
        feed += frames.terminal("Step one.\n\nDone.")
        assert _run(a, feed) == "Step one.\n\nDone."

    def test_invisible_narration_is_dropped(self) -> None:
        a = ReplyAssembler()
        feed = [
            frames.narration_delta("thinking out loud", "r1"),
            frames.narration_end("r1", answer_visible=False),
            frames.final_delta("Answer."),
        ]
        feed += frames.terminal("Answer.")
        assert _run(a, feed) == "Answer."

    def test_narration_is_never_emitted_before_its_verdict(self) -> None:
        a = ReplyAssembler()
        assert a.feed(frames.narration_delta("maybe secret", "r1")) == ""


class TestReasoning:
    def test_thinking_never_lands_in_content(self) -> None:
        a = ReplyAssembler(expose_reasoning=True)
        feed = [
            frames.event("thinking", "internal monologue"),
            frames.final_delta("Answer."),
        ]
        feed += frames.terminal("Answer.")
        assert _run(a, feed) == "Answer."
        assert "internal monologue" in a.reasoning

    def test_reasoning_dropped_when_disabled(self) -> None:
        a = ReplyAssembler(expose_reasoning=False)
        a.feed(frames.event("thinking", "internal"))
        assert a.reasoning == ""


class TestGracefulDegradation:
    def test_unrecognised_call_kind_still_yields_full_reply(self) -> None:
        # If a future DeepTutor renames call_kind, nothing streams — but the
        # terminal frame must still produce the whole answer.
        a = ReplyAssembler()
        feed = [frames.event("content", "hi", call_id="x", call_kind="something_new")]
        feed += frames.terminal("The full answer.")
        assert _run(a, feed) == "The full answer."
        assert a.saw_final_round is False

    def test_buffered_mode_emits_nothing_until_the_end(self) -> None:
        a = ReplyAssembler(mode="buffered")
        streamed = "".join(a.feed(f) for f in [frames.final_delta("Hel"), frames.final_delta("lo")])
        assert streamed == ""
        a.feed({"type": "content", "content": "Hello"})
        assert a.finish() == "Hello"

    def test_divergence_is_reported_and_not_duplicated(self) -> None:
        a = ReplyAssembler()
        feed = [frames.final_delta("streamed text")] + frames.terminal("completely different")
        assert _run(a, feed) == "streamed text"
        assert a.diverged is True

    def test_error_only_turn_surfaces_the_error(self) -> None:
        a = ReplyAssembler()
        out = _run(a, [{"type": "error", "content": "model unavailable"}, {"type": "done"}])
        assert out == "model unavailable"


class TestArtifacts:
    def test_artifact_harvested_from_tool_result(self) -> None:
        a = ReplyAssembler()
        a.feed(frames.tool_result_with_artifact("/data/partners/x/plot.png", "plot.png"))
        assert len(a.artifacts) == 1
        assert a.artifacts[0].path == "/data/partners/x/plot.png"
        assert a.artifacts[0].is_image

    def test_duplicate_artifacts_are_deduped(self) -> None:
        a = ReplyAssembler()
        frame = frames.tool_result_with_artifact("/d/plot.png", "plot.png")
        a.feed(frame)
        a.feed(frame)
        assert len(a.artifacts) == 1

    def test_artifact_harvested_from_sources_event(self) -> None:
        a = ReplyAssembler()
        a.feed(
            frames.event(
                "sources",
                "",
                sources=[
                    {"type": "artifact", "filename": "r.pptx", "path": "/d/r.pptx"},
                    {"type": "web", "url": "https://example.com"},
                ],
            )
        )
        assert [x.filename for x in a.artifacts] == ["r.pptx"]

    def test_rows_without_a_path_are_skipped(self) -> None:
        a = ReplyAssembler()
        a.feed(frames.event("tool_result", "", tool_metadata={"artifacts": [{"filename": "x"}]}))
        assert a.artifacts == []


class TestArtifactBlock:
    def test_images_embed_and_files_link(self) -> None:
        block = render_artifact_block(
            [
                Artifact(filename="p.png", path="/d/p.png", mime_type="image/png"),
                Artifact(filename="r.pptx", path="/d/r.pptx", size_bytes=245760),
            ],
            lambda a: f"http://host/v1/artifacts/{a.filename}",
        )
        assert "![p.png](http://host/v1/artifacts/p.png)" in block
        assert "[r.pptx](http://host/v1/artifacts/r.pptx) · 240 KB" in block

    def test_empty_when_no_artifacts(self) -> None:
        assert render_artifact_block([], lambda a: "x") == ""


class TestContentParts:
    def test_plain_string(self) -> None:
        assert parse_content_parts("hello").text == "hello"

    def test_data_uri_image_becomes_attachment(self) -> None:
        parsed = parse_content_parts(
            [
                {"type": "text", "text": "what is this?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
            ]
        )
        assert parsed.text == "what is this?"
        assert parsed.attachments[0]["base64"] == "QUJD"
        assert parsed.attachments[0]["mime_type"] == "image/png"

    def test_remote_url_dropped_by_default_with_a_note(self) -> None:
        parsed = parse_content_parts(
            [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]
        )
        assert parsed.attachments == []
        assert parsed.remote_urls == []
        assert "remote fetch disabled" in parsed.notes[0]

    def test_remote_url_collected_when_allowed(self) -> None:
        parsed = parse_content_parts(
            [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}],
            allow_remote=True,
        )
        assert parsed.remote_urls == ["https://example.com/a.png"]

    def test_oversized_image_is_flagged_not_silently_dropped(self) -> None:
        # DeepTutor's runtime skips images over 8MB even though the endpoint
        # accepts 20MB — the user must be told.
        payload = "A" * (12 * 1024 * 1024)
        parsed = parse_content_parts(
            [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{payload}"}}]
        )
        assert parsed.attachments == []
        assert "too large" in parsed.notes[0]

    def test_file_part_becomes_document_attachment(self) -> None:
        parsed = parse_content_parts(
            [
                {
                    "type": "file",
                    "file": {
                        "filename": "notes.pdf",
                        "file_data": "data:application/pdf;base64,QUJD",
                    },
                }
            ]
        )
        assert parsed.attachments[0]["filename"] == "notes.pdf"
        assert parsed.attachments[0]["type"] == "file"

    def test_unknown_part_types_are_ignored(self) -> None:
        parsed = parse_content_parts(
            [{"type": "text", "text": "hi"}, {"type": "brand_new_thing", "x": 1}]
        )
        assert parsed.text == "hi"

    def test_audio_is_noted(self) -> None:
        parsed = parse_content_parts([{"type": "input_audio", "input_audio": {}}])
        assert "audio omitted" in parsed.notes[0]


class TestDefaultPrompt:
    def test_images_get_an_image_prompt(self) -> None:
        prompt = default_attachment_prompt([{"type": "image", "filename": "a.png"}])
        assert "image" in prompt and "a.png" in prompt

    def test_mixed_gets_a_file_prompt(self) -> None:
        prompt = default_attachment_prompt(
            [{"type": "image", "filename": "a.png"}, {"type": "file", "filename": "b.pdf"}]
        )
        assert "file" in prompt
