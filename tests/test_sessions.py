"""Tests for mapping stateless OpenAI conversations onto DeepTutor sessions."""

from __future__ import annotations

from gateway.sessions import (
    SessionIndex,
    hash_reply,
    last_assistant_text,
    last_user_message,
    resolve_session,
    split_model,
)


def _index(tmp_path) -> SessionIndex:
    return SessionIndex(tmp_path / "sessions.json")


class TestSplitModel:
    def test_bare_model(self) -> None:
        assert split_model("ada") == ("ada", "")

    def test_session_suffix(self) -> None:
        assert split_model("ada@homework") == ("ada", "homework")

    def test_only_last_at_splits(self) -> None:
        assert split_model("a@b@c") == ("a@b", "c")


class TestExtraction:
    def test_last_assistant_text(self) -> None:
        messages = [
            {"role": "assistant", "content": "first"},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "second"},
            {"role": "user", "content": "q2"},
        ]
        assert last_assistant_text(messages) == "second"

    def test_last_assistant_from_parts(self) -> None:
        messages = [{"role": "assistant", "content": [{"type": "text", "text": "parts"}]}]
        assert last_assistant_text(messages) == "parts"

    def test_last_user_message(self) -> None:
        messages = [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]
        assert last_user_message(messages)["content"] == "b"

    def test_no_assistant_yet(self) -> None:
        assert last_assistant_text([{"role": "user", "content": "hi"}]) == ""


class TestResolution:
    def test_first_turn_mints_a_new_session(self, tmp_path) -> None:
        resolution = resolve_session([{"role": "user", "content": "hi"}], _index(tmp_path))
        assert resolution.is_new
        assert resolution.session_id.startswith("oai-")
        assert resolution.rehydrate == []

    def test_continuation_reuses_the_session(self, tmp_path) -> None:
        index = _index(tmp_path)
        first = resolve_session([{"role": "user", "content": "hi"}], index)
        index.put(hash_reply("The answer."), first.session_id)

        second = resolve_session(
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "The answer."},
                {"role": "user", "content": "follow up"},
            ],
            index,
        )
        assert second.session_id == first.session_id
        assert second.is_new is False
        assert second.rehydrate == []

    def test_two_conversations_opening_identically_stay_separate(self, tmp_path) -> None:
        # The reason we hash the last assistant reply, not the first user message.
        index = _index(tmp_path)
        a = resolve_session([{"role": "user", "content": "hi"}], index)
        b = resolve_session([{"role": "user", "content": "hi"}], index)
        assert a.session_id != b.session_id

    def test_index_miss_with_history_rehydrates_into_a_fresh_session(self, tmp_path) -> None:
        resolution = resolve_session(
            [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "q2"},
            ],
            _index(tmp_path),
        )
        assert resolution.is_new
        assert resolution.rehydrate == [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
        ]

    def test_rehydration_excludes_the_trailing_user_turn(self, tmp_path) -> None:
        # The trailing turn is what we are about to send; including it would
        # duplicate the question.
        resolution = resolve_session(
            [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "SENDING NOW"},
            ],
            _index(tmp_path),
        )
        assert all(t["content"] != "SENDING NOW" for t in resolution.rehydrate)

    def test_pin_wins_over_everything(self, tmp_path) -> None:
        resolution = resolve_session(
            [{"role": "assistant", "content": "x"}, {"role": "user", "content": "y"}],
            _index(tmp_path),
            pinned="homework",
        )
        assert resolution.session_id == "homework"
        assert resolution.is_new is False


class TestIndexPersistence:
    def test_survives_reload(self, tmp_path) -> None:
        index = _index(tmp_path)
        index.put("abc", "oai-1")
        assert _index(tmp_path).get("abc") == "oai-1"

    def test_lru_evicts_oldest(self, tmp_path) -> None:
        index = SessionIndex(tmp_path / "s.json", max_entries=2)
        index.put("a", "1")
        index.put("b", "2")
        index.put("c", "3")
        assert index.get("a") is None
        assert index.get("c") == "3"

    def test_get_refreshes_recency(self, tmp_path) -> None:
        index = SessionIndex(tmp_path / "s.json", max_entries=2)
        index.put("a", "1")
        index.put("b", "2")
        index.get("a")
        index.put("c", "3")
        assert index.get("a") == "1"
        assert index.get("b") is None

    def test_corrupt_index_is_ignored_not_fatal(self, tmp_path) -> None:
        path = tmp_path / "s.json"
        path.write_text("{not json", encoding="utf-8")
        assert SessionIndex(path).get("anything") is None
