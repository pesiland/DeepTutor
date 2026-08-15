"""Tests for settings loading and API-key handling."""

from __future__ import annotations

import json

from gateway.config import (
    KEY_PREFIX,
    Settings,
    generate_key,
    hash_key,
    load_or_create_secret,
    load_settings,
    save_settings,
    verify_key,
)


class TestKeys:
    def test_generated_key_has_the_prefix(self) -> None:
        assert generate_key().startswith(KEY_PREFIX)

    def test_keys_are_unique(self) -> None:
        assert generate_key() != generate_key()

    def test_verify_roundtrip(self) -> None:
        key = generate_key()
        assert verify_key(key, hash_key(key))

    def test_wrong_key_rejected(self) -> None:
        assert not verify_key("dt-sk-wrong", hash_key(generate_key()))

    def test_empty_inputs_rejected(self) -> None:
        assert not verify_key("", hash_key("x"))
        assert not verify_key("x", "")


class TestSecret:
    def test_created_once_and_reused(self, tmp_path) -> None:
        first = load_or_create_secret(tmp_path)
        assert first == load_or_create_secret(tmp_path)
        assert len(first) == 64

    def test_secret_file_is_owner_only(self, tmp_path) -> None:
        load_or_create_secret(tmp_path)
        assert (tmp_path / "signing_secret").stat().st_mode & 0o077 == 0


class TestPersistence:
    def test_plaintext_key_is_never_written(self, tmp_path) -> None:
        key = generate_key()
        settings = Settings(api_key_hash=hash_key(key), api_key_prefix=key[:10])
        save_settings(settings, tmp_path)
        written = (tmp_path / "config.json").read_text(encoding="utf-8")
        assert key not in written
        assert hash_key(key) in written

    def test_roundtrip(self, tmp_path) -> None:
        save_settings(
            Settings(deeptutor_base_url="http://host:9000", default_partner="ada"), tmp_path
        )
        loaded = load_settings(tmp_path)
        assert loaded.deeptutor_base_url == "http://host:9000"
        assert loaded.default_partner == "ada"

    def test_signing_secret_is_not_in_config_json(self, tmp_path) -> None:
        save_settings(Settings(signing_secret="SHOULD-NOT-PERSIST"), tmp_path)
        payload = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
        assert "signing_secret" not in payload

    def test_corrupt_config_falls_back_to_defaults(self, tmp_path) -> None:
        (tmp_path / "config.json").write_text("{oops", encoding="utf-8")
        assert load_settings(tmp_path).deeptutor_base_url == "http://127.0.0.1:8001"

    def test_unknown_keys_in_config_are_ignored(self, tmp_path) -> None:
        (tmp_path / "config.json").write_text(
            json.dumps({"deeptutor_base_url": "http://x:1", "from_a_newer_version": 1}),
            encoding="utf-8",
        )
        assert load_settings(tmp_path).deeptutor_base_url == "http://x:1"


class TestEnvOverrides:
    def test_env_key_overrides_file(self, tmp_path, monkeypatch) -> None:
        save_settings(Settings(api_key_hash=hash_key("from-file")), tmp_path)
        monkeypatch.setenv("GATEWAY_API_KEY", "from-env")
        loaded = load_settings(tmp_path)
        assert verify_key("from-env", loaded.api_key_hash)
        assert not verify_key("from-file", loaded.api_key_hash)

    def test_bool_override(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setenv("GATEWAY_EXPOSE_REASONING", "true")
        assert load_settings(tmp_path).expose_reasoning is True

    def test_artifact_roots_default_to_partner_data(self, tmp_path) -> None:
        roots = load_settings(tmp_path).artifact_roots
        assert roots and roots[0].endswith("data/partners")
