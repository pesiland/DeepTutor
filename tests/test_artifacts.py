"""Tests for signed artifact URLs.

The signature proves we minted the token. The *boundary* is
``resolve_artifact_path`` — that is what the escape tests below pin.
"""

from __future__ import annotations

import time

import pytest

from gateway.artifacts import (
    ArtifactTokenError,
    artifact_url,
    mint_token,
    resolve_artifact_path,
    verify_token,
)

SECRET = "a" * 64


class TestTokenRoundTrip:
    def test_mint_and_verify(self) -> None:
        token = mint_token("/data/partners/x/plot.png", SECRET)
        assert verify_token(token, SECRET) == "/data/partners/x/plot.png"

    def test_tampered_payload_rejected(self) -> None:
        token = mint_token("/data/partners/x/plot.png", SECRET)
        payload, signature = token.split(".", 1)
        with pytest.raises(ArtifactTokenError):
            verify_token(f"{payload}x.{signature}", SECRET)

    def test_wrong_secret_rejected(self) -> None:
        token = mint_token("/d/p.png", SECRET)
        with pytest.raises(ArtifactTokenError):
            verify_token(token, "b" * 64)

    def test_expired_rejected(self) -> None:
        token = mint_token("/d/p.png", SECRET, ttl_hours=1, now=time.time() - 7200)
        with pytest.raises(ArtifactTokenError):
            verify_token(token, SECRET)

    def test_malformed_rejected(self) -> None:
        for bad in ("", "no-dot", "!!!.???"):
            with pytest.raises(ArtifactTokenError):
                verify_token(bad, SECRET)

    def test_url_is_absolute(self) -> None:
        assert artifact_url("http://host:8100/", "TOK") == "http://host:8100/v1/artifacts/TOK"


class TestPathBoundary:
    def test_serves_a_file_inside_a_root(self, tmp_path) -> None:
        root = tmp_path / "partners"
        root.mkdir()
        target = root / "plot.png"
        target.write_bytes(b"\x89PNG")
        assert resolve_artifact_path(str(target), (str(root),)) == target.resolve()

    def test_traversal_outside_the_root_is_refused(self, tmp_path) -> None:
        # A token signed with the REAL secret still must not escape.
        root = tmp_path / "partners"
        root.mkdir()
        outside = tmp_path / "secret.png"
        outside.write_bytes(b"x")
        escape = str(root / ".." / "secret.png")
        assert resolve_artifact_path(escape, (str(root),)) is None

    def test_symlink_out_of_the_root_is_refused(self, tmp_path) -> None:
        root = tmp_path / "partners"
        root.mkdir()
        outside = tmp_path / "outside.png"
        outside.write_bytes(b"x")
        link = root / "link.png"
        link.symlink_to(outside)
        assert resolve_artifact_path(str(link), (str(root),)) is None

    def test_private_suffixes_are_refused(self, tmp_path) -> None:
        root = tmp_path / "partners"
        root.mkdir()
        for name in ("config.json", "store.db", "script.py", "notes.md"):
            path = root / name
            path.write_text("x", encoding="utf-8")
            assert resolve_artifact_path(str(path), (str(root),)) is None

    def test_missing_file_is_refused(self, tmp_path) -> None:
        assert resolve_artifact_path(str(tmp_path / "nope.png"), (str(tmp_path),)) is None

    def test_directory_is_refused(self, tmp_path) -> None:
        assert resolve_artifact_path(str(tmp_path), (str(tmp_path),)) is None

    def test_no_roots_configured_refuses_everything(self, tmp_path) -> None:
        target = tmp_path / "a.png"
        target.write_bytes(b"x")
        assert resolve_artifact_path(str(target), ()) is None

    def test_one_partner_cannot_read_another(self, tmp_path) -> None:
        # Pins the scoping bug that makes /api/outputs unusable for partners.
        a = tmp_path / "partners" / "ada" / "workspace"
        b = tmp_path / "partners" / "kim" / "workspace"
        a.mkdir(parents=True)
        b.mkdir(parents=True)
        secret = b / "plot.png"
        secret.write_bytes(b"x")
        assert resolve_artifact_path(str(secret), (str(a),)) is None
