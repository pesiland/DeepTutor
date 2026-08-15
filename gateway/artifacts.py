"""Signed, expiring URLs for files a partner turn generated.

The problem: a markdown renderer in a native client fetches image URLs with a
plain request and no ``Authorization`` header, ever. So the credential has to be
*in the URL*, scoped to one file, and short-lived.

The signature proves the gateway minted the token. It is **not** the security
boundary — the boundary is :func:`resolve_artifact_path`, which re-checks on
every fetch that the resolved path is really inside an allow-listed root and is
not a private file type. A token forged with a stolen secret still cannot escape
``data/partners/`` or read a ``.db``.

This also sidesteps a live DeepTutor bug: ``/api/outputs`` resolves paths against
the *caller's* scope, while partner artifacts live under
``data/partners/<id>/workspace/``, so partner-generated images 404 there for
everyone. Reading the file directly avoids that entirely.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from pathlib import Path
import time

# Never serve these, whatever the token says: they are DeepTutor's own state,
# not something a turn meant to publish. Mirrors the spirit of DeepTutor's
# PathService._PRIVATE_SUFFIXES.
PRIVATE_SUFFIXES = frozenset(
    {".json", ".jsonl", ".db", ".sqlite", ".sqlite3", ".py", ".env", ".yaml", ".yml", ".md"}
)


class ArtifactTokenError(Exception):
    """Token is malformed, forged, or expired."""


def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64d(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def mint_token(path: str, secret: str, *, ttl_hours: int = 168, now: float | None = None) -> str:
    """Sign a reference to one absolute file path, valid for *ttl_hours*."""
    expiry = int((now if now is not None else time.time()) + ttl_hours * 3600)
    payload = json.dumps({"p": path, "e": expiry}, separators=(",", ":")).encode("utf-8")
    signature = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).digest()
    return f"{_b64e(payload)}.{_b64e(signature)}"


def verify_token(token: str, secret: str, *, now: float | None = None) -> str:
    """Return the signed path, or raise :class:`ArtifactTokenError`."""
    try:
        encoded_payload, encoded_signature = token.split(".", 1)
        payload = _b64d(encoded_payload)
        signature = _b64d(encoded_signature)
    except (ValueError, base64.binascii.Error) as exc:  # type: ignore[attr-defined]
        raise ArtifactTokenError("malformed token") from exc

    expected = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).digest()
    if not hmac.compare_digest(signature, expected):
        raise ArtifactTokenError("bad signature")

    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ArtifactTokenError("malformed payload") from exc

    expiry = data.get("e")
    if not isinstance(expiry, int):
        raise ArtifactTokenError("missing expiry")
    if (now if now is not None else time.time()) > expiry:
        raise ArtifactTokenError("expired")

    path = data.get("p")
    if not isinstance(path, str) or not path:
        raise ArtifactTokenError("missing path")
    return path


def resolve_artifact_path(path: str, roots: tuple[str, ...]) -> Path | None:
    """Resolve *path* and confirm it is a servable file under an allowed root.

    This is the real boundary. It runs on every fetch, after signature checks,
    so a forged or replayed token still cannot escape the allow-list, follow a
    symlink out of it, or read DeepTutor's own state files.
    """
    if not roots:
        return None
    try:
        resolved = Path(path).resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if not resolved.is_file():
        return None
    if resolved.suffix.lower() in PRIVATE_SUFFIXES:
        return None
    for root in roots:
        try:
            root_path = Path(root).resolve(strict=False)
        except (OSError, RuntimeError):
            continue
        if resolved == root_path or root_path in resolved.parents:
            return resolved
    return None


def artifact_url(base_url: str, token: str) -> str:
    """Absolute URL for a token. Relative URLs have no base in a native client."""
    return f"{base_url.rstrip('/')}/v1/artifacts/{token}"
