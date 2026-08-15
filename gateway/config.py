"""Gateway settings and API-key handling.

Config is a single JSON file plus environment overrides. The API key is stored
as a sha256 hash and never in plaintext, so the config file, a backup, or a
stray `cat` cannot leak a working credential.

sha256 rather than bcrypt is deliberate: the key is a 256-bit random token, not
a human password, so there is no dictionary to slow down — and a work factor
would be paid on *every* request, including every artifact fetch a markdown
renderer makes.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import json
import os
from pathlib import Path
import secrets
from typing import Any

KEY_PREFIX = "dt-sk-"
DEFAULT_STATE_DIR = Path(os.environ.get("GATEWAY_STATE_DIR", "state"))
CONFIG_FILENAME = "config.json"


@dataclass(frozen=True)
class Settings:
    """Everything the gateway needs to run."""

    # Where DeepTutor is. The gateway talks to it over the loopback/host network.
    deeptutor_base_url: str = "http://127.0.0.1:8001"
    # Only needed when DeepTutor has auth.enabled = true; it defaults to false.
    deeptutor_username: str = ""
    deeptutor_password: str = ""

    # sha256 of the key the phone sends. Empty means the gateway refuses to serve.
    api_key_hash: str = ""
    api_key_prefix: str = ""

    # Absolute base for artifact URLs handed to the client, e.g.
    # "http://tutor.tailnet:8100". Falls back to the request's own base URL.
    public_base_url: str = ""

    # Roots an artifact token is allowed to resolve inside. Anything outside is
    # refused even with a valid signature.
    artifact_roots: tuple[str, ...] = ()
    artifact_ttl_hours: int = 168

    default_partner: str = ""
    streaming_mode: str = "live"  # "live" | "buffered"
    expose_reasoning: bool = False
    allow_remote_image_fetch: bool = False

    signing_secret: str = field(default="", repr=False)

    def with_defaults(self) -> Settings:
        """Fill in anything that can be derived rather than configured."""
        roots = self.artifact_roots
        if not roots:
            roots = (str((Path.cwd() / "data" / "partners").resolve()),)
        return replace(self, artifact_roots=tuple(str(Path(r).resolve()) for r in roots))


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def generate_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


def verify_key(presented: str, expected_hash: str) -> bool:
    """Constant-time check of a presented key against the stored hash.

    Compares the *hashes*, not the raw strings, so the comparison is also
    length-invariant.
    """
    if not presented or not expected_hash:
        return False
    return secrets.compare_digest(hash_key(presented), expected_hash)


def load_or_create_secret(state_dir: Path) -> str:
    """Read the HMAC signing secret, creating a 0600 one on first use."""
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / "signing_secret"
    if path.exists():
        value = path.read_text(encoding="utf-8").strip()
        if value:
            return value
    secret = secrets.token_hex(32)
    path.write_text(secret + "\n", encoding="utf-8")
    path.chmod(0o600)
    return secret


_ENV_OVERRIDES: dict[str, str] = {
    "GATEWAY_DEEPTUTOR_URL": "deeptutor_base_url",
    "GATEWAY_DEEPTUTOR_USERNAME": "deeptutor_username",
    "GATEWAY_DEEPTUTOR_PASSWORD": "deeptutor_password",
    "GATEWAY_PUBLIC_BASE_URL": "public_base_url",
    "GATEWAY_DEFAULT_PARTNER": "default_partner",
    "GATEWAY_STREAMING_MODE": "streaming_mode",
}

_BOOL_OVERRIDES: dict[str, str] = {
    "GATEWAY_EXPOSE_REASONING": "expose_reasoning",
    "GATEWAY_ALLOW_REMOTE_IMAGE_FETCH": "allow_remote_image_fetch",
}


def load_settings(state_dir: Path | None = None) -> Settings:
    """Load config.json from *state_dir*, then apply environment overrides."""
    directory = Path(state_dir) if state_dir is not None else DEFAULT_STATE_DIR
    raw: dict[str, Any] = {}
    path = directory / CONFIG_FILENAME
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw = loaded
        except (json.JSONDecodeError, OSError):
            raw = {}

    known = {f for f in Settings.__dataclass_fields__ if f != "signing_secret"}
    kwargs = {k: v for k, v in raw.items() if k in known}
    if "artifact_roots" in kwargs and isinstance(kwargs["artifact_roots"], list):
        kwargs["artifact_roots"] = tuple(str(r) for r in kwargs["artifact_roots"])

    for env_name, field_name in _ENV_OVERRIDES.items():
        value = os.environ.get(env_name)
        if value:
            kwargs[field_name] = value
    for env_name, field_name in _BOOL_OVERRIDES.items():
        value = os.environ.get(env_name)
        if value is not None:
            kwargs[field_name] = value.strip().lower() in ("1", "true", "yes", "on")

    key = os.environ.get("GATEWAY_API_KEY")
    if key:
        kwargs["api_key_hash"] = hash_key(key)
        kwargs["api_key_prefix"] = key[: len(KEY_PREFIX) + 4]

    settings = Settings(**kwargs).with_defaults()
    return replace(settings, signing_secret=load_or_create_secret(directory))


def save_settings(settings: Settings, state_dir: Path) -> None:
    """Persist config.json. The signing secret lives in its own 0600 file."""
    state_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        f: getattr(settings, f) for f in Settings.__dataclass_fields__ if f != "signing_secret"
    }
    payload["artifact_roots"] = list(settings.artifact_roots)
    path = state_dir / CONFIG_FILENAME
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    path.chmod(0o600)
