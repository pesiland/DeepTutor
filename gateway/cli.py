"""Small CLI: mint an API key, show config, run the server."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from gateway.config import (
    KEY_PREFIX,
    generate_key,
    hash_key,
    load_settings,
    save_settings,
)


def _state_dir(args: argparse.Namespace) -> Path:
    return Path(args.state_dir or os.environ.get("GATEWAY_STATE_DIR", "state"))


def _keygen(args: argparse.Namespace) -> int:
    state_dir = _state_dir(args)
    settings = load_settings(state_dir)
    key = generate_key()
    settings = type(settings)(
        **{
            **{
                f: getattr(settings, f)
                for f in type(settings).__dataclass_fields__
                if f != "signing_secret"
            },
            "api_key_hash": hash_key(key),
            "api_key_prefix": key[: len(KEY_PREFIX) + 4],
        }
    )
    save_settings(settings, state_dir)
    print("API key (shown once — store it in your iOS client now):\n")
    print(f"    {key}\n")
    print(f"Saved hash to {state_dir / 'config.json'}")
    return 0


def _show(args: argparse.Namespace) -> int:
    settings = load_settings(_state_dir(args))
    print(f"DeepTutor URL     : {settings.deeptutor_base_url}")
    print(
        f"API key           : {settings.api_key_prefix + '…' if settings.api_key_hash else 'NOT SET'}"
    )
    print(f"Public base URL   : {settings.public_base_url or '(derived from request)'}")
    print(f"Artifact roots    : {', '.join(settings.artifact_roots)}")
    print(f"Default partner   : {settings.default_partner or '(none)'}")
    print(f"Streaming mode    : {settings.streaming_mode}")
    print(f"Expose reasoning  : {settings.expose_reasoning}")
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    os.environ.setdefault("GATEWAY_STATE_DIR", str(_state_dir(args)))
    uvicorn.run("gateway.main:app", host=args.host, port=args.port, log_level="info")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="deeptutor-gateway")
    parser.add_argument("--state-dir", default="")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("keygen", help="generate and store a new API key").set_defaults(func=_keygen)
    sub.add_parser("show", help="print effective settings").set_defaults(func=_show)

    serve = sub.add_parser("serve", help="run the gateway")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8100)
    serve.set_defaults(func=_serve)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
