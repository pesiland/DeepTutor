# DeepTutor OpenAI Gateway

Talk to a [DeepTutor](https://github.com/HKUDS/DeepTutor) **Partner** from a
native iOS app, privately, without deploying a chat platform.

This is a small sidecar that puts an **OpenAI-compatible API** in front of a
DeepTutor partner. Point any native iOS LLM client that accepts a custom base
URL — [Cumbersome](https://apps.apple.com/us/app/cumbersome-ai-llm-api-client/id6753016821),
OpenClient, Chapper — at it, and each partner shows up as a model.

```
iPhone (native app)  ──tailnet──▶  gateway :8100  ──WS──▶  DeepTutor :8001
                                        │                  /api/v1/partners/{id}/ws
                                        └── serves generated images directly
```

**It does not modify DeepTutor.** It talks only to DeepTutor's existing HTTP and
WebSocket API, so there is no fork to maintain and nothing to rebase.

## Why not just use an IM channel?

DeepTutor ships channels for Telegram, Slack, Matrix, Mattermost, SimpleX and a
dozen more. They work, but every one of them is a lossy downgrade of a web UI
that renders KaTeX, Mermaid, syntax-highlighted code and tables:

- Most IM clients render little or no markdown. SimpleX actively *reinterprets*
  it — `**bold**` shows its asterisks and `*italic*` comes out bold.
- **No IM channel can deliver a generated image at all.** `OutboundMessage.media`
  is never populated anywhere in DeepTutor, so charts and generated pictures
  never leave the server.

A native LLM client renders LaTeX and markdown properly, and this gateway makes
generated images actually arrive.

## What works, and what does not

| | |
|---|---|
| Rendered LaTeX | **Yes** — the client does it |
| Generated images (`imagegen`, matplotlib via `exec`) | **Yes** — served as signed URLs |
| Sending photos and files to the tutor | **Yes** |
| Generated documents (pptx/xlsx/pdf) | **Yes**, as tappable links |
| Session continuity across app restarts | **Yes** |
| Slash-commands (`/new`, `/history`, `/status`) | **Yes** — just type them |
| Live token streaming | **Yes** |
| Mermaid / SVG diagrams | **No** — see below |
| Function calling, `n > 1`, `logprobs`, audio | **No** — ignored |

**Mermaid and SVG** would need server-side rasterisation to become images a chat
client can show. Not implemented. Note also that DeepTutor's `visualize`
capability is unreachable from a partner turn anyway (the partner runtime pins
`active_capability="chat"`), so diagrams only appear if the model writes a fence
unprompted.

## Setup

```bash
pip install -e .
deeptutor-gateway keygen        # prints the API key once — save it now
deeptutor-gateway serve         # listens on :8100
```

Then in the iOS app add a custom OpenAI-compatible provider:

- **Base URL** `http://<your-tailscale-host>:8100/v1`
- **API key** the `dt-sk-…` from `keygen`

Refresh the model list and your partners appear. Pick one and start talking.

### Configuration

`state/config.json`, or the matching `GATEWAY_*` environment variables:

| Setting | Default | Notes |
|---|---|---|
| `deeptutor_base_url` | `http://127.0.0.1:8001` | Where DeepTutor is |
| `deeptutor_username` / `deeptutor_password` | — | Only if DeepTutor has `auth.enabled` (off by default) |
| `public_base_url` | derived from the request | Absolute base for artifact URLs |
| `artifact_roots` | `./data/partners` | Paths a signed artifact URL may resolve inside |
| `default_partner` | — | Fallback when the client asks for `gpt-4o` |
| `streaming_mode` | `live` | `buffered` waits and sends the reply in one piece |
| `expose_reasoning` | `false` | Send thinking as `reasoning_content` |
| `allow_remote_image_fetch` | `false` | Fetch `http(s)` image URLs server-side |

The API key is stored as a sha256 hash. The plaintext is shown once, by `keygen`.

### Pinning a session

`model` accepts a `partner@session` suffix, so typing `ada@homework` as the model
name in your client gives that thread a stable, named DeepTutor session. An
`X-DeepTutor-Session` header does the same.

## Security

- **Run it behind a VPN.** Tailscale or WireGuard back to the host. Nothing here
  is meant to face the public internet.
- The gateway **always** requires its API key, whatever DeepTutor is configured
  to do. With no key configured it refuses every request rather than serving open.
- `/v1/artifacts/{token}` is deliberately *not* key-protected: a markdown
  renderer fetches images with no `Authorization` header. The HMAC token is the
  credential. The real boundary is the path allow-list, re-checked on every
  fetch, so a forged token still cannot escape `artifact_roots`, follow a symlink
  out, or read a `.db`/`.json`/`.py`.
- Worth knowing about **DeepTutor itself**: `auth.enabled` is `false` by default,
  which makes its admin gate a no-op, and `/docs` + `/openapi.json` are served
  unauthenticated. Bind DeepTutor to your tailnet interface rather than `0.0.0.0`.

## How conversations map to sessions

OpenAI clients are stateless — they resend the whole message array every turn and
have no session id. DeepTutor partners are stateful. The gateway bridges them by
hashing the **last assistant reply** and looking it up in its own index: a hit
means "this is the conversation whose last reply I produced".

Consequences worth knowing:

- Deleting a message on the phone does **not** make the server forget it. Type
  `/new` to start a clean session.
- "Regenerate" appends a turn rather than replacing one, so the phone's
  transcript and the server's can diverge by an exchange.
- Editing an earlier message forks a new server-side session, seeded with a short
  recap of the thread so the tutor does not lose the plot.
- These sessions appear in DeepTutor's own web UI as `web:oai-…` and can be
  archived, branched or deleted there.

## Upstream drift

The gateway trades fork maintenance for API drift risk. It depends on:

| Surface | Risk |
|---|---|
| `WS /api/v1/partners/{id}/ws` frames | Low — documented in DeepTutor's handler docstring |
| `GET /api/v1/partners` | Low — the web UI uses it |
| `StreamEvent` fields | Low — stable core type |
| `metadata.call_kind` / `answer_visible` / `call_state` | **Highest** — undocumented internals |
| `metadata.tool_metadata.artifacts[].path` | Low — stable dataclass |

Only the streaming *heuristics* depend on the fragile row, and they degrade
gracefully: if no round is recognised, the reply still arrives in full from the
terminal frame. `tests/frames.py` holds the recorded shapes — re-record there
after a DeepTutor upgrade. If streaming ever looks wrong, set
`streaming_mode: "buffered"`, which is correct by construction.

## Development

```bash
pip install -e ".[dev]"
pytest -q
ruff check . && ruff format --check .
```

Tests use a fake DeepTutor and never need a running server or an LLM.
`gateway/translate.py` is pure and holds all the protocol interpretation — that
is the file to look at first.
