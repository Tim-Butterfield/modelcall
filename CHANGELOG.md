# Changelog

All notable changes to modelcall are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). While the major version is 0, a minor release may change
behaviour or the API; such changes are listed under **Changed**.

## [0.2.0] - 2026-12-10

### Added

- `Result.Usage` reports the tokens and cost an executor gives for a call. Each field has its own
  `Has` flag: a field the executor does not report is never zero by assumption, and a missing cost
  is never treated as free. Cache read, cache write and reasoning tokens are reported where the
  executor gives them. See the README's "Usage and cost" table for what each adapter reports.
- `Usage.Speed` reports the speed that served the call (`fast` or `standard`) where the executor
  says.
- `Call.Fast` asks for the executor's faster serving mode: claude-code, codex-cli, the `anthropic`
  and `openai` presets, and `OpenAICompatible` through the new `httpapi.Recipe.FastFields`. Every
  other adapter refuses a Fast call before sending anything.
- `Result.FinishReason` says why the model stopped (`end_turn`, `length`, `turn_limit`, `refusal`,
  `content_filter`, `cancelled`, `other`), normalized across claude-code, grok-cli, the HTTP adapter
  and ACP agents. Empty means the executor did not report one.
- Signals `rate_limited`, `overloaded` and `context_too_long`. When several match, they rank
  `overloaded`, `quota_exhausted`, `rate_limited`, `content_refused`, `context_too_long`, then the
  setup signals.
- `modelcalltest.Response.FinishReason`.

### Changed

- `quota_exhausted` now means only a used-up quota, credit or spending limit. An HTTP 429, a
  `rate_limit_error` or a per-minute Google quota is `rate_limited`; a 529, a 503 or xAI's
  `Error: High Load` is `overloaded`. A caller that falls back to another executor on
  `quota_exhausted` should do the same for these.
- A refusal is a failed call on every adapter: exit code 1, no `Payload`, `Signal`
  `content_refused`, with `FinishReason` `refusal` kept. This includes claude-code, which exits 0
  for a refusal.
- On the HTTP and ACP adapters, a turn that was cut off at the token limit, cancelled, stopped at a
  turn limit or paused for a tool call is a failed call.
- grok-cli: every call, probe and model listing runs with a fresh, empty, private home directory
  (`HOME`, and `USERPROFILE` on Windows), removed afterwards, so grok no longer picks up Claude Code
  or Cursor plugins, hooks, MCP servers or instructions from your home. `GROK_HOME` still points at
  your real `~/.grok`, so the sign-in keeps working.
- grok-cli: a model name with an effort suffix (`grok-4.7-high`) is refused with a hint to pass the
  base name and `Effort`. Replies under a cursor.com sign-in are recorded as reported, not proving.

### Fixed

- grok-cli: "Cannot use this model" is classified as `model_invalid`.
- The HTTP adapter ranks the response status together with the error's message, type and code, and
  a failed response keeps the `Usage` and `FinishReason` it reported.

## [0.1.1] - 2026-12-09

### Fixed

- The gRPC status `resource_exhausted` and xAI's `Error: High Load` are classified as
  `quota_exhausted` (refined in 0.2.0: see `rate_limited` and `overloaded`).

## [0.1.0] - 2026-12-06

First release.

### Added

- `shell` recipes for claude-code, codex-cli, gemini-cli, grok-cli, copilot-cli, devin-cli,
  agy-cli and ollama. No built-in recipe passes the prompt in the argument list.
- `httpapi` presets for Anthropic, OpenAI and OpenRouter, plus any OpenAI-compatible server.
- `acpagent`, an experimental driver for Agent Client Protocol agents.
- `modelcalltest`, a scripted fake adapter and a conformance check for custom adapters.
- claude-code accepts a dated snapshot of an undated requested model name.

[0.2.0]: https://github.com/Tim-Butterfield/modelcall/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/Tim-Butterfield/modelcall/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/Tim-Butterfield/modelcall/releases/tag/v0.1.0
