A real claude-code `--output-format json` envelope (sanitized: session_id, uuid, costs, cache and durations
removed; no secrets or paths).
Its `modelUsage` lists two models: a small `claude-haiku-4-5-20251001` helper (14 output tokens) and
`claude-opus-4-8[1m]` (170 output tokens), which produced the answer. `parseModelUsage` returns both as
candidates weighted by output tokens; the judge (`modelcall.Finish`), not the parser, decides which producer
dominates. `result` carries the answer text, which `parseClaudePayload` unwraps into the payload.
