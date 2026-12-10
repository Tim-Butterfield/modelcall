# claude-code envelope with usage and cost

`claude -p --permission-mode plan --disallowedTools "Edit Write NotebookEdit" --output-format json`
(claude 2.1.341, subscription sign-in), default model, prompt "Reply with exactly the word PONG and
nothing else.", recorded 2026-12-10 through the claude-code recipe. `session_id`, `uuid` and
`credential_expires_at` were removed; nothing else was changed.

`total_cost_usd` (also `modelUsage.<model>.costUSD`, with `costBasis: "list"`) is Claude Code's own
estimate at list price. Under a subscription sign-in no per-call charge follows from it.

`usage.input_tokens` (2) excludes the cache: the prompt the model processed is input_tokens +
cache_creation_input_tokens + cache_read_input_tokens = 2 + 17901 + 11509 = 29412.
