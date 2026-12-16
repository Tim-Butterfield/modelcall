# modelcall

Invoke a model through a provider CLI, a hosted or local model API (Anthropic, OpenAI, OpenRouter, any
OpenAI-compatible server) or an Agent Client Protocol agent, and record what the executor reports about
which model answered, judged against what you asked for — no more confidently than that report allows.

```
module github.com/Tim-Butterfield/modelcall
```

**Status: v0.** The API is unstable and may change in any minor release until v1.0.0. The module has
no third-party dependencies (standard library only) and requires Go 1.25 or later.
[aimesh](https://github.com/Tim-Butterfield/aimesh) and
[modelteam](https://github.com/Tim-Butterfield/modelteam) use it; see [Used by](#used-by).

## Install

```bash
go get github.com/Tim-Butterfield/modelcall@latest
```

Reference documentation: [pkg.go.dev/github.com/Tim-Butterfield/modelcall](https://pkg.go.dev/github.com/Tim-Butterfield/modelcall).

## Quick start

A complete program: a Claude Code call that must be served by one concrete model.

```go
package main

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/Tim-Butterfield/modelcall"
	"github.com/Tim-Butterfield/modelcall/shell"
)

func main() {
	a := shell.New(shell.Recipes()["claude-code"], "", 5*time.Minute) // "" = find `claude` on PATH
	res, err := modelcall.Invoke(context.Background(), a, modelcall.Call{
		Model:  "claude-opus-4-8", // MatchExact is the zero value
		Prompt: "Summarize RFC 9110 in one sentence.",
	})
	switch {
	case errors.Is(err, modelcall.ErrMismatch):
		// proving evidence shows another model answered; res is still fully populated
		fmt.Println("served by", res.Identity.Served())
	case err != nil:
		// refused before sending (modelcall.ExitCodeRefused), could not start, timed out
		// (ExitCodeTimeout) or cancelled (ExitCodeCanceled)
		fmt.Println("error:", err)
	case res.ExitCode != 0:
		// the CLI failed; res.Signal may say why (SignalLoginRequired, SignalQuotaExhausted, ...)
		fmt.Println("exit", res.ExitCode, res.Signal)
	default:
		// Payload is the unwrapped answer (Stdout keeps the raw envelope); the status is verified,
		// ambiguous, ...
		fmt.Printf("%s\n(%s)\n", res.Payload, res.Identity.Status())
	}
}
```

The same call to a local OpenAI-compatible server (Ollama, LM Studio, vLLM, llama.cpp) on a loopback
address, with no key, needs only a different adapter. Import
`github.com/Tim-Butterfield/modelcall/httpapi` in place of `shell`, replace the first line of `main`
with this one, and request a model the server has, such as `Model: "llama3.2"`:

```go
a := httpapi.New(httpapi.OpenAICompatible("local", "http://127.0.0.1:11434/v1"), 2*time.Minute)
```

Its identity status is `reported` (see below).

Runnable versions of the first, using the scripted fake adapter so they run offline, are the `Example`
functions in [`example_test.go`](example_test.go); in a clone of this repo, `go test -run '^Example' -v .`
runs them and checks their output. The examples in
[`httpapi/example_test.go`](httpapi/example_test.go) are compiled but not run by `go test`, because
they show configuration for a real server: a local one on `127.0.0.1:11434`, or Anthropic or OpenRouter
with a key you supply.

## Packages

| Package | What it is |
|---|---|
| `modelcall` | The contract: `Call`, `Result`, `Identity`, `Adapter`, the judge `Finish`, the entry point `Invoke`, and the optional `Prober`, `DeepProber`, `Lister` and `ArgPreviewer` capabilities. |
| `modelcall/shell` | Runs a provider CLI from a `Recipe`. Built-in recipes: `claude-code`, `codex-cli`, `gemini-cli`, `grok-cli`, `copilot-cli`, `agy-cli`, `devin-cli`, `ollama`. There is no Cursor recipe: Cursor's terminal agent is being replaced by grok (Grok Build); use `grok-cli`. |
| `modelcall/httpapi` | Calls a hosted or local model API: `Anthropic()`, `OpenAI()` and `OpenRouter()` presets, and `OpenAICompatible(name, baseURL)` for any OpenAI chat-completions server. The only package that imports `net/http`, as a client. |
| `modelcall/acpagent` | **Experimental.** Drives any agent that serves the Agent Client Protocol over stdio. |
| `modelcall/modelcalltest` | A scripted fake `Adapter` and `CheckResult`, a conformance check for custom adapters. |

## Identity

**The requested model is not proof of the served model.** A CLI that is told `--model X` and echoes
`X` back has told you nothing; an alias can resolve to a model you did not expect. modelcall cannot
guarantee which model served a call: it reports what the executor's own output says against what was
requested, and each status below is only as good as that report. Every call's
`Result.Identity` records what was requested, what was actually sent (`Invoked`), what the evidence
says served it (`Served`, with every `Candidates` claim), the evidence `Source`, and a `Status`:

| Status | Meaning | Fails the call? | Shown by |
|---|---|---|---|
| `verified` | Proving evidence: the sole or dominant producer satisfies the request. | no | [`TestGrok_RealEnvelopeVerifies`](shell/grok_test.go) |
| `observed` | Proving evidence, but nothing to judge it against (a selector without `Accept`, or no model requested). | no | [`TestGrok_RealEnvelopeVerifies`](shell/grok_test.go), with no model requested |
| `ambiguous` | Proving evidence lists several producing models and the request can be neither confirmed nor ruled out. | no | [`TestClaude_JudgedEndToEnd`](shell/shell_test.go) |
| `mismatch` | Proving evidence: no producing model satisfies the request. | **yes** — `*MismatchError` | [`TestGrok_SubstitutionIsAMismatch`](shell/grok_test.go), [`ExampleMismatchError`](example_test.go) |
| `reported` | The executor or service named a model through a channel not shown to reflect substitution. | no | [`TestGrok_CursorEnvelopeIsReported`](shell/grok_test.go), [`TestCopilot_RealAnswer`](shell/copilot_test.go) |
| `self_reported` | The model named itself. | no | [`TestDevin_SelfReport`](shell/shell_test.go) |
| `accepted` | The executor accepted the selector and reported nothing else; no served model is recorded. | no | [`TestInvoke_ConfigOptions_SelectsAndRecordsAcceptance`](acpagent/adapter_test.go) |
| `unknown` | No usable evidence. | no | [`TestCodex_BannerIsNotIdentityEvidence`](shell/shell_test.go) |

Each test named is one example of its status. [`TestFinish_TruthTable`](finish_test.go) checks the
judge's rules for every status.

**Exact or selector.** `MatchExact` (the zero value) says `Model` names one concrete model; it is
compared with the served name after the adapter's lossless normalization (for example Claude Code's
`[1m]` context suffix, or the `-build` name xAI reports for a base Grok id), trimmed and lower-cased.
A normalization never merges two models that can be requested separately. An adapter may also declare
a one-way naming rule for names its service reports for a request: OpenAI and Anthropic report an
undated alias (`gpt-5.4-nano`, `claude-haiku-4-5`) as its dated snapshot (`gpt-5.4-nano-2026-03-17`,
`claude-haiku-4-5-20251001`), and OpenRouter reports `anthropic/claude-haiku-5-5` as
`anthropic/claude-haiku-5.5`. A request for the alias is satisfied by its snapshot; a request for a
snapshot only by that snapshot. The served name is recorded either way. `MatchSelector` says `Model` is an alias, family,
router or fallback selector the executor resolves. Whatever serves it is recorded, and nothing is
enforced unless you supply `Accept`, a predicate you write:

```go
modelcall.Call{
	Model:  "opus",
	Match:  modelcall.MatchSelector,
	Accept: func(served string) bool { return strings.Contains(served, "opus") },
	Prompt: "...",
}
```

The library holds no model catalog, so it cannot know which concrete models belong to a family; that
knowledge lives in your `Accept`. `Accept` is valid only with `MatchSelector` (`Call.Validate` rejects
it under `MatchExact`), must be pure and safe for concurrent use, and a panic inside it is recovered
and reported as an error.

**Multi-model reports.** Some evidence names several models for one call: Claude Code's usage envelope
can list an auxiliary model beside the one that answered. Each claim is a `Candidate` weighted by its
output tokens. A request is `verified` only when the unique heaviest producer satisfies it, a
`mismatch` only when no producer satisfies it (a candidate with zero output tokens never counts when
another candidate has some), and `ambiguous` otherwise.

**Empty model.** An empty `Call.Model` asks for the executor's default: shell recipes then pass no
model flag. `ollama` has no default and refuses an empty model before spawning; the HTTP adapter
refuses one because the service would pick a model itself.

**How the model is passed.** Each adapter sends `Call.Model` in its executor's own form:

| Adapter | Model passed as | Empty `Model` |
|---|---|---|
| `claude-code`, `copilot-cli`, `gemini-cli`, `agy-cli` | `--model <model>` | no flag: the CLI's default |
| `codex-cli` | `-m <model>` | no flag: the CLI's default |
| `grok-cli` | `-m <model>`; a name ending in an effort level is refused (see the effort table) | no flag: the CLI's default |
| `devin-cli` | `--model <slug>`; a display name is rendered into a slug (see Devin model names) | no flag: the CLI's default |
| `ollama` | `ollama run <tag>` | refused |
| `anthropic`, `openai`, `openrouter`, `OpenAICompatible` | the request body's `model` | refused |
| ACP agents | the session's model config option (`session/set_config_option`), or else `session/set_model`. The value must match one the agent offers, ignoring case; a request without a parameter suffix also matches the one offered variant whose base name equals it. Anything else is refused with `ErrModelUnavailable` before the prompt | the session's current model, recorded as `reported`; `unknown` if the agent names none |

**Mismatch is an error.** `Invoke` returns a `*MismatchError` (which wraps `ErrMismatch`) for a proven
mismatch, with the `Result` fully populated — output, payload, usage and identity — so you can record
what happened. Nothing weaker than proving evidence ever fails a call. An adapter that cannot offer the
requested model at all may refuse before the prompt is sent with an error wrapping
`ErrModelUnavailable`.

**Effort is requested, never verified.** `Call.Effort` is passed to the executor in its own syntax;
no built-in adapter can confirm the effort that was used. An adapter that has no way to pass it
refuses a non-empty `Effort` before sending anything, rather than run without it:

| Adapter | Effort |
|---|---|
| `claude-code` | `--effort <effort>` |
| `codex-cli` | `-c model_reasoning_effort=<effort>` |
| `grok-cli` | `--reasoning-effort <effort>`; only `low`, `medium`, `high` or `xhigh`, anything else refused. A model name ending in one of those levels (`grok-4.7-high`) is refused too, with a hint to pass the base id and the level as `Effort`. A high level can be slow: under a cursor.com sign-in, `grok-4.7` at `high` took about 19 minutes per call (grok 2.0.15), past the default 600-second timeout; set `Adapter.Timeout` for such calls |
| `copilot-cli` | `--reasoning-effort <effort>`; only `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`, anything else refused |
| `devin-cli` | rendered into the model slug (see below) |
| `anthropic` | `{"output_config": {"effort": ...}}` |
| `openai` | `reasoning_effort` |
| `openrouter` | `{"reasoning": {"effort": ...}}` |
| `OpenAICompatible` | refused unless you set the recipe's `EffortParam` |
| `agy-cli` | refused: the reasoning tier is part of the model name (`Gemini 3.1 Pro (High)`) |
| `gemini-cli`, `ollama`, ACP agents | refused: no effort setting |

**Fast is requested too.** `Call.Fast` asks for the executor's faster serving mode, which usually
costs more. It is passed in each executor's own form, and refused before anything is sent where there
is none, as an unpassable effort is. `Usage.Speed` reports the speed that served the call where the
executor says (`fast` or `standard`); elsewhere a Fast call is requested, not verified.

| Adapter | Fast | Served speed reported |
|---|---|---|
| `claude-code` | `--settings {"fastMode":true}`: print mode keeps fast mode off unless the session opts in (claude 2.1.341) | yes, `usage.speed`; `standard` for a model without fast mode |
| `codex-cli` | `-c service_tier="priority"`, the tier Codex's catalog names "Fast" for every model (codex 0.175.0); a model without it gets a warning and the tier is left out | no |
| `anthropic` | `{"speed": "fast"}`; the API rejects it for a model without fast mode | yes, `usage.speed` |
| `openai` | `{"service_tier": "priority"}`, OpenAI's fast mode | yes, from `service_tier`: `priority` is `fast`, and `default` (also what a downgraded request comes back as) is `standard` |
| `OpenAICompatible` | refused unless you set the recipe's `FastFields` | from `service_tier` as for `openai`, if the server sends one |
| `grok-cli`, `copilot-cli`, `devin-cli`, `agy-cli`, `gemini-cli`, `ollama`, `openrouter`, ACP agents | refused: no fast setting a request can carry (name a faster model instead, where the CLI offers one) | — |

On every chat-completions recipe, `Usage.Speed` is read from a `service_tier` the response carries,
Fast or not; a tier other than `priority`, `fast` or `default` (such as `flex`), or none, reports no
speed.

A non-zero exit is not an error: it is `Result.ExitCode` with a nil error, for you to classify.
`Result.Signal` is an advisory, heuristic hint; new values may appear. A timeout's error wraps
`context.DeadlineExceeded` and a cancellation returns `context.Canceled`. A call that fails or is
refused after validation still carries an `Identity` recording the request, with status `unknown`.

Every adapter's `Timeout` defaults to 600 seconds. On a timeout or a cancellation of the caller's
context, the result has `ExitCodeTimeout` (124) or `ExitCodeCanceled` (125), and each adapter stops
its executor as follows:

| Adapter | On timeout or cancellation |
|---|---|
| shell recipes | On Unix, the CLI's process group gets SIGTERM, and the CLI is force-killed after a short grace period; descendants are reached only on a best-effort basis. On Windows, only the CLI itself is killed, at once. |
| ACP agents | As for shell recipes, except that on Unix the whole process group is force-killed after the grace period. The handshake before the prompt has its own limit, `StartupTimeout` (default 30 seconds); a handshake that stalls past it is a timeout. |
| `anthropic`, `openai`, `openrouter`, `OpenAICompatible` | The HTTP request is cancelled. |

The signals group by what an orchestrator does next:

| Signal | Meaning | Typical response |
|---|---|---|
| `overloaded` | the provider is out of capacity (Anthropic's `overloaded_error` or 529, an HTTP 503, xAI's `Error: High Load`) | fall back to another executor now, or retry later |
| `rate_limited` | a short-term request or token rate limit (an HTTP 429, a `rate_limit_error`, or a quota named per minute or per second, as Google reports its rate limits) | wait briefly, or fall back |
| `quota_exhausted` | a usage window, plan quota or credit is used up (an HTTP 402, "usage limit reached", `insufficient_quota` or a spend limit, Claude's "Credit balance is too low" or "hit your weekly limit", or the gRPC status `resource_exhausted` with no rate-limit or capacity message) | fall back; this account will not succeed until it resets |
| `context_too_long` | the prompt exceeds the model's context window | escalate to a model with a larger window, or shorten the prompt |
| `content_refused` | the provider's service declined the content | another provider may or may not accept it; do not retry unchanged |
| `login_required`, `folder_trust`, `model_invalid`, `update_prompt` | the executor's setup needs a person | stop and fix the setup |
| `timeout` | the deadline fired and nothing else matched | retry with a longer `Adapter.Timeout`, or fall back |

Each is recognized from the provider's own wording or status, never predicted. When several match,
capacity outranks a quota, which outranks a rate limit (a 429 that says the quota is used up is a
quota).

`Result.FinishReason` says why the model stopped, where the executor reports it: `end_turn`, `length`
(the output token limit), `turn_limit` (an agent's turn or request limit), `refusal`,
`content_filter`, `cancelled`, or `other`; empty means not reported. It is set for failed calls too.
A `refusal` is always a failed call: on every adapter it has exit code 1, no `Payload` and `Signal`
`content_refused` (unless the output names a stronger signal), even where the CLI itself exits 0, as
claude-code does.

| Adapter | Finish reason source |
|---|---|
| `claude-code` | the envelope's `stop_reason` |
| `grok-cli` | the envelope's `stopReason` |
| `anthropic`, `openai`, `openrouter`, `OpenAICompatible` | `stop_reason` or the first choice's `finish_reason` |
| ACP agents | the `session/prompt` response's `stopReason` |
| `codex-cli`, `gemini-cli`, `devin-cli`, `ollama`, `copilot-cli`, `agy-cli` | none: their output in the recipe's format carries no stop reason |

**JSON.** Only `Identity` (with its `Candidate` claims), `Usage` and the enums (`Match`, `Evidence`,
`Status`) have a stable JSON form. An `Identity` is encode-only: decoding into one returns
`ErrIdentityDecode`, because only `Finish` may construct a judged identity; decode a stored record into
your own struct. `Result`, `Call` and `ProbeResult` have no stable JSON form; encode the fields you need
yourself.

## What each built-in adapter can establish

| Adapter | Evidence source | Evidence | Notes |
|---|---|---|---|
| `claude-code` (shell) | the `modelUsage` object in `--output-format json` | proving | Echo-tested: a request for an alias came back naming the model of another family that served it, so the field is not our argument echoed. It may list auxiliary models beside the answering one, which yields `ambiguous` when the weights cannot settle it. The keys are the names the Anthropic API reported, so a request for an undated alias is satisfied by its dated snapshot (`claude-haiku-4-5-20251001`), and a request for a snapshot only by that snapshot. |
| `grok-cli` (shell) | the `modelUsage` object in `--output-format json` | proving / reported | Echo-tested under a grok.com sign-in: the CLI sends the requested id (`grok-4.7`) and the xAI API reports the model that served it (`grok-4.7-build`), so the field is not our argument echoed. Only a name with a `-build` segment is proving. The `-build` serving name is normalized to the base id it was requested as; a `-build` name cannot itself be requested, and a different model such as `grok-4.7-build-fast` keeps its name, so a substitution is a `mismatch`. Under a cursor.com sign-in (`grok models` says "You are logged in with cursor.com"), the call goes through Cursor-managed inference and the field names the requested id unchanged, so it is `reported`: it may repeat the request, and it never fails a call. The answer (`text`, or `result` when `text` is absent) is `Payload` only when the turn ended with `stopReason` `end_turn` and is not an error: grok can exit 0 with a cancelled turn. A third-party model id (Anthropic, Google, OpenAI) is served by that provider through grok, and the egress note says so; such a model's name has no `-build` segment, so it is `reported`. |
| `anthropic` (httpapi) | the response's `model` field | proving | Echo-tested: a request for the alias `claude-haiku-4-5` came back as `claude-haiku-4-5-20251001`. Current models have no dated ids and come back as requested. |
| `openai` (httpapi) | the response's `model` field | proving | Echo-tested: a request for `gpt-5.4-nano` came back as `gpt-5.4-nano-2026-03-17`. A router alias such as `chat-latest` comes back under its own name, so it cannot reveal which model served the call. |
| `openrouter` (httpapi) | the response's `model` field | proving | A router such as `openrouter/auto` comes back naming the model it routed to. An alias id comes back as the alias, as requested, so it cannot reveal which snapshot behind the alias served the call. The upstream `provider` is recorded, never compared. A version written with dashes matches OpenRouter's dotted spelling; a dated slug or a `:variant` suffix is a different name under `MatchExact`. |
| `copilot-cli` (shell) | the `model` of each `assistant.message` event in `--output-format json` | reported | The model Copilot attributes the answer to, including the one auto routing chose for `--model auto`. Not echo-tested (the free plan offers one model), so it is not shown to reflect a substitution and never fails a call. The answer is `Payload` only when the run's `result` event reports exit code 0 with no `session.error`. Each call costs one premium request. |
| `OpenAICompatible` (httpapi) | the response's `model` field | reported | Such servers echo the model they loaded; none has been shown to name the model that actually answered. |
| ACP agents (acpagent) | the session's model selection | accepted / reported | With a model requested, the selection the agent confirms is recorded as `accepted` — it is our own choice echoed back. With none requested, the session's current model is `reported`. An unsolicited model change during the turn is `reported`. A requested model the agent does not offer is refused before the prompt with `ErrModelUnavailable`. A turn whose `stopReason` is not `end_turn` (cancelled, refused, cut off) returns ExitCode 1 and no `Payload`. Experimental. Do not use it for grok: see Authority boundaries. |
| `ollama` (shell) | none beyond the tag we sent | accepted | `ollama run <tag>` runs the local tag it was given; the tag is never recorded as served. |
| `agy-cli`, `devin-cli` (shell) | a JSON object in which the model names itself | self-report | Model-generated and never authoritative. Exists only when your prompt asks for it (see below). |
| `codex-cli`, `gemini-cli` (shell) | — | none | The CLI reports nothing that reflects the served model (Codex's banner echoes the requested name even for a model that does not exist). |

The [Grok identity case study](docs/grok-identity-case-study.md) shows how the `grok-cli` row was
measured, and how those measurements shaped the identity rules, with the recordings and tests behind
each step.

**Self-report convention.** `agy-cli` and `devin-cli` read a self-report only when your prompt asks
the model to answer with this wrapper around its result:

```json
{"modelIdentity": {"model": "<name>", "effort": "<level>", "source": "<how it knows>"}, "result": <answer>}
```

The recipe records `modelIdentity` as a self-report and returns the inner `result` as
`Result.Payload`. A bare object whose only keys are `model`, `effort` and `source` is also read as a
self-report; any other output, including an answer that merely has a `model` field, records none.

**Devin model names.** A `devin-cli` model with no space and no effort is a CLI slug (`gpt-5.4-medium`,
`composer-2`) and is passed verbatim. A display name such as `Claude Opus 4.8`, or any model with an
effort, is rendered into a slug (`claude-opus-4-8-medium`); the display name must begin with a known
brand.

## Usage and cost

`Result.Usage` holds the token counts and cost the executor itself reported. Each count and the cost
is meaningful only when its `Has` flag is set; an unset flag means not reported, never zero, and each
field is reported or not on its own. Sum costs only over calls whose `HasCost` is set, and count the
others separately. modelcall never computes a cost from token counts or prices.

| Adapter | Cost | Input | Output | Cache read / write | Reasoning | Source |
|---|---|---|---|---|---|---|
| `claude-code` (shell) | yes | yes | yes | yes / yes | yes (in output) | `total_cost_usd` and `usage` in the `--output-format json` envelope; reasoning is `output_tokens_details.thinking_tokens`. The cost is Claude Code's own estimate at list price (`costBasis: "list"`); under a subscription sign-in no per-call charge follows from it. |
| `grok-cli` (shell) | no | yes | yes | yes / yes | yes (in output) | The envelope's `usage`. |
| `agy-cli` (shell) | no | yes | yes | yes / no | yes (in output) | The `usage` of the final stream-json `result` event; a call refused for quota reports zero. |
| `copilot-cli` (shell) | no | no | yes | no | no | The sum of `outputTokens` over the `assistant.message` events of a run that reached its `result` event. Copilot counts premium requests and AI units, not dollars. |
| ACP agents (acpagent) | no | yes | yes | when sent | when sent (not in output for gemini) | The `usage` of the `session/prompt` response, when the agent sends one (gemini 0.73.0 and copilot 1.0.124 do): `cachedReadTokens`, `cachedWriteTokens`, `thoughtTokens`. Their `usage_update` notifications report the context window only. |
| `anthropic` (httpapi) | no | yes | yes | yes / yes | no | The response's `usage`. |
| `openai`, `openrouter`, `OpenAICompatible` (httpapi) | when the server sends `usage.cost` (OpenRouter does) | yes | yes | when sent / when sent (OpenRouter) | when sent (in output) | The response's `usage`, with `prompt_tokens_details.cached_tokens` and `cache_write_tokens` and `completion_tokens_details.reasoning_tokens`. |
| `codex-cli`, `gemini-cli`, `devin-cli`, `ollama` (shell) | no | no | no | no | no | Their plain-text output carries no split counts (Codex prints one combined "tokens used" figure on stderr). The recipes keep their output formats, because no format these CLIs offer reports a cost: `codex exec --json` and `gemini -o json` add token counts only (checked 2026-12-10), devin has no structured output, and `ollama run --verbose` prints local timing and counts. |

Input tokens count the whole prompt the model processed, and `CacheReadTokens` and
`CacheWriteTokens` are parts of it. When a CLI reports cache reads and cache writes separately from the
uncached input (`claude-code`, `grok-cli`, `agy-cli`, and the `anthropic` HTTP adapter, whose Messages
API does so), they are added to it, matching Chat Completions' `prompt_tokens`, which already includes
cached tokens; every recorded grok envelope's sum equals its own `total_tokens`. `ReasoningTokens` is
part of `OutputTokens` where the table says "in output". ACP counts are taken as the agent reports
them, because agents differ on whether cached and reasoning tokens are inside them: gemini 0.73.0
reported 40 `thoughtTokens` outside its 2 `outputTokens`. Usage is kept for a failed, refused or
interrupted call when its output carries it, because such a call may still have been billed.

## Authority boundaries

**modelcall does not sandbox or confine the process it starts.** A spawned CLI or ACP agent runs as
your user, with your environment — including the credentials in it — and your filesystem access. What
the library does and does not control:

| | |
|---|---|
| **Enforced by modelcall** | A fresh private temporary `WorkDir` per call when you supply none, removed afterwards — never your current directory. Refusal before anything is sent: an invalid `Call`, a selector a recipe cannot render, a prompt beginning with `-` on a recipe that passes the prompt in argv, a missing binary or API key, an empty model on HTTP or `ollama`, a keyless HTTP recipe whose base URL is not loopback, an API key that would travel over plain `http://` to a non-loopback address, an effort or a fast mode the adapter has no way to pass (see the effort and fast tables above), an ACP model the agent does not offer or a base name that matches several offered variants. An HTTP redirect is followed only to the same host, and only where the request could have been sent directly; any other is refused. An API key reflected back in a response body, error or debug output is replaced with `[redacted]`. A per-call timeout and context cancellation: the CLI or ACP agent runs in its own process group on Unix, which is signalled on timeout or cancellation (SIGTERM), and is force-killed after a short grace period; descendants are reached only on a best-effort basis, and on Windows only the direct child is killed. Captured CLI output streams and HTTP response bodies are capped at 32 MiB each. The prompt kept out of argv by every built-in recipe, so it is not limited by the OS argument size or visible in the process list: on standard input (`agy-cli` as one stream-json message), and for `devin-cli`, whose print mode does not read standard input, in a temporary file passed as `--prompt-file` and removed when the call returns (a removal that fails is reported in `Result.Stderr`). The file is owner-only (0600 in a 0700 directory) on Unix; on Windows it inherits the access list of the user's temporary directory, which by default only that user can read. For `grok-cli`, an empty temporary home directory for each call, probe and model listing (0700 on Unix; on Windows the temporary directory's access list), removed when it returns, with a removal that fails reported in `Result.Stderr`, the probe's detail or the listing's error (see Imported allow-rules below). The identity judgement. OpenRouter attribution headers are sent only by a recipe that declares them, never to an `OpenAICompatible` endpoint. The ACP client advertises no filesystem or terminal capability and cancels every permission request the agent sends it — which protects only tools the agent asks about (see below). |
| **Requested from the executor, not verified** | Read-only, plan and sandbox modes, tool allowlists and tool-deny flags, per recipe (for example `claude --permission-mode plan --disallowedTools ...`, `codex exec -s read-only`, `gemini --approval-mode plan`, `grok --tools read,grep,glob --permission-mode dontAsk`, `copilot --available-tools view,grep,glob`, an ACP `ask` or `plan` session mode); `agy-cli` and `devin-cli` have none. The model selection. The reasoning effort. |
| **Depends on configuration outside modelcall** | The CLI's own configuration files, hooks, MCP servers and allow/deny lists; its authentication; network egress; any OS-level sandbox. |

**Imported allow-rules.** Some CLIs pre-approve tools from configuration outside their own: grok
(1.0.96) imports the permission allow-rules in Claude Code's `~/.claude/settings.json`. With an
imported rule such as `Bash(mkdir:*)` or `Bash(find:*)`, grok ran the command without asking even
under `--permission-mode dontAsk`. The `grok-cli` recipe therefore passes the built-in tool allowlist
`--tools read,grep,glob`, which removes the shell, write and edit tools so no imported rule can fire;
measured with and without it, only the allowlist kept the files intact. The allowlist does not
remove MCP tools, and grok also loads MCP servers and hooks from Claude Code's and Cursor's
settings files, so the recipe turns that loading off (`GROK_CLAUDE_MCPS_ENABLED`,
`GROK_CLAUDE_HOOKS_ENABLED`, `GROK_CURSOR_MCPS_ENABLED`, `GROK_CURSOR_HOOKS_ENABLED` set to `false`).
Those switches do not cover Claude Code plugins: grok 2.0.15 still loaded the plugins enabled in
`~/.claude/settings.json`, with their hooks and MCP servers, and a headless `grok -p` counts the
folder as trusted for your own hooks, so a plugin's hook commands ran in every call, outside the
tool allowlist, and a `UserPromptSubmit` hook received the prompt. No grok flag or variable turns
plugins off, so the recipe runs grok with an empty home: `HOME` (and `USERPROFILE` on Windows) is a
fresh private temporary directory, removed when the call, probe or model listing returns, and
`GROK_HOME` points at your real `~/.grok` unless you set a non-empty `GROK_HOME` yourself, in the
environment or the recipe's `Env` (an empty one counts as unset, since grok would then look under the
empty home and lose its sign-in). Under it grok finds no Claude
Code plugins, hooks or MCP servers, no `~/.claude/Claude.md` (which it would send to the model as
instructions), no Claude skills or settings.json allow-rules, nothing of Cursor's, and nothing else it
or a tool would find through your home directory, such as git's global configuration or credential
helpers. Your grok sign-in, grok's own configuration and its folder-trust store stay in `GROK_HOME`
and still apply, and a project folder that needs trust stays untrusted. Measured on macOS with grok
2.0.15. An empty folder can report itself trusted under the empty home: grok asks for folder trust
while you have hooks of your own, and the empty home has none, so a folder with nothing to gate is
not held back; that is not trust granted by the empty home. On Windows (grok 2.0.15,
arm64) grok finds the user's settings through `USERPROFILE`, not `HOME`: the empty `USERPROFILE`
removed a user hook and 14 skills found in the profile, an empty `HOME` alone removed nothing, and the
sign-in kept working. The recipe also forces cross-session memory off (`--no-memory` and `GROK_MEMORY=0`) and
keeps a call from updating the CLI or applying remote experiments (`GROK_DISABLE_AUTOUPDATER=1`,
`GROK_DISABLE_EXPERIMENTS=1`). MCP servers, hooks and plugins from grok's own configuration in
`GROK_HOME` still load: under `--permission-mode dontAsk` their MCP tools run only if one of your
allow rules pre-approves them, and their hooks run as configured. The
flags carry what read-only depends on, because grok refuses a flag it does not know and the call then
fails; the variables are defense in depth, which a grok version that does not know them ignores.
The ACP route has no such
flag: through `acpagent`, `grok agent stdio` ran `mkdir` and `find … -delete` although the client
cancelled every permission request, because grok never asked. An ACP agent that pre-approves tools is
not read-only under modelcall; use the `grok-cli` shell recipe for grok.

**Copilot CLI.** Without a tool allowlist, a headless Copilot CLI (1.0.120) refused file writes only
because it could not ask for approval; `COPILOT_ALLOW_ALL` or a saved approval would let them run. The
`copilot-cli` recipe passes `--available-tools view,grep,glob`, which removes every other tool, forces
`COPILOT_ALLOW_ALL=false`, and removes the `COPILOT_PROVIDER_*`, `COPILOT_PROVIDERS_CONFIG` and
`COPILOT_OFFLINE` variables, each of which would send the prompt to a provider other than GitHub's. A
model you added with your own key in Copilot's settings is still sent to that provider when selected.

If you need a guarantee that the executor cannot modify something, run the call in a directory you can
afford to have modified, under an OS sandbox of your choosing.

## HTTP

`httpapi.OpenAICompatible(name, baseURL)` reaches any server that speaks the OpenAI chat-completions
protocol. It has no key variable, so it is keyless — allowed only when `baseURL` is a loopback address
(`127.0.0.1`, `::1`, `localhost`); set `KeyEnv` on the returned recipe for a server that needs a bearer
key. Its probe lists `/models`, and its served-model evidence is `reported`. Its `EffortParam` is
empty, so a call with an `Effort` is refused before sending; set `EffortParam` (for example
`reasoning_effort`) on the returned recipe for a server known to take one.

`httpapi.OpenRouter()` is a preset: the key in `OPENROUTER_API_KEY` (read on every call, never written
to a result, error or debug output), a probe at `/key`, `response.model` as proving evidence, the
effort sent as `{"reasoning": {"effort": ...}}`, and a request that OpenRouter route only to providers
that do not collect prompts (`"provider": {"data_collection": "deny"}`), which rules out many free
models.

`httpapi.Anthropic()` speaks Anthropic's Messages API: the key in `ANTHROPIC_API_KEY` (sent as
`x-api-key`), `anthropic-version` `2026-10-21`, `max_tokens` 16000, the effort sent as
`{"output_config": {"effort": ...}}`, a Fast call sent with `{"speed": "fast"}`, and the answer taken
from the response's text blocks. `httpapi.OpenAI()` uses OpenAI's chat completions: the key in
`OPENAI_API_KEY`, the effort sent as `reasoning_effort`, and a Fast call sent with
`{"service_tier": "priority"}`. Both list models for their probe, and both take `response.model` as
proving evidence. A recipe's `FastFields` are the request fields a Fast call adds; a recipe without
them refuses a Fast call.

On every protocol, a response whose turn did not end normally (cut off at the output token limit,
refused, filtered, cancelled, stopped at a turn limit, or paused for a tool call or a continuation) is
a failed call with exit code 1; a stop reason no provider is recorded sending is not treated as a
failure: its text stays in `Stdout` but is not the
`Payload`, `FinishReason` says why, and a refusal sets `Signal` to `content_refused`. The HTTP status
is classified too (401 and 403 `login_required`, 402 `quota_exhausted`, 429 `rate_limited`, 503 and
529 `overloaded`) and ranked with the error's message, type and code by the same precedence. A failed
response keeps the `Usage` and `FinishReason` it reported.

**Keys and transport.** Each preset names a standard variable (`ANTHROPIC_API_KEY`,
`OPENAI_API_KEY`, `OPENROUTER_API_KEY`), and the key is read from it on every call. To read another
variable, set `KeyEnv` on the recipe; to supply the key from anywhere else, such as a secret store,
pass `httpapi.WithKeySource(func(name string) string)` or set `Adapter.Getenv`. Other tools read the
standard variables too (Claude Code reads `ANTHROPIC_API_KEY`), so a separate variable can keep their
billing apart. A key is sent only over `https`
or to a loopback address. Requests use `http.DefaultClient` unless you pass `httpapi.WithHTTPClient`,
so the `HTTPS_PROXY`, `HTTP_PROXY` and `NO_PROXY` environment variables apply through its default
transport.

**Attribution.** OpenRouter lists applications by the attribution headers their traffic carries
(`HTTP-Referer`, `X-OpenRouter-Title` and `X-Title`). The preset sends the library's own:
Title `modelcall`, Referer `https://github.com/Tim-Butterfield/modelcall`. Every application that keeps
that default is grouped under one shared entry on OpenRouter's public app pages, so set your own:

```go
a := httpapi.New(httpapi.OpenRouter(), 0,
	httpapi.WithAttribution(httpapi.Attribution{Referer: "https://example.com/myapp", Title: "myapp"}))
b := httpapi.New(httpapi.OpenRouter(), 0, httpapi.WithoutAttribution()) // send none
```

Attribution is sent only on chat-completions requests, never on probes or model listings. The
`User-Agent` is separate: every request sends `modelcall` unless you pass `httpapi.WithUserAgent`.

## Custom adapters

Implement `modelcall.Adapter` (`Name`, `Available`, `Invoke`). In `Invoke`:

1. Refuse an invalid call before sending anything: `if err := c.Validate(); err != nil { ... }`.
2. Run the executor, honouring `ctx` cancellation and an empty `c.WorkDir` (do not run in the caller's
   directory).
3. End every completed call with `modelcall.Finish(c, res, obs)` and return its result and error,
   where `obs` is the `Observation` of identity evidence you gathered. `Finish` is the only way to set a
   judged `Identity`.

Test it against a fake executor and pass each outcome to `modelcalltest.CheckResult`, which asserts
the invariants every adapter keeps (a mismatch status exactly when the error is a `*MismatchError`; an
accepted selector records no served model; under accepted or no evidence, the served model never
equals the request, so an adapter cannot confirm a call with its own argument).

**Never declare `EvidenceProving` for a source that has not passed an echo test.** Request a model
the channel could contradict — an alias that resolves elsewhere, a router, or a model you know is
substituted — and confirm the channel names the model that actually served the call rather than
repeating your argument. Until a channel passes, declare `EvidenceReported` (or `EvidenceNone`), which
records what it says without ever failing a call. A shell recipe that knows nothing beyond its own
argument declares `EvidenceAccepted` or `EvidenceNone` and no parser.

## Non-goals

modelcall runs one call. It does not orchestrate several, retry, route or fall back between models,
keep sessions or conversation state, sandbox the executor, template prompts, or provide a
configuration system or model catalog. Those belong to the application.

## Used by

Two public Go modules build their own policies on the same `Result`:

- [aimesh](https://github.com/Tim-Butterfield/aimesh) runs reviews and explorations across models.
  A proven mismatch (`ErrMismatch`) halts the run as a model fault. A weaker identity never discards
  valid output: any other identity short of `verified` is recorded as a caveat on the output it
  describes.
- [modelteam](https://github.com/Tim-Butterfield/modelteam) pairs a lead model with cheaper worker
  models. When a worker's model cannot be had (`ErrModelUnavailable`, or an exit with `quota_exhausted`,
  `rate_limited`, `overloaded` or `model_invalid`), the next fallback configured for that worker takes
  over. A proven mismatch never falls back: the run stops with it. Its spend totals cost, input tokens
  and output tokens only over the calls that reported each, says how many did, and keeps the caller's
  own price estimates apart.

## Development

```bash
go vet ./...
go test -race ./...
```

Tests are hermetic: they need no model CLI, network access or API key. Several replay output recorded
from real CLI runs; [`shell/testdata/README.md`](shell/testdata/README.md) lists each recording and
the tests that replay it. Opt-in smoke tests re-check
measured behaviour against the real executor when asked:

- `MODELCALL_OLLAMA_MODEL=<tag>`: a local ollama call.
- `MODELCALL_GROK_MODEL=<model>`: billed grok calls that re-check the `grok-cli` recipe (stdin prompt,
  identity, read-only) after a grok update.
- `MODELCALL_ANTHROPIC_MODEL`, `MODELCALL_OPENAI_MODEL`, `MODELCALL_OPENROUTER_MODEL` (with an optional
  `MODELCALL_<NAME>_ALIAS` for the alias-to-snapshot check): billed calls to each hosted preset. The
  keys are read from `MODELCALL_ANTHROPIC_API_KEY`, `MODELCALL_OPENAI_API_KEY` and
  `OPENROUTER_API_KEY`, so the standard variables other tools read need not be set.

CI runs `gofmt`, a
`go mod tidy` check, `go vet`, `staticcheck` and `govulncheck` on Linux with the current stable Go,
and builds and runs the race-enabled tests on Linux, macOS and Windows with both the minimum supported
Go version (1.25) and the current stable one.

## Security

Report vulnerabilities privately; see [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE).
