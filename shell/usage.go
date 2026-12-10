package shell

import (
	"encoding/json"
	"strings"

	"github.com/Tim-Butterfield/modelcall"
	"github.com/Tim-Butterfield/modelcall/internal/finish"
)

// Usage parsers. Each fills only the fields its CLI's output reports in the format the recipe already
// requests, and leaves the others unflagged (unknown, never zero). InputTokens counts every prompt token
// the CLI reports: when it splits out cache reads and cache writes, they are added to the uncached count,
// so the figure is the prompt the model processed, and they are also reported as CacheReadTokens and
// CacheWriteTokens. OutputTokens is the CLI's own output count, which includes the reasoning tokens
// claude-code, grok-cli and agy-cli report separately as ReasoningTokens.
//
// What the built-in recipes report (measured 2026-12-10):
//
//	claude-code  cost and tokens  `total_cost_usd`, Claude Code's own estimate at list price; under a
//	                              subscription no per-call charge follows from it; cache reads and
//	                              writes, thinking tokens and the serving speed
//	grok-cli     tokens only      the envelope's `usage`, with cache reads and writes and reasoning
//	agy-cli      tokens only      the final result event's `usage`, with cache reads and thinking
//	copilot-cli  output tokens    the sum over assistant.message events; its result event counts premium
//	                              requests and session.usage_checkpoint AI units, neither of them dollars
//	codex-cli, gemini-cli, devin-cli, ollama  nothing: their plain-text output carries no split counts
//	                              (codex prints one combined "tokens used" total on stderr). Their
//	                              formats are kept because none they offer reports a cost: `codex exec
//	                              --json` and `gemini -o json` add token counts only, devin has no
//	                              structured output.

// usageInt returns *p and true, or 0 and false when p is nil.
func usageInt(p *int64) (int64, bool) {
	if p == nil {
		return 0, false
	}
	return *p, true
}

// setCount stores *p in *n and flags it, when p is present.
func setCount(p *int64, n *int64, has *bool) {
	if p != nil {
		*n, *has = *p, true
	}
}

// promptTokens adds the cache counts that are present to the uncached input count. It reports nothing
// when the uncached count itself is absent: a cache count alone is not the prompt.
func promptTokens(input *int64, cache ...*int64) (int64, bool) {
	n, ok := usageInt(input)
	if !ok {
		return 0, false
	}
	for _, c := range cache {
		if c != nil {
			n += *c
		}
	}
	return n, true
}

// parseClaudeUsage reads the claude-code `--output-format json` envelope: `total_cost_usd` and `usage`.
// The envelope carries both on error replies too.
func parseClaudeUsage(stdout, _ []byte) modelcall.Usage {
	var env struct {
		TotalCostUSD *float64 `json:"total_cost_usd"`
		Usage        *struct {
			Input       *int64 `json:"input_tokens"`
			CacheWrite  *int64 `json:"cache_creation_input_tokens"`
			CacheRead   *int64 `json:"cache_read_input_tokens"`
			OutputCount *int64 `json:"output_tokens"`
			Details     *struct {
				Thinking *int64 `json:"thinking_tokens"`
			} `json:"output_tokens_details"`
			Speed string `json:"speed"`
		} `json:"usage"`
	}
	var u modelcall.Usage
	if json.Unmarshal(stdout, &env) != nil {
		return u
	}
	if env.TotalCostUSD != nil && *env.TotalCostUSD >= 0 {
		u.CostUSD, u.HasCost = *env.TotalCostUSD, true
	}
	if t := env.Usage; t != nil {
		u.InputTokens, u.HasInputTokens = promptTokens(t.Input, t.CacheWrite, t.CacheRead)
		u.OutputTokens, u.HasOutputTokens = usageInt(t.OutputCount)
		setCount(t.CacheRead, &u.CacheReadTokens, &u.HasCacheReadTokens)
		setCount(t.CacheWrite, &u.CacheWriteTokens, &u.HasCacheWriteTokens)
		if t.Details != nil {
			setCount(t.Details.Thinking, &u.ReasoningTokens, &u.HasReasoningTokens)
		}
		// "fast" or "standard": the speed that served the call (claude-code reports "standard" unless
		// the call opted into fast mode).
		u.Speed = finish.Speed(t.Speed)
	}
	return u
}

// claudeFinish returns the claude-code envelope's stop_reason. claude-code exits 0 for a "refusal";
// Invoke makes that a failed call.
func claudeFinish(stdout []byte) string {
	var env struct {
		StopReason string `json:"stop_reason"`
	}
	_ = json.Unmarshal(stdout, &env)
	return env.StopReason
}

// grokFinish returns the grok envelope's stopReason (ACP spellings: end_turn, cancelled, …).
func grokFinish(stdout []byte) string {
	var env struct {
		StopReason string `json:"stopReason"`
	}
	_ = json.Unmarshal(stdout, &env)
	return env.StopReason
}

// parseGrokUsage reads the grok `--output-format json` envelope's `usage`, printed for failed and
// cancelled turns as well. grok reports no cost.
func parseGrokUsage(stdout, _ []byte) modelcall.Usage {
	var env struct {
		Usage *struct {
			Input       *int64 `json:"input_tokens"`
			CacheRead   *int64 `json:"cache_read_input_tokens"`
			CacheWrite  *int64 `json:"cache_creation_input_tokens"`
			OutputCount *int64 `json:"output_tokens"`
			Reasoning   *int64 `json:"reasoning_tokens"`
		} `json:"usage"`
	}
	var u modelcall.Usage
	if json.Unmarshal(stdout, &env) != nil || env.Usage == nil {
		return u
	}
	t := env.Usage
	u.InputTokens, u.HasInputTokens = promptTokens(t.Input, t.CacheRead, t.CacheWrite)
	u.OutputTokens, u.HasOutputTokens = usageInt(t.OutputCount)
	setCount(t.CacheRead, &u.CacheReadTokens, &u.HasCacheReadTokens)
	setCount(t.CacheWrite, &u.CacheWriteTokens, &u.HasCacheWriteTokens)
	// reasoning_tokens is part of output_tokens: in every recorded envelope input + cache reads + cache
	// writes + output equals total_tokens.
	setCount(t.Reasoning, &u.ReasoningTokens, &u.HasReasoningTokens)
	return u
}

// parseAgyUsage reads the `usage` of agy's last stream-json result event. A stream whose last result
// event is malformed or truncated reports nothing, as agyResponse does for the answer. agy reports no
// cost.
func parseAgyUsage(stdout, _ []byte) modelcall.Usage {
	type counts struct {
		Input       *int64 `json:"input_tokens"`
		CacheRead   *int64 `json:"cache_read_tokens"`
		OutputCount *int64 `json:"output_tokens"`
		Thinking    *int64 `json:"thinking_tokens"`
	}
	var last *counts
	for line := range strings.SplitSeq(string(stdout), "\n") {
		line = strings.TrimSpace(line)
		var ev struct {
			Event  string `json:"event"`
			Result *struct {
				Usage *counts `json:"usage"`
			} `json:"result"`
		}
		if json.Unmarshal([]byte(line), &ev) != nil {
			if strings.HasPrefix(line, "{") && strings.Contains(line, `"result"`) {
				last = nil // a truncated or corrupt result event (a plain-text line is not one)
			}
			continue
		}
		if ev.Event != "result" {
			continue
		}
		last = nil
		if ev.Result != nil {
			last = ev.Result.Usage
		}
	}
	var u modelcall.Usage
	if last != nil {
		u.InputTokens, u.HasInputTokens = promptTokens(last.Input, last.CacheRead)
		u.OutputTokens, u.HasOutputTokens = usageInt(last.OutputCount)
		setCount(last.CacheRead, &u.CacheReadTokens, &u.HasCacheReadTokens)
		// thinking_tokens is part of output_tokens: the recorded total_tokens is input + output.
		setCount(last.Thinking, &u.ReasoningTokens, &u.HasReasoningTokens)
	}
	return u
}

// parseCopilotUsage sums the output tokens of the assistant.message events of a run that reached its
// result event. Copilot reports no input count and no dollar cost (its result event counts premium
// requests, and session.usage_checkpoint AI units), so only OutputTokens is filled, and only when every
// assistant.message carries a count.
func parseCopilotUsage(stdout, _ []byte) modelcall.Usage {
	var u modelcall.Usage
	var sum int64
	messages, complete := 0, false
	for line := range strings.SplitSeq(string(stdout), "\n") {
		var ev struct {
			Type string `json:"type"`
			Data struct {
				OutputTokens *int64 `json:"outputTokens"`
			} `json:"data"`
		}
		if json.Unmarshal([]byte(strings.TrimSpace(line)), &ev) != nil {
			continue
		}
		switch ev.Type {
		case "assistant.message":
			if ev.Data.OutputTokens == nil {
				return u
			}
			sum += *ev.Data.OutputTokens
			messages++
		case "result":
			complete = true
		}
	}
	if complete && messages > 0 {
		u.OutputTokens, u.HasOutputTokens = sum, true
	}
	return u
}
