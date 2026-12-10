// Package finish normalizes the stop reasons executors report into modelcall.FinishReason values, and
// the serving speeds they report into Usage.Speed values.
package finish

import (
	"strings"

	"github.com/Tim-Butterfield/modelcall"
)

// reasons maps each recorded spelling, lowercased, to its normalized value. The sources are the
// Anthropic Messages API and claude-code (end_turn, stop_sequence, max_tokens, refusal, tool_use,
// pause_turn), Chat Completions (stop, length, content_filter, tool_calls, function_call), the Agent
// Client Protocol (end_turn, max_tokens, max_turn_requests, refusal, cancelled) and grok-cli, which
// uses the ACP spellings.
var reasons = map[string]modelcall.FinishReason{
	"end_turn":          modelcall.FinishEndTurn,
	"stop":              modelcall.FinishEndTurn,
	"stop_sequence":     modelcall.FinishEndTurn,
	"max_tokens":        modelcall.FinishLength,
	"length":            modelcall.FinishLength,
	"max_turn_requests": modelcall.FinishTurnLimit,
	"refusal":           modelcall.FinishRefusal,
	"content_filter":    modelcall.FinishContentFilter,
	"cancelled":         modelcall.FinishCanceled,
	"canceled":          modelcall.FinishCanceled,
}

// Reason returns the normalized reason for a reported one: "" when nothing was reported, and
// modelcall.FinishOther for a reason with no closer match (a tool-call pause, or one not recorded).
func Reason(raw string) modelcall.FinishReason {
	raw = strings.ToLower(strings.TrimSpace(raw))
	if raw == "" {
		return ""
	}
	if r, ok := reasons[raw]; ok {
		return r
	}
	return modelcall.FinishOther
}

// Speed returns a reported serving speed as Usage.Speed holds it: "fast" or "standard", and "" for
// anything else, so a value the executor sent is never passed through unchecked.
func Speed(raw string) string {
	switch s := strings.ToLower(strings.TrimSpace(raw)); s {
	case "fast", "standard":
		return s
	}
	return ""
}
