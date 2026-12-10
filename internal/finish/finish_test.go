package finish

import (
	"testing"

	"github.com/Tim-Butterfield/modelcall"
)

func TestReason(t *testing.T) {
	for raw, want := range map[string]modelcall.FinishReason{
		"":                  "",
		"  ":                "",
		"end_turn":          modelcall.FinishEndTurn,
		"stop":              modelcall.FinishEndTurn,
		"STOP":              modelcall.FinishEndTurn,
		"stop_sequence":     modelcall.FinishEndTurn,
		"max_tokens":        modelcall.FinishLength,
		"length":            modelcall.FinishLength,
		"max_turn_requests": modelcall.FinishTurnLimit,
		"refusal":           modelcall.FinishRefusal,
		"content_filter":    modelcall.FinishContentFilter,
		"cancelled":         modelcall.FinishCanceled,
		"canceled":          modelcall.FinishCanceled,
		"tool_use":          modelcall.FinishOther,
		"pause_turn":        modelcall.FinishOther,
		"something_new":     modelcall.FinishOther,
	} {
		if got := Reason(raw); got != want {
			t.Errorf("Reason(%q) = %q, want %q", raw, got, want)
		}
	}
}
