package acpagent

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/Tim-Butterfield/modelcall"
)

// geminiUsage is gemini 0.73.0's recorded usage: thoughtTokens are reported alongside, not added in.
var geminiUsage = modelcall.Usage{InputTokens: 10420, HasInputTokens: true, OutputTokens: 2, HasOutputTokens: true,
	ReasoningTokens: 40, HasReasoningTokens: true}

func TestPromptUsage(t *testing.T) {
	for _, tc := range []struct {
		name string
		raw  string
		want modelcall.Usage
	}{
		{"copilot 1.0.124", `{"stopReason":"end_turn","usage":{"inputTokens":16629,"outputTokens":6,"totalTokens":16635,"thoughtTokens":0,"cachedReadTokens":0,"cachedWriteTokens":0}}`,
			modelcall.Usage{InputTokens: 16629, HasInputTokens: true, OutputTokens: 6, HasOutputTokens: true,
				HasReasoningTokens: true, HasCacheReadTokens: true, HasCacheWriteTokens: true}},
		{"gemini 0.73.0", `{"stopReason":"end_turn","usage":{"inputTokens":10420,"outputTokens":2,"thoughtTokens":40,"totalTokens":10422}}`,
			geminiUsage},
		{"cache counts", `{"stopReason":"end_turn","usage":{"inputTokens":100,"cachedReadTokens":60,"cachedWriteTokens":30}}`,
			modelcall.Usage{InputTokens: 100, HasInputTokens: true, CacheReadTokens: 60, HasCacheReadTokens: true, CacheWriteTokens: 30, HasCacheWriteTokens: true}},
		{"output only", `{"stopReason":"end_turn","usage":{"outputTokens":0}}`,
			modelcall.Usage{OutputTokens: 0, HasOutputTokens: true}},
		{"no usage", `{"stopReason":"end_turn"}`, modelcall.Usage{}},
		{"usage null", `{"stopReason":"end_turn","usage":null}`, modelcall.Usage{}},
		{"malformed", `{"stopReason":`, modelcall.Usage{}},
		{"empty", ``, modelcall.Usage{}},
	} {
		if got := promptUsage(json.RawMessage(tc.raw)); got != tc.want {
			t.Errorf("%s: promptUsage = %+v, want %+v", tc.name, got, tc.want)
		}
	}
}

func TestInvoke_Usage(t *testing.T) {
	res, err := fakeAdapter("m1", "PONG", "usage_end_turn").Invoke(context.Background(), modelcall.Call{Prompt: "p"})
	if err != nil || res.ExitCode != 0 {
		t.Fatalf("invoke: exit %d err %v", res.ExitCode, err)
	}
	if res.Usage != geminiUsage || res.FinishReason != modelcall.FinishEndTurn {
		t.Errorf("usage = %+v finish %q, want %+v end_turn", res.Usage, res.FinishReason, geminiUsage)
	}
	// A turn that did not end normally was still billed: its usage is kept, and its reason reported.
	res, err = fakeAdapter("m1", "no", "usage_refusal").Invoke(context.Background(), modelcall.Call{Prompt: "p"})
	if err != nil || res.ExitCode != 1 {
		t.Fatalf("refusal: exit %d err %v", res.ExitCode, err)
	}
	if res.Usage != geminiUsage || res.FinishReason != modelcall.FinishRefusal {
		t.Errorf("refusal usage = %+v finish %q, want %+v refusal", res.Usage, res.FinishReason, geminiUsage)
	}
	// No usage in the response: nothing is flagged, and no cost ever is.
	res, _ = fakeAdapter("m1", "PONG", "").Invoke(context.Background(), modelcall.Call{Prompt: "p"})
	if res.Usage != (modelcall.Usage{}) {
		t.Errorf("usage without a usage object = %+v, want none", res.Usage)
	}
}

// A provider refusal the agent reports as a JSON-RPC error, with nothing on stderr, is classified.
func TestInvoke_RPCErrorIsClassified(t *testing.T) {
	for msg, want := range map[string]modelcall.Signal{
		"Error: HTTP 429":                    modelcall.SignalRateLimited,
		"The model is overloaded. Try later": modelcall.SignalOverloaded,
		"prompt is too long: 215000 tokens":  modelcall.SignalContextTooLong,
		"the turn failed":                    "",
	} {
		res, err := fakeAdapter("m1", "x", "rpcerr:"+msg).Invoke(context.Background(), modelcall.Call{Prompt: "p"})
		if err == nil || res.Signal != want {
			t.Errorf("%q: signal %q err %v, want %q", msg, res.Signal, err, want)
		}
	}
}

// A failed turn's stderr is classified, and a refusal stop reason ranks below a capacity diagnostic.
func TestInvoke_StopReasonRankedWithStderr(t *testing.T) {
	for mode, want := range map[string]modelcall.Signal{
		"stderr503_stop_refusal":    modelcall.SignalOverloaded,
		"stderr503_stop_max_tokens": modelcall.SignalOverloaded,
		"stop_refusal":              modelcall.SignalContentRefused,
		"stop_max_tokens":           "",
	} {
		res, _ := fakeAdapter("m1", "x", mode).Invoke(context.Background(), modelcall.Call{Prompt: "p"})
		if res.ExitCode != 1 || res.Signal != want {
			t.Errorf("%s: exit %d signal %q, want %q", mode, res.ExitCode, res.Signal, want)
		}
	}
}

// Success follows the normalized stop reason, so FinishReason and the exit code never disagree.
func TestInvoke_StopReasonSpelling(t *testing.T) {
	res, err := fakeAdapter("m1", `{"ok":true}`, "stop_End_Turn").Invoke(context.Background(), modelcall.Call{Prompt: "p"})
	if err != nil || res.ExitCode != 0 || res.FinishReason != modelcall.FinishEndTurn || res.Payload == nil {
		t.Errorf("exit %d finish %q payload %q err %v", res.ExitCode, res.FinishReason, res.Payload, err)
	}
}

// ACP has no speed setting, so a Fast call is refused before the agent starts.
func TestInvoke_FastRefused(t *testing.T) {
	res, err := fakeAdapter("m1", "PONG", "").Invoke(context.Background(), modelcall.Call{Prompt: "p", Model: "m1", Fast: true})
	if err == nil || res.ExitCode != modelcall.ExitCodeRefused || !strings.Contains(err.Error(), "fast mode") {
		t.Fatalf("exit %d err %v, want a refusal", res.ExitCode, err)
	}
	if res.Identity.Requested() != "m1" {
		t.Errorf("refused call identity = %+v", res.Identity)
	}
}
