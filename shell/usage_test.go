package shell

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"github.com/Tim-Butterfield/modelcall"
)

func tokens(in, out int64) modelcall.Usage {
	return modelcall.Usage{InputTokens: in, HasInputTokens: true, OutputTokens: out, HasOutputTokens: true}
}

// withCache adds reported cache reads and writes; a negative count means not reported.
func withCache(u modelcall.Usage, read, write int64) modelcall.Usage {
	if read >= 0 {
		u.CacheReadTokens, u.HasCacheReadTokens = read, true
	}
	if write >= 0 {
		u.CacheWriteTokens, u.HasCacheWriteTokens = write, true
	}
	return u
}

// withReasoning adds a reported reasoning count.
func withReasoning(u modelcall.Usage, n int64) modelcall.Usage {
	u.ReasoningTokens, u.HasReasoningTokens = n, true
	return u
}

func TestClaudeUsage(t *testing.T) {
	got := parseClaudeUsage(claudeFixture(t, "real-envelope-usage-opus-5-5"), nil)
	want := withReasoning(withCache(tokens(2+17901+11509, 5), 11509, 17901), 0)
	want.CostUSD, want.HasCost = 0.1456178, true
	want.Speed = "standard"
	if got != want {
		t.Errorf("recorded envelope: usage = %+v, want %+v", got, want)
	}
	// An older envelope with modelUsage but no top-level usage or cost reports nothing.
	if got := parseClaudeUsage(claudeFixture(t, "real-envelope-opus-4-8"), nil); got != (modelcall.Usage{}) {
		t.Errorf("envelope without usage: %+v, want none", got)
	}
	for _, tc := range []struct {
		name, out string
		want      modelcall.Usage
	}{
		{"error reply keeps cost", `{"type":"result","is_error":true,"total_cost_usd":0.002,"usage":{"input_tokens":10,"output_tokens":0}}`,
			modelcall.Usage{InputTokens: 10, HasInputTokens: true, HasOutputTokens: true, CostUSD: 0.002, HasCost: true}},
		{"zero cost is reported", `{"total_cost_usd":0}`, modelcall.Usage{HasCost: true}},
		{"cost only", `{"total_cost_usd":0.5}`, modelcall.Usage{CostUSD: 0.5, HasCost: true}},
		{"cache without input is not the prompt", `{"usage":{"cache_read_input_tokens":9,"output_tokens":1}}`,
			modelcall.Usage{OutputTokens: 1, HasOutputTokens: true, CacheReadTokens: 9, HasCacheReadTokens: true}},
		{"fast call", `{"usage":{"input_tokens":3,"output_tokens":1,"output_tokens_details":{"thinking_tokens":0},"speed":"fast"}}`,
			modelcall.Usage{InputTokens: 3, HasInputTokens: true, OutputTokens: 1, HasOutputTokens: true, HasReasoningTokens: true, Speed: "fast"}},
		{"negative cost ignored", `{"total_cost_usd":-1}`, modelcall.Usage{}},
		{"not json", `PONG`, modelcall.Usage{}},
		{"truncated", `{"total_cost_usd":0.1,"usage":{"input_tokens":`, modelcall.Usage{}},
	} {
		if got := parseClaudeUsage([]byte(tc.out), nil); got != tc.want {
			t.Errorf("%s: usage = %+v, want %+v", tc.name, got, tc.want)
		}
	}
}

// Every recorded grok envelope reports input (cache included) and output tokens that add up to its own
// total_tokens, and never a cost.
func TestGrokUsage_Fixtures(t *testing.T) {
	paths, _ := filepath.Glob(filepath.Join("testdata", "grok", "*", "stdout.txt"))
	checked := 0
	for _, p := range paths {
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		var env struct {
			Usage *struct {
				Total int64 `json:"total_tokens"`
			} `json:"usage"`
		}
		if json.Unmarshal(b, &env) != nil || env.Usage == nil {
			if u := parseGrokUsage(b, nil); u != (modelcall.Usage{}) {
				t.Errorf("%s: no usage object, but parsed %+v", p, u)
			}
			continue
		}
		checked++
		u := parseGrokUsage(b, nil)
		if !u.HasInputTokens || !u.HasOutputTokens || u.HasCost {
			t.Errorf("%s: usage flags = %+v, want tokens and no cost", p, u)
		}
		if u.InputTokens+u.OutputTokens != env.Usage.Total {
			t.Errorf("%s: input %d + output %d != total_tokens %d", p, u.InputTokens, u.OutputTokens, env.Usage.Total)
		}
		// Reasoning is part of the output count, and the cache counts part of the input count.
		if u.HasReasoningTokens && u.ReasoningTokens > u.OutputTokens {
			t.Errorf("%s: reasoning %d exceeds output %d", p, u.ReasoningTokens, u.OutputTokens)
		}
		if u.CacheReadTokens+u.CacheWriteTokens > u.InputTokens {
			t.Errorf("%s: cache %d+%d exceeds input %d", p, u.CacheReadTokens, u.CacheWriteTokens, u.InputTokens)
		}
	}
	if checked == 0 {
		t.Fatal("no grok fixture with usage found")
	}
	got := parseGrokUsage(mustRead(t, filepath.Join("testdata", "grok", "real-cursor-envelope-4-7", "stdout.txt")), nil)
	if want := withReasoning(withCache(tokens(13304+3200, 27), 3200, 0), 25); got != want {
		t.Errorf("cursor envelope: usage = %+v, want %+v", got, want)
	}
}

func mustRead(t *testing.T, p string) []byte {
	t.Helper()
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestAgyUsage(t *testing.T) {
	// Recorded agy 1.5.23 success stream (see TestShell_AgyStdin's sample) and agy 1.5.28 quota error.
	success := `{"event":"step_update","step_update":{"conversation_id":"c","step_index":1,"state":"DONE","step_type":"agent_response","text_delta":"X\n","usage":{"input_tokens":1,"output_tokens":1,"thinking_tokens":0,"cache_read_tokens":0,"total_tokens":2}}}
{"event":"result","result":{"conversation_id":"c","status":"SUCCESS","response":"X\n","duration_seconds":2.587189,"num_turns":1,"usage":{"input_tokens":2085,"output_tokens":54,"thinking_tokens":40,"cache_read_tokens":8139,"total_tokens":2139}}}
`
	quota := `{"event":"result","result":{"conversation_id":"c","status":"ERROR","response":"","error":"Individual quota reached.","duration_seconds":0,"num_turns":1,"usage":{"input_tokens":0,"output_tokens":0,"thinking_tokens":0,"cache_read_tokens":0,"total_tokens":0},"finished_reason":"error"}}
`
	for _, tc := range []struct {
		name, out string
		want      modelcall.Usage
	}{
		{"success: the result event, cache reads added", success, withReasoning(withCache(tokens(2085+8139, 54), 8139, -1), 40)},
		{"quota error reports zero", quota, withReasoning(withCache(tokens(0, 0), 0, -1), 0)},
		{"truncated final result", success + `{"event":"result","result":{"usage":{"input_tok`, modelcall.Usage{}},
		{"plain-text line after the result", success + "warning: could not save the \"result\" cache\n", withReasoning(withCache(tokens(2085+8139, 54), 8139, -1), 40)},
		{"result without usage", `{"event":"result","result":{"status":"SUCCESS","response":"x"}}`, modelcall.Usage{}},
		{"no result event", `{"event":"init"}`, modelcall.Usage{}},
	} {
		if got := parseAgyUsage([]byte(tc.out), nil); got != tc.want {
			t.Errorf("%s: usage = %+v, want %+v", tc.name, got, tc.want)
		}
	}
}

func TestCopilotUsage(t *testing.T) {
	rec := mustRead(t, filepath.Join("testdata", "copilot", "real-answer-auto", "stdout.txt"))
	if got, want := parseCopilotUsage(rec, nil), (modelcall.Usage{OutputTokens: 9, HasOutputTokens: true}); got != want {
		t.Errorf("recorded run: usage = %+v, want %+v", got, want)
	}
	msg := func(n string) string {
		return `{"type":"assistant.message","data":{"model":"m","content":"x","outputTokens":` + n + `}}` + "\n"
	}
	result := `{"type":"result","exitCode":0,"usage":{"premiumRequests":1}}` + "\n"
	for _, tc := range []struct {
		name, out string
		want      modelcall.Usage
	}{
		{"summed over messages", msg("3") + msg("4") + result, modelcall.Usage{OutputTokens: 7, HasOutputTokens: true}},
		{"no result event: incomplete", msg("3"), modelcall.Usage{}},
		{"a message without a count", msg("3") + `{"type":"assistant.message","data":{"content":"x"}}` + "\n" + result, modelcall.Usage{}},
		{"no messages", result, modelcall.Usage{}},
	} {
		if got := parseCopilotUsage([]byte(tc.out), nil); got != tc.want {
			t.Errorf("%s: usage = %+v, want %+v", tc.name, got, tc.want)
		}
	}
}

// Recipes whose current output carries no split token counts or cost report nothing.
func TestUsage_RecipesWithout(t *testing.T) {
	rs := Recipes()
	for _, name := range []string{"codex-cli", "gemini-cli", "devin-cli", "ollama"} {
		if rs[name].parseUsage != nil {
			t.Errorf("%s: unexpected usage parser", name)
		}
	}
	for _, name := range []string{"claude-code", "grok-cli", "agy-cli", "copilot-cli"} {
		if rs[name].parseUsage == nil {
			t.Errorf("%s: missing usage parser", name)
		}
	}
}

// Usage reaches Result through Invoke, for a failed run too.
func TestClaude_InvokeUsage(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("fake CLI is a shell script")
	}
	res, err := claudeRun(t, claudeFixture(t, "real-envelope-usage-opus-5-5"), modelcall.Call{})
	if err != nil {
		t.Fatal(err)
	}
	if !res.Usage.HasCost || res.Usage.CostUSD != 0.1456178 || res.Usage.InputTokens != 29412 || res.Usage.OutputTokens != 5 {
		t.Errorf("usage = %+v", res.Usage)
	}
	if res.FinishReason != modelcall.FinishEndTurn {
		t.Errorf("FinishReason = %q, want %q", res.FinishReason, modelcall.FinishEndTurn)
	}
	p := filepath.Join(t.TempDir(), "err.json")
	if err := os.WriteFile(p, []byte(`{"type":"result","is_error":true,"total_cost_usd":0.25}`), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("MODELCALL_FAKE_OUT", p)
	bin := fakeBin(t, `cat > /dev/null; cat "$MODELCALL_FAKE_OUT"; exit 1`)
	res, _ = New(claudeRecipe(), bin, time.Minute).Invoke(t.Context(), modelcall.Call{Prompt: "p"})
	if res.ExitCode != 1 || !res.Usage.HasCost || res.Usage.CostUSD != 0.25 || res.Usage.HasInputTokens {
		t.Errorf("failed run: exit %d usage %+v", res.ExitCode, res.Usage)
	}
}
