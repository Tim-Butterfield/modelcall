package shell

import (
	"bytes"
	"context"
	"errors"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/Tim-Butterfield/modelcall"
	"github.com/Tim-Butterfield/modelcall/internal/finish"
)

// claude-code and codex-cli pass Fast in their own form, and only when it is set.
func TestFast_Args(t *testing.T) {
	for _, tc := range []struct {
		recipe Recipe
		want   []string
	}{
		{claudeRecipe(), []string{"--settings", `{"fastMode":true}`}},
		{codexRecipe(), []string{"-c", `service_tier="priority"`}},
	} {
		fast := tc.recipe.BuildArgs(modelcall.Call{Prompt: "p", Fast: true}, "m")
		if !containsRun(fast, tc.want) {
			t.Errorf("%s fast argv %q lacks %q", tc.recipe.Name, fast, tc.want)
		}
		normal := tc.recipe.BuildArgs(modelcall.Call{Prompt: "p"}, "m")
		if containsRun(normal, tc.want) || slices.Contains(normal, tc.want[1]) {
			t.Errorf("%s normal argv %q carries the fast setting", tc.recipe.Name, normal)
		}
	}
}

// containsRun reports whether want appears in args as consecutive elements.
func containsRun(args, want []string) bool {
	for i := 0; i+len(want) <= len(args); i++ {
		if slices.Equal(args[i:i+len(want)], want) {
			return true
		}
	}
	return false
}

// Every other recipe, and any recipe defined outside the package, refuses a Fast call before spawning:
// the binary path does not exist, so reaching the spawn would report a missing binary instead.
func TestFast_RefusedWhereTheCLIHasNone(t *testing.T) {
	missing := filepath.Join(t.TempDir(), "no-such-binary")
	custom := Recipe{Name: "custom", Detect: "custom", BuildArgs: func(modelcall.Call, string) []string { return nil }}
	recipes := Recipes()
	recipes["custom"] = custom
	for name, r := range recipes {
		res, err := New(r, missing, time.Minute).Invoke(t.Context(), modelcall.Call{Prompt: "p", Model: "m", Fast: true})
		if r.takesFast {
			if res.ExitCode == modelcall.ExitCodeRefused && strings.Contains(string(res.Stderr), "fast mode") {
				t.Errorf("%s: refused a Fast call it can pass: %v", name, err)
			}
			continue
		}
		if err == nil || res.ExitCode != modelcall.ExitCodeRefused || !strings.Contains(err.Error(), "fast mode was requested") {
			t.Errorf("%s: Fast call: exit %d, err %v; want a refusal before spawning", name, res.ExitCode, err)
		}
		if errors.Is(err, modelcall.ErrMismatch) || res.Identity.Requested() != "m" {
			t.Errorf("%s: refused call identity %+v", name, res.Identity)
		}
	}
	for _, name := range []string{"claude-code", "codex-cli"} {
		if !recipes[name].takesFast {
			t.Errorf("%s should take Fast", name)
		}
	}
}

// A claude-code envelope whose stop_reason is "refusal" is a failed call although the CLI exits 0:
// no Payload, FinishReason kept, content_refused, and usage still reported. The same envelope with
// end_turn is a success, so the stop reason alone decides.
func TestClaude_RefusalIsAFailedCall(t *testing.T) {
	ok := mustRead(t, filepath.Join("testdata", "claude", "real-envelope-usage-opus-5-5", "stdout.txt"))
	refusal := bytes.Replace(ok, []byte(`"stop_reason":"end_turn"`), []byte(`"stop_reason":"refusal"`), 1)
	if bytes.Equal(ok, refusal) {
		t.Fatal("fixture has no end_turn stop_reason to replace")
	}
	res, err := claudeRun(t, refusal, modelcall.Call{Model: "claude-opus-5-5"})
	if err != nil || res.ExitCode != 1 || res.Payload != nil || res.FinishReason != modelcall.FinishRefusal ||
		res.Signal != modelcall.SignalContentRefused || !res.Usage.HasOutputTokens ||
		!bytes.Contains(res.Stderr, []byte(`the model declined the request`)) {
		t.Errorf("refusal: exit %d payload %q finish %q signal %q usage %+v err %v stderr %q",
			res.ExitCode, res.Payload, res.FinishReason, res.Signal, res.Usage, err, res.Stderr)
	}
	res, err = claudeRun(t, ok, modelcall.Call{Model: "claude-opus-5-5"})
	if err != nil || res.ExitCode != 0 || res.Payload == nil || res.FinishReason != modelcall.FinishEndTurn || res.Signal != "" {
		t.Errorf("end_turn: exit %d payload %q finish %q signal %q err %v", res.ExitCode, res.Payload, res.FinishReason, res.Signal, err)
	}
}

// A deep probe answered with a refusal fails with content_refused, not "no recognized blocker".
func TestClaude_RefusalProbeDeep(t *testing.T) {
	ok := mustRead(t, filepath.Join("testdata", "claude", "real-envelope-usage-opus-5-5", "stdout.txt"))
	refusal := bytes.Replace(ok, []byte(`"stop_reason":"end_turn"`), []byte(`"stop_reason":"refusal"`), 1)
	res := New(claudeRecipe(), fakeBinPrinting(t, string(refusal)), time.Minute).ProbeDeep(context.Background(),
		modelcall.DeepProbeSpec{Model: "claude-opus-5-5", Timeout: 30 * time.Second})
	if res.OK || res.Signal != modelcall.SignalContentRefused || strings.Contains(res.Detail, "No recognized blocker") {
		t.Errorf("probe: ok %v signal %q detail %q", res.OK, res.Signal, res.Detail)
	}
}

// The recorded envelopes report their stop reasons, normalized.
func TestFinish_RecordedEnvelopes(t *testing.T) {
	for _, tc := range []struct {
		parse   func([]byte) string
		fixture string
		want    modelcall.FinishReason
	}{
		{claudeFinish, filepath.Join("claude", "real-envelope-usage-opus-5-5"), modelcall.FinishEndTurn},
		{grokFinish, filepath.Join("grok", "real-cursor-envelope-4-7"), modelcall.FinishEndTurn},
		{grokFinish, filepath.Join("grok", "real-cancelled-turn"), modelcall.FinishCanceled},
	} {
		raw := tc.parse(mustRead(t, filepath.Join("testdata", tc.fixture, "stdout.txt")))
		if got := finish.Reason(raw); got != tc.want {
			t.Errorf("%s: finish %q (raw %q), want %q", tc.fixture, got, raw, tc.want)
		}
	}
	for _, out := range []string{"", "PONG", `{"result":"x"}`, `{"stop_reason":`} {
		if got := claudeFinish([]byte(out)); got != "" {
			t.Errorf("claudeFinish(%q) = %q, want none", out, got)
		}
	}
	// Recipes whose output carries no stop reason report none.
	for name, r := range Recipes() {
		has := name == "claude-code" || name == "grok-cli"
		if (r.parseFinish != nil) != has {
			t.Errorf("%s: parseFinish set = %v, want %v", name, r.parseFinish != nil, has)
		}
	}
}
