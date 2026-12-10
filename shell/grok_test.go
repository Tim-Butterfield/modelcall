package shell

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/Tim-Butterfield/modelcall"
)

// grokRun replays a captured grok run from testdata/grok/<name> (stdout, stderr and exit status)
// through the grok-cli recipe over a fake binary.
func grokRun(t *testing.T, name string, c modelcall.Call) (modelcall.Result, error) {
	t.Helper()
	return grokRunRecipe(t, grokRecipe(), name, c)
}

// grokRunRecipe is grokRun with a caller-supplied recipe.
func grokRunRecipe(t *testing.T, rec Recipe, name string, c modelcall.Call) (modelcall.Result, error) {
	t.Helper()
	dir := filepath.Join("testdata", "grok", name)
	for _, f := range []string{"stdout.txt", "stderr.txt", "exit-code.txt"} {
		if _, err := os.Stat(filepath.Join(dir, f)); err != nil {
			t.Fatalf("fixture %s: %v", name, err)
		}
	}
	abs, err := filepath.Abs(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("MODELCALL_FAKE_FIXTURE", abs)
	bin := fakeBin(t, `cat > /dev/null; cat "$MODELCALL_FAKE_FIXTURE/stdout.txt"; cat "$MODELCALL_FAKE_FIXTURE/stderr.txt" 1>&2; exit "$(cat "$MODELCALL_FAKE_FIXTURE/exit-code.txt")"`)
	if c.Prompt == "" {
		c.Prompt = "p"
	}
	return New(rec, bin, time.Minute).Invoke(context.Background(), c)
}

// evidenceFor only ever weakens: a recipe declared below proving keeps its tier even for a -build
// reply grokEvidence would call proving, so a different model is recorded, never a mismatch.
func TestGrok_EvidenceHookNeverStrengthens(t *testing.T) {
	for _, declared := range []modelcall.Evidence{modelcall.EvidenceReported, modelcall.EvidenceSelfReport} {
		for fixture, served := range map[string]string{"real-envelope-4-7-build": "grok-4.7-build", "real-cursor-envelope-4-7": "grok-4.7"} {
			rec := grokRecipe()
			rec.Evidence = declared
			res, err := grokRunRecipe(t, rec, fixture, modelcall.Call{Model: "grok-4.6"})
			if err != nil || res.Identity.Evidence() != declared || res.Identity.Served() != served {
				t.Errorf("declared %s, %s: err=%v evidence=%s served=%q", declared, fixture, err, res.Identity.Evidence(), res.Identity.Served())
			}
		}
	}
}

// The real envelope names the API's serving model, grok-4.7-build, for a grok-4.7 request: an exact
// request verifies through the documented -build alias, and the answer is the envelope's text.
func TestGrok_RealEnvelopeVerifies(t *testing.T) {
	for _, model := range []string{"grok-4.7", "GROK-4.7", " grok-4.7 "} {
		res, err := grokRun(t, "real-envelope-4-7-build", modelcall.Call{Model: model, Effort: "low"})
		if err != nil {
			t.Fatalf("%q: %v", model, err)
		}
		id := res.Identity
		if !id.Verified() || id.Served() != "grok-4.7-build" || id.Source() != "grok-cli modelUsage" {
			t.Errorf("%q: identity = %s served=%q source=%q", model, id.Status(), id.Served(), id.Source())
		}
		if string(res.Payload) != "PINEAPPLE-42" {
			t.Errorf("%q: payload = %q, want the envelope's text", model, res.Payload)
		}
	}
	// With no model requested the served model is observed, not judged.
	res, err := grokRun(t, "real-envelope-4-7-build", modelcall.Call{})
	if err != nil || res.Identity.Status() != modelcall.StatusObserved || res.Identity.Served() != "grok-4.7-build" {
		t.Errorf("no model: %v %s %q", err, res.Identity.Status(), res.Identity.Served())
	}
}

// A different model is still a proven mismatch: the -build alias does not absorb a suffixed model.
func TestGrok_SubstitutionIsAMismatch(t *testing.T) {
	res, err := grokRun(t, "real-envelope-build-fast", modelcall.Call{Model: "grok-4.7"})
	var me *modelcall.MismatchError
	if !errors.As(err, &me) || res.Identity.Served() != "grok-4.7-build-fast" || string(res.Payload) != "OK" {
		t.Fatalf("grok-4.7 served by grok-4.7-build-fast: err=%v served=%q payload=%q", err, res.Identity.Served(), res.Payload)
	}
	res, err = grokRun(t, "real-envelope-build-fast", modelcall.Call{Model: "grok-4.7-build-fast", Effort: "high"})
	if err != nil || !res.Identity.Verified() {
		t.Errorf("a suffixed id must verify against itself: %v %s", err, res.Identity.Status())
	}
	res, err = grokRun(t, "real-envelope-4-7-build", modelcall.Call{Model: "grok-4.6"})
	if !errors.Is(err, modelcall.ErrMismatch) {
		t.Errorf("grok-4.6 served by grok-4.7-build must be a mismatch: %v %s", err, res.Identity.Status())
	}
}

// A turn that exit 0 but stopped early yields no payload; the raw stdout is kept and identity is still
// judged from the usage envelope.
func TestGrok_CancelledTurnHasNoPayload(t *testing.T) {
	res, err := grokRun(t, "real-cancelled-turn", modelcall.Call{Model: "grok-4.7"})
	if err != nil || res.ExitCode != 0 {
		t.Fatalf("exit=%d err=%v", res.ExitCode, err)
	}
	if res.Payload != nil {
		t.Errorf("a cancelled turn must not yield a payload, got %q", res.Payload)
	}
	if !strings.Contains(string(res.Stdout), `"cancelled"`) || !res.Identity.Verified() {
		t.Errorf("stdout must be kept and identity judged: %s", res.Identity.Status())
	}
}

// grok's error envelope on stdout and its stderr line both classify the failure.
func TestGrok_ErrorSignals(t *testing.T) {
	res, err := grokRun(t, "real-error-unknown-model", modelcall.Call{Model: "grok-4"})
	if err != nil || res.ExitCode != 1 || res.Signal != modelcall.SignalModelInvalid {
		t.Errorf("unknown model: exit=%d signal=%q err=%v", res.ExitCode, res.Signal, err)
	}
	if res.Identity.Status() != modelcall.StatusUnknown || res.Payload != nil {
		t.Errorf("a failed call records no served model or payload: %s %q", res.Identity.Status(), res.Payload)
	}
	res, err = grokRun(t, "real-error-content-refusal", modelcall.Call{Model: "grok-4.7"})
	if err != nil || res.ExitCode != 1 || res.Signal != modelcall.SignalContentRefused {
		t.Errorf("content refusal: exit=%d signal=%q err=%v", res.ExitCode, res.Signal, err)
	}
}

// Under a cursor.com sign-in the reply goes through Cursor-managed inference and names the requested id
// unchanged (no -build), so the name is recorded as reported: it may repeat the request, and it never
// fails a call, even against a different request.
func TestGrok_CursorEnvelopeIsReported(t *testing.T) {
	for _, tc := range []struct {
		fixture string
		call    modelcall.Call
	}{
		{"real-cursor-envelope-4-7", modelcall.Call{Model: "grok-4.7", Effort: "low"}},
		{"real-cursor-envelope-4-7-high", modelcall.Call{Model: "grok-4.7", Effort: "high"}},
		{"real-cursor-envelope-4-7", modelcall.Call{Model: "grok-4.6"}},
		{"real-cursor-envelope-4-7", modelcall.Call{}},
	} {
		res, err := grokRun(t, tc.fixture, tc.call)
		if err != nil {
			t.Fatalf("%s %q: %v", tc.fixture, tc.call.Model, err)
		}
		id := res.Identity
		if id.Status() != modelcall.StatusReported || id.Evidence() != modelcall.EvidenceReported || id.Served() != "grok-4.7" {
			t.Errorf("%s %q: identity = %s evidence=%s served=%q, want reported grok-4.7", tc.fixture, tc.call.Model, id.Status(), id.Evidence(), id.Served())
		}
		if string(res.Payload) != "PONG" {
			t.Errorf("%s: payload = %q", tc.fixture, res.Payload)
		}
	}
}

// grok 2.0's refusal of an id the cursor.com sign-in does not offer classifies as an invalid model.
func TestGrok_CursorCannotUseModel(t *testing.T) {
	res, err := grokRun(t, "real-cursor-error-cannot-use-model", modelcall.Call{Model: "grok-4.7-build-fast", Effort: "low"})
	if err != nil || res.ExitCode != 1 || res.Signal != modelcall.SignalModelInvalid {
		t.Errorf("exit=%d signal=%q err=%v", res.ExitCode, res.Signal, err)
	}
	if res.Identity.Status() != modelcall.StatusUnknown || res.Payload != nil {
		t.Errorf("a failed call records no served model or payload: %s %q", res.Identity.Status(), res.Payload)
	}
}

// A model name ending in a reasoning level is refused before spawning, with a hint naming the base id
// and the Effort to pass; other names, including a -fast variant and a -build serving name, pass.
func TestGrok_EffortSuffixedModelRefused(t *testing.T) {
	for in, hint := range map[string]string{
		"grok-4.7-low":         `use Model "grok-4.7" with Effort "low"`,
		"grok-4.7-medium":      `use Model "grok-4.7" with Effort "medium"`,
		"grok-4.7-high":        `use Model "grok-4.7" with Effort "high"`,
		"grok-4.7-xhigh":       `use Model "grok-4.7" with Effort "xhigh"`,
		"GROK-4.7-HIGH":        `use Model "GROK-4.7" with Effort "high"`,
		" grok-4.7-high ":      `use Model "grok-4.7" with Effort "high"`,
		"claude-opus-5-5-high": `use Model "claude-opus-5-5" with Effort "high"`,
	} {
		_, err := grokSelect(modelcall.Call{Model: in})
		if err == nil || !strings.Contains(err.Error(), hint) {
			t.Errorf("grokSelect(%q) = %v, want an error containing %s", in, err, hint)
		}
	}
	for _, ok := range []string{"grok-4.7", "grok-4.7-build-fast", "grok-4.7-high-fast", "high", "-high", "composer-2.5", ""} {
		if sel, err := grokSelect(modelcall.Call{Model: ok}); err != nil || sel != ok {
			t.Errorf("grokSelect(%q) = %q, %v; want it passed unchanged", ok, sel, err)
		}
	}
	// The refusal comes before anything is spawned: the fixture's binary never runs.
	res, err := grokRun(t, "real-cursor-envelope-4-7-high", modelcall.Call{Model: "grok-4.7-high"})
	if err == nil || len(res.Stdout) != 0 || res.Payload != nil {
		t.Errorf("grok-4.7-high: err=%v stdout=%q", err, res.Stdout)
	}
}

// Only a reply whose every name has a -build segment, the xAI API's serving form, is proving.
func TestGrok_Evidence(t *testing.T) {
	for _, tc := range []struct {
		names []string
		want  modelcall.Evidence
	}{
		{[]string{"grok-4.7-build"}, modelcall.EvidenceProving},
		{[]string{"GROK-4.7-BUILD"}, modelcall.EvidenceProving},
		{[]string{"grok-4.7-build-fast"}, modelcall.EvidenceProving},
		{[]string{" grok-4.6-build "}, modelcall.EvidenceProving},
		{[]string{"grok-4.7"}, modelcall.EvidenceReported},
		{[]string{"grok-4.7-builder"}, modelcall.EvidenceReported},
		{[]string{"claude-opus-5-5"}, modelcall.EvidenceReported},
		{[]string{"grok-4.7-build", "grok-4.7"}, modelcall.EvidenceReported},
	} {
		var cands []modelcall.Candidate
		for _, n := range tc.names {
			cands = append(cands, modelcall.Candidate{Model: n, Weight: 1})
		}
		if got := grokEvidence(cands); got != tc.want {
			t.Errorf("grokEvidence(%q) = %s, want %s", tc.names, got, tc.want)
		}
	}
	// Only the producers the judge weighs count: a blank or non-producing key cannot veto proving.
	for _, tc := range []struct {
		name  string
		cands []modelcall.Candidate
		want  modelcall.Evidence
	}{
		{"zero-weight sidecar", []modelcall.Candidate{{Model: "grok-4.7-build-fast", Weight: 28}, {Model: "sidecar", Weight: 0}}, modelcall.EvidenceProving},
		{"blank key", []modelcall.Candidate{{Model: "grok-4.7-build", Weight: 5}, {Model: "  ", Weight: 0}}, modelcall.EvidenceProving},
		{"producing non-build key", []modelcall.Candidate{{Model: "grok-4.7-build", Weight: 5}, {Model: "grok-4.7", Weight: 1}}, modelcall.EvidenceReported},
		{"no weights at all", []modelcall.Candidate{{Model: "grok-4.7-build"}, {Model: "grok-4.7"}}, modelcall.EvidenceReported},
		{"no weights, all build", []modelcall.Candidate{{Model: "grok-4.7-build"}}, modelcall.EvidenceProving},
		{"only blank", []modelcall.Candidate{{Model: " "}}, modelcall.EvidenceReported},
	} {
		if got := grokEvidence(tc.cands); got != tc.want {
			t.Errorf("%s: grokEvidence = %s, want %s", tc.name, got, tc.want)
		}
	}
}

// End to end: a substituted producer beside a non-producing key without -build is still a proven
// mismatch.
func TestGrok_NonProducingKeyKeepsMismatch(t *testing.T) {
	const out = `{"text":"OK","stopReason":"end_turn","modelUsage":{"grok-4.7-build-fast":{"outputTokens":28},"sidecar":{"outputTokens":0}}}`
	bin := fakeBinPrinting(t, out)
	res, err := New(grokRecipe(), bin, time.Minute).Invoke(context.Background(), modelcall.Call{Model: "grok-4.7", Prompt: "p"})
	if !errors.Is(err, modelcall.ErrMismatch) || res.Identity.Served() != "grok-4.7-build-fast" {
		t.Errorf("err=%v status=%s served=%q", err, res.Identity.Status(), res.Identity.Served())
	}
}

// The payload parser follows grok's documented json object: `text`, or `result` when `text` is
// absent; only an end_turn stop that is not an error yields an answer.
func TestGrok_PayloadShapes(t *testing.T) {
	const usage = `"modelUsage":{"grok-4.7-build":{"outputTokens":3}}`
	for _, tc := range []struct {
		name, stdout, want string
	}{
		{"text", `{"text":"A","result":"B","stopReason":"end_turn",` + usage + `}`, "A"},
		{"result only (a version without text)", `{"result":"B","type":"result","is_error":false,"stopReason":"end_turn",` + usage + `}`, "B"},
		{"empty text does not fall back", `{"text":"","result":"B","stopReason":"end_turn",` + usage + `}`, ""},
		{"is_error", `{"text":"A","is_error":true,"stopReason":"end_turn",` + usage + `}`, ""},
		{"error object", `{"type":"error","text":"partial","stopReason":"end_turn",` + usage + `}`, ""},
		{"unknown stop reason", `{"text":"A","stopReason":"hook_stopped",` + usage + `}`, ""},
		{"max tokens", `{"text":"A","stopReason":"max_tokens",` + usage + `}`, ""},
		{"end_turn spelled differently", `{"text":"A","stopReason":" End_Turn ",` + usage + `}`, "A"},
		{"no stop reason", `{"text":"A",` + usage + `}`, ""},
		{"no modelUsage", `{"text":"A","stopReason":"end_turn"}`, ""},
		{"not json", `A`, ""},
	} {
		got := parseGrokPayload([]byte(tc.stdout), nil, modelcall.Call{})
		if string(got) != tc.want || (tc.want == "" && got != nil) {
			t.Errorf("%s: payload = %q, want %q", tc.name, got, tc.want)
		}
	}
}

// The spawned environment forces memory off and turns off what would widen a call or change the
// install: Claude Code's and Cursor's MCP servers and hooks, the auto-updater and remote experiments.
// The recipe's values win over the caller's environment.
func TestGrok_Env(t *testing.T) {
	t.Setenv("GROK_MEMORY", "1")
	t.Setenv("GROK_CLAUDE_MCPS_ENABLED", "true")
	t.Setenv("GROK_CLAUDE_HOOKS_ENABLED", "true")
	t.Setenv("GROK_CURSOR_MCPS_ENABLED", "true")
	t.Setenv("GROK_CURSOR_HOOKS_ENABLED", "true")
	t.Setenv("GROK_DISABLE_AUTOUPDATER", "0")
	t.Setenv("GROK_DISABLE_EXPERIMENTS", "0")
	// A CI runner sets CI, and the child inherits it; clear it so the check below sees only the recipe.
	t.Setenv("CI", "")
	os.Unsetenv("CI")
	env := spawnedEnv(t, grokRecipe())
	for k, want := range map[string]string{
		"GROK_MEMORY":               "0",
		"GROK_CLAUDE_MCPS_ENABLED":  "false",
		"GROK_CLAUDE_HOOKS_ENABLED": "false",
		"GROK_CURSOR_MCPS_ENABLED":  "false",
		"GROK_CURSOR_HOOKS_ENABLED": "false",
		"GROK_DISABLE_AUTOUPDATER":  "1",
		"GROK_DISABLE_EXPERIMENTS":  "1",
	} {
		if env[k] != want {
			t.Errorf("%s = %q, want %q", k, env[k], want)
		}
	}
	if _, set := env["CI"]; set {
		t.Error("grok-cli must not set CI (see Recipes)")
	}
}

// The egress record says a cursor.com sign-in sends the prompt to Cursor-managed inference first, and
// that a third-party or config-overridden model id leaves xAI.
func TestGrok_EgressNote(t *testing.T) {
	e, ok := EgressFor("grok-cli")
	if !ok || e.Destination != "xAI" || e.Local || !strings.Contains(e.Note, "Cursor-managed inference") ||
		!strings.Contains(e.Note, "third-party") || !strings.Contains(e.Note, "config.toml") {
		t.Errorf("egress = %+v ok=%v", e, ok)
	}
}

// grokCanon removes exactly one trailing -build and nothing else.
func TestGrok_Canon(t *testing.T) {
	for in, want := range map[string]string{
		"grok-4.7-build": "grok-4.7", "GROK-4.7-BUILD": "GROK-4.7", " grok-4.6-build ": "grok-4.6",
		"grok-4.7": "grok-4.7", "grok-4.7-build-fast": "grok-4.7-build-fast", "grok-4.7-build-build": "grok-4.7-build",
		"-build": "-build", "grok-4.7build": "grok-4.7build",
	} {
		if got := grokCanon(in); got != want {
			t.Errorf("grokCanon(%q) = %q, want %q", in, got, want)
		}
	}
}

// The read-only flags are always present, the prompt never reaches argv, and no directory grant is
// added even when the caller names a WorkDir (headless grok refuses one).
func TestGrok_Args(t *testing.T) {
	r := grokRecipe()
	args := r.BuildArgs(modelcall.Call{Model: "grok-4.7", Effort: "high", Prompt: "SECRET-PROMPT", WorkDir: "/x"}, "grok-4.7")
	want := []string{"-m", "grok-4.7", "--reasoning-effort", "high", "--output-format", "json",
		"--tools", "read,grep,glob", "--permission-mode", "dontAsk",
		"--disable-web-search", "--no-subagents", "--no-memory", "-p"}
	if !slices.Equal(args, want) {
		t.Errorf("args = %q\nwant  %q", args, want)
	}
	if !r.PromptOnStdin {
		t.Error("grok-cli must deliver the prompt on stdin")
	}
	bare := r.BuildArgs(modelcall.Call{Prompt: "p"}, "")
	if slices.Contains(bare, "-m") || slices.Contains(bare, "--reasoning-effort") || bare[len(bare)-1] != "-p" {
		t.Errorf("no model or effort: args = %q", bare)
	}
	for _, forbidden := range []string{"--add-dir", "--always-approve", "--sandbox", "plan", "bypassPermissions"} {
		if slices.Contains(args, forbidden) {
			t.Errorf("grok args must not contain %q: %q", forbidden, args)
		}
	}
}
