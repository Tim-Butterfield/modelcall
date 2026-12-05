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
	return New(grokRecipe(), bin, time.Minute).Invoke(context.Background(), c)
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
