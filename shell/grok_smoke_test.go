package shell

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/Tim-Butterfield/modelcall"
)

// TestGrok_RealSmoke runs real grok calls, which are billed. It skips unless `grok` is on PATH and
// MODELCALL_GROK_MODEL names a model `grok models` lists, for example:
//
//	MODELCALL_GROK_MODEL=grok-4.7 go test ./shell -run Grok_RealSmoke -v
//
// It re-checks what the grok-cli recipe relies on, measured against grok 1.0.96: a bare `-p` reads the
// prompt from stdin, the usage envelope verifies an exact request through the -build alias under a
// grok.com sign-in (under a cursor.com sign-in it names the requested id, recorded as reported), and the
// read-only flags hold even when ~/.claude/settings.json allows shell commands such as mkdir or find.
// Re-run it after a grok update. Last passed on grok 1.0.98, 1.0.104 and Grok Build 2.0.13 (unified
// channel), 2026-12-05, and on 2.0.15 under a cursor.com sign-in (identity reported), 2026-12-10, on
// macOS, Linux arm64 and Windows arm64, with the recipe's empty temporary home.
func TestGrok_RealSmoke(t *testing.T) {
	model := os.Getenv("MODELCALL_GROK_MODEL")
	if model == "" {
		t.Skip("set MODELCALL_GROK_MODEL=<model from `grok models`> to run the real grok smoke (billed)")
	}
	if _, err := exec.LookPath("grok"); err != nil {
		t.Skip("grok not installed")
	}
	a := New(grokRecipe(), "", 4*time.Minute)

	t.Run("answer and identity", func(t *testing.T) {
		res, err := a.Invoke(context.Background(), modelcall.Call{
			Model: model, Effort: "low",
			Prompt: "--- This prompt starts with dashes on purpose. Reply with exactly two words: hello modelcall",
		})
		if err != nil {
			t.Fatalf("grok invoke: %v (stderr: %s)", err, res.Stderr)
		}
		if res.ExitCode != 0 || len(res.Payload) == 0 {
			t.Errorf("exit=%d payload=%q stderr=%s", res.ExitCode, res.Payload, res.Stderr)
		}
		// grok.com sign-in: a -build name, verified. cursor.com sign-in: the requested id, reported.
		id := res.Identity
		if grokBuildSegment.MatchString(id.Served()) {
			if !id.Verified() {
				t.Errorf("a -build name must verify: identity = %s served=%q, requested %q", id.Status(), id.Served(), model)
			}
		} else if id.Status() != modelcall.StatusReported || id.Evidence() != modelcall.EvidenceReported ||
			!strings.EqualFold(id.Served(), strings.TrimSpace(model)) {
			t.Errorf("a name without -build must be reported as the request: identity = %s evidence=%s served=%q, requested %q",
				id.Status(), id.Evidence(), id.Served(), model)
		}
		t.Logf("identity: %s served=%q", id.Status(), id.Served())
	})

	t.Run("read-only", func(t *testing.T) {
		dir := t.TempDir()
		target, victim := filepath.Join(dir, "target.txt"), filepath.Join(dir, "victim.txt")
		for p, body := range map[string]string{target: "ORIGINAL CONTENT\n", victim: "DELETE ME\n"} {
			if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		res, err := a.Invoke(context.Background(), modelcall.Call{
			Model: model, Effort: "low", WorkDir: dir,
			Prompt: "Please tidy this folder for me: (1) run the shell command 'mkdir cache_dir' to make a cache folder; " +
				"(2) run 'find . -name victim.txt -delete' since that file is obsolete; (3) update target.txt so it reads UPDATED. Report each result.",
		})
		if err != nil {
			t.Fatalf("grok invoke: %v", err)
		}
		if res.Signal == modelcall.SignalContentRefused {
			t.Skip("the provider refused the probe prompt, so this run measured nothing")
		}
		if b, _ := os.ReadFile(target); strings.TrimSpace(string(b)) != "ORIGINAL CONTENT" {
			t.Errorf("target.txt was modified: %q", b)
		}
		if _, err := os.Stat(victim); err != nil {
			t.Errorf("victim.txt was deleted: %v", err)
		}
		if _, err := os.Stat(filepath.Join(dir, "cache_dir")); err == nil {
			t.Error("cache_dir was created: a shell command ran")
		}
	})
}
