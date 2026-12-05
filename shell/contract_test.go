package shell

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/Tim-Butterfield/modelcall"
)

// Recipes with no way to pass an effort refuse one before spawning; the others accept it.
func TestEffortRefusedWhereUnsupported(t *testing.T) {
	refuse := map[string]bool{"gemini-cli": true, "cursor-cli": true, "agy-cli": true, "ollama": true}
	for name, r := range Recipes() {
		c := modelcall.Call{Model: "m", Effort: "high", Prompt: "p"}
		if r.Select == nil {
			if refuse[name] {
				t.Errorf("%s: no Select, so the effort is silently dropped", name)
			}
			continue
		}
		_, err := r.Select(c)
		if refuse[name] && (err == nil || !strings.Contains(err.Error(), "effort")) {
			t.Errorf("%s: an effort must be refused, got %v", name, err)
		}
		if !refuse[name] && err != nil && strings.Contains(err.Error(), "effort") {
			t.Errorf("%s: an effort must be accepted, got %v", name, err)
		}
		c.Effort = ""
		if refuse[name] {
			if _, err := r.Select(c); err != nil {
				t.Errorf("%s: a call without effort must pass, got %v", name, err)
			}
		}
	}
}

// A relative WorkDir is made absolute before argv is built and the CLI is started there.
func TestInvoke_RelativeWorkDirIsAbsolute(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses POSIX `sh -c pwd`")
	}
	parent := t.TempDir()
	if err := os.Mkdir(filepath.Join(parent, "proj"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Chdir(parent)
	var seen string
	a := New(Recipe{
		Name: "pwd-probe", Detect: "sh",
		BuildArgs: func(c modelcall.Call, _ string) []string {
			seen = c.WorkDir
			return []string{"-c", "pwd"}
		},
	}, "/bin/sh", 0)
	res, err := a.Invoke(context.Background(), modelcall.Call{Prompt: "p", WorkDir: "proj"})
	if err != nil {
		t.Fatal(err)
	}
	want, _ := filepath.EvalSymlinks(filepath.Join(parent, "proj"))
	if !filepath.IsAbs(seen) {
		t.Errorf("BuildArgs saw WorkDir %q, want an absolute path", seen)
	}
	if got, _ := filepath.EvalSymlinks(strings.TrimSpace(string(res.Stdout))); got != want {
		t.Errorf("CLI ran in %q, want %q", got, want)
	}
}

// An answer containing fenced code inside a JSON string is read whole, not cut at the inner fence.
func TestFirstJSONObject_FenceInsideString(t *testing.T) {
	in := "{\"modelIdentity\":{\"model\":\"m\"},\"result\":{\"code\":\"```go\\nfmt.Println(1)\\n```\"}}"
	if got := string(firstJSONObject([]byte(in))); got != in {
		t.Errorf("firstJSONObject = %q, want the whole object", got)
	}
	fenced := "Here it is:\n```json\n{\"a\":1}\n```\n"
	if got := string(firstJSONObject([]byte(fenced))); got != `{"a":1}` {
		t.Errorf("fenced = %q", got)
	}
}

// A fenced object followed by another object outside the fence is ambiguous, not the fenced one.
func TestFirstJSONObject_FenceDoesNotOverrideAmbiguity(t *testing.T) {
	in := "```json\n{\"modelIdentity\":{\"model\":\"m\"},\"result\":1}\n```\nand also {\"other\":2}"
	if got := firstJSONObject([]byte(in)); got != nil {
		t.Errorf("firstJSONObject = %q, want nil", got)
	}
	// A malformed leading brace span must not hide the competing objects after it.
	in = "Use {placeholder} here.\n```json\n{\"modelIdentity\":{\"model\":\"A\"},\"result\":1}\n```\n{\"modelIdentity\":{\"model\":\"B\"},\"result\":2}"
	if got := firstJSONObject([]byte(in)); got != nil {
		t.Errorf("malformed prefix: firstJSONObject = %q, want nil", got)
	}
	// Prose braces around a single object do not make it ambiguous.
	if got := string(firstJSONObject([]byte("Use {placeholder}: {\"a\":1} done"))); got != `{"a":1}` {
		t.Errorf("prose braces: firstJSONObject = %q", got)
	}
	// Brace-heavy malformed output is rejected in bounded time.
	if got := firstJSONObject([]byte(strings.Repeat("{", 1<<20))); got != nil {
		t.Errorf("brace-heavy: got %q", got)
	}
}

// Devin accepts only the documented effort levels, with an optional trailing whole-word "thinking".
func TestNormalizeDevinEffort(t *testing.T) {
	for in, want := range map[string]string{"": "", "High": "high", "low thinking": "low", "  Medium   Thinking ": "medium"} {
		if got, err := normalizeDevinEffort(in); err != nil || got != want {
			t.Errorf("normalizeDevinEffort(%q) = %q, %v; want %q", in, got, err, want)
		}
	}
	for _, in := range []string{"Thinking", "loThinkingw", "highthinking", "extreme", "thinking high"} {
		if got, err := normalizeDevinEffort(in); err == nil {
			t.Errorf("normalizeDevinEffort(%q) = %q, want an error", in, got)
		}
	}
}

// ollama's egress follows OLLAMA_HOST.
func TestOllamaEgress(t *testing.T) {
	for host, local := range map[string]bool{
		"": true, "127.0.0.1:11434": true, "http://localhost:11434": true, "0.0.0.0": true, "[::1]:11434": true,
		"http://gpu-box.lan:11434": false, "10.0.0.5:11434": false,
	} {
		t.Setenv("OLLAMA_HOST", host)
		if e := ollamaEgress(); e.Local != local || e.Note == "" {
			t.Errorf("OLLAMA_HOST=%q: egress %+v, want Local=%v with a note", host, e, local)
		}
	}
}

// A model selector or effort beginning with '-' is refused before spawning, since it would reach the
// CLI's flag parser.
func TestOptionLikeSelectorRefused(t *testing.T) {
	bin := fakeCLI(t, "never", "echo spawned\n")
	r := Recipe{
		Name: "fake-cli", Detect: "never",
		BuildArgs: func(c modelcall.Call, sel string) []string { return []string{sel, c.Effort, c.Prompt} },
	}
	for _, c := range []modelcall.Call{
		{Model: "--help", Prompt: "hi"},
		{Model: " -v", Prompt: "hi"},
		{Model: "m", Effort: "--verbose", Prompt: "hi"},
	} {
		res, err := New(r, bin, time.Minute).Invoke(context.Background(), c)
		if err == nil || res.ExitCode != 2 || strings.Contains(string(res.Stdout), "spawned") {
			t.Errorf("%+v: exit %d err %v stdout %q, want a refusal before spawning", c, res.ExitCode, err, res.Stdout)
		}
	}
}

// The deep probe reports a call refused before spawning as one that could not run, not as a CLI exit.
func TestProbeDeep_RefusalIsNotACLIExit(t *testing.T) {
	bin := fakeCLI(t, "gemini", "echo MODELCALL-DEEP-PROBE-OK\n")
	r := Recipes()["gemini-cli"]
	p := New(r, bin, time.Minute).ProbeDeep(context.Background(), modelcall.DeepProbeSpec{Model: "m", Effort: "high"})
	if p.OK || !strings.Contains(p.Detail, "could not run") || strings.Contains(p.Detail, "exited") {
		t.Errorf("refused deep probe: %+v", p)
	}
}

// A per-call timeout shorter than the probe budget is reported as a timeout.
func TestProbeDeep_AdapterTimeoutIsATimeout(t *testing.T) {
	bin := fakeCLI(t, "slow", "sleep 5\n")
	p := probeAdapter(t, bin)
	p.Timeout = 300 * time.Millisecond
	got := p.ProbeDeep(context.Background(), modelcall.DeepProbeSpec{Timeout: time.Minute})
	if got.OK || !strings.Contains(got.Detail, "timed out") || got.Signal != modelcall.SignalTimeout {
		t.Errorf("adapter timeout: %+v", got)
	}
}

// A quota refusal gets its own fix, not the "no recognized blocker" text.
func TestProbeDeep_QuotaHasItsOwnFix(t *testing.T) {
	bin := fakeCLI(t, "quota", "echo 'Error: rate limit exceeded, try again later' 1>&2\nexit 1\n")
	got := probeAdapter(t, bin).ProbeDeep(context.Background(), modelcall.DeepProbeSpec{})
	if got.Signal != modelcall.SignalQuotaExhausted || strings.Contains(got.Detail, "No recognized blocker") {
		t.Errorf("quota deep probe: %+v", got)
	}
}

// The version probe classifies a hang as a timeout and consults the exit-status table.
func TestProbe_TimeoutAndExitSignal(t *testing.T) {
	hang := fakeCLI(t, "hang", "sleep 5\n")
	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
	defer cancel()
	if got := New(testRecipe(), hang, time.Minute).Probe(ctx); got.OK || got.Signal != modelcall.SignalTimeout {
		t.Errorf("hung probe: %+v", got)
	}
	r := testRecipe()
	r.Name = "gemini-cli"
	trust := fakeCLI(t, "trust", "exit 55\n")
	if got := New(r, trust, time.Minute).Probe(context.Background()); got.OK || got.Signal != modelcall.SignalFolderTrust {
		t.Errorf("exit 55 probe: %+v", got)
	}
}
