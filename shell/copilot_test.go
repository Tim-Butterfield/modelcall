package shell

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/Tim-Butterfield/modelcall"
)

// copilotRun replays a captured Copilot CLI run from testdata/copilot/<name> through the copilot-cli
// recipe over a fake binary.
func copilotRun(t *testing.T, name string, c modelcall.Call) (modelcall.Result, error) {
	t.Helper()
	abs, err := filepath.Abs(filepath.Join("testdata", "copilot", name))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(abs, "stdout.txt")); err != nil {
		t.Fatalf("fixture %s: %v", name, err)
	}
	t.Setenv("MODELCALL_FAKE_FIXTURE", abs)
	bin := fakeBin(t, `cat > /dev/null; cat "$MODELCALL_FAKE_FIXTURE/stdout.txt"; cat "$MODELCALL_FAKE_FIXTURE/stderr.txt" 1>&2; exit "$(cat "$MODELCALL_FAKE_FIXTURE/exit-code.txt")"`)
	if c.Prompt == "" {
		c.Prompt = "p"
	}
	return New(copilotRecipe(), bin, time.Minute).Invoke(context.Background(), c)
}

// The model auto routing chose is recorded as reported evidence, never judged, and the answer is the
// final_answer message.
func TestCopilot_RealAnswer(t *testing.T) {
	res, err := copilotRun(t, "real-answer-auto", modelcall.Call{Model: "auto", Match: modelcall.MatchSelector})
	if err != nil || res.ExitCode != 0 {
		t.Fatalf("exit %d err %v", res.ExitCode, err)
	}
	id := res.Identity
	if id.Status() != modelcall.StatusReported || id.Served() != "mai-code-2-flash" || id.Source() != "copilot-cli assistant.message model" {
		t.Errorf("identity = %s served=%q source=%q", id.Status(), id.Served(), id.Source())
	}
	if string(res.Payload) != "PINEAPPLE-42" {
		t.Errorf("payload = %q", res.Payload)
	}
	// Reported evidence never fails a call, even when it names another model than an exact request.
	res, err = copilotRun(t, "real-answer-auto", modelcall.Call{Model: "gpt-5.4"})
	if err != nil || res.Identity.Status() != modelcall.StatusReported || res.Identity.Served() != "mai-code-2-flash" {
		t.Errorf("exact request: %v %s %q", err, res.Identity.Status(), res.Identity.Served())
	}
}

func TestCopilot_UnknownModel(t *testing.T) {
	res, err := copilotRun(t, "real-error-unknown-model", modelcall.Call{Model: "gpt-nonexistent-9"})
	if err != nil || res.ExitCode != 1 || res.Signal != modelcall.SignalModelInvalid {
		t.Errorf("exit=%d signal=%q err=%v", res.ExitCode, res.Signal, err)
	}
	if res.Payload != nil || res.Identity.Served() != "" {
		t.Errorf("a failed call records no payload or served model: %q %q", res.Payload, res.Identity.Served())
	}
}

func TestCopilot_PayloadNeedsCleanResult(t *testing.T) {
	msg := `{"type":"assistant.message","data":{"model":"m","content":"partial","phase":"final_answer","toolRequests":[]}}` + "\n"
	for name, tc := range map[string]struct {
		stream string
		want   string
	}{
		"clean":         {msg + `{"type":"result","exitCode":0}`, "partial"},
		"failed result": {msg + `{"type":"result","exitCode":1}`, ""},
		"no result":     {msg, ""},
		"session error": {msg + `{"type":"session.error","data":{"message":"x"}}` + "\n" + `{"type":"result","exitCode":0}`, ""},
		"tool request": {`{"type":"assistant.message","data":{"model":"m","content":"let me look","phase":"final_answer","toolRequests":[{"name":"view"}]}}` + "\n" +
			`{"type":"result","exitCode":0}`, ""},
	} {
		if got := string(parseCopilotPayload([]byte(tc.stream), nil, modelcall.Call{})); got != tc.want {
			t.Errorf("%s: payload = %q, want %q", name, got, tc.want)
		}
	}
}

func TestCopilot_IdentityWeights(t *testing.T) {
	stream := `{"type":"assistant.message","data":{"model":"a","outputTokens":5}}
{"type":"assistant.message","data":{"model":"b","outputTokens":2}}
not json
{"type":"assistant.message","data":{"model":"a","outputTokens":7}}
{"type":"model.call_final_result","data":{"model":"z"}}`
	got := parseCopilotIdentity([]byte(stream), nil, modelcall.Call{})
	want := []modelcall.Candidate{{Model: "a", Weight: 12}, {Model: "b", Weight: 2}}
	if !slices.Equal(got, want) {
		t.Errorf("candidates = %+v, want %+v", got, want)
	}
}

func TestCopilot_Args(t *testing.T) {
	r := copilotRecipe()
	args := r.BuildArgs(modelcall.Call{Model: "gpt-5.4", Effort: "high", Prompt: "SECRET-PROMPT"}, "gpt-5.4")
	want := []string{"--model", "gpt-5.4", "--reasoning-effort", "high", "--output-format", "json",
		"--available-tools", "view,grep,glob", "--disable-builtin-mcps", "--no-custom-instructions",
		"--no-ask-user", "--no-auto-update"}
	if !slices.Equal(args, want) {
		t.Errorf("args = %q\nwant  %q", args, want)
	}
	if !r.PromptOnStdin {
		t.Error("copilot-cli must deliver the prompt on stdin")
	}
	for _, forbidden := range []string{"-p", "--allow-all", "--allow-all-tools", "--yolo", "--autopilot"} {
		if slices.Contains(args, forbidden) {
			t.Errorf("args must not contain %q", forbidden)
		}
	}
	if _, err := r.Select(modelcall.Call{Effort: "turbo"}); err == nil {
		t.Error("an effort copilot does not accept must be refused before spawning")
	}
}

// The recipe's environment forces tool auto-approval off and removes the variables that would send the
// prompt to another provider, while keeping the GitHub token.
func TestCopilot_Env(t *testing.T) {
	t.Setenv("COPILOT_ALLOW_ALL", "true")
	t.Setenv("COPILOT_PROVIDER_BASE_URL", "https://example.invalid/v1")
	t.Setenv("COPILOT_PROVIDER_API_KEY", "k")
	t.Setenv("COPILOT_PROVIDERS_CONFIG", "/x/providers.json")
	t.Setenv("COPILOT_OFFLINE", "true")
	t.Setenv("COPILOT_GITHUB_TOKEN", "keep-me")
	env := spawnedEnv(t, copilotRecipe())
	if env["COPILOT_ALLOW_ALL"] != "false" || env["COPILOT_AUTO_UPDATE"] != "false" {
		t.Errorf("COPILOT_ALLOW_ALL=%q COPILOT_AUTO_UPDATE=%q", env["COPILOT_ALLOW_ALL"], env["COPILOT_AUTO_UPDATE"])
	}
	for _, k := range []string{"COPILOT_PROVIDER_BASE_URL", "COPILOT_PROVIDER_API_KEY", "COPILOT_PROVIDERS_CONFIG", "COPILOT_OFFLINE"} {
		if v, ok := env[k]; ok {
			t.Errorf("%s reached the CLI (%q)", k, v)
		}
	}
	if env["COPILOT_GITHUB_TOKEN"] != "keep-me" {
		t.Error("the GitHub token must still reach the CLI")
	}
}
