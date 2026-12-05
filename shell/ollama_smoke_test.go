package shell

import (
	"context"
	"os"
	"os/exec"
	"testing"
	"time"

	"github.com/Tim-Butterfield/modelcall"
)

// TestOllama_RealSmoke runs a real local Ollama invocation. It skips unless `ollama` is on PATH and
// MODELCALL_OLLAMA_MODEL names an installed tag, for example:
//
//	MODELCALL_OLLAMA_MODEL=qwen2.5-coder:14b go test ./shell -run Ollama -v
//
// Ollama has no model-identity envelope, so the invocation tag is the identity signal.
func TestOllama_RealSmoke(t *testing.T) {
	tag := os.Getenv("MODELCALL_OLLAMA_MODEL")
	if tag == "" {
		t.Skip("set MODELCALL_OLLAMA_MODEL=<installed tag> to run the real ollama smoke")
	}
	if _, err := exec.LookPath("ollama"); err != nil {
		t.Skip("ollama not installed")
	}
	a := New(ollamaRecipe(), "", 180*time.Second)
	res, err := a.Invoke(context.Background(), modelcall.Call{
		Model:  tag,
		Prompt: "Reply with exactly two words: hello modelcall",
	})
	if err != nil {
		t.Fatalf("ollama invoke: %v (stderr: %s)", err, res.Stderr)
	}
	if res.ExitCode != 0 {
		t.Errorf("exit code = %d (stderr: %s)", res.ExitCode, res.Stderr)
	}
	if len(res.Stdout) == 0 {
		t.Error("expected some model output")
	}
	if res.Identity.Invoked() != tag || res.Identity.Status() != modelcall.StatusAccepted {
		t.Errorf("identity = %q (%s), want the accepted tag %q", res.Identity.Invoked(), res.Identity.Status(), tag)
	}
}
