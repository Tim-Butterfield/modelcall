package shell

import (
	"context"
	"strings"
	"testing"

	"github.com/Tim-Butterfield/modelcall"
)

// The debug diagnostic is written even for a call refused before anything is spawned.
func TestInvoke_DebugOnRefusal(t *testing.T) {
	var buf strings.Builder
	a := New(Recipe{Name: "missing", Detect: "modelcall-no-such-binary", BuildArgs: func(modelcall.Call, string) []string { return nil }}, "", 0)
	res, err := a.Invoke(modelcall.WithDebug(context.Background(), &buf), modelcall.Call{Model: "m", Prompt: "p"})
	if err == nil || res.ExitCode != 127 {
		t.Fatalf("exit=%d err=%v; want 127 and an error for a missing binary", res.ExitCode, err)
	}
	if !strings.Contains(buf.String(), "adapter debug: missing") || !strings.Contains(buf.String(), "exit:     127") {
		t.Errorf("no debug output for a refused call: %q", buf.String())
	}
}

// A custom recipe without BuildArgs is refused, not a panic; so is discovery without Parse.
func TestInvoke_NilRecipeFuncsRefused(t *testing.T) {
	a := New(Recipe{Name: "bare", Detect: "sh", Discovery: &Discovery{Args: []string{"-c", "true"}}}, "", 0)
	res, err := a.Invoke(context.Background(), modelcall.Call{Model: "m", Prompt: "p"})
	if err == nil || res.ExitCode != 2 {
		t.Fatalf("exit=%d err=%v; want a refusal", res.ExitCode, err)
	}
	if _, err := a.ListModels(context.Background()); err == nil {
		t.Fatal("discovery without Parse was not refused")
	}
	if got := a.PreviewArgs("m", ""); len(got) != 1 || got[0] != "sh" {
		t.Errorf("PreviewArgs = %q, want just the binary", got)
	}
}
