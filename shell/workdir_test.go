package shell

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/Tim-Butterfield/modelcall"
)

// pwdAdapter returns an adapter whose "CLI" prints its working directory and then lists it.
func pwdAdapter(t *testing.T) *Adapter {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("uses POSIX `sh -c pwd`")
	}
	return New(Recipe{
		Name: "pwd-probe", Detect: "sh",
		BuildArgs: func(modelcall.Call, string) []string { return []string{"-c", "pwd"} },
	}, "/bin/sh", 0)
}

// TestInvoke_WorkDir_Containment proves the adapter runs the CLI in the caller's WorkDir.
func TestInvoke_WorkDir_Containment(t *testing.T) {
	work := t.TempDir()
	wantResolved, _ := filepath.EvalSymlinks(work) // macOS /var → /private/var
	res, err := pwdAdapter(t).Invoke(context.Background(), modelcall.Call{WorkDir: work, Prompt: "x"})
	if err != nil {
		t.Fatalf("invoke with WorkDir: %v", err)
	}
	got, _ := filepath.EvalSymlinks(strings.TrimSpace(string(res.Stdout)))
	if got != wantResolved {
		t.Errorf("CLI ran in %q, want the caller's WorkDir %q", got, wantResolved)
	}
	if _, err := os.Stat(work); err != nil {
		t.Errorf("the caller's WorkDir must not be removed: %v", err)
	}
}

// TestInvoke_EmptyWorkDir_FreshPrivateDir proves an empty WorkDir is a fresh private temporary
// directory, different per call, never the process cwd, and removed after the call.
func TestInvoke_EmptyWorkDir_FreshPrivateDir(t *testing.T) {
	a := pwdAdapter(t)
	cwd, _ := os.Getwd()
	cwdResolved, _ := filepath.EvalSymlinks(cwd)
	var seen []string
	for range 2 {
		res, err := a.Invoke(context.Background(), modelcall.Call{Prompt: "x"})
		if err != nil {
			t.Fatalf("invoke: %v", err)
		}
		ran := strings.TrimSpace(string(res.Stdout))
		if ran == "" {
			t.Fatal("the CLI reported no working directory")
		}
		resolved, _ := filepath.EvalSymlinks(ran)
		if ran == cwd || resolved == cwdResolved {
			t.Fatalf("an empty WorkDir ran the CLI in the process cwd %q", cwd)
		}
		if !strings.Contains(filepath.Base(ran), "modelcall-") {
			t.Errorf("ran in %q, want a modelcall- temporary directory", ran)
		}
		if _, err := os.Stat(ran); !os.IsNotExist(err) {
			t.Errorf("the private directory %q was not removed after the call (stat err %v)", ran, err)
		}
		seen = append(seen, ran)
	}
	if seen[0] == seen[1] {
		t.Error("each call must get a fresh directory")
	}
}
