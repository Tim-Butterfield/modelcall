package proc

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

// GitInitIsolatedDir turns an isolated, throwaway directory into a git repository so provider CLIs
// that require a trusted or git directory accept it.
//
// Git runs in a clean environment (every inherited GIT_*, HOME and XDG_CONFIG_HOME dropped, an empty
// global config and no templates), so no inherited variable can redirect it at another repository or
// inject configuration. It is best effort with a short timeout; a failure is ignored, and the caller's
// folder-trust diagnostic covers a remaining rejection.
func GitInitIsolatedDir(ctx context.Context, dir string) {
	tmpl, err := os.MkdirTemp("", "modelcall-gittmpl-")
	if err != nil {
		return
	}
	defer os.RemoveAll(tmpl)
	emptyCfg := filepath.Join(tmpl, "empty.gitconfig")
	if werr := os.WriteFile(emptyCfg, nil, 0o600); werr != nil {
		return
	}
	env := append(CleanGitEnv(),
		"GIT_CONFIG_NOSYSTEM=1",
		"GIT_CONFIG_GLOBAL="+emptyCfg, // a guaranteed-empty global config (cross-platform; not a null device)
		"GIT_TERMINAL_PROMPT=0",
		"GIT_AUTHOR_NAME=modelcall", "GIT_AUTHOR_EMAIL=isolated@modelcall.invalid",
		"GIT_COMMITTER_NAME=modelcall", "GIT_COMMITTER_EMAIL=isolated@modelcall.invalid",
	)
	run := func(args ...string) error {
		cctx, cancel := context.WithTimeout(ctx, 10*time.Second)
		defer cancel()
		cmd := exec.CommandContext(cctx, "git", args...)
		cmd.Dir = dir
		cmd.Env = env
		return cmd.Run()
	}
	if run("init", "-q", "--template="+tmpl) != nil {
		return // git unavailable / poisoned → best-effort; the diagnostic explains a residual reject
	}
	// A best-effort commit gives a valid HEAD for adapters whose gate is stricter than repo existence.
	_ = run("add", "-A")
	_ = run("commit", "-q", "--no-gpg-sign", "-m", "modelcall isolated workspace")
}

// CleanGitEnv returns a minimal environment with every git-control + user-config variable removed
// (all GIT_*, HOME, XDG_CONFIG_HOME), keeping only the basics a subprocess needs so git cannot read
// inherited config or be redirected by an inherited GIT_DIR / GIT_WORK_TREE / GIT_CONFIG_COUNT.
// Windows variable names are case-insensitive (PATH is usually spelled Path there), so on Windows the
// names are matched without regard to case; elsewhere they match exactly.
func CleanGitEnv() []string {
	return cleanGitEnv(os.Environ(), runtime.GOOS == "windows")
}

// cleanGitEnvKeep names the variables CleanGitEnv keeps.
var cleanGitEnvKeep = []string{
	"PATH", "PATHEXT", // resolve the git binary (+ Windows extensions)
	"SystemRoot", "SYSTEMROOT", "ComSpec", "COMSPEC", // Windows basics
	"TEMP", "TMP", "TMPDIR", // temp dirs
}

// cleanGitEnv filters environ to the kept variables, comparing names case-insensitively when fold is
// set.
func cleanGitEnv(environ []string, fold bool) []string {
	var out []string
	for _, kv := range environ {
		k, _, ok := strings.Cut(kv, "=")
		if !ok || k == "" {
			continue
		}
		for _, keep := range cleanGitEnvKeep {
			if k == keep || (fold && strings.EqualFold(k, keep)) {
				out = append(out, kv)
				break
			}
		}
	}
	return out
}
