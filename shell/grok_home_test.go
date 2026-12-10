package shell

import (
	"context"
	"maps"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/Tim-Butterfield/modelcall"
)

// unsetForTest clears an inherited variable for one test and restores it afterwards.
func unsetForTest(t *testing.T, name string) {
	t.Helper()
	t.Setenv(name, "")
	os.Unsetenv(name)
}

// envLookup reads the last KEY=VALUE entry for name, as os/exec resolves duplicates (case-insensitively
// on Windows).
func envLookup(env []string, name string) (string, bool) {
	val, found := "", false
	for _, kv := range env {
		k, v, ok := strings.Cut(kv, "=")
		if ok && (k == name || (runtime.GOOS == "windows" && strings.EqualFold(k, name))) {
			val, found = v, true
		}
	}
	return val, found
}

// TestGrokSpawnEnv_EmptyHome pins grok-cli's home isolation at the environment it builds, on every
// platform: HOME (and USERPROFILE on Windows) is a fresh, empty, absolute temporary directory that is
// not the real home, GROK_HOME points at the real ~/.grok, the recipe's Env still applies, and the
// cleanup removes the directory.
func TestGrokSpawnEnv_EmptyHome(t *testing.T) {
	unsetForTest(t, "GROK_HOME")
	realHome, err := os.UserHomeDir()
	if err != nil {
		t.Skipf("no home directory: %v", err)
	}
	a := New(grokRecipe(), "", time.Minute)
	env, cleanup, err := a.spawnEnv()
	if err != nil {
		t.Fatalf("spawnEnv: %v", err)
	}
	home, ok := envLookup(env, "HOME")
	if !ok || !filepath.IsAbs(home) || home == realHome || !strings.HasPrefix(filepath.Base(home), "modelcall-home-") {
		t.Fatalf("HOME = %q, want a fresh absolute modelcall-home-* directory, not the real home %q", home, realHome)
	}
	if runtime.GOOS == "windows" {
		if up, _ := envLookup(env, "USERPROFILE"); up != home {
			t.Errorf("USERPROFILE = %q, want the empty home %q", up, home)
		}
	}
	entries, err := os.ReadDir(home)
	if err != nil || len(entries) != 0 {
		t.Errorf("the temporary home must exist and be empty: %d entries, err %v", len(entries), err)
	}
	if gh, _ := envLookup(env, "GROK_HOME"); gh != filepath.Join(realHome, ".grok") {
		t.Errorf("GROK_HOME = %q, want the real %q so the sign-in still works", gh, filepath.Join(realHome, ".grok"))
	}
	if v, _ := envLookup(env, "GROK_CLAUDE_HOOKS_ENABLED"); v != "false" {
		t.Errorf("grokEnv must still apply under the empty home: GROK_CLAUDE_HOOKS_ENABLED = %q", v)
	}
	if err := cleanup(); err != nil {
		t.Fatalf("cleanup: %v", err)
	}
	if _, err := os.Stat(home); !os.IsNotExist(err) {
		t.Errorf("the temporary home %q must be removed by the cleanup, stat err %v", home, err)
	}
}

// TestGrokSpawnEnv_CallerGrokHomeKept: a GROK_HOME the caller set is inherited unchanged, not replaced by
// the default under the real home.
func TestGrokSpawnEnv_CallerGrokHomeKept(t *testing.T) {
	custom := filepath.Join(t.TempDir(), "my-grok")
	t.Setenv("GROK_HOME", custom)
	env, cleanup, err := New(grokRecipe(), "", time.Minute).spawnEnv()
	if err != nil {
		t.Fatalf("spawnEnv: %v", err)
	}
	defer func() { _ = cleanup() }()
	if gh, _ := envLookup(env, "GROK_HOME"); gh != custom {
		t.Errorf("GROK_HOME = %q, want the caller's %q", gh, custom)
	}
}

// TestGrokSpawnEnv_EmptyGrokHomeIsUnset: an empty GROK_HOME would leave grok looking under the empty
// home and lose the sign-in, so it counts as unset and the real ~/.grok is used.
func TestGrokSpawnEnv_EmptyGrokHomeIsUnset(t *testing.T) {
	t.Setenv("GROK_HOME", "")
	realHome, err := os.UserHomeDir()
	if err != nil {
		t.Skipf("no home directory: %v", err)
	}
	env, cleanup, err := New(grokRecipe(), "", time.Minute).spawnEnv()
	if err != nil {
		t.Fatalf("spawnEnv: %v", err)
	}
	defer func() { _ = cleanup() }()
	if gh, _ := envLookup(env, "GROK_HOME"); gh != filepath.Join(realHome, ".grok") {
		t.Errorf("GROK_HOME = %q, want %q for an empty inherited value", gh, filepath.Join(realHome, ".grok"))
	}
}

// TestGrokSpawnEnv_RecipeEnvWins: a GROK_HOME in the recipe's Env is kept, not replaced by the default;
// a recipe Env spelling of HOME or USERPROFILE (in any case) cannot replace the empty home; and with a
// GROK_HOME supplied, an unknown real home does not refuse the spawn.
func TestGrokSpawnEnv_RecipeEnvWins(t *testing.T) {
	unsetForTest(t, "GROK_HOME")
	t.Setenv("HOME", "")
	if runtime.GOOS == "windows" {
		t.Setenv("USERPROFILE", "")
	}
	custom := filepath.Join(t.TempDir(), "configured-grok")
	rec := grokRecipe()
	rec.Env["GROK_HOME"] = custom
	rec.Env["Home"] = "/real/home"
	rec.Env["UserProfile"] = "/real/home"
	env, cleanup, err := New(rec, "", time.Minute).spawnEnv()
	if err != nil {
		t.Fatalf("spawnEnv with a configured GROK_HOME must not need the real home: %v", err)
	}
	defer func() { _ = cleanup() }()
	if gh, _ := envLookup(env, "GROK_HOME"); gh != custom {
		t.Errorf("GROK_HOME = %q, want the recipe's %q", gh, custom)
	}
	home, _ := envLookup(env, "HOME")
	if !strings.HasPrefix(filepath.Base(home), "modelcall-home-") {
		t.Errorf("HOME = %q, want the empty temporary home whatever the recipe's Env spells", home)
	}
	if runtime.GOOS == "windows" {
		if up, _ := envLookup(env, "USERPROFILE"); up != home {
			t.Errorf("USERPROFILE = %q, want the empty home %q", up, home)
		}
	}
}

// TestGrokSpawnEnv_EffectiveGrokHome: the default is chosen from the spawn's effective environment. An
// empty GROK_HOME in the recipe's Env is replaced by the real ~/.grok, whatever is inherited; an
// inherited GROK_HOME the recipe removes through UnsetEnv is replaced too.
func TestGrokSpawnEnv_EffectiveGrokHome(t *testing.T) {
	realHome, err := os.UserHomeDir()
	if err != nil {
		t.Skipf("no home directory: %v", err)
	}
	want := filepath.Join(realHome, ".grok")
	for _, tc := range []struct {
		name, inherited string
		env             map[string]string
		unset           []string
	}{
		{"empty Env value, nothing inherited", "", map[string]string{"GROK_HOME": ""}, nil},
		{"empty Env value over an inherited one", "/inherited/grok", map[string]string{"GROK_HOME": ""}, nil},
		{"inherited value removed by UnsetEnv", "/inherited/grok", nil, []string{"GROK_HOME"}},
		{"inherited value removed by a wildcard", "/inherited/grok", nil, []string{"GROK_*"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.inherited == "" {
				unsetForTest(t, "GROK_HOME")
			} else {
				t.Setenv("GROK_HOME", tc.inherited)
			}
			rec := grokRecipe()
			maps.Copy(rec.Env, tc.env)
			rec.UnsetEnv = tc.unset
			env, cleanup, err := New(rec, "", time.Minute).spawnEnv()
			if err != nil {
				t.Fatalf("spawnEnv: %v", err)
			}
			defer func() { _ = cleanup() }()
			if gh, _ := envLookup(env, "GROK_HOME"); gh != want {
				t.Errorf("GROK_HOME = %q, want %q", gh, want)
			}
		})
	}
}

// TestGrokSpawnEnv_NoHomeAndNoGrokHomeRefuses: with neither GROK_HOME nor a known home directory there is
// nowhere to point grok's sign-in, so the spawn is refused with a reason.
func TestGrokSpawnEnv_NoHomeAndNoGrokHomeRefuses(t *testing.T) {
	if runtime.GOOS == "windows" || runtime.GOOS == "plan9" {
		t.Skip("os.UserHomeDir reads HOME on Unix only")
	}
	unsetForTest(t, "GROK_HOME")
	t.Setenv("HOME", "")
	_, _, err := New(grokRecipe(), "", time.Minute).spawnEnv()
	if err == nil || !strings.Contains(err.Error(), "GROK_HOME is not set") {
		t.Fatalf("err = %v, want a refusal naming GROK_HOME", err)
	}
}

// TestGrokSpawnEnv_FreshPrivateHomes: each spawn gets its own directory, owner-only on Unix.
func TestGrokSpawnEnv_FreshPrivateHomes(t *testing.T) {
	a := New(grokRecipe(), "", time.Minute)
	env1, c1, err := a.spawnEnv()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = c1() }()
	env2, c2, err := a.spawnEnv()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = c2() }()
	h1, _ := envLookup(env1, "HOME")
	h2, _ := envLookup(env2, "HOME")
	if h1 == h2 {
		t.Fatalf("two spawns share the home %q", h1)
	}
	if runtime.GOOS != "windows" {
		fi, err := os.Stat(h1)
		if err != nil {
			t.Fatal(err)
		}
		if perm := fi.Mode().Perm(); perm != 0o700 {
			t.Errorf("temporary home mode = %o, want 700", perm)
		}
	}
}

// TestSpawnEnv_NoHomeEnvKeepsHome: a recipe without homeEnv keeps the inherited HOME and gets no
// temporary directory.
func TestSpawnEnv_NoHomeEnvKeepsHome(t *testing.T) {
	t.Setenv("HOME", "/inherited/home")
	env, cleanup, err := New(testRecipe(), "", time.Minute).spawnEnv()
	if err != nil {
		t.Fatalf("spawnEnv: %v", err)
	}
	defer func() { _ = cleanup() }()
	if h, _ := envLookup(env, "HOME"); h != "/inherited/home" {
		t.Errorf("HOME = %q, want the inherited value for a recipe without homeEnv", h)
	}
}

// homeReport is a fake grok that reports, as KEY=VALUE lines, the HOME it was given, how many entries
// that directory held when it started, and GROK_HOME.
const homeReport = `echo "HOME=$HOME"; echo "HOMEFILES=$(ls -A "$HOME" | wc -l | tr -d ' ')"; echo "GROK_HOME=$GROK_HOME"`

func parseReport(out string) map[string]string {
	m := map[string]string{}
	for line := range strings.SplitSeq(out, "\n") {
		if k, v, ok := strings.Cut(line, "="); ok {
			m[k] = v
		}
	}
	return m
}

// TestGrok_CallRunsWithEmptyHome proves the isolation reaches a real spawn: the CLI starts with an empty
// HOME that is not the real one, GROK_HOME at the real ~/.grok, and the directory is gone after Invoke.
func TestGrok_CallRunsWithEmptyHome(t *testing.T) {
	unsetForTest(t, "GROK_HOME")
	realHome, err := os.UserHomeDir()
	if err != nil {
		t.Skipf("no home directory: %v", err)
	}
	rec := grokRecipe()
	rec.Detect = "definitely-not-on-path-xyz"
	res, err := New(rec, fakeBin(t, homeReport), time.Minute).Invoke(context.Background(),
		modelcall.Call{Model: "grok-4.7", Prompt: "p"})
	if err != nil && res.ExitCode != 0 {
		t.Fatalf("invoke: exit %d, %v", res.ExitCode, err)
	}
	r := parseReport(string(res.Stdout))
	if r["HOME"] == "" || r["HOME"] == realHome || !strings.HasPrefix(filepath.Base(r["HOME"]), "modelcall-home-") {
		t.Fatalf("spawned HOME = %q, want a modelcall-home-* temporary directory (real home %q)", r["HOME"], realHome)
	}
	if r["HOMEFILES"] != "0" {
		t.Errorf("the spawned HOME held %s entries, want 0", r["HOMEFILES"])
	}
	if r["GROK_HOME"] != filepath.Join(realHome, ".grok") {
		t.Errorf("spawned GROK_HOME = %q, want %q", r["GROK_HOME"], filepath.Join(realHome, ".grok"))
	}
	if _, err := os.Stat(r["HOME"]); !os.IsNotExist(err) {
		t.Errorf("the temporary home %q must be removed when the call returns, stat err %v", r["HOME"], err)
	}
}

// TestGrok_FailedCallRemovesHome: a call whose CLI exits non-zero still ran under the empty home and
// still removes it.
func TestGrok_FailedCallRemovesHome(t *testing.T) {
	rec := grokRecipe()
	rec.Detect = "definitely-not-on-path-xyz"
	res, _ := New(rec, fakeBin(t, homeReport+"; exit 3"), time.Minute).Invoke(context.Background(),
		modelcall.Call{Model: "grok-4.7", Prompt: "p"})
	if res.ExitCode != 3 {
		t.Fatalf("exit = %d, want 3", res.ExitCode)
	}
	home := parseReport(string(res.Stdout))["HOME"]
	if !strings.HasPrefix(filepath.Base(home), "modelcall-home-") {
		t.Fatalf("spawned HOME = %q, want a modelcall-home-* directory", home)
	}
	if _, err := os.Stat(home); !os.IsNotExist(err) {
		t.Errorf("the temporary home %q must be removed after a failed call, stat err %v", home, err)
	}
}

// TestGrok_ListingRunsWithEmptyHome: `grok models` (ListModels) spawns under the empty home too, with
// GROK_HOME at the real ~/.grok, and the directory is gone afterwards.
func TestGrok_ListingRunsWithEmptyHome(t *testing.T) {
	unsetForTest(t, "GROK_HOME")
	realHome, err := os.UserHomeDir()
	if err != nil {
		t.Skipf("no home directory: %v", err)
	}
	rec := grokRecipe()
	rec.Detect = "definitely-not-on-path-xyz"
	// The fake records its environment in a file, so a path with spaces is read whole.
	report := filepath.Join(t.TempDir(), "env.txt")
	script := `printf '%s\n%s\n' "$HOME" "$GROK_HOME" > '` + report + `'; printf 'Available models:\n- grok-4.7\n'`
	models, err := New(rec, fakeBin(t, script), time.Minute).ListModels(context.Background())
	if err != nil || len(models) != 1 {
		t.Fatalf("ListModels = %v, %v; want one model", models, err)
	}
	b, err := os.ReadFile(report)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimRight(string(b), "\n"), "\n")
	if len(lines) != 2 {
		t.Fatalf("env report = %q, want two lines", b)
	}
	home, grokHome := lines[0], lines[1]
	if home == realHome || !strings.HasPrefix(filepath.Base(home), "modelcall-home-") {
		t.Errorf("listing ran with HOME %q, want a modelcall-home-* directory", home)
	}
	if grokHome != filepath.Join(realHome, ".grok") {
		t.Errorf("listing ran with GROK_HOME %q, want %q", grokHome, filepath.Join(realHome, ".grok"))
	}
	if _, err := os.Stat(home); !os.IsNotExist(err) {
		t.Errorf("the listing's temporary home %q must be removed, stat err %v", home, err)
	}
}

// TestGrok_ProbeRunsWithEmptyHome: the probe spawns grok under the same empty home as a call.
func TestGrok_ProbeRunsWithEmptyHome(t *testing.T) {
	realHome, _ := os.UserHomeDir()
	rec := grokRecipe()
	rec.Detect = "definitely-not-on-path-xyz"
	pr := New(rec, fakeBin(t, `echo "$HOME"`), time.Minute).Probe(context.Background())
	got := strings.TrimPrefix(pr.Detail, "probe ok: ")
	if !pr.OK || got == realHome || !strings.HasPrefix(filepath.Base(got), "modelcall-home-") {
		t.Fatalf("probe ran with HOME %q (ok=%v), want a modelcall-home-* directory", got, pr.OK)
	}
	if _, err := os.Stat(got); !os.IsNotExist(err) {
		t.Errorf("the probe's temporary home %q must be removed, stat err %v", got, err)
	}
}

// lockHome is a fake grok prefix that records its HOME in report and leaves a read-only directory
// holding a file inside it, so removing the temporary home fails (on Unix, for a non-root user).
func lockHome(report string) string {
	return `printf '%s\n' "$HOME" > '` + report + `'; mkdir "$HOME/locked"; : > "$HOME/locked/f"; chmod 0555 "$HOME/locked"; `
}

// unlockHome restores write permission on the home the fake locked and removes it.
func unlockHome(t *testing.T, report string) {
	t.Helper()
	b, err := os.ReadFile(report)
	if err != nil {
		return
	}
	home := strings.TrimSpace(string(b))
	if !strings.HasPrefix(filepath.Base(home), "modelcall-home-") {
		t.Errorf("recorded HOME %q is not a modelcall-home-* directory", home)
		return
	}
	_ = os.Chmod(filepath.Join(home, "locked"), 0o700)
	if err := os.RemoveAll(home); err != nil {
		t.Errorf("cleanup of %q: %v", home, err)
	}
}

// TestGrok_HomeRemovalFailureIsReported: a temporary home that cannot be removed is reported on each
// API's channel: the call's Stderr, the probe's Detail and the listing's error.
func TestGrok_HomeRemovalFailureIsReported(t *testing.T) {
	if runtime.GOOS == "windows" || os.Geteuid() == 0 {
		t.Skip("needs Unix permissions that bind the current user")
	}
	const want = "could not remove the temporary home directory"
	rec := grokRecipe()
	rec.Detect = "definitely-not-on-path-xyz"
	newReport := func(t *testing.T) string {
		report := filepath.Join(t.TempDir(), "home.txt")
		t.Cleanup(func() { unlockHome(t, report) })
		return report
	}

	t.Run("call", func(t *testing.T) {
		report := newReport(t)
		res, _ := New(rec, fakeBin(t, lockHome(report)+`echo '{}'`), time.Minute).Invoke(context.Background(),
			modelcall.Call{Model: "grok-4.7", Prompt: "p"})
		if !strings.Contains(string(res.Stderr), want) {
			t.Errorf("call Stderr = %q, want it to report %q", res.Stderr, want)
		}
	})
	t.Run("probe", func(t *testing.T) {
		report := newReport(t)
		pr := New(rec, fakeBin(t, lockHome(report)+`echo grok 2.0.15`), time.Minute).Probe(context.Background())
		if !strings.Contains(pr.Detail, want) {
			t.Errorf("probe Detail = %q, want it to report %q", pr.Detail, want)
		}
	})
	// A deep probe reports it whatever its verdict: an answered probe and a failed one.
	envelope, err := filepath.Abs(filepath.Join("testdata", "grok", "real-cursor-envelope-4-7", "stdout.txt"))
	if err != nil {
		t.Fatal(err)
	}
	for name, script := range map[string]string{"answered": `cat '` + envelope + `'`, "failed": `echo 'Error: boom' >&2; exit 1`} {
		t.Run("deep probe "+name, func(t *testing.T) {
			report := newReport(t)
			pr := New(rec, fakeBin(t, lockHome(report)+script), time.Minute).ProbeDeep(context.Background(),
				modelcall.DeepProbeSpec{Model: "grok-4.7"})
			if (name == "answered") != pr.OK || !strings.Contains(pr.Detail, want) {
				t.Errorf("deep probe OK=%v Detail = %q, want it to report %q", pr.OK, pr.Detail, want)
			}
		})
	}
	t.Run("listing", func(t *testing.T) {
		report := newReport(t)
		_, err := New(rec, fakeBin(t, lockHome(report)+`printf 'Available models:\n- grok-4.7\n'`), time.Minute).ListModels(context.Background())
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("listing error = %v, want it to report %q", err, want)
		}
	})
}
