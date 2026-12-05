// Package proc holds the process helpers the built-in adapters share: the spawned-process environment,
// the per-call private working directory, and a git initializer for throwaway directories.
package proc

import (
	"os"
	"runtime"
	"slices"
	"sort"
	"strings"
)

// HardenedEnv returns the environment for a spawned executor: the inherited environment, which carries
// its authentication, plus NO_UPDATE_NOTIFIER=1 appended last so it takes precedence. CI=1 is not set
// here because some CLIs change their output under it; recipes enable it individually.
func HardenedEnv() []string {
	return append(os.Environ(), "NO_UPDATE_NOTIFIER=1")
}

// HardenedEnvWith returns HardenedEnv without the inherited variables unset names, then with one `K=V`
// entry per override appended in sorted key order, so each override takes precedence while inherited
// authentication variables are kept. An unset entry ending in "*" removes every variable with that
// prefix. Names compare exactly, except on Windows, where they compare case-insensitively.
func HardenedEnvWith(overrides map[string]string, unset ...string) []string {
	env := HardenedEnv()
	if len(unset) > 0 {
		env = slices.DeleteFunc(env, func(kv string) bool {
			name, _, _ := strings.Cut(kv, "=")
			return unsetMatch(name, unset)
		})
	}
	if len(overrides) == 0 {
		return env
	}
	keys := make([]string, 0, len(overrides))
	for k := range overrides {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		env = append(env, k+"="+overrides[k])
	}
	return env
}

// unsetMatch reports whether the variable name is listed in unset, by exact name or "*" prefix.
func unsetMatch(name string, unset []string) bool {
	fold := runtime.GOOS == "windows"
	for _, u := range unset {
		pattern, prefix := strings.CutSuffix(u, "*")
		n := name
		if fold {
			n, pattern = strings.ToUpper(n), strings.ToUpper(pattern)
		}
		if (prefix && strings.HasPrefix(n, pattern)) || (!prefix && n == pattern) {
			return true
		}
	}
	return false
}

// WorkDir returns the directory a call runs in. A non-empty dir is the caller's and is returned with a
// no-op cleanup. An empty dir yields a fresh private temporary directory and a cleanup that removes
// it, so an executor never inherits the caller's working directory.
func WorkDir(dir string) (string, func(), error) {
	if dir != "" {
		return dir, func() {}, nil
	}
	tmp, err := os.MkdirTemp("", "modelcall-")
	if err != nil {
		return "", func() {}, err
	}
	return tmp, func() { _ = os.RemoveAll(tmp) }, nil
}
