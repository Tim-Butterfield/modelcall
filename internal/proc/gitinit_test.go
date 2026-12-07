package proc

import (
	"slices"
	"testing"
)

func TestCleanGitEnv_KeepsBasicsDropsGitControl(t *testing.T) {
	env := []string{"PATH=/bin", "GIT_DIR=/x", "GIT_CONFIG_COUNT=1", "HOME=/h", "XDG_CONFIG_HOME=/c", "TMPDIR=/t"}
	if got := cleanGitEnv(env, false); !slices.Equal(got, []string{"PATH=/bin", "TMPDIR=/t"}) {
		t.Errorf("cleanGitEnv = %v", got)
	}
}

// Windows spells PATH as Path, and variable names there are case-insensitive, so a case-sensitive
// match would drop the search path and git would not be found.
func TestCleanGitEnv_FoldsCaseOnWindows(t *testing.T) {
	env := []string{`Path=C:\Windows`, `SystemRoot=C:\Windows`, `Temp=C:\t`, `Git_Dir=C:\x`, `Home=C:\h`, `=C:=C:\`}
	got := cleanGitEnv(env, true)
	if want := []string{`Path=C:\Windows`, `SystemRoot=C:\Windows`, `Temp=C:\t`}; !slices.Equal(got, want) {
		t.Errorf("cleanGitEnv(fold) = %v, want %v", got, want)
	}
	// Elsewhere names are case-sensitive: "Path" is not PATH.
	if got := cleanGitEnv([]string{"Path=/bin"}, false); len(got) != 0 {
		t.Errorf("case-sensitive cleanGitEnv kept %v", got)
	}
}
