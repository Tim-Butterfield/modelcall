package acpagent

import (
	"context"
	"fmt"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/Tim-Butterfield/modelcall"
	"github.com/Tim-Butterfield/modelcall/internal/proc"
)

// candidateArgSets are the ACP-server launch shapes tried blindly during validation, most-common first.
// A CLI with no standardized invocation is discovered by trying these against a real handshake. Only
// option-shaped arguments are tried blindly: a bare `acp` could be taken as a positional prompt by a
// CLI that has no such subcommand, so it is tried only when `--help` advertises it.
var candidateArgSets = [][]string{{"--acp"}, {"--acp", "--stdio"}}

// acpSubcommandRe matches a bare `acp` token in --help output (a likely subcommand) when no `--acp`
// flag is present.
var acpSubcommandRe = regexp.MustCompile(`(?m)(^|\s)acp(\s|$)`)

// Validation is the result of validating a binary as an ACP adapter: the Args that worked, the Model the
// handshake reported (may be empty), a suggested Title, and OK/Detail.
type Validation struct {
	Args   []string // launch args that started the ACP server
	Model  string   // model the handshake reported, or ""
	Title  string   // suggested display title
	OK     bool     // the binary completed the ACP handshake
	Detail string   // human-readable outcome
}

// DetectACPArgs runs `<bin> --help` and scans its output for the flag that starts the CLI's ACP server
// over stdio. It is only an ordering hint and returns nil when it cannot tell; ValidateCandidate always
// verifies with a real handshake.
func DetectACPArgs(ctx context.Context, bin string) []string {
	l := strings.ToLower(runHelp(ctx, bin))
	switch {
	case strings.Contains(l, "--acp") && strings.Contains(l, "--stdio"):
		return []string{"--acp", "--stdio"}
	case strings.Contains(l, "--acp"):
		return []string{"--acp"}
	case acpSubcommandRe.MatchString(l):
		return []string{"acp"}
	}
	return nil
}

// helpTimeout bounds a `--help` probe when the caller supplied no deadline of its own.
const helpTimeout = 5 * time.Second

// helpCapture bounds the `--help` output kept for scanning.
const helpCapture = 256 << 10

// runHelp captures `<bin> --help` (stdout and stderr, hardened environment), ignoring the exit code,
// since many CLIs print help to stderr or exit non-zero. It is bounded in output (helpCapture), in
// time, and in process lifetime: the CLI runs in its own process group, which is signalled on the
// deadline, and output pipes a descendant keeps open are abandoned after a short delay. A caller's
// deadline is respected; helpTimeout applies only without one, because output cut off by a timeout
// would read as "no ACP flag".
func runHelp(ctx context.Context, bin string) string {
	if _, hasDeadline := ctx.Deadline(); !hasDeadline {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, helpTimeout)
		defer cancel()
	}
	// Resolve bin before the directory changes, so a relative path names the binary the caller meant.
	if p, err := exec.LookPath(bin); err == nil {
		if abs, aerr := filepath.Abs(p); aerr == nil {
			bin = abs
		}
	}
	dir, cleanup, err := proc.WorkDir("")
	if err != nil {
		return ""
	}
	defer cleanup()
	out := &cappedBuffer{max: helpCapture}
	cmd := exec.CommandContext(ctx, bin, "--help")
	cmd.Env = proc.HardenedEnv()
	cmd.Dir = dir // a fresh private directory: never the caller's, never a shared temp directory
	cmd.Stdout, cmd.Stderr = out, out
	cmd.SysProcAttr = sysProcAttr()
	cmd.Cancel = func() error { return forceKillProcessGroup(cmd.Process) }
	cmd.WaitDelay = 2 * time.Second
	_ = cmd.Run()
	return string(out.Bytes())
}

// ValidateCandidate points the generic ACP driver at a candidate binary and finds the args that start
// its ACP server: it tries argsHint, then the `--help`-detected shape, then the candidate set, until a
// full `initialize` + `session/new` handshake succeeds. On success it returns the winning Args and the
// model the session reports as current (its model config option, else the legacy `currentModelId`),
// with any "[...]" parameters removed. The `--help` scan runs only when argsHint is empty or fails.
//
// It launches the real CLI, with each guessed argument set, in a fresh private directory with the
// JSON-RPC handshake on stdin, bounded by the startup watchdog, so a CLI blocked on login/folder-trust
// surfaces as an error rather than hanging. No ACP prompt is sent, but a CLI that does not speak ACP
// interprets the guessed arguments its own way; validate only binaries you intend to run.
func ValidateCandidate(ctx context.Context, bin string, argsHint []string) Validation {
	var lastErr error
	tried := map[string]bool{}
	try := func(args []string) (Validation, bool) {
		k := strings.Join(args, " ")
		if len(args) == 0 || tried[k] {
			return Validation{}, false
		}
		tried[k] = true
		a := &Adapter{
			Recipe:         Recipe{Name: "acp-probe", Detect: filepath.Base(bin), ACPArgs: args},
			Path:           bin,
			Timeout:        60 * time.Second,
			StartupTimeout: 20 * time.Second,
		}
		m, err := a.probeModel(ctx)
		if err != nil {
			lastErr = err
			return Validation{}, false
		}
		return Validation{Args: args, Model: m, Title: suggestTitle(bin), OK: true}, true
	}
	// Try order: the hint, then the --help-detected shape (computed only if the hint failed), then the
	// blind candidate set.
	if v, ok := try(argsHint); ok {
		return v
	}
	if v, ok := try(DetectACPArgs(ctx, bin)); ok {
		return v
	}
	for _, c := range candidateArgSets {
		if v, ok := try(c); ok {
			return v
		}
	}
	detail := "no ACP server responded to any known launch flag"
	if lastErr != nil {
		detail = lastErr.Error()
	}
	return Validation{Title: suggestTitle(bin), Detail: detail}
}

// probeModel opens an ACP session (initialize → session/new) against a throwaway workspace and returns
// the session's active model, then shuts the child down. No prompt is sent: no session/prompt request,
// so no model call through ACP.
func (a *Adapter) probeModel(ctx context.Context) (string, error) {
	bin, err := a.resolveBinary()
	if err != nil {
		return "", err
	}
	pctx, cancel := context.WithTimeout(ctx, a.timeout())
	defer cancel()
	cwd, cleanup, err := proc.WorkDir("")
	if err != nil {
		return "", err
	}
	defer cleanup()
	s, _, err := a.openSession(pctx, bin, cwd, maxCapture)
	if err != nil {
		return "", err
	}
	defer s.Close()
	m, _ := s.sn.currentModel()
	return stripParams(m), nil
}

// DiscoveryMechanism implements modelcall.Lister: models come from the model config option a session
// advertises in its `session/new` result, or the legacy `availableModels` list. Kind "acp" marks a
// live handshake rather than an offline catalog.
func (a *Adapter) DiscoveryMechanism() (command, kind string) {
	return "ACP session/new model options", "acp"
}

// ListModels implements modelcall.Lister by opening a session against a throwaway workspace and reading the
// models it advertises; no prompt is sent. An empty list is an error: the caller must then name a
// model itself.
func (a *Adapter) ListModels(ctx context.Context) ([]modelcall.DiscoveredModel, error) {
	models, err := a.probeModels(ctx)
	if err != nil {
		return nil, err
	}
	if len(models) == 0 {
		return nil, fmt.Errorf("the ACP session advertised no selectable models; name a model ID explicitly")
	}
	return models, nil
}

// probeModels opens an ACP session, requests the read-only mode Invoke requests, and returns the models
// the session then advertises, then shuts the child down. No prompt is sent. Each value is reported by its base slug (without a trailing "[...]" or "(...)"
// parameter suffix) when that base names exactly one offered value, and in full otherwise, so every
// returned Arg selects exactly one value when passed back to Invoke.
func (a *Adapter) probeModels(ctx context.Context) ([]modelcall.DiscoveredModel, error) {
	bin, err := a.resolveBinary()
	if err != nil {
		return nil, err
	}
	pctx, cancel := context.WithTimeout(ctx, a.timeout())
	defer cancel()
	cwd, cleanup, err := proc.WorkDir("")
	if err != nil {
		return nil, err
	}
	defer cleanup()
	s, _, err := a.openSession(pctx, bin, cwd, maxCapture)
	if err != nil {
		return nil, err
	}
	defer s.Close()
	// The same read-only mode Invoke requests is requested first, so the models listed are the ones a
	// call will be offered when the choice depends on the mode.
	sn := a.requestReadOnlyMode(s.cl, s.sn)
	// The model config option is preferred; the legacy availableModels list is the fallback.
	var values []string
	if o := modelOption(sn.ConfigOptions); o != nil {
		values = o.values()
	} else {
		for _, mdl := range sn.Models.AvailableModels {
			values = append(values, mdl.ModelID)
		}
	}
	return discoveredArgs(values), nil
}

// discoveredArgs turns offered values into discovery arguments, de-duplicated in offer order: the base
// slug when matchValue selects exactly that value from it, the full value otherwise. Every argument
// therefore round-trips through selection to the value it was made from.
func discoveredArgs(values []string) []modelcall.DiscoveredModel {
	var out []modelcall.DiscoveredModel
	seen := map[string]bool{}
	for _, v := range values {
		arg := strings.TrimSpace(v)
		if base := stripParams(v); base != "" {
			if pick, _ := matchValue(values, base); pick == v {
				arg = base
			}
		}
		if arg == "" || seen[strings.ToLower(arg)] {
			continue
		}
		seen[strings.ToLower(arg)] = true
		out = append(out, modelcall.DiscoveredModel{Arg: arg})
	}
	return out
}

// suggestTitle proposes the "ACP: <CLI name>" display title from the binary basename (editable by the
// user). The detected model is returned separately (Validation.Model) for display.
func suggestTitle(bin string) string {
	base := strings.TrimSuffix(filepath.Base(bin), ".exe")
	if base == "" {
		return "ACP: CLI"
	}
	return "ACP: " + strings.ToUpper(base[:1]) + base[1:]
}
