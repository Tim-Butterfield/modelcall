// Package shell is the command-exec model adapter: it runs a provider CLI according to a Recipe
// (binary lookup, model-selector rendering, argv construction, timeout and cancellation, output
// capture, identity evidence) and judges every completed call with modelcall.Finish. Recipes returns
// the built-in recipe for each supported CLI.
//
// Where a CLI offers a read-only, sandbox or plan mode, its recipe requests it on the command line.
// The CLI honors that request; this package does not enforce it, so a caller that needs a guarantee
// runs the call in a directory it can afford to have modified.
package shell

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"time"

	"github.com/Tim-Butterfield/modelcall"
	"github.com/Tim-Butterfield/modelcall/internal/clihint"
	"github.com/Tim-Butterfield/modelcall/internal/finish"
	"github.com/Tim-Butterfield/modelcall/internal/proc"
)

// Recipe describes how to drive one CLI.
type Recipe struct {
	Name   string // adapter name, e.g. "codex-cli"
	Detect string // binary name for PATH lookup, e.g. "codex"
	// Egress is where this recipe's content goes; it lives on the recipe because the recipe names the
	// binary that receives the prompt. A zero Egress means the destination is unknown.
	Egress modelcall.Egress
	// Evidence is the kind of evidence ParseIdentity's candidates are. A recipe with no parser sets
	// modelcall.EvidenceNone, or modelcall.EvidenceAccepted when the CLI's acceptance of our selector is
	// all there is to record.
	Evidence modelcall.Evidence
	// evidenceFor, when set, decides a successful call's evidence from the parsed candidates, for a
	// channel that proves the served model on some routes only (grok-cli: the xAI API's `-build` serving
	// names prove it, a reply through Cursor-managed inference does not). It applies only when Evidence
	// is EvidenceProving and there are candidates, and its result is used only if it is weaker.
	evidenceFor func(cands []modelcall.Candidate) modelcall.Evidence
	// Source names the evidence channel for the record, such as "claude-code modelUsage".
	Source string
	// Normalize is the lossless normalization the judge applies to both the requested and the served
	// name under modelcall.MatchExact: syntax, or a documented equal-name alias (see
	// modelcall.Observation). Nil means none.
	Normalize func(string) string
	// Resolves is passed to the judge as modelcall.Observation.Resolves: it says when the served name
	// is the executor's own name for the requested one, such as the dated snapshot the Anthropic API
	// reports for an undated alias. It applies under modelcall.MatchExact only. Nil means none.
	Resolves func(requested, served string) bool
	// Env holds this recipe's environment overrides, appended to the inherited environment at spawn
	// time so they take precedence. Hints such as CI=1 are set per recipe because some CLIs change the
	// output identity parsing reads under them. Nil when nothing extra is needed.
	Env map[string]string
	// UnsetEnv names inherited variables removed from the CLI's environment before Env is applied, for
	// settings that would change where the prompt goes or what the CLI may do and that have no
	// documented "off" value. An entry ending in "*" removes every variable with that prefix.
	UnsetEnv []string
	// homeEnv, when set, runs the CLI with HOME (and USERPROFILE on Windows) set to a fresh private empty
	// directory, removed when the spawn returns, so nothing the CLI would find through the user's home
	// directory is loaded. It receives a lookup of the spawn's effective environment (inherited, less
	// UnsetEnv, plus Env) and returns the variables to add that point the CLI back at what it needs from
	// the real home, such as its own sign-in; they and the empty home are appended last, so they win. An
	// error refuses the spawn.
	homeEnv func(getenv func(name string) string) (map[string]string, error)
	// Select renders the selector the CLI receives from the call's Model and Effort. Nil means
	// c.Model unchanged. An error refuses the call before anything is spawned.
	Select func(c modelcall.Call) (string, error)
	// BuildArgs constructs the argv (excluding the binary) for a call, given the rendered selector.
	// c.WorkDir is the caller's value made absolute, empty when the caller supplied none. When
	// PromptOnStdin is set it must not include c.Prompt; the adapter delivers it separately.
	BuildArgs func(c modelcall.Call, selector string) []string
	// PromptOnStdin delivers the prompt on standard input instead of in argv. The OS bounds argv
	// size (on Linux, typically 128 KiB per argument), so a large prompt fails at exec time with
	// no output, and an argv element is visible to other users in the process list; standard input
	// is bounded only by memory. Every built-in recipe keeps the prompt out of argv.
	PromptOnStdin bool
	// stdinBody, when set with PromptOnStdin, encodes the prompt into what the CLI reads on stdin
	// (agy-cli reads one stream-json message). Nil sends the prompt as is.
	stdinBody func(prompt string) []byte
	// promptFileFlag, when set, delivers the prompt in a private temporary file: the adapter writes
	// the prompt there and appends the flag and the file's path to argv (devin-cli's --prompt-file).
	// The file is removed when the call returns.
	promptFileFlag string
	// answerInPayloadOnly marks a CLI whose raw stdout is never itself an answer (agy-cli's event
	// stream, grok-cli's JSON envelope, which is printed even for a cancelled or failed turn): the deep
	// probe then counts only a parsed payload as an answer.
	answerInPayloadOnly bool
	// ParseIdentity extracts served-model claims from the output. Nil, or no candidates, records no
	// served model: never the requested model, which would be our own argument echoed back.
	ParseIdentity func(stdout, stderr []byte, c modelcall.Call) []modelcall.Candidate
	// ParsePayload extracts the semantic content when the CLI wraps it in an envelope (e.g.
	// claude-code's `result` field). May be nil. Returns nil when there is nothing to unwrap.
	ParsePayload func(stdout, stderr []byte, c modelcall.Call) []byte
	// parseUsage, when set, reads the token counts and cost the CLI reported (see usage.go). It runs on
	// whatever output was captured, including a failed, timed-out or cancelled run's, and fills only what
	// it finds. Nil reports nothing.
	parseUsage func(stdout, stderr []byte) modelcall.Usage
	// parseFinish, when set, returns the stop reason the CLI reported, as it spells it (see
	// modelcall.FinishReason). It runs on whatever output was captured. Nil reports none.
	parseFinish func(stdout []byte) string
	// takesFast marks a recipe whose BuildArgs passes Call.Fast to the CLI. Any other recipe, including
	// every recipe defined outside this package, refuses a Fast call before anything is spawned.
	takesFast bool
	// Discovery is the optional model-listing mechanism (see Adapter.ListModels). Nil when the CLI documents
	// no non-interactive way to enumerate models.
	Discovery *Discovery
}

// Adapter runs a Recipe.
type Adapter struct {
	Recipe  Recipe        // the CLI the adapter runs
	Path    string        // configured binary path override ("" = look up Detect on PATH)
	Timeout time.Duration // per-call timeout (<=0 → default)
}

// defaultTimeout is the per-call timeout a Timeout <= 0 selects.
const defaultTimeout = 600 * time.Second

// timeout is the effective per-call timeout: Timeout, or defaultTimeout when it is <= 0.
func (a *Adapter) timeout() time.Duration {
	if a.Timeout > 0 {
		return a.Timeout
	}
	return defaultTimeout
}

// New builds a shell adapter.
func New(r Recipe, path string, timeout time.Duration) *Adapter {
	if timeout <= 0 {
		timeout = defaultTimeout
	}
	return &Adapter{Recipe: r, Path: path, Timeout: timeout}
}

// Registry builds one runnable adapter per known recipe, keyed by adapter name. paths[name] is an
// optional configured binary-path override for that adapter (absent or "" → look up the recipe's
// Detect name on PATH). A nil paths map is fine.
func Registry(paths map[string]string, timeout time.Duration) map[string]modelcall.Adapter {
	recipes := Recipes()
	reg := make(map[string]modelcall.Adapter, len(recipes))
	for name, r := range recipes {
		reg[name] = New(r, paths[name], timeout)
	}
	return reg
}

// Name returns the adapter's stable registry key (the recipe name, e.g. "claude-code").
func (a *Adapter) Name() string { return a.Recipe.Name }

// resolveBinary returns the binary to run. A configured Path is made absolute against the current
// directory, so the binary checked here is the one started from the call's own working directory.
func (a *Adapter) resolveBinary() (string, error) {
	if a.Path != "" {
		fi, err := os.Stat(a.Path)
		if err != nil {
			return "", fmt.Errorf("configured path %q not found", a.Path)
		}
		if fi.IsDir() {
			return "", fmt.Errorf("configured path %q is a directory, not a binary", a.Path)
		}
		if runtime.GOOS != "windows" && fi.Mode()&0o111 == 0 {
			return "", fmt.Errorf("configured path %q is not executable", a.Path)
		}
		abs, err := filepath.Abs(a.Path)
		if err != nil {
			return "", fmt.Errorf("configured path %q: %v", a.Path, err)
		}
		return abs, nil
	}
	bin, err := exec.LookPath(a.Recipe.Detect)
	if err != nil {
		return "", fmt.Errorf("binary %q not found on PATH; install it or set the adapter's binary path", a.Recipe.Detect)
	}
	return bin, nil
}

// DetectName is the binary name this adapter looks for on PATH (e.g. "claude" for the claude-code
// adapter), used to render repair hints.
func (a *Adapter) DetectName() string { return a.Recipe.Detect }

// Available reports whether the binary is present and the specific reason if not (configured path
// missing, a directory or not executable, or not found on PATH). It makes no model call.
// Authentication remains the CLI's own concern.
func (a *Adapter) Available() (bool, string) {
	bin, err := a.resolveBinary()
	if err != nil {
		return false, err.Error()
	}
	if a.Path != "" {
		return true, "found at configured path " + bin
	}
	return true, "found on PATH at " + bin
}

// Probe implements modelcall.Prober with a bounded `<bin> --version` run. It sends no prompt and
// answers no interactive prompt; a login or folder-trust signature, or a hang, is classified. Success
// proves only that the binary starts, not that a real call will succeed.
func (a *Adapter) Probe(ctx context.Context) (pr modelcall.ProbeResult) {
	bin, err := a.resolveBinary()
	if err != nil {
		return modelcall.ProbeResult{OK: false, Stage: "resolve", Detail: err.Error()}
	}
	dir, cleanupDir, derr := proc.WorkDir("")
	if derr != nil {
		return modelcall.ProbeResult{OK: false, Stage: "resolve", Detail: "private working directory: " + derr.Error()}
	}
	defer cleanupDir()
	pctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(pctx, bin, "--version")
	cmd.Dir = dir // containment: never the caller's directory
	// The same environment as a real call, so recipe-specific behavior shows up in the probe.
	env, cleanupHome, eerr := a.spawnEnv()
	if eerr != nil {
		return modelcall.ProbeResult{OK: false, Stage: "resolve", Detail: eerr.Error()}
	}
	defer func() {
		if cerr := cleanupHome(); cerr != nil {
			pr.Detail += "; could not remove the temporary home directory: " + cerr.Error()
		}
	}()
	cmd.Env = env
	// Separate bounded buffers for stdout/stderr — os/exec pumps them on distinct
	// goroutines, so a single shared buffer would data-race (and could OOM unbounded).
	stdout := &cappedBuffer{max: 64 << 10}
	stderr := &cappedBuffer{max: 64 << 10}
	cmd.Stdout, cmd.Stderr = stdout, stderr
	cmd.SysProcAttr = sysProcAttr()
	cmd.Cancel = func() error { return killProcessGroup(cmd.Process) }
	cmd.WaitDelay = 2 * time.Second
	runErr := cmd.Run()
	// No prompt was sent, so there is no echo to remove; the exit-status table and the watchdog status
	// apply as they do to a real call.
	f := clihint.Failure{Stderr: string(stderr.Bytes()), Stdout: string(stdout.Bytes()), Adapter: a.Recipe.Name}
	code, exited := exitStatus(cmd, runErr)
	switch {
	case pctx.Err() == context.DeadlineExceeded:
		f.ExitCode, f.TimedOut = modelcall.ExitCodeTimeout, true
	case exited:
		f.ExitCode = code
	}
	sig := clihint.ForFailure(f)
	if pctx.Err() == context.DeadlineExceeded {
		return modelcall.ProbeResult{OK: false, Stage: "version", Signal: sig, Detail: "probe timed out — the CLI may be waiting on native login or a folder-trust prompt; complete its own setup first"}
	}
	if !exited || code != 0 {
		return modelcall.ProbeResult{OK: false, Stage: "version", Signal: sig, Detail: fmt.Sprintf("probe failed: %v", runErr)}
	}
	text := string(stdout.Bytes())
	if strings.TrimSpace(text) == "" {
		text = string(stderr.Bytes()) // some CLIs print --version to stderr
	}
	line := strings.TrimSpace(text)
	if i := strings.IndexByte(line, '\n'); i >= 0 {
		line = line[:i]
	}
	return modelcall.ProbeResult{OK: true, Stage: "version", Detail: "probe ok: " + line}
}

var _ modelcall.Prober = (*Adapter)(nil)

// promptReachesArgv reports whether this recipe hands the prompt to the CLI as an argv element: it
// does unless the prompt goes on stdin or in a prompt file, under the BuildArgs contract.
func (r Recipe) promptReachesArgv() bool { return !r.PromptOnStdin && r.promptFileFlag == "" }

// writePromptFile writes prompt to a file in a fresh temporary directory and returns its absolute path
// and a cleanup that removes the directory. On Unix the directory is mode 0700 and the file 0600, so
// only this user can read them. On Windows those modes do not set an access list: the files are as
// private as the temporary directory they inherit from, which by default is the user's own %TEMP%.
// The path is absolute because the CLI runs in another directory and resolves it from there.
func writePromptFile(prompt string) (string, func() error, error) {
	dir, err := os.MkdirTemp("", "modelcall-prompt-")
	if err != nil {
		return "", func() error { return nil }, err
	}
	if abs, aerr := filepath.Abs(dir); aerr == nil {
		dir = abs
	} else {
		_ = os.RemoveAll(dir)
		return "", func() error { return nil }, aerr
	}
	cleanup := func() error { return removeAllRetry(dir) }
	path := filepath.Join(dir, "prompt.txt")
	if err := os.WriteFile(path, []byte(prompt), 0o600); err != nil {
		if cerr := cleanup(); cerr != nil {
			err = errors.Join(err, cerr)
		}
		return "", func() error { return nil }, err
	}
	return path, cleanup, nil
}

// spawnEnv returns the environment for one spawn of the recipe's CLI and a cleanup to run when the
// spawn returns: the inherited environment, hardened hints and the recipe's Env, which win. For a
// recipe with homeEnv it also creates a fresh private empty directory and sets HOME, and USERPROFILE
// on Windows, to it; those and homeEnv's variables are appended after everything else, and os/exec
// keeps the last value of a duplicated name (case-insensitively on Windows), so they win. The cleanup
// removes the directory.
func (a *Adapter) spawnEnv() ([]string, func() error, error) {
	noop := func() error { return nil }
	env := proc.HardenedEnvWith(a.Recipe.Env, a.Recipe.UnsetEnv...)
	if a.Recipe.homeEnv == nil {
		return env, noop, nil
	}
	extra, err := a.Recipe.homeEnv(func(name string) string { return lastEnvValue(env, name) })
	if err != nil {
		return nil, noop, err
	}
	home, err := os.MkdirTemp("", "modelcall-home-")
	if err != nil {
		return nil, noop, fmt.Errorf("temporary home directory: %w", err)
	}
	if abs, aerr := filepath.Abs(home); aerr == nil {
		home = abs
	} else {
		err := fmt.Errorf("temporary home directory: %w", aerr)
		if rerr := os.RemoveAll(home); rerr != nil {
			err = errors.Join(err, fmt.Errorf("could not remove the temporary home directory: %w", rerr))
		}
		return nil, noop, err
	}
	for _, k := range slices.Sorted(maps.Keys(extra)) {
		env = append(env, k+"="+extra[k])
	}
	env = append(env, "HOME="+home)
	if runtime.GOOS == "windows" {
		env = append(env, "USERPROFILE="+home)
	}
	return env, func() error { return removeAllRetry(home) }, nil
}

// lastEnvValue returns the value os/exec would give name from env: the last entry for it, matched
// case-insensitively on Windows, or "" when there is none.
func lastEnvValue(env []string, name string) string {
	val := ""
	for _, kv := range env {
		k, v, ok := strings.Cut(kv, "=")
		if ok && (k == name || (runtime.GOOS == "windows" && strings.EqualFold(k, name))) {
			val = v
		}
	}
	return val
}

// removeAllRetry removes dir, retrying briefly: on Windows a file still open in an exiting process
// cannot be deleted at once.
func removeAllRetry(dir string) error {
	var err error
	for i := range 5 {
		if err = os.RemoveAll(dir); err == nil {
			return nil
		}
		time.Sleep(time.Duration(50<<i) * time.Millisecond)
	}
	return err
}

// checkPromptNotOptionLike refuses, before anything is spawned, a prompt that an argv-passing CLI
// would parse as an option. A prompt passed as a positional argument or option value reaches the
// CLI's flag parser, so a leading `-` yields a usage error that looks like an ordinary non-zero exit.
// Checking at the adapter reports one clear cause instead. Recipes that use stdin are unaffected.
func checkPromptNotOptionLike(r Recipe, prompt string) error {
	if !r.promptReachesArgv() || !strings.HasPrefix(prompt, "-") {
		return nil
	}
	return fmt.Errorf("%s: refusing to call: this recipe passes the prompt as an argv element, and a "+
		"prompt beginning with '-' is parsed by the CLI as an option rather than as the prompt — the "+
		"call would produce a usage error, not an answer. Fix the prompt's first character (a letter "+
		"or '=' is safe), or give this recipe PromptOnStdin. Prompt head: %.80q", r.Name, prompt)
}

// selector renders the CLI's model selector for c.
func (r Recipe) selector(c modelcall.Call) (string, error) {
	if r.Select == nil {
		return c.Model, nil
	}
	return r.Select(c)
}

// Invoke runs the CLI under a timeout in the call's WorkDir (a fresh private temporary directory when
// the caller supplied none), captures output, and judges the identity with modelcall.Finish. A
// non-zero exit is reported via Result.ExitCode with a nil error so the caller classifies it; a
// timeout returns modelcall.ExitCodeTimeout and an error wrapping context.DeadlineExceeded; a
// cancellation returns modelcall.ExitCodeCanceled and context.Canceled; a missing binary returns
// modelcall.ExitCodeNotFound; a call refused before spawning returns modelcall.ExitCodeRefused (or
// ExitCodeNotFound) and an error, and spawns
// nothing; that includes a Fast call to a recipe with no fast setting (only claude-code and codex-cli
// have one). Every valid call's Result carries a judged Identity: one that failed or was refused records
// the request with StatusUnknown. A failed run of a recipe whose evidence is acceptance records no
// evidence.
func (a *Adapter) Invoke(ctx context.Context, c modelcall.Call) (res modelcall.Result, err error) {
	// Optional per-invocation diagnostic (opt-in via modelcall.WithDebug), emitted on every return
	// path, including a call refused before spawning (bin and argv are then empty).
	var bin string
	var argv []string
	start := time.Now()
	if w := modelcall.DebugWriter(ctx); w != nil {
		defer func() { emitDebug(w, a.Recipe.Name, bin, argv, res, err, time.Since(start)) }()
	}
	if verr := c.Validate(); verr != nil {
		return modelcall.Result{ExitCode: modelcall.ExitCodeRefused, Stderr: []byte(verr.Error())}, verr
	}
	if a.Recipe.BuildArgs == nil {
		e := fmt.Errorf("shell recipe %q has no BuildArgs: refusing to call", a.Recipe.Name)
		return unjudged(c, "", modelcall.Result{ExitCode: modelcall.ExitCodeRefused, Stderr: []byte(e.Error())}), e
	}
	if c.Fast && !a.Recipe.takesFast {
		e := fmt.Errorf("%s: refusing to call: fast mode was requested but this CLI has no fast setting the recipe can pass, so the call would run at normal speed", a.Recipe.Name)
		return unjudged(c, "", modelcall.Result{ExitCode: modelcall.ExitCodeRefused, Stderr: []byte(e.Error())}), e
	}
	sel, serr := a.Recipe.selector(c)
	if serr != nil {
		e := fmt.Errorf("%s: refusing to call: %w", a.Recipe.Name, serr)
		return unjudged(c, "", modelcall.Result{ExitCode: modelcall.ExitCodeRefused, Stderr: []byte(e.Error())}), e
	}
	// The selector and the effort always reach argv, as a positional argument or an option value, so
	// one beginning with '-' could be parsed as an option.
	for _, v := range [...]struct{ what, val string }{{"model selector", sel}, {"effort", c.Effort}} {
		if strings.HasPrefix(strings.TrimSpace(v.val), "-") {
			e := fmt.Errorf("%s: refusing to call: the %s %q begins with '-', which the CLI would parse as an option", a.Recipe.Name, v.what, v.val)
			return unjudged(c, sel, modelcall.Result{ExitCode: modelcall.ExitCodeRefused, Stderr: []byte(e.Error())}), e
		}
	}
	// An option-like prompt is refused before resolving a binary (see checkPromptNotOptionLike).
	if perr := checkPromptNotOptionLike(a.Recipe, c.Prompt); perr != nil {
		return unjudged(c, sel, modelcall.Result{ExitCode: modelcall.ExitCodeRefused, Stderr: []byte(perr.Error())}), perr
	}
	bin, berr := a.resolveBinary()
	if berr != nil {
		return unjudged(c, sel, modelcall.Result{ExitCode: modelcall.ExitCodeNotFound, Stderr: []byte(berr.Error())}), berr
	}
	// A caller's WorkDir is made absolute, so the directory the CLI runs in and any directory argument
	// the recipe renders from it (such as claude's --add-dir) name the same place.
	run := c
	if run.WorkDir != "" {
		abs, aerr := filepath.Abs(run.WorkDir)
		if aerr != nil {
			e := fmt.Errorf("%s: working directory %q: %w", a.Recipe.Name, run.WorkDir, aerr)
			return unjudged(c, sel, modelcall.Result{ExitCode: 1, Stderr: []byte(e.Error())}), e
		}
		run.WorkDir = abs
	}
	dir, cleanupDir, derr := proc.WorkDir(run.WorkDir)
	if derr != nil {
		e := fmt.Errorf("%s: private working directory: %w", a.Recipe.Name, derr)
		return unjudged(c, sel, modelcall.Result{ExitCode: 1, Stderr: []byte(e.Error())}), e
	}
	defer cleanupDir()

	// Derive from the caller's context so a run-level cancel also stops the CLI.
	parent := ctx
	ctx, cancel := context.WithTimeout(ctx, a.timeout())
	defer cancel()

	argv = a.Recipe.BuildArgs(run, sel)
	if a.Recipe.promptFileFlag != "" {
		path, cleanupPrompt, perr := writePromptFile(c.Prompt)
		if perr != nil {
			e := fmt.Errorf("%s: prompt file: %w", a.Recipe.Name, perr)
			return unjudged(c, sel, modelcall.Result{ExitCode: 1, Stderr: []byte(e.Error())}), e
		}
		// A prompt file that cannot be removed is reported, since it holds the prompt.
		defer func() {
			if cerr := cleanupPrompt(); cerr != nil {
				res.Stderr = append(res.Stderr, fmt.Sprintf("\n%s: could not remove the prompt file %s: %v\n", a.Recipe.Name, path, cerr)...)
			}
		}()
		argv = append(argv, a.Recipe.promptFileFlag, path)
	}
	cmd := exec.CommandContext(ctx, bin, argv...)
	cmd.Dir = dir // containment: never the process cwd
	// Inherited environment less UnsetEnv, hardened hints and this recipe's Env, then, for a recipe with
	// homeEnv, its variables and the empty HOME (USERPROFILE on Windows), which take precedence.
	env, cleanupHome, eerr := a.spawnEnv()
	if eerr != nil {
		e := fmt.Errorf("%s: %w", a.Recipe.Name, eerr)
		return unjudged(c, sel, modelcall.Result{ExitCode: 1, Stderr: []byte(e.Error())}), e
	}
	defer func() {
		if cerr := cleanupHome(); cerr != nil {
			res.Stderr = append(res.Stderr, fmt.Sprintf("\n%s: could not remove the temporary home directory: %v\n", a.Recipe.Name, cerr)...)
		}
	}()
	cmd.Env = env
	if a.Recipe.PromptOnStdin {
		if a.Recipe.stdinBody != nil {
			cmd.Stdin = bytes.NewReader(a.Recipe.stdinBody(c.Prompt))
		} else {
			cmd.Stdin = strings.NewReader(c.Prompt)
		}
	}
	stdout := &cappedBuffer{max: maxCapture}
	stderr := &cappedBuffer{max: maxCapture}
	cmd.Stdout, cmd.Stderr = stdout, stderr
	// Run the CLI in its own process group and, on timeout/cancel, signal the group (best-effort)
	// then force-kill the child after a short grace period.
	cmd.SysProcAttr = sysProcAttr()
	cmd.Cancel = func() error { return killProcessGroup(cmd.Process) }
	cmd.WaitDelay = 5 * time.Second

	runErr := cmd.Run()
	res = modelcall.Result{Stdout: stdout.Bytes(), Stderr: stderr.Bytes()}
	for _, s := range [...]struct {
		name string
		buf  *cappedBuffer
	}{{"stdout", stdout}, {"stderr", stderr}} {
		if s.buf.truncated {
			res.Stderr = append(res.Stderr, fmt.Sprintf("\n%s: %s truncated at %d bytes\n", a.Recipe.Name, s.name, maxCapture)...)
		}
	}
	// Usage is read before the outcome is judged: a failed or interrupted run may still have been billed.
	if a.Recipe.parseUsage != nil {
		res.Usage = a.Recipe.parseUsage(res.Stdout, res.Stderr)
	}
	if a.Recipe.parseFinish != nil {
		res.FinishReason = finish.Reason(a.Recipe.parseFinish(res.Stdout))
	}
	if ctx.Err() == context.DeadlineExceeded {
		res.ExitCode = modelcall.ExitCodeTimeout
		res.Signal = a.failureSignal(res, c.Prompt, true)
		return unjudged(c, sel, res), proc.DeadlineError(a.Recipe.Name, parent, a.timeout())
	}
	if ctx.Err() == context.Canceled {
		res.ExitCode = modelcall.ExitCodeCanceled
		return unjudged(c, sel, res), context.Canceled // run-level cancellation
	}
	if code, exited := exitStatus(cmd, runErr); exited {
		res.ExitCode = code // a non-zero exit is reported, not returned: the caller classifies it
	} else {
		res.ExitCode = 1
		return unjudged(c, sel, res), runErr // could not start / I/O error
	}
	// A refusal is a failed call even when the CLI exits 0 (claude-code does, with stop_reason
	// "refusal" in its envelope), as on the HTTP and ACP adapters: no Payload, FinishReason kept, and
	// Signal content_refused unless the output names a stronger one.
	refused := res.ExitCode == 0 && res.FinishReason == modelcall.FinishRefusal
	if refused {
		res.ExitCode = 1
		res.Stderr = append(res.Stderr, fmt.Sprintf("\n%s: the model declined the request (stop reason \"refusal\")\n", a.Recipe.Name)...)
	}
	evidence := a.Recipe.Evidence
	if res.ExitCode != 0 {
		res.Signal = a.failureSignal(res, c.Prompt, false)
		if refused {
			res.Signal = clihint.Stronger(res.Signal, modelcall.SignalContentRefused)
		}
		// A failed run did not accept our selector in any meaningful sense.
		if evidence == modelcall.EvidenceAccepted {
			evidence = modelcall.EvidenceNone
		}
	}
	var cands []modelcall.Candidate
	if a.Recipe.ParseIdentity != nil {
		cands = a.Recipe.ParseIdentity(res.Stdout, res.Stderr, c)
	}
	if a.Recipe.evidenceFor != nil && evidence == modelcall.EvidenceProving && len(cands) > 0 {
		// Only ever weakened: reported or none, never upgraded past what the recipe declares.
		if e := a.Recipe.evidenceFor(cands); e == modelcall.EvidenceReported || e == modelcall.EvidenceNone {
			evidence = e
		}
	}
	if a.Recipe.ParsePayload != nil && res.ExitCode == 0 { // a failed run has no answer to unwrap
		res.Payload = a.Recipe.ParsePayload(res.Stdout, res.Stderr, c)
	}
	return modelcall.Finish(c, res, modelcall.Observation{
		Invoked: sel, Candidates: cands, Evidence: evidence,
		Source: a.Recipe.Source, Normalize: a.Recipe.Normalize, Resolves: a.Recipe.Resolves,
	})
}

// exitStatus reports the exit code of a finished run and whether the process ran to an exit. A run
// whose process exited but whose output pipes a descendant kept open past WaitDelay
// (exec.ErrWaitDelay) counts as exited with its own status: the CLI's output is complete. Any other
// error means the process could not be started or waited for.
func exitStatus(cmd *exec.Cmd, runErr error) (code int, exited bool) {
	var ee *exec.ExitError
	switch {
	case runErr == nil:
		return 0, true
	case errors.As(runErr, &ee):
		return ee.ExitCode(), true
	case errors.Is(runErr, exec.ErrWaitDelay) && cmd.ProcessState != nil:
		return cmd.ProcessState.ExitCode(), true
	}
	return 0, false
}

// unjudged records the request on a call that failed or was refused before producing output: Finish
// with no evidence, so Requested, Match and Invoked are populated and the status is unknown. The
// call's own error is returned by the caller unchanged.
func unjudged(c modelcall.Call, sel string, res modelcall.Result) modelcall.Result {
	out, _ := modelcall.Finish(c, res, modelcall.Observation{Invoked: sel})
	return out
}

// failureSignal classifies a failed call's output, with the prompt echo removed. timedOut says the
// adapter's own deadline killed the CLI.
func (a *Adapter) failureSignal(res modelcall.Result, prompt string, timedOut bool) modelcall.Signal {
	return clihint.ForFailure(clihint.Failure{
		Stderr: string(res.Stderr), Stdout: string(res.Stdout), Prompt: prompt,
		ExitCode: res.ExitCode, Adapter: a.Recipe.Name, TimedOut: timedOut,
	})
}

var _ modelcall.Adapter = (*Adapter)(nil)

// --- optional per-invocation debug (opt-in via modelcall.WithDebug) ---

// debugCap bounds how much of each captured stream the debug block prints (the streams may be many
// MiB; a truncated head is enough to diagnose auth/flag/output problems).
const debugCap = 4 << 10 // 4 KiB

func emitDebug(w io.Writer, name, bin string, argv []string, res modelcall.Result, err error, dur time.Duration) {
	id := res.Identity
	fmt.Fprintf(w, "\n── adapter debug: %s ──\n", name)
	fmt.Fprintf(w, "  bin:      %s\n", bin)
	fmt.Fprintf(w, "  argv:     %s %s\n", bin, strings.Join(argvForDebug(argv), " "))
	fmt.Fprintf(w, "  exit:     %d   (%s)\n", res.ExitCode, dur.Round(time.Millisecond))
	if err != nil {
		fmt.Fprintf(w, "  error:    %v\n", err)
	}
	fmt.Fprintf(w, "  identity: invoked=%q served=%q evidence=%s status=%s\n", id.Invoked(), id.Served(), id.Evidence(), id.Status())
	fmt.Fprintf(w, "  stderr (%d bytes):\n%s", len(res.Stderr), indentCapped(res.Stderr))
	fmt.Fprintf(w, "  stdout (%d bytes):\n%s", len(res.Stdout), indentCapped(res.Stdout))
	fmt.Fprintf(w, "──\n")
}

// argvForDebug truncates any very long arg (e.g. an inlined prompt) so the argv line stays readable.
func argvForDebug(argv []string) []string {
	out := make([]string, len(argv))
	for i, a := range argv {
		if len(a) > 300 {
			out[i] = a[:300] + fmt.Sprintf("…(+%d bytes)", len(a)-300)
		} else {
			out[i] = a
		}
	}
	return out
}

// debugANSI strips terminal control/escape sequences (CSI, incl. private `?` modes) so a diagnostic
// dump of a CLI's captured stderr/stdout stays readable (e.g. ollama's spinner escapes).
var debugANSI = regexp.MustCompile(`\x1b\[[0-9;?]*[ -/]*[@-~]`)

func indentCapped(b []byte) string {
	s := debugANSI.ReplaceAllString(string(b), "")
	truncated := false
	if len(s) > debugCap {
		s, truncated = s[:debugCap], true
	}
	if strings.TrimSpace(s) == "" {
		return "    (empty)\n"
	}
	s = "    " + strings.ReplaceAll(strings.TrimRight(s, "\n"), "\n", "\n    ") + "\n"
	if truncated {
		s += "    …(truncated)\n"
	}
	return s
}

// maxCapture bounds per-stream output so a runaway CLI cannot OOM the host.
const maxCapture = 32 << 20 // 32 MiB

// cappedBuffer captures up to max bytes and silently drops the rest (reporting the
// full length as written so the child never sees a short write / SIGPIPE).
type cappedBuffer struct {
	buf       bytes.Buffer
	max       int
	truncated bool
}

func (c *cappedBuffer) Write(p []byte) (int, error) {
	if room := c.max - c.buf.Len(); room > 0 {
		if len(p) <= room {
			return c.buf.Write(p)
		}
		_, _ = c.buf.Write(p[:room])
	}
	c.truncated = true
	return len(p), nil
}

func (c *cappedBuffer) Bytes() []byte { return c.buf.Bytes() }
