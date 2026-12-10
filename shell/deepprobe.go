package shell

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/Tim-Butterfield/modelcall"
	"github.com/Tim-Butterfield/modelcall/internal/clihint"
	"github.com/Tim-Butterfield/modelcall/internal/proc"
)

// This file implements the deep readiness probe. Probe runs `<bin> --version` with no working
// directory, which proves only that the binary starts. Real calls run in a fresh isolated directory,
// where authentication, folder trust, the model argument and the recipe's argv all matter, so the deep
// probe performs one bounded real invocation through Invoke in a representative isolated directory and
// classifies the outcome with the internal classifier. It spends tokens and is opt-in at every caller.

// deepProbeToken is what the probe asks the model to echo; an empty answer is not real work.
const deepProbeToken = "MODELCALL-DEEP-PROBE-OK"

// deepProbePrompt is the smallest question that still requires a real model turn.
const deepProbePrompt = "Reply with exactly this text and nothing else: " + deepProbeToken

// defaultDeepProbeTimeout bounds one deep probe: enough for a cold CLI to authenticate and answer, and
// well below the adapter's per-call timeout.
const defaultDeepProbeTimeout = 120 * time.Second

// deepProbeFile is the content of the isolated directory, since some CLIs behave differently in an empty
// directory than in a project.
const deepProbeFile = "# readiness probe\n\nThis throwaway directory exists only to ask the CLI whether it can work here.\n"

// ProbeDeep implements modelcall.DeepProber. It runs in its own temporary directory, which it makes a
// git repository on a best-effort basis by running `git init`, `git add` and `git commit` from PATH
// there (a missing or failing git is ignored). It never answers an interactive prompt: the child's
// stdin carries at most the probe prompt, in the form the recipe sends it, and the probe adds no
// arguments of its own. A CLI blocked on a trust or login prompt is reported with the fix a human must
// perform.
func (a *Adapter) ProbeDeep(ctx context.Context, spec modelcall.DeepProbeSpec) modelcall.ProbeResult {
	bin, err := a.resolveBinary()
	if err != nil {
		return modelcall.ProbeResult{OK: false, Stage: "resolve", Detail: err.Error()}
	}
	// The budget covers the whole probe, preparing the isolated directory included.
	budget := spec.Timeout
	if budget <= 0 {
		budget = defaultDeepProbeTimeout
	}
	pctx, cancel := context.WithTimeout(ctx, budget)
	defer cancel()

	dir, cleanup, derr := isolatedProbeDir(pctx)
	if derr != nil {
		return modelcall.ProbeResult{OK: false, Stage: "isolate", Detail: "could not build an isolated probe directory: " + derr.Error()}
	}
	defer cleanup()

	// A deep probe checks readiness, not identity, so the model is sent as an unconstrained selector:
	// whatever served the call is recorded, and nothing here can fail on identity.
	res, rerr := a.Invoke(pctx, modelcall.Call{
		Model: spec.Model, Match: modelcall.MatchSelector, Effort: spec.Effort,
		WorkDir: dir, Prompt: deepProbePrompt,
	})
	stderr, stdout := string(res.Stderr), string(res.Stdout)
	pr := a.deepProbeVerdict(pctx, res, rerr, budget, bin, spec, stderr, stdout)
	// A temporary file or home the call could not remove is reported whatever the verdict.
	if note := cleanupNotes(stderr, a.Recipe.Name); note != "" {
		pr.Detail += note
	}
	return pr
}

// cleanupNotes returns the lines Invoke appended to stderr for a temporary home or prompt file it could
// not remove, joined as a detail suffix, or "".
func cleanupNotes(stderr, recipe string) string {
	var b strings.Builder
	for line := range strings.SplitSeq(stderr, "\n") {
		line = strings.TrimSpace(line)
		if rest, ok := strings.CutPrefix(line, recipe+": could not remove the "); ok {
			b.WriteString("; could not remove the ")
			b.WriteString(rest)
		}
	}
	return b.String()
}

// deepProbeVerdict judges one deep-probe invocation.
func (a *Adapter) deepProbeVerdict(pctx context.Context, res modelcall.Result, rerr error, budget time.Duration, bin string, spec modelcall.DeepProbeSpec, stderr, stdout string) modelcall.ProbeResult {
	timedOut := pctx.Err() == context.DeadlineExceeded || errors.Is(rerr, context.DeadlineExceeded)
	// The prompt is removed from the output before classifying (see the internal classifier).
	sig := clihint.ForFailure(clihint.Failure{
		Stderr: stderr, Stdout: stdout, Prompt: deepProbePrompt, ExitCode: res.ExitCode,
		Adapter: a.Recipe.Name, TimedOut: timedOut,
	})
	// Invoke may already know a cause the output alone does not show, such as a refusal stop reason.
	sig = clihint.Stronger(sig, res.Signal)

	// On a timeout, the probe's own or the adapter's shorter per-call one, the report names what was
	// tried and what to do.
	if timedOut {
		return modelcall.ProbeResult{
			OK: false, Stage: "invoke", Signal: sig,
			Detail: fmt.Sprintf(
				"deep probe timed out after %s: a REAL invocation in a throwaway directory produced no answer. %s",
				min(budget, a.timeout()).Round(time.Second), fixFor(sig, bin, spec)),
		}
	}
	if rerr != nil {
		// Refused before spawning, could not start, cancelled, or an I/O error: not a CLI verdict. A
		// non-zero CLI exit returns no error, so every error here means the CLI gave no answer of its own.
		return modelcall.ProbeResult{OK: false, Stage: "invoke", Signal: sig, Detail: "deep probe could not run: " + rerr.Error()}
	}
	if res.ExitCode != 0 {
		return modelcall.ProbeResult{
			OK: false, Stage: "invoke", Signal: sig,
			Detail: fmt.Sprintf("deep probe FAILED in a throwaway directory: %s exited %d%s. %s",
				a.Recipe.Name, res.ExitCode, excerpt(stderr, stdout), fixFor(sig, bin, spec)),
		}
	}

	// Exit 0 without an answer is not readiness. For a CLI whose stdout is an event stream, only a
	// parsed answer counts: a failed or incomplete turn still prints events.
	answer := string(res.Payload)
	if strings.TrimSpace(answer) == "" && !a.Recipe.answerInPayloadOnly {
		answer = stdout
	}
	if strings.TrimSpace(answer) == "" {
		return modelcall.ProbeResult{
			OK: false, Stage: "invoke", Signal: sig,
			Detail: fmt.Sprintf("deep probe FAILED: %s exited 0 in a throwaway directory but produced NO answer%s. %s",
				a.Recipe.Name, excerpt(stderr, ""), fixFor(sig, bin, spec)),
		}
	}
	detail := fmt.Sprintf("deep probe ok: a real invocation in a throwaway directory answered (%d bytes)", len(strings.TrimSpace(answer)))
	if strings.Contains(answer, deepProbeToken) {
		detail += "; the probe token was echoed"
	}
	return modelcall.ProbeResult{OK: true, Stage: "invoke", Detail: detail}
}

var _ modelcall.DeepProber = (*Adapter)(nil)

// isolatedProbeDir builds a directory like the one a real call gets: a throwaway temp directory holding
// a file, made a git repository with GitInitIsolatedDir so a CLI that requires a repository is not
// failed by the probe itself.
func isolatedProbeDir(ctx context.Context) (string, func(), error) {
	dir, err := os.MkdirTemp("", "modelcall-deep-probe-")
	if err != nil {
		return "", func() {}, err
	}
	if werr := os.WriteFile(filepath.Join(dir, "README.md"), []byte(deepProbeFile), 0o644); werr != nil {
		_ = os.RemoveAll(dir)
		return "", func() {}, werr
	}
	proc.GitInitIsolatedDir(ctx, dir) // best-effort; a residual trust refusal is classified below
	return dir, func() { _ = os.RemoveAll(dir) }, nil
}

// fixFor renders the human step for a classified blocker. The fix is always something the operator does
// once in their own terminal; nothing in this process answers a prompt.
func fixFor(sig modelcall.Signal, bin string, spec modelcall.DeepProbeSpec) string {
	switch sig {
	case clihint.FolderTrust:
		return "The CLI refused the throwaway directory under its OWN folder-trust / git-repo policy. " +
			"Nothing was auto-answered — a trust prompt is the operator's to answer. FIX: run `" + bin + "` yourself once " +
			"and complete its folder-trust setup so it stops gating a fresh directory, or configure this adapter's " +
			"recipe to pass the CLI's documented skip-trust flag. Trusting your project alone does not clear this " +
			"when calls run in directories other than your project."
	case clihint.LoginRequired:
		return "The CLI is not authenticated. FIX: run `" + bin + "`'s own login command in your terminal, then re-run this probe."
	case clihint.ModelInvalid:
		return fmt.Sprintf("The CLI rejected the model argument %q. FIX: choose a model this account can use (see the adapter's model discovery) and use it in the call.", spec.Model)
	case clihint.QuotaExhausted:
		return "The provider refused the call because a usage window, quota or credit is used up; the provider's own message says when it resets. FIX: wait for the window to reset, or check the account's quota and billing, then re-run this probe."
	case clihint.RateLimited:
		return "The provider refused the call on a short-term rate limit; the CLI and its login work. FIX: wait a minute, then re-run this probe."
	case clihint.Overloaded:
		return "The provider refused the call for lack of capacity; the CLI and its login work. FIX: nothing to set up — re-run this probe later."
	case clihint.ContextTooLong:
		return "The provider said the prompt is longer than the model's context window. FIX: choose a model with a larger context window, or shorten the prompt."
	case clihint.ContentRefused:
		return "The provider's service declined the probe prompt's content; the CLI and its login work. FIX: nothing to set up — re-run the probe, and if a real call is refused, change what that prompt asks for."
	case clihint.UpdatePrompt:
		return "The CLI is asking to update, which can block a non-interactive run. FIX: update it once in your terminal, then re-run this probe."
	case clihint.Timeout:
		return "No output matched a known blocker, so the hang itself is the only signal. FIX: run `" + bin +
			"` yourself in an EMPTY directory and complete whatever it asks for (login, folder trust, first-run setup); nothing here will answer it for you."
	default:
		return "No recognized blocker was in the output. " +
			"FIX: run the same command yourself in an empty directory to see what the CLI wants; the probe result reports the stage and signal."
	}
}

// excerpt renders a short, single-line excerpt of whatever the CLI said, so a failure report is not
// merely an exit code. It is bounded because this string reaches a terminal and a JSON projection.
func excerpt(stderr, stdout string) string {
	text := strings.TrimSpace(stderr)
	if text == "" {
		text = strings.TrimSpace(stdout)
	}
	if text == "" {
		return " with no output at all"
	}
	text = strings.ReplaceAll(text, "\n", " ")
	if len(text) > 200 {
		text = text[:200] + "…"
	}
	return " saying: " + text
}
