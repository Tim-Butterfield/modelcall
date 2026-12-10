package shell

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os/exec"
	"strings"
	"time"

	"github.com/Tim-Butterfield/modelcall"
	"github.com/Tim-Butterfield/modelcall/internal/proc"
)

// This file implements model discovery (modelcall.Lister): a per-recipe listing command, never a model
// invocation, plus its parser. Discovery runs only on demand, never from default tests or Probe.
// Recipes without a mechanism leave Discovery nil.

// Discovery describes a recipe's model-listing mechanism.
type Discovery struct {
	Args []string // argv (excluding the binary) of the listing command
	Kind string   // "local" (local runtime), "bundled" (offline CLI catalog), "best_effort"
	// Parse extracts the discovered models. It should be tolerant of cosmetic variation
	// but return an error for unrecognizable output (the caller reports "failed", never
	// guesses). Parsers are unit-tested against captured fixtures.
	Parse func(stdout, stderr []byte) ([]modelcall.DiscoveredModel, error)
}

// discoveryTimeout bounds a listing command. Listing is metadata-only and local/bundled;
// a hang usually means a CLI waiting on interactive input, which discovery must never do.
const discoveryTimeout = 30 * time.Second

// DiscoveryMechanism implements modelcall.Lister. Empty strings mean the recipe has no discovery mechanism.
func (a *Adapter) DiscoveryMechanism() (string, string) {
	if a.Recipe.Discovery == nil {
		return "", ""
	}
	return strings.TrimSpace(a.Recipe.Detect + " " + strings.Join(a.Recipe.Discovery.Args, " ")), a.Recipe.Discovery.Kind
}

// ListModels implements modelcall.Lister: it runs the recipe's listing command under a timeout and parses
// the output. Errors say why discovery failed (binary missing, non-zero exit, unparseable output). A
// temporary home directory (see Recipe.homeEnv) that could not be removed is reported as an error too.
func (a *Adapter) ListModels(ctx context.Context) (models []modelcall.DiscoveredModel, err error) {
	d := a.Recipe.Discovery
	if d == nil {
		return nil, fmt.Errorf("%s has no model-discovery mechanism", a.Recipe.Name)
	}
	if d.Parse == nil {
		return nil, fmt.Errorf("%s: discovery has no Parse function", a.Recipe.Name)
	}
	bin, err := a.resolveBinary()
	if err != nil {
		return nil, fmt.Errorf("discovery unavailable: %s", err.Error())
	}
	dir, cleanupDir, derr := proc.WorkDir("")
	if derr != nil {
		return nil, fmt.Errorf("discovery unavailable: private working directory: %v", derr)
	}
	defer cleanupDir()
	dctx, cancel := context.WithTimeout(ctx, discoveryTimeout)
	defer cancel()
	cmd := exec.CommandContext(dctx, bin, d.Args...)
	cmd.Dir = dir                          // containment: never the caller's directory
	env, cleanupHome, eerr := a.spawnEnv() // one env policy per recipe, on every spawn site
	if eerr != nil {
		return nil, fmt.Errorf("discovery unavailable: %v", eerr)
	}
	defer func() {
		if cerr := cleanupHome(); cerr != nil {
			err = errors.Join(err, fmt.Errorf("could not remove the temporary home directory: %w", cerr))
		}
	}()
	cmd.Env = env
	stdout := &cappedBuffer{max: 4 << 20}
	stderr := &cappedBuffer{max: 256 << 10}
	cmd.Stdout, cmd.Stderr = stdout, stderr
	cmd.SysProcAttr = sysProcAttr()
	cmd.Cancel = func() error { return killProcessGroup(cmd.Process) }
	cmd.WaitDelay = 2 * time.Second
	runErr := cmd.Run()
	if dctx.Err() == context.DeadlineExceeded {
		return nil, fmt.Errorf("discovery timed out after %s — the CLI may be waiting on interactive input; discovery never answers prompts", discoveryTimeout)
	}
	if code, exited := exitStatus(cmd, runErr); !exited || code != 0 {
		detail := strings.TrimSpace(string(stderr.Bytes()))
		if detail == "" {
			detail = runErr.Error()
		}
		if len(detail) > 300 {
			detail = detail[:300] + "…"
		}
		return nil, fmt.Errorf("discovery command failed: %s", detail)
	}
	models, perr := d.Parse(stdout.Bytes(), stderr.Bytes())
	if perr != nil {
		return nil, fmt.Errorf("discovery output not recognized (the CLI's format may have changed): %v", perr)
	}
	if len(models) == 0 {
		return nil, fmt.Errorf("discovery returned no models")
	}
	return models, nil
}

var (
	_ modelcall.Lister       = (*Adapter)(nil)
	_ modelcall.ArgPreviewer = (*Adapter)(nil)
)

// PreviewArgs implements modelcall.ArgPreviewer: the argv built by the same recipe real calls use, prefixed
// with the binary name, with the prompt shown as "<prompt>".
func (a *Adapter) PreviewArgs(model, effort string) []string {
	c := modelcall.Call{Model: model, Effort: effort, Prompt: "<prompt>"}
	sel, err := a.Recipe.selector(c)
	if err != nil {
		sel = model // the real call would refuse; the preview still shows where the model goes
	}
	var args []string
	if a.Recipe.BuildArgs != nil {
		args = a.Recipe.BuildArgs(c, sel)
	}
	out := append([]string{a.Recipe.Detect}, args...)
	// Show where the prompt goes, so a recipe that keeps it out of argv does not look like it takes no
	// prompt: the prompt-file argument, or the stdin redirection.
	if a.Recipe.promptFileFlag != "" {
		out = append(out, a.Recipe.promptFileFlag, "<prompt-file>")
	}
	if a.Recipe.PromptOnStdin {
		out = append(out, "<", "<prompt>")
	}
	return out
}

// --- per-recipe discovery parsers (tested against captured fixtures) ---

// parseOllamaList parses `ollama list` table output: a NAME/ID/SIZE/MODIFIED header line
// followed by one row per locally installed model; the first column is the model tag.
func parseOllamaList(stdout, _ []byte) ([]modelcall.DiscoveredModel, error) {
	lines := strings.Split(string(stdout), "\n")
	var out []modelcall.DiscoveredModel
	sawHeader := false
	for _, line := range lines {
		fields := strings.Fields(line)
		if len(fields) == 0 {
			continue
		}
		if !sawHeader {
			if strings.EqualFold(fields[0], "NAME") {
				sawHeader = true
				continue
			}
			return nil, fmt.Errorf("expected a NAME header line, got %q", strings.TrimSpace(line))
		}
		out = append(out, modelcall.DiscoveredModel{Arg: fields[0]})
	}
	if !sawHeader {
		return nil, fmt.Errorf("no NAME header line found")
	}
	return out, nil
}

// parseCodexBundled parses `codex debug models --bundled` JSON:
// {"models":[{"slug","default_reasoning_level","supported_reasoning_levels":[{"effort",…}],"visibility",…}]}.
// Only visibility "list" entries are offered (hidden/internal entries are skipped).
func parseCodexBundled(stdout, _ []byte) ([]modelcall.DiscoveredModel, error) {
	var doc struct {
		Models []struct {
			Slug                     string `json:"slug"`
			DefaultReasoningLevel    string `json:"default_reasoning_level"`
			SupportedReasoningLevels []struct {
				Effort string `json:"effort"`
			} `json:"supported_reasoning_levels"`
			Visibility string `json:"visibility"`
		} `json:"models"`
	}
	if err := json.Unmarshal(stdout, &doc); err != nil {
		return nil, err
	}
	if len(doc.Models) == 0 {
		return nil, fmt.Errorf("no models array in output")
	}
	var out []modelcall.DiscoveredModel
	for _, m := range doc.Models {
		if m.Slug == "" || (m.Visibility != "" && m.Visibility != "list") {
			continue
		}
		dm := modelcall.DiscoveredModel{Arg: m.Slug, DefaultEffort: m.DefaultReasoningLevel}
		for _, l := range m.SupportedReasoningLevels {
			if l.Effort != "" {
				dm.Efforts = append(dm.Efforts, l.Effort)
			}
		}
		out = append(out, dm)
	}
	return out, nil
}

// parseGrokModels parses `grok models` output: a login line, a "Default model:" line, then an
// "Available models:" header followed by one bulleted id per line ("* grok-4.7 (default)",
// "- grok-4.6"). The ids are what `grok -m` accepts. The listing ends at the first line after the
// header that is not a bullet. Efforts are not listed, so none is reported.
func parseGrokModels(stdout, _ []byte) ([]modelcall.DiscoveredModel, error) {
	var out []modelcall.DiscoveredModel
	inList := false
	for line := range strings.SplitSeq(string(stdout), "\n") {
		t := strings.TrimSpace(line)
		if !inList {
			inList = strings.EqualFold(t, "Available models:")
			continue
		}
		if t == "" {
			continue
		}
		rest, ok := strings.CutPrefix(t, "* ")
		if !ok {
			if rest, ok = strings.CutPrefix(t, "- "); !ok {
				break
			}
		}
		if fields := strings.Fields(rest); len(fields) > 0 {
			out = append(out, modelcall.DiscoveredModel{Arg: fields[0]})
		}
	}
	if !inList {
		return nil, fmt.Errorf("no \"Available models:\" header found")
	}
	return out, nil
}

// parseAgyModels parses `agy models` output: one display name per line (e.g.
// "Gemini 3.1 Pro (High)", "Claude Opus 4.6 (Thinking)"). The names are the exact
// adapter-specific arguments `agy --model <name>` accepts; any reasoning tier is
// name-bound (encoded in the variant suffix), so no separate effort is reported.
func parseAgyModels(stdout, _ []byte) ([]modelcall.DiscoveredModel, error) {
	var out []modelcall.DiscoveredModel
	for line := range strings.SplitSeq(string(stdout), "\n") {
		name := strings.TrimSpace(line)
		if name == "" {
			continue
		}
		// A line that looks like an error/log rather than a model name fails the parse
		// (an error the caller can report beats a guessed model list).
		if strings.ContainsAny(name, "{}<>") || strings.HasPrefix(strings.ToLower(name), "error") {
			return nil, fmt.Errorf("unexpected line %q", name)
		}
		out = append(out, modelcall.DiscoveredModel{Arg: name})
	}
	return out, nil
}
