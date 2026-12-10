// Package acpagent is experimental: its behavior follows an Agent Client Protocol whose model-selection
// surface is still settling, and its API may change.
//
// It is a model adapter that drives any ACP-capable agent as a client over stdio. Each instance names
// the CLI and the arguments that start its ACP server (for example `copilot --acp --stdio` or
// `gemini --acp`), so one code path serves every ACP agent.
//
// Per call it spawns the agent in the call's WorkDir (a fresh private temporary directory when the
// caller supplied none), sends `initialize` (refusing an agent that does not agree to ACP protocol
// version 1) and `session/new` with that directory as the session directory, requests a read-only
// session mode (ask or plan) when the agent offers one through a config option of category "mode"
// (preferred) or its legacy modes, selects the requested model, sends the prompt,
// and aggregates the streamed `agent_message_chunk` updates. The mode is honored by the agent, not
// enforced by this package; a caller that needs a guarantee runs the call in a directory it can afford
// to have modified.
//
// The client cancels every `session/request_permission` it receives, but that protects only tools the
// agent asks about. An agent that pre-approves tools from its own configuration runs them without
// asking. Measured case: `grok agent stdio` (grok 1.0.96) imports the allow-rules in Claude Code's
// ~/.claude/settings.json, and through this adapter it ran `mkdir` and `find … -delete` in the call's
// directory while every permission request was cancelled. Such an agent is not read-only here; for grok
// use the shell package's grok-cli recipe, which removes those tools.
//
// ACP defines no reasoning-effort setting, so a call with a non-empty Effort is refused before the
// agent is started rather than sent without it.
//
// Model selection prefers the session config option of category "model" (`session/set_config_option`,
// reading the selected value back from the response) and falls back to the legacy `models` API
// (`session/set_model`). The requested model must match an offered value exactly, ignoring case; a
// request with no parameter suffix also matches the one offered value whose base, without a trailing
// "[...]" or "(...)" suffix, equals it. There is no prefix matching. When a model is requested and the
// agent offers no matching selection, or the base name matches several offered variants, the call is
// refused with modelcall.ErrModelUnavailable before the prompt is sent. A successful selection is
// recorded as modelcall.EvidenceAccepted — the agent echoing our own choice proves nothing about what
// served the prompt — and only an unsolicited `config_option_update` naming a different model is
// recorded, as a non-proving report.
//
// Result.Stdout holds the full aggregated reply. Result.Payload is the first valid JSON object in the
// reply, a convenience for JSON-answering prompts; it is nil when the reply holds none.
package acpagent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/Tim-Butterfield/modelcall"
	"github.com/Tim-Butterfield/modelcall/internal/acpframe"
	"github.com/Tim-Butterfield/modelcall/internal/clihint"
	"github.com/Tim-Butterfield/modelcall/internal/finish"
	"github.com/Tim-Butterfield/modelcall/internal/proc"
)

// Recipe describes how to launch and drive one ACP-capable CLI as a client.
type Recipe struct {
	Name    string   // adapter name, e.g. "gemini-acp"
	Detect  string   // binary name for PATH lookup, e.g. "gemini"
	ACPArgs []string // args that start the CLI's ACP server over stdio, e.g. {"acp"} / {"--acp"} / {"--acp","--stdio"}
}

// Instance is a user-defined ACP adapter: its Name, the launch binary (Path, else Detect on PATH), and
// the Args that start the CLI's ACP server over stdio.
type Instance struct {
	Name   string   // adapter name the instance registers under
	Detect string   // binary name for PATH lookup when Path is empty
	Path   string   // binary path override ("" = look up Detect on PATH)
	Args   []string // args that start the CLI's ACP server over stdio
}

// Adapter drives one ACP Recipe.
type Adapter struct {
	Recipe  Recipe        // the CLI the adapter launches
	Path    string        // configured binary path override ("" = look up Detect on PATH)
	Timeout time.Duration // per-call timeout (<=0 → default)
	// StartupTimeout bounds the ACP handshake (spawn → initialize → session/new) separately from the
	// per-call Timeout: a handshake that stalls past it is treated as a blocked first-run prompt and
	// the process is killed, instead of hanging for the full Timeout. <=0 → default (30s).
	StartupTimeout time.Duration
}

func (a *Adapter) startupTimeout() time.Duration {
	if a.StartupTimeout > 0 {
		return a.StartupTimeout
	}
	return 30 * time.Second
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

// New builds an ACP adapter.
func New(r Recipe, path string, timeout time.Duration) *Adapter {
	if timeout <= 0 {
		timeout = defaultTimeout
	}
	return &Adapter{Recipe: r, Path: path, Timeout: timeout}
}

// Registry builds one ACP adapter per configured instance, keyed by name. A missing Detect falls back
// to the instance name for PATH lookup when Path is empty.
func Registry(instances map[string]Instance, timeout time.Duration) map[string]modelcall.Adapter {
	reg := make(map[string]modelcall.Adapter, len(instances))
	for name, in := range instances {
		detect := in.Detect
		if detect == "" {
			detect = name
		}
		reg[name] = New(Recipe{Name: name, Detect: detect, ACPArgs: in.Args}, in.Path, timeout)
	}
	return reg
}

// Name returns the adapter's stable registry key (the instance name).
func (a *Adapter) Name() string { return a.Recipe.Name }

// DetectName is the binary name looked for on PATH, used for repair hints.
func (a *Adapter) DetectName() string { return a.Recipe.Detect }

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

// Available reports whether the binary is present (no model call, no ACP handshake).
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

// acpModel / acpMode mirror the legacy shapes ACP returned in `session/new`.
type acpModel struct {
	ModelID string `json:"modelId"`
	Name    string `json:"name"`
}
type acpMode struct {
	ID string `json:"id"`
}

// configOption is one session configuration option. Options is either a flat list of {value, name}
// entries or a list of groups each carrying its own options; values() flattens both.
type configOption struct {
	ID           string            `json:"id"`
	Name         string            `json:"name"`
	Category     string            `json:"category"`
	Type         string            `json:"type"`
	CurrentValue string            `json:"currentValue"`
	Options      []json.RawMessage `json:"options"`
}

// values returns every selectable value of the option, flattening grouped options.
func (o configOption) values() []string {
	var out []string
	for _, raw := range o.Options {
		var entry struct {
			Value   string            `json:"value"`
			Options []json.RawMessage `json:"options"`
		}
		if json.Unmarshal(raw, &entry) != nil {
			continue
		}
		if entry.Value != "" {
			out = append(out, entry.Value)
		}
		out = append(out, configOption{Options: entry.Options}.values()...)
	}
	return out
}

// modelOption returns the select option of category "model", or nil.
func modelOption(opts []configOption) *configOption { return optionOf(opts, "model") }

// optionOf returns the select option of the given category, or nil.
func optionOf(opts []configOption, category string) *configOption {
	for i := range opts {
		if opts[i].Category == category && (opts[i].Type == "" || opts[i].Type == "select") {
			return &opts[i]
		}
	}
	return nil
}

type sessionNewResult struct {
	SessionID     string         `json:"sessionId"`
	ConfigOptions []configOption `json:"configOptions"`
	Models        struct {
		CurrentModelID  string     `json:"currentModelId"`
		AvailableModels []acpModel `json:"availableModels"`
	} `json:"models"`
	Modes struct {
		CurrentModeID  string    `json:"currentModeId"`
		AvailableModes []acpMode `json:"availableModes"`
	} `json:"modes"`
}

// currentModel returns the session's active model as the agent reports it, and the channel it came
// from: the model config option when present, else the legacy currentModelId.
func (sn sessionNewResult) currentModel() (string, string) {
	if o := modelOption(sn.ConfigOptions); o != nil && o.CurrentValue != "" {
		return o.CurrentValue, "acp configOptions"
	}
	if sn.Models.CurrentModelID != "" {
		return sn.Models.CurrentModelID, "acp currentModelId"
	}
	return "", ""
}

// selection is the outcome of selecting the requested model before the prompt.
type selection struct {
	value  string // the value the agent confirmed (config options) or accepted (legacy)
	source string
}

// selectModel selects want for the session, or returns an error wrapping
// modelcall.ErrModelUnavailable when the agent offers no matching selection.
func (a *Adapter) selectModel(cl *client, sn sessionNewResult, want string) (selection, error) {
	if o := modelOption(sn.ConfigOptions); o != nil {
		vals := o.values()
		pick, many := matchValue(vals, want)
		if len(many) > 1 {
			return selection{}, a.ambiguous(want, many)
		}
		if pick == "" {
			return selection{}, a.unavailable(want, vals, "its model config option")
		}
		raw, err := cl.call("session/set_config_option", map[string]any{
			"sessionId": sn.SessionID, "configId": o.ID, "value": pick,
		}, nil)
		if err != nil {
			return selection{}, fmt.Errorf("%s: selecting model %q failed: %v: %w", a.Recipe.Name, pick, err, modelcall.ErrModelUnavailable)
		}
		var resp struct {
			ConfigOptions []configOption `json:"configOptions"`
		}
		_ = json.Unmarshal(raw, &resp)
		got := ""
		for _, ro := range resp.ConfigOptions {
			if ro.ID == o.ID {
				got = ro.CurrentValue
			}
		}
		if !strings.EqualFold(got, pick) {
			return selection{}, fmt.Errorf("%s: selected model %q but the session reports %q: %w", a.Recipe.Name, pick, got, modelcall.ErrModelUnavailable)
		}
		return selection{value: got, source: "acp configOptions"}, nil
	}
	if len(sn.Models.AvailableModels) > 0 {
		ids := make([]string, 0, len(sn.Models.AvailableModels))
		for _, m := range sn.Models.AvailableModels {
			ids = append(ids, m.ModelID)
		}
		pick, many := matchValue(ids, want)
		if len(many) > 1 {
			return selection{}, a.ambiguous(want, many)
		}
		if pick == "" {
			return selection{}, a.unavailable(want, ids, "its availableModels")
		}
		if _, err := cl.call("session/set_model", map[string]any{"sessionId": sn.SessionID, "modelId": pick}, nil); err != nil {
			return selection{}, fmt.Errorf("%s: selecting model %q failed: %v: %w", a.Recipe.Name, pick, err, modelcall.ErrModelUnavailable)
		}
		return selection{value: pick, source: "acp session/set_model"}, nil
	}
	return selection{}, fmt.Errorf("%s: model %q was requested but the agent offers no model selection: %w", a.Recipe.Name, want, modelcall.ErrModelUnavailable)
}

func (a *Adapter) unavailable(want string, offered []string, where string) error {
	shown := offered
	if len(shown) > 20 {
		shown = append(append([]string(nil), shown[:20]...), fmt.Sprintf("… %d more", len(offered)-20))
	}
	return fmt.Errorf("%s: model %q is not offered by %s (available: %s): %w",
		a.Recipe.Name, want, where, strings.Join(shown, ", "), modelcall.ErrModelUnavailable)
}

// ambiguous refuses a base-name request that matches several offered variants.
func (a *Adapter) ambiguous(want string, matches []string) error {
	return fmt.Errorf("%s: model %q matches several offered values (%s); request one of them in full: %w",
		a.Recipe.Name, want, strings.Join(matches, ", "), modelcall.ErrModelUnavailable)
}

// matchValue returns the offered value equal to want, ignoring case. A want without a parameter suffix
// also matches an offered value whose base (without a trailing "[...]" or "(...)") equals it, but only
// when exactly one value does: several such values are returned as many, and pick is empty. There is
// no prefix matching.
func matchValue(offered []string, want string) (pick string, many []string) {
	w := strings.TrimSpace(want)
	if w == "" {
		return "", nil
	}
	for _, v := range offered {
		if strings.EqualFold(v, w) {
			return v, nil
		}
	}
	if stripParams(w) != w {
		return "", nil // a parameterized request must match in full
	}
	var hits []string
	for _, v := range offered {
		if strings.EqualFold(stripParams(v), w) {
			hits = append(hits, v)
		}
	}
	if len(hits) == 1 {
		return hits[0], nil
	}
	return "", hits
}

// Invoke drives the full ACP turn and judges the identity with modelcall.Finish. A timeout, including
// a handshake that stalls past StartupTimeout, returns modelcall.ExitCodeTimeout and an error wrapping
// context.DeadlineExceeded; a cancellation returns modelcall.ExitCodeCanceled and context.Canceled; a
// missing binary returns modelcall.ExitCodeNotFound; a protocol or handshake failure (e.g. an
// account-gated `session/new`) returns a non-nil error; a requested model the agent does not offer, or
// a base name that matches several offered variants, returns modelcall.ExitCodeRefused and an error
// wrapping modelcall.ErrModelUnavailable before the prompt is sent; a non-empty Effort or a Fast call
// returns modelcall.ExitCodeRefused before the agent is started, since ACP defines neither setting. A failed or refused valid call still records the
// request in an Identity with StatusUnknown, and keeps whatever reply text had already arrived.
//
// A turn whose stopReason is anything but end_turn (cancelled, refusal, max_tokens,
// max_turn_requests) returns ExitCode 1 with a nil error and no Payload, its reason appended to
// Stderr; a refusal sets Signal to modelcall.SignalContentRefused. FinishReason reports the
// stopReason, normalized, for every turn that sent one.
//
// Stdout holds the full aggregated reply (capped at 32 MiB). Payload is the first valid JSON object
// in the reply, a convenience for JSON-answering prompts; it is nil when the reply holds none. Usage
// holds the token counts of the session/prompt response's `usage` (input, output, cache reads and
// writes, thought tokens), when the agent sends one, including for a turn that did not end normally;
// ACP agents report no cost.
func (a *Adapter) Invoke(ctx context.Context, c modelcall.Call) (res modelcall.Result, err error) {
	// Optional per-invocation diagnostic, emitted on every return path, including a call refused
	// before the agent starts (bin is then empty).
	var bin string
	start := time.Now()
	if w := modelcall.DebugWriter(ctx); w != nil {
		defer func() { emitDebug(w, a.Recipe.Name, bin, a.Recipe.ACPArgs, res, err, time.Since(start)) }()
	}
	if verr := c.Validate(); verr != nil {
		return modelcall.Result{ExitCode: modelcall.ExitCodeRefused, Stderr: []byte(verr.Error())}, verr
	}
	if c.Effort != "" {
		e := fmt.Errorf("%s: refusing to call: effort %q was requested but ACP defines no effort setting, so the agent would never receive it", a.Recipe.Name, c.Effort)
		return unjudged(c, "", modelcall.Result{ExitCode: modelcall.ExitCodeRefused, Stderr: []byte(e.Error())}), e
	}
	if c.Fast {
		e := fmt.Errorf("%s: refusing to call: fast mode was requested but ACP defines no speed setting, so the agent would never receive it", a.Recipe.Name)
		return unjudged(c, "", modelcall.Result{ExitCode: modelcall.ExitCodeRefused, Stderr: []byte(e.Error())}), e
	}
	bin, berr := a.resolveBinary()
	if berr != nil {
		return unjudged(c, "", modelcall.Result{ExitCode: modelcall.ExitCodeNotFound, Stderr: []byte(berr.Error())}), berr
	}
	parent := ctx
	ctx, cancel := context.WithTimeout(ctx, a.timeout())
	defer cancel()

	// A caller's WorkDir is made absolute, so the directory the agent runs in and the cwd sent in
	// session/new name the same place.
	workDir := c.WorkDir
	if workDir != "" {
		abs, aerr := filepath.Abs(workDir)
		if aerr != nil {
			e := fmt.Errorf("%s: working directory %q: %w", a.Recipe.Name, workDir, aerr)
			return unjudged(c, "", modelcall.Result{ExitCode: 1, Stderr: []byte(e.Error())}), e
		}
		workDir = abs
	}
	cwd, cleanupCwd, derr := proc.WorkDir(workDir)
	if derr != nil {
		e := fmt.Errorf("%s: private working directory: %w", a.Recipe.Name, derr)
		return unjudged(c, "", modelcall.Result{ExitCode: 1, Stderr: []byte(e.Error())}), e
	}
	defer cleanupCwd()

	s, sig, oerr := a.openSession(ctx, bin, cwd, maxCapture)
	if oerr != nil {
		ec := 1
		switch {
		case errors.Is(oerr, context.Canceled):
			ec = modelcall.ExitCodeCanceled
		case errors.Is(oerr, context.DeadlineExceeded):
			ec = modelcall.ExitCodeTimeout
		}
		return unjudged(c, "", modelcall.Result{ExitCode: ec, Stderr: []byte(oerr.Error()), Signal: sig}), oerr
	}
	defer s.Close()
	cl, sn := s.cl, s.sn

	// Request a read-only mode; the agent honors it, this package does not enforce it. A config-option
	// response refreshes the session's options, so selection and the default-model report use them.
	sn = a.requestReadOnlyMode(cl, sn)

	obs := modelcall.Observation{}
	var sel selection
	if c.Model != "" {
		var serr error
		sel, serr = a.selectModel(cl, sn, c.Model)
		if serr != nil {
			if ctx.Err() != nil { // a timeout or cancellation during selection is not an unoffered model
				s.Close()
				fres, ferr := a.failResult(ctx, parent, s.stderr.Bytes(), c.Prompt, serr)
				return unjudged(c, "", fres), ferr
			}
			s.Close()
			return unjudged(c, "", modelcall.Result{ExitCode: modelcall.ExitCodeRefused, Stderr: []byte(serr.Error())}), serr
		}
		obs = modelcall.Observation{Invoked: sel.value, Evidence: modelcall.EvidenceAccepted, Source: sel.source}
	} else if cur, src := sn.currentModel(); cur != "" {
		obs = modelcall.Observation{Evidence: modelcall.EvidenceReported, Source: src,
			Candidates: []modelcall.Candidate{{Model: cur}}}
	}
	current := sel.value
	if current == "" && len(obs.Candidates) > 0 {
		current = obs.Candidates[0].Model
	}

	// Send the prompt and aggregate the assistant's message chunks. An unsolicited model change during
	// the turn is kept as a report.
	reply := &cappedBuffer{max: maxCapture}
	drift := ""
	presult, perr := cl.call("session/prompt", map[string]any{
		"sessionId": sn.SessionID,
		"prompt":    []any{map[string]any{"type": "text", "text": c.Prompt}},
	}, func(u sessionUpdate) {
		switch u.SessionUpdate {
		case "agent_message_chunk":
			if u.Content.Type == "text" {
				_, _ = reply.Write([]byte(u.Content.Text))
			}
		case "config_option_update":
			if o := modelOption(u.ConfigOptions); o != nil && o.CurrentValue != "" && !strings.EqualFold(o.CurrentValue, current) {
				drift = o.CurrentValue
			}
		}
	})
	// A response that arrives after the deadline or a cancellation (an agent answering during its
	// termination grace period, which exists on Unix only; on Windows the agent is killed at once) is
	// still a timed-out or cancelled call.
	if perr == nil && ctx.Err() != nil {
		perr = ctx.Err()
	}
	// The agent is stopped and reaped before its stderr is read, so the result holds all of it.
	s.Close()
	if perr != nil {
		fres, ferr := a.failResult(ctx, parent, s.stderr.Bytes(), c.Prompt, fmt.Errorf("%s: session/prompt: %w", a.Recipe.Name, perr))
		fres.Stdout = reply.Bytes()
		// A response that did arrive (late) still reports what the turn used and why it stopped; a
		// failed request leaves presult empty, so both stay unreported.
		fres.Usage, fres.FinishReason = promptUsage(presult), finish.Reason(stopReason(presult))
		return unjudged(c, sel.value, fres), ferr
	}
	if drift != "" {
		obs.Evidence, obs.Source = modelcall.EvidenceReported, "acp config_option_update"
		obs.Candidates = []modelcall.Candidate{{Model: drift}}
	}

	full := reply.Bytes()
	res = modelcall.Result{Stdout: full, Stderr: s.stderr.Bytes(), Usage: promptUsage(presult),
		FinishReason: finish.Reason(stopReason(presult))}
	for _, b := range [...]struct {
		name string
		buf  *cappedBuffer
	}{{"reply", reply}, {"stderr", s.stderr}} {
		if b.buf.Truncated() {
			res.Stderr = fmt.Appendf(res.Stderr, "\n%s: %s truncated at %d bytes\n", a.Recipe.Name, b.name, b.buf.max)
		}
	}
	// A turn that did not end normally (cancelled, refused, cut off by a token or turn limit) is a
	// failed call: its reply is partial, so it carries no Payload and a non-zero ExitCode.
	if stop := stopReason(presult); stop != "" && finish.Reason(stop) != modelcall.FinishEndTurn {
		res.ExitCode = 1
		// The agent's stderr is classified like any failure's (the stop-reason line added below is our
		// own), and a refusal is ranked with it, so a capacity or quota diagnostic still comes first.
		res.Signal = clihint.ForFailure(clihint.Failure{Stderr: string(res.Stderr), Prompt: c.Prompt, ExitCode: 1, Adapter: a.Recipe.Name})
		if finish.Reason(stop) == modelcall.FinishRefusal {
			res.Signal = clihint.Stronger(res.Signal, modelcall.SignalContentRefused)
		}
		res.Stderr = fmt.Appendf(res.Stderr, "\n%s: the turn ended with stopReason %q, not end_turn\n", a.Recipe.Name, stop)
		// A failed turn did not accept our selection in any meaningful sense.
		if obs.Evidence == modelcall.EvidenceAccepted {
			obs.Evidence = modelcall.EvidenceNone
		}
		return modelcall.Finish(c, res, obs)
	}
	// Agentic ACP CLIs narrate and may fence their answer, so the first valid JSON object becomes
	// Payload, a convenience for JSON-answering prompts, while Stdout keeps the full reply. Payload is
	// nil without a JSON object.
	res.Payload = extractJSONObject(string(full))
	return modelcall.Finish(c, res, obs)
}

// stopReason returns the stopReason of a session/prompt response, or "" when it has none.
func stopReason(result json.RawMessage) string {
	var r struct {
		StopReason string `json:"stopReason"`
	}
	_ = json.Unmarshal(result, &r)
	return strings.TrimSpace(r.StopReason)
}

// promptUsage returns the token counts of a session/prompt response's `usage` object, each flagged
// only when present. Every count is taken as the agent reports it: agents differ on whether cached and
// reasoning ("thought") tokens are inside inputTokens and outputTokens (gemini 0.73.0 reported
// thoughtTokens 40 outside outputTokens 2 and totalTokens 10422 = input + output), so the separate
// counts are reported alongside and never added in. ACP agents report no cost in the response (gemini
// 0.73.0 and copilot 1.0.124, measured 2026-12-10; their usage_update notifications report
// context-window size only), so CostUSD is never filled.
func promptUsage(result json.RawMessage) modelcall.Usage {
	var r struct {
		Usage *struct {
			InputTokens       *int64 `json:"inputTokens"`
			OutputTokens      *int64 `json:"outputTokens"`
			CachedReadTokens  *int64 `json:"cachedReadTokens"`
			CachedWriteTokens *int64 `json:"cachedWriteTokens"`
			ThoughtTokens     *int64 `json:"thoughtTokens"`
		} `json:"usage"`
	}
	var u modelcall.Usage
	if json.Unmarshal(result, &r) != nil || r.Usage == nil {
		return u
	}
	set := func(p *int64, n *int64, has *bool) {
		if p != nil {
			*n, *has = *p, true
		}
	}
	set(r.Usage.InputTokens, &u.InputTokens, &u.HasInputTokens)
	set(r.Usage.OutputTokens, &u.OutputTokens, &u.HasOutputTokens)
	set(r.Usage.CachedReadTokens, &u.CacheReadTokens, &u.HasCacheReadTokens)
	set(r.Usage.CachedWriteTokens, &u.CacheWriteTokens, &u.HasCacheWriteTokens)
	set(r.Usage.ThoughtTokens, &u.ReasoningTokens, &u.HasReasoningTokens)
	return u
}

// requestReadOnlyMode asks for a read-only session mode (ask, else plan): through a config option of
// category "mode" when the agent offers one, as ACP recommends when both APIs exist, else through the
// legacy modes API. It is best effort: a refusal leaves the session in the agent's default mode.
// Changing the mode can change other options, such as the current model or the models offered, so it
// returns sn with its config options replaced by any complete set the agent reports meanwhile: a
// config_option_update during either request, or the set_config_option response (even an empty one).
func (a *Adapter) requestReadOnlyMode(cl *client, sn sessionNewResult) sessionNewResult {
	onUpdate := func(u sessionUpdate) {
		if u.SessionUpdate == "config_option_update" {
			sn.ConfigOptions = u.ConfigOptions
		}
	}
	if o := optionOf(sn.ConfigOptions, "mode"); o != nil {
		modes := make([]acpMode, 0, len(o.Options))
		for _, v := range o.values() {
			modes = append(modes, acpMode{ID: v})
		}
		if value := pickReadOnlyMode(modes); value != "" {
			raw, err := cl.call("session/set_config_option", map[string]any{
				"sessionId": sn.SessionID, "configId": o.ID, "value": value,
			}, onUpdate)
			if err != nil {
				return sn
			}
			var resp struct {
				ConfigOptions *[]configOption `json:"configOptions"`
			}
			if json.Unmarshal(raw, &resp) == nil && resp.ConfigOptions != nil {
				sn.ConfigOptions = *resp.ConfigOptions
			}
			return sn
		}
	}
	if modeID := pickReadOnlyMode(sn.Modes.AvailableModes); modeID != "" {
		_, _ = cl.call("session/set_mode", map[string]any{"sessionId": sn.SessionID, "modeId": modeID}, onUpdate)
	}
	return sn
}

// unjudged records the request on a call that failed or was refused: Finish with no evidence, so
// Requested, Match and Invoked are populated and the status is unknown. The caller returns the call's
// own error unchanged.
func unjudged(c modelcall.Call, invoked string, res modelcall.Result) modelcall.Result {
	out, _ := modelcall.Finish(c, res, modelcall.Observation{Invoked: invoked})
	return out
}

// extractJSONObject returns the first valid JSON object embedded in text — tolerating leading
// narration prose and ``` fences that agentic ACP agents emit around their answer — or nil if none is
// present. A balanced brace span that is not valid JSON (prose such as "{x}") is skipped and the scan
// continues after its opening brace. The total scan work is bounded (extractWork bytes inspected), so
// a brace-heavy malformed reply costs linear time at most; when the bound is reached the reply has no
// Payload, and Stdout still holds all of it.
func extractJSONObject(s string) []byte {
	budget := extractWork
	for off := 0; off < len(s) && budget > 0; {
		i := strings.IndexByte(s[off:], '{')
		if i < 0 {
			return nil
		}
		start := off + i
		if obj := balancedObject(s, start, &budget); obj != "" && json.Valid([]byte(obj)) {
			return []byte(obj)
		}
		off = start + 1
	}
	return nil
}

// extractWork bounds the bytes extractJSONObject inspects in all.
const extractWork = 16 << 20

// balancedObject returns the brace-balanced span of s beginning at the '{' at start, or "" when it
// never closes or *budget runs out; each byte inspected is charged to *budget. It is string-aware, so
// braces inside string literals do not unbalance the scan.
func balancedObject(s string, start int, budget *int) string {
	depth, inStr, esc := 0, false, false
	for i := start; i < len(s); i++ {
		if *budget--; *budget < 0 {
			return ""
		}
		c := s[i]
		if inStr {
			switch {
			case esc:
				esc = false
			case c == '\\':
				esc = true
			case c == '"':
				inStr = false
			}
			continue
		}
		switch c {
		case '"':
			inStr = true
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				return s[start : i+1]
			}
		}
	}
	return ""
}

// emitDebug prints a per-invocation ACP diagnostic (launch argv, exit/identity, captured
// stderr + aggregated response) mirroring the shell adapter's debug block.
func emitDebug(w io.Writer, name, bin string, acpArgs []string, res modelcall.Result, err error, dur time.Duration) {
	id := res.Identity
	fmt.Fprintf(w, "\n── acp adapter debug: %s ──\n", name)
	fmt.Fprintf(w, "  launch:   %s %s\n", bin, strings.Join(acpArgs, " "))
	fmt.Fprintf(w, "  exit:     %d   (%s)\n", res.ExitCode, dur.Round(time.Millisecond))
	if err != nil {
		fmt.Fprintf(w, "  error:    %v\n", err)
	}
	fmt.Fprintf(w, "  identity: invoked=%q served=%q evidence=%s status=%s\n", id.Invoked(), id.Served(), id.Evidence(), id.Status())
	fmt.Fprintf(w, "  stderr (%d bytes):\n%s", len(res.Stderr), indentCapped(res.Stderr))
	fmt.Fprintf(w, "  response (%d bytes):\n%s", len(res.Stdout), indentCapped(res.Stdout))
	fmt.Fprintf(w, "──\n")
}

// debugCap bounds how much of each captured stream the debug block prints.
const debugCap = 4 << 10

func indentCapped(b []byte) string {
	s := string(b)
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

var _ modelcall.Adapter = (*Adapter)(nil)
var _ modelcall.Prober = (*Adapter)(nil)

// killGrace is how long a stopped agent has to exit after the termination request before its process
// group is force-killed and both protocol pipes are closed.
const killGrace = 3 * time.Second

// shutdownWriteTimeout bounds the best-effort shutdown notification to an agent that stopped reading.
const shutdownWriteTimeout = time.Second

// acpSession is a live ACP session over a spawned CLI. Close terminates it.
type acpSession struct {
	cmd       *exec.Cmd
	stdin     io.WriteCloser
	stdout    io.ReadCloser
	cl        *client
	stderr    *cappedBuffer
	sn        sessionNewResult
	cancelCmd context.CancelFunc // cancels the command's context; os/exec then calls cmd.Cancel
	unwatch   func() bool        // disarms the stop registered on the call's context

	mu        sync.Mutex
	reaped    bool
	hardKill  *time.Timer
	stopOnce  sync.Once
	closeOnce sync.Once
}

// stop makes the agent exit and guarantees that a pending read returns. It asks the process group to
// terminate (through the command's context and cmd.Cancel) and, after killGrace, force-kills the group
// and closes the agent's stdout, so neither an agent that ignores the request nor a descendant that
// still holds the pipe can block the caller. It is idempotent and safe to call from any goroutine.
func (s *acpSession) stop() {
	s.stopOnce.Do(func() {
		s.cancelCmd()
		s.mu.Lock()
		defer s.mu.Unlock()
		if s.reaped {
			return
		}
		s.hardKill = time.AfterFunc(killGrace, func() {
			s.mu.Lock()
			defer s.mu.Unlock()
			if s.reaped {
				return // never signal a process group whose leader has been reaped
			}
			_ = forceKillProcessGroup(s.cmd.Process)
			// Closing both protocol pipes unblocks a pending read and a pending write (a large prompt
			// to an agent, or a surviving descendant, that stopped reading).
			_ = s.stdout.Close()
			_ = s.stdin.Close()
		})
	})
}

// Close ends the session: a bounded best-effort `shutdown` notification (a request could hang on a
// CLI that does not implement it), stdin EOF, stop, and reaping. It is idempotent.
func (s *acpSession) Close() {
	s.closeOnce.Do(func() {
		done := make(chan struct{})
		go func() { _ = s.cl.notify("shutdown", nil); close(done) }()
		select {
		case <-done:
		case <-time.After(shutdownWriteTimeout):
		}
		_ = s.stdin.Close() // also unblocks a shutdown write to an agent that stopped reading
		s.stop()
		_ = s.cmd.Wait()
		_ = s.stdout.Close()
		s.mu.Lock()
		s.reaped = true
		if s.hardKill != nil {
			s.hardKill.Stop()
		}
		s.mu.Unlock()
		s.unwatch()
	})
}

// protocolVersion is the ACP protocol version this client speaks and requires the agent to agree to.
const protocolVersion = 1

// checkProtocolVersion reads an initialize result and returns an error unless the agent agreed to
// protocolVersion. A missing or malformed version is refused too: the session that follows would use
// semantics the agent never agreed to.
func checkProtocolVersion(raw json.RawMessage) error {
	var r struct {
		ProtocolVersion *int `json:"protocolVersion"`
	}
	if err := json.Unmarshal(raw, &r); err != nil {
		return fmt.Errorf("malformed initialize result: %v", err)
	}
	if r.ProtocolVersion == nil {
		return errors.New("the agent named no protocol version")
	}
	if *r.ProtocolVersion != protocolVersion {
		return fmt.Errorf("the agent speaks ACP protocol version %d; this client supports only version %d", *r.ProtocolVersion, protocolVersion)
	}
	return nil
}

// initializeParams advertises no client filesystem or terminal capability, so the client never reads or
// writes files on the agent's behalf. An agent may still read the workspace with its own tools.
func initializeParams() map[string]any {
	return map[string]any{
		"protocolVersion":    protocolVersion,
		"clientCapabilities": map[string]any{"fs": map[string]any{"readTextFile": false, "writeTextFile": false}},
	}
}

// openSession spawns the CLI in cwd and completes the handshake (initialize, session/new) under a
// startup watchdog. The process is bound to ctx, so a prompt can use the full Timeout, and is stopped
// (see acpSession.stop) when ctx ends; the watchdog stops it if the handshake stalls, as a first-run
// login or folder-trust prompt does, and is disarmed once session/new returns. It returns the session,
// any classified failure signal, and an error; on error nothing is left running.
func (a *Adapter) openSession(ctx context.Context, bin, cwd string, stderrCap int) (*acpSession, modelcall.Signal, error) {
	cmdCtx, cancelCmd := context.WithCancel(ctx)
	cmd := exec.CommandContext(cmdCtx, bin, a.Recipe.ACPArgs...)
	cmd.Dir = cwd // containment: the agent never starts in the caller's directory
	cmd.Env = proc.HardenedEnv()
	// The protocol pipes are created here rather than with StdinPipe/StdoutPipe so that every path
	// closes every descriptor: the child's ends right after Start (or on any failure before it), the
	// adapter's ends in Close.
	inR, stdin, err := os.Pipe()
	if err != nil {
		cancelCmd()
		return nil, "", err
	}
	stdout, outW, err := os.Pipe()
	if err != nil {
		_ = inR.Close()
		_ = stdin.Close()
		cancelCmd()
		return nil, "", err
	}
	cmd.Stdin, cmd.Stdout = inR, outW
	stderr := &cappedBuffer{max: stderrCap}
	cmd.Stderr = stderr
	cmd.SysProcAttr = sysProcAttr()
	cmd.Cancel = func() error { return killProcessGroup(cmd.Process) }
	cmd.WaitDelay = 5 * time.Second
	err = cmd.Start()
	_ = inR.Close() // the child holds its own copies now, or never will
	_ = outW.Close()
	if err != nil {
		_ = stdin.Close()
		_ = stdout.Close()
		cancelCmd()
		return nil, "", err
	}
	s := &acpSession{cmd: cmd, stdin: stdin, stdout: stdout, stderr: stderr, cancelCmd: cancelCmd,
		cl: newClient(acpframe.NewFramer(acpframe.FramingNewline, stdout, stdin))}
	s.unwatch = context.AfterFunc(ctx, s.stop)

	startupCtx, cancelStartup := context.WithTimeout(ctx, a.startupTimeout())
	stopWatch := context.AfterFunc(startupCtx, s.stop)
	disarm := func() { stopWatch(); cancelStartup() }

	// A response that arrives after the startup deadline or the call's end (an agent answering during
	// its termination grace period) is a failed handshake, as if the request itself had failed.
	late := func(err error) error {
		if err == nil {
			if e := startupCtx.Err(); e != nil {
				return e
			}
		}
		return err
	}
	initRaw, err := s.cl.call("initialize", initializeParams(), nil)
	if err = late(err); err != nil {
		stalled := startupCtx.Err() == context.DeadlineExceeded
		disarm()
		s.Close()
		sig, e := a.handshakeErr("initialize", ctx, stalled, stderr.Bytes(), err)
		return nil, sig, e
	}
	if verr := checkProtocolVersion(initRaw); verr != nil {
		disarm()
		s.Close()
		return nil, "", fmt.Errorf("%s: initialize: %w", a.Recipe.Name, verr)
	}
	snRaw, err := s.cl.call("session/new", map[string]any{"cwd": cwd, "mcpServers": []any{}}, nil)
	err = late(err)
	stalled := startupCtx.Err() == context.DeadlineExceeded
	disarm() // handshake done — the watchdog must not affect the subsequent prompt
	if err != nil {
		s.Close()
		sig, e := a.handshakeErr("session/new", ctx, stalled, stderr.Bytes(), err)
		return nil, sig, e
	}
	_ = json.Unmarshal(snRaw, &s.sn)
	if s.sn.SessionID == "" {
		s.Close()
		return nil, "", fmt.Errorf("%s: session/new returned no sessionId", a.Recipe.Name)
	}
	return s, "", nil
}

// handshakeErr classifies a failed handshake. A cancellation or an expired call deadline comes first
// and keeps its sentinel error; a stalled startup wraps context.DeadlineExceeded too. A prompt
// signature captured on stderr (an interactive prompt prints, then hangs) is the advisory signal and
// names the fix, but never hides the timeout or cancellation behind it.
func (a *Adapter) handshakeErr(stage string, ctx context.Context, stalled bool, stderr []byte, cause error) (modelcall.Signal, error) {
	hint := clihint.First(string(stderr)+rpcDiagnostic(cause), "")
	switch {
	case ctx.Err() == context.Canceled:
		return hint, context.Canceled
	case ctx.Err() == context.DeadlineExceeded:
		return orTimeout(hint), fmt.Errorf("%s: %s: %w", a.Recipe.Name, stage, context.DeadlineExceeded)
	case stalled && hint != "":
		return hint, fmt.Errorf("%s: %s blocked (%s) — run the CLI's own setup once (login / folder-trust), then retry: %w", a.Recipe.Name, stage, hint, context.DeadlineExceeded)
	case stalled:
		return modelcall.SignalTimeout, fmt.Errorf("%s: %s: startup stalled after %s — the CLI may be waiting on login or a folder-trust prompt; complete its own setup once: %w", a.Recipe.Name, stage, a.startupTimeout(), context.DeadlineExceeded)
	case hint != "":
		return hint, fmt.Errorf("%s: %s blocked (%s) — run the CLI's own setup once (login / folder-trust), then retry: %w", a.Recipe.Name, stage, hint, cause)
	default:
		return "", fmt.Errorf("%s: %s: %w", a.Recipe.Name, stage, cause)
	}
}

// orTimeout returns sig, or modelcall.SignalTimeout when there is none.
func orTimeout(sig modelcall.Signal) modelcall.Signal {
	if sig == "" {
		return modelcall.SignalTimeout
	}
	return sig
}

// failResult maps a post-handshake failure to a Result, distinguishing timeout/cancel from a fault.
// stderr is the agent's captured stderr, read after the agent was reaped.
func (a *Adapter) failResult(ctx, parent context.Context, stderr []byte, prompt string, e error) (modelcall.Result, error) {
	res := modelcall.Result{ExitCode: 1, Stderr: stderr}
	diag := rpcDiagnostic(e) // before e is replaced: a late RPC error still says why
	switch {
	case ctx.Err() == context.DeadlineExceeded:
		res.ExitCode = modelcall.ExitCodeTimeout
		e = proc.DeadlineError(a.Recipe.Name, parent, a.timeout())
	case ctx.Err() == context.Canceled:
		res.ExitCode = modelcall.ExitCodeCanceled
		return res, context.Canceled
	}
	res.Signal = clihint.ForFailure(clihint.Failure{Stderr: string(stderr) + diag, Prompt: prompt, ExitCode: res.ExitCode,
		Adapter: a.Recipe.Name, TimedOut: ctx.Err() == context.DeadlineExceeded})
	return res, e
}

// rpcDiagnostic returns the message and data of a JSON-RPC error the agent sent, prefixed with a
// newline, or "" when err carries none. An agent reports a provider's refusal (a rate limit, a used-up
// quota, an overloaded service) this way, so it is classified alongside stderr. It is the agent's own
// error, not model output.
func rpcDiagnostic(err error) string {
	var re *rpcError
	if !errors.As(err, &re) {
		return ""
	}
	s := "\n" + re.Message
	if len(re.Data) > 0 {
		s += "\n" + string(re.Data)
	}
	return s
}

// Probe implements modelcall.Prober with a bounded ACP handshake through openSession, in a fresh empty
// temp dir, sending no prompt. Success does not prove a real prompt will not block on an approval the
// handshake never reaches.
func (a *Adapter) Probe(ctx context.Context) modelcall.ProbeResult {
	bin, err := a.resolveBinary()
	if err != nil {
		return modelcall.ProbeResult{OK: false, Stage: "resolve", Detail: err.Error()}
	}
	cwd, cleanup, derr := proc.WorkDir("") // a fresh temp dir — never the user's project
	if derr != nil {
		return modelcall.ProbeResult{OK: false, Stage: "resolve", Detail: derr.Error()}
	}
	defer cleanup()
	// The handshake is bounded by the startup watchdog; the probe as a whole by the per-call timeout.
	ctx, cancel := context.WithTimeout(ctx, a.timeout())
	defer cancel()
	s, sig, oerr := a.openSession(ctx, bin, cwd, 64<<10)
	if oerr != nil {
		return modelcall.ProbeResult{OK: false, Stage: "handshake", Signal: sig, Detail: oerr.Error()}
	}
	defer s.Close()
	detail := "acp session ok"
	if m, _ := s.sn.currentModel(); m != "" {
		detail += " (model: " + stripParams(m) + ")"
	}
	return modelcall.ProbeResult{OK: true, Stage: "session_new", Detail: detail}
}

// stripParams drops one trailing ACP parameter suffix, `[...]` or `(...)` (`composer-2.5[fast=true]` →
// `composer-2.5`). A bracket elsewhere in the name is kept.
func stripParams(s string) string {
	s = strings.TrimSpace(s)
	for _, p := range [][2]string{{"[", "]"}, {"(", ")"}} {
		if strings.HasSuffix(s, p[1]) {
			if i := strings.LastIndex(s, p[0]); i > 0 {
				return strings.TrimSpace(s[:i])
			}
		}
	}
	return s
}

// pickReadOnlyMode chooses a read-only session mode, preferring "ask" over "plan": both prevent edits,
// but "plan" lets the agent search the workspace and narrate a plan instead of answering. Either is a
// request the agent honors, not something this package enforces.
func pickReadOnlyMode(modes []acpMode) string {
	have := make(map[string]bool, len(modes))
	for _, m := range modes {
		have[m.ID] = true
	}
	for _, cand := range []string{"ask", "plan"} {
		if have[cand] {
			return cand
		}
	}
	return ""
}

// maxCapture bounds captured stderr so a runaway CLI cannot OOM the host.
const maxCapture = 32 << 20 // 32 MiB

// cappedBuffer captures up to max bytes and drops the rest (reporting full length so the child never
// sees a short write). It is safe for concurrent use: os/exec writes a process's stderr from its own
// goroutine while the adapter may read it.
type cappedBuffer struct {
	mu        sync.Mutex
	buf       []byte
	max       int
	truncated bool
}

func (c *cappedBuffer) Write(p []byte) (int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	room := c.max - len(c.buf)
	if room >= len(p) {
		c.buf = append(c.buf, p...)
		return len(p), nil
	}
	if room > 0 {
		c.buf = append(c.buf, p[:room]...)
	}
	c.truncated = true
	return len(p), nil
}

// Truncated reports whether anything was dropped at the cap.
func (c *cappedBuffer) Truncated() bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.truncated
}

// Bytes returns a copy of what has been captured so far.
func (c *cappedBuffer) Bytes() []byte {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]byte(nil), c.buf...)
}
