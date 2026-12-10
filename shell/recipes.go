package shell

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"

	"github.com/Tim-Butterfield/modelcall"
	"github.com/Tim-Butterfield/modelcall/internal/finish"
	"github.com/Tim-Butterfield/modelcall/internal/naming"
)

// Recipes returns the built-in per-CLI recipes, freshly built on each call. A recipe whose CLI reports
// nothing about the serving model declares modelcall.EvidenceNone and has no parser, so its calls are
// recorded as unknown rather than confirmed by our own argument.
//
// There is no Cursor recipe. Cursor's terminal agent is being replaced by the Grok Build TUI (grok),
// whose installer can also claim the `agent` and `cursor-agent` names; use grok-cli, which reports the
// served model.
//
// CI=1 is set only for gemini-cli, which reads no identity from the CLI's output (so CI mode cannot
// remove a recorded identity signal) and was checked under CI=1. It is not set for codex-cli, which
// also reads no identity but whose behavior under CI mode is unverified; for claude-code,
// whose usage envelope is untested under CI; for grok-cli, whose usage envelope is parsed from stdout
// and which showed no difference under CI=1; for copilot-cli, whose event stream is parsed from stdout
// and which disables auto-update explicitly instead; for agy-cli and devin-cli, whose self-report is
// parsed from stdout; or for ollama, where it has no defined effect.
//
// An empty Call.Model passes no model flag, so the CLI uses its own default; ollama, which has no
// default, refuses an empty Model before spawning.
//
// No built-in recipe puts the prompt in argv, where the OS limits its size and other users can read it
// in the process list. Every CLI but devin-cli reads it from stdin (agy-cli as one stream-json
// message); devin-cli, whose print mode does not read stdin, reads it from a private temporary file
// passed as --prompt-file.
//
// Call.Effort is passed by codex-cli (`-c model_reasoning_effort=`), claude-code (`--effort`),
// grok-cli and copilot-cli (`--reasoning-effort`, one of the levels each CLI accepts) and devin-cli (rendered into the
// model slug). The other recipes have no effort setting — agy-cli binds the reasoning tier into the
// model name, gemini-cli and ollama take none — so they refuse a non-empty Effort
// before spawning rather than run without it.
//
// Call.Fast is passed by claude-code (`--settings {"fastMode":true}`) and codex-cli (`-c
// service_tier="priority"`, Codex's "Fast" tier). The other CLIs have no fast setting a recipe can
// pass, so they refuse a Fast call before spawning; where a CLI offers a faster model, name it as the
// Model instead.
//
// The agy-cli and devin-cli self-reports exist only when the caller's prompt asks the model to answer
// with the identity wrapper
//
//	{"modelIdentity":{"model":"<name>","effort":"<level>","source":"<how it knows>"},"result":<answer>}
//
// The recipe records modelIdentity as a self-report and returns the inner result as Result.Payload. A
// bare object whose only keys are model, effort and source is also read as a self-report; any other
// output records no identity.
func Recipes() map[string]Recipe {
	return map[string]Recipe{
		"ollama":      ollamaRecipe(),
		"codex-cli":   codexRecipe(),
		"claude-code": claudeRecipe(),
		"grok-cli":    grokRecipe(),
		"copilot-cli": copilotRecipe(),
		"devin-cli":   devinRecipe(),
		"agy-cli":     agyRecipe(),
		"gemini-cli":  geminiRecipe(),
	}
}

// EgressFor reports where a named adapter's content goes. ok is false for adapters this package does
// not own, whose destination is whatever the operator chose; callers must render that as unknown,
// never as local.
func EgressFor(adapter string) (modelcall.Egress, bool) {
	r, ok := Recipes()[adapter]
	if !ok || (r.Egress.Destination == "" && !r.Egress.Local) {
		return modelcall.Egress{}, false
	}
	return r.Egress, true
}

// noEffort returns a Select that passes c.Model unchanged and refuses a non-empty Effort, which the
// recipe's CLI has no way to receive.
func noEffort(why string) func(modelcall.Call) (string, error) {
	return func(c modelcall.Call) (string, error) {
		if c.Effort != "" {
			return "", fmt.Errorf("effort %q was requested but %s", c.Effort, why)
		}
		return c.Model, nil
	}
}

// ollamaEgress reports where `ollama run` sends a prompt: the server OLLAMA_HOST names, this machine
// when it is unset or a loopback address. Either way a cloud model tag is forwarded to Ollama's cloud.
func ollamaEgress() modelcall.Egress {
	const cloud = "a cloud model tag is forwarded to Ollama's cloud service"
	host := strings.TrimSpace(os.Getenv("OLLAMA_HOST"))
	if host == "" || isLoopbackHost(host) {
		return modelcall.Egress{Local: true, Destination: "this machine", Note: cloud}
	}
	return modelcall.Egress{Destination: "the Ollama server at " + host + " (OLLAMA_HOST)", Note: cloud}
}

// isLoopbackHost reports whether an OLLAMA_HOST value (host, host:port or a URL) names localhost, a
// loopback IP address, or the unspecified address, which a client reaches on this machine.
func isLoopbackHost(h string) bool {
	if u, err := url.Parse(h); err == nil && u.Host != "" {
		h = u.Host
	}
	if host, _, err := net.SplitHostPort(h); err == nil {
		h = host
	}
	h = strings.Trim(h, "[]")
	if strings.EqualFold(h, "localhost") {
		return true
	}
	ip := net.ParseIP(h)
	return ip != nil && (ip.IsLoopback() || ip.IsUnspecified())
}

func ollamaRecipe() Recipe {
	return Recipe{
		Name: "ollama", Detect: "ollama",
		Egress: ollamaEgress(),
		// `ollama run <tag>` runs exactly the local tag it was given and reports nothing else, so the
		// only fact is that it accepted our selector; the tag is never recorded as a served model.
		Evidence: modelcall.EvidenceAccepted,
		Source:   "ollama run tag",
		// ollama has no default model, so an empty Model is refused before anything is spawned, and no
		// effort setting.
		Select: func(c modelcall.Call) (string, error) {
			if strings.TrimSpace(c.Model) == "" {
				return "", errors.New("ollama has no default model; name a local model tag")
			}
			return noEffort("ollama has no effort setting")(c)
		},
		// --nowordwrap is required: without it `ollama run` emits cursor-control escapes into
		// piped stdout, corrupting the answer text (verified against ollama 0.31.1). With no prompt
		// argument, `ollama run` reads the whole piped stdin as the prompt (verified against 0.40.16).
		BuildArgs: func(_ modelcall.Call, sel string) []string {
			return []string{"run", "--nowordwrap", sel}
		},
		PromptOnStdin: true,
		// Locally installed model tags via the local runtime (no network, no tokens).
		Discovery: &Discovery{Args: []string{"list"}, Kind: "local", Parse: parseOllamaList},
	}
}

func codexRecipe() Recipe {
	return Recipe{
		Name: "codex-cli", Detect: "codex",
		Egress: modelcall.Egress{Destination: "OpenAI"},
		// No identity evidence: the stderr banner's `model:` line echoes the requested argument even
		// for a nonexistent model, so it cannot detect substitution. Do not add a parser unless the
		// banner is shown to reflect the served model.
		Evidence: modelcall.EvidenceNone,
		BuildArgs: func(c modelcall.Call, sel string) []string {
			// A read-only sandbox, with reasoning effort added only when set.
			// --skip-git-repo-check lets Codex run in the fresh non-repository directories calls use;
			// without it Codex exits with no output.
			args := []string{"exec", "-s", "read-only", "--skip-git-repo-check"}
			args = withModelFlag(args, "-m", sel)
			if c.Effort != "" {
				args = append(args, "-c", "model_reasoning_effort="+c.Effort)
			}
			// Fast is Codex's "Fast" service tier, whose id is "priority" for every model in its
			// catalog (codex 0.175.0). Requested, not verified: a model that does not advertise the
			// tier gets a warning and the tier is left out of the request.
			if c.Fast {
				args = append(args, "-c", `service_tier="priority"`)
			}
			// No prompt argument: `codex exec` reads its instructions from stdin.
			return args
		},
		PromptOnStdin: true,
		takesFast:     true,
		// Discovery uses the offline bundled catalog, never a networked refresh. A Codex version
		// without the subcommand reports discovery as failed.
		Discovery: &Discovery{Args: []string{"debug", "models", "--bundled"}, Kind: "bundled", Parse: parseCodexBundled},
	}
}

func claudeRecipe() Recipe {
	return Recipe{
		Name: "claude-code", Detect: "claude",
		Egress: modelcall.Egress{Destination: "Anthropic"},
		// `--output-format json` emits an envelope whose `modelUsage` object is keyed by every model
		// that produced output for the call, with its output tokens.
		Evidence:  modelcall.EvidenceProving,
		Source:    "claude-code modelUsage",
		Normalize: stripContextSuffix,
		Resolves:  claudeResolves,
		BuildArgs: func(c modelcall.Call, sel string) []string {
			// `-p` with no prompt argument: claude reads the piped prompt from stdin.
			args := []string{"-p", "--permission-mode", "plan",
				"--disallowedTools", "Edit Write NotebookEdit", "--output-format", "json"}
			// Pin the model when one is requested, so claude-code does not fall back to the user's
			// externally-configured default.
			args = withModelFlag(args, "--model", sel)
			// Effort is requested, not verified: the CLI falls back to the highest supported
			// level at or below the request without reporting it.
			if c.Effort != "" {
				args = append(args, "--effort", c.Effort)
			}
			// Print mode leaves fast mode off unless the session opts in (the envelope reports
			// fast_mode_disabled_reason "sdk_opt_in_required"); the fastMode setting is that opt-in.
			// The envelope's usage.speed then reports "fast", or "standard" when the model has no
			// fast mode (claude 2.1.341, 2026-12-10).
			if c.Fast {
				args = append(args, "--settings", `{"fastMode":true}`)
			}
			// Only a directory the caller chose is added; a private temporary one needs no grant.
			if c.WorkDir != "" {
				args = append(args, "--add-dir", c.WorkDir)
			}
			return args
		},
		PromptOnStdin: true,
		ParseIdentity: parseModelUsage,
		ParsePayload:  parseClaudePayload,
		parseUsage:    parseClaudeUsage, // cost and tokens
		parseFinish:   claudeFinish,
		takesFast:     true,
	}
}

// grokEfforts are the reasoning levels `grok --reasoning-effort` accepts (grok 1.0.96 rejects any
// other value with "unknown effort level ... use one of: xhigh, high, medium, low").
var grokEfforts = []string{"low", "medium", "high", "xhigh"}

// grokRecipe drives xAI's Grok CLI in single-turn headless mode.
//
// Read-only posture, measured against grok 1.0.96; Grok Build 2.0.13 accepts the same flags and returns
// the same json envelope, and the live smoke test passes on it. grok imports permission allow-rules from Claude
// Code's ~/.claude/settings.json, and under --permission-mode dontAsk alone an imported rule such as
// Bash(mkdir:*) or Bash(find:*) executed. The built-in tool allowlist `--tools read,grep,glob` is
// therefore load-bearing: with no shell, write or edit tool present, no imported rule can fire. dontAsk
// refuses anything else that no rule pre-approves, such as MCP tools, because a headless run cannot
// ask; grokEnv also stops grok loading MCP servers from Claude Code's and Cursor's settings files. Those
// switches miss Claude Code plugins, whose hooks run in a headless call, so grokHomeEnv runs grok with
// an empty home: Claude Code's and Cursor's files are then not found at all, and the allowlist remains
// the guard against rules in grok's own configuration. `--sandbox read-only` is not used: with tool approval it let grok overwrite a file and run `touch`. `--permission-mode plan`
// is not used: grok answers with a plan instead of the requested output.
//
// The `--output-format json` envelope's `modelUsage` object names the model reported for the response,
// with the same shape as claude-code's. Under a grok.com sign-in the CLI sends the requested id
// ("grok-4.7") to the xAI API and the response names "grok-4.7-build": that rename is the echo test the
// evidence needs, so a reply whose producing names all have a `-build` segment is proving. Under a cursor.com sign-in (grok 2.0
// unified channel) the call goes through Cursor-managed inference, and `modelUsage` names the requested
// id unchanged ("grok-4.7"), even for a request of "grok-4.7-high", so nothing shows the name came from
// the serving model; grokEvidence records such a name as reported. grokCanon treats the `-build`
// serving name as the requested base id.
//
// `-m` takes the base ids `grok models` lists, with the level in `--reasoning-effort`. grok 2.0 also
// accepts an effort-suffixed name such as "grok-4.7-high" (Cursor's backend catalog uses that form) and
// reports the base name, which could never match the request, so grokSelect refuses one before
// spawning and points to Effort.
//
// A call can outlast the default 600-second timeout: under a cursor.com sign-in, grok-4.7 at effort
// high took about 19 minutes per call in a code review (grok 2.0.15, 2026-12-10) and then succeeded.
// A caller that expects slow turns sets Adapter.Timeout; an expired timeout reports ExitCodeTimeout.
//
// Headless grok refuses `--add-dir` ("a session works only in its cwd"); the call's WorkDir is already
// the process's working directory, so nothing is lost. A bare `-p` reads the prompt from stdin.
//
// Flags carry what the read-only posture depends on, because grok refuses an unknown flag and the
// call then fails rather than running with less protection. grokEnv adds defense in depth through
// environment variables, which a grok version that does not know them ignores.
func grokRecipe() Recipe {
	return Recipe{
		Name: "grok-cli", Detect: "grok",
		Egress: modelcall.Egress{Destination: "xAI",
			Note: "under a cursor.com sign-in the prompt goes first to Cursor-managed inference, which passes it on to the serving model; a third-party model id (Anthropic, Google, OpenAI) is routed onward to that provider, and a [model.*] entry in grok's config.toml can send any id to the endpoint it names"},
		// Proving at most: grokEvidence weakens a reply whose name has no `-build` segment to reported.
		Evidence:    modelcall.EvidenceProving,
		evidenceFor: grokEvidence,
		Source:      "grok-cli modelUsage",
		Normalize:   grokCanon,
		Select:      grokSelect,
		Env:         grokEnv(),
		homeEnv:     grokHomeEnv,
		BuildArgs: func(c modelcall.Call, sel string) []string {
			args := withModelFlag(nil, "-m", sel)
			if c.Effort != "" {
				args = append(args, "--reasoning-effort", c.Effort)
			}
			args = append(args, "--output-format", "json",
				"--tools", "read,grep,glob", "--permission-mode", "dontAsk",
				"--disable-web-search", "--no-subagents", "--no-memory")
			// `-p` with no prompt words: grok reads the piped prompt from stdin.
			return append(args, "-p")
		},
		PromptOnStdin: true,
		// grok prints its JSON envelope, and can exit 0, for a cancelled or failed turn too, so the
		// deep probe counts only an answer parseGrokPayload accepts.
		answerInPayloadOnly: true,
		ParseIdentity:       parseModelUsage,
		ParsePayload:        parseGrokPayload,
		parseUsage:          parseGrokUsage, // tokens; grok reports no cost
		parseFinish:         grokFinish,
		// `grok models` prints the ids `-m` accepts. It reports the login and may consult xAI for the
		// catalog, so it is best effort rather than an offline listing.
		Discovery: &Discovery{Args: []string{"models"}, Kind: "best_effort", Parse: parseGrokModels},
	}
}

// grokEnv returns grok-cli's environment overrides (names from grok's configuration reference):
//
//   - GROK_MEMORY=0 forces cross-session memory off for the process, as --no-memory does, so a renamed
//     flag cannot bring memory back. Only an enterprise requirements.toml outranks it.
//   - GROK_CLAUDE_MCPS_ENABLED, GROK_CLAUDE_HOOKS_ENABLED, GROK_CURSOR_MCPS_ENABLED and
//     GROK_CURSOR_HOOKS_ENABLED (false) stop grok loading MCP servers and hooks from Claude Code's and
//     Cursor's settings files. MCP tools are not removed by --tools, and an allow rule imported from
//     ~/.claude/settings.json would pre-approve one even under dontAsk; imported hooks would run the
//     user's own commands inside every call. These switches do not cover plugins: grok 2.0.15 still
//     loads Claude Code plugins, with their hooks and MCP servers, under them. grokHomeEnv's empty
//     home does.
//   - GROK_DISABLE_AUTOUPDATER=1 keeps a call from updating the installed CLI, and
//     GROK_DISABLE_EXPERIMENTS=1 keeps remote experiments from changing its settings or channel.
func grokEnv() map[string]string {
	return map[string]string{
		"GROK_MEMORY":               "0",
		"GROK_CLAUDE_MCPS_ENABLED":  "false",
		"GROK_CLAUDE_HOOKS_ENABLED": "false",
		"GROK_CURSOR_MCPS_ENABLED":  "false",
		"GROK_CURSOR_HOOKS_ENABLED": "false",
		"GROK_DISABLE_AUTOUPDATER":  "1",
		"GROK_DISABLE_EXPERIMENTS":  "1",
	}
}

// grokHomeEnv is grok-cli's homeEnv: grok runs with an empty temporary HOME (USERPROFILE on Windows)
// and GROK_HOME pointing at the real ~/.grok, unless the spawn's environment (inherited, less
// UnsetEnv, plus the recipe's Env) already has a non-empty GROK_HOME, which is then kept unchanged. An
// empty GROK_HOME counts as unset and is replaced, as it would leave grok looking under the empty home
// and lose the sign-in. The real home directory is looked up only when the default is needed.
//
// grok 2.0.15 loads Claude Code plugins from ~/.claude/plugins (those enabled in
// ~/.claude/settings.json) whatever the GROK_CLAUDE_* switches say, and no flag, environment variable
// or GROK_CONFIG overlay key turns that off. A plugin brings hooks and MCP servers: a headless `grok -p`
// counts the folder as trusted for the user's own hooks, so a plugin's SessionStart and
// UserPromptSubmit commands run in every call, outside the --tools allowlist, and the latter receives
// the prompt. Under the empty home grok finds none of that, nor ~/.claude/Claude.md (sent to the model
// as instructions), Claude skills, the permission rules in ~/.claude/settings.json, or anything else it
// or a tool would find through HOME, such as git's global configuration or credential helpers. The
// grok sign-in, configuration and folder-trust store live in GROK_HOME and still apply; so does the
// macOS keychain. Measured on grok 2.0.15 under a cursor.com sign-in (2026-12-10): `grok inspect`
// lists no plugin, hook, MCP server, Claude.md or Claude skill, a billed call's debug log shows
// "plugins: discovery complete discovered=0" and no hook load, the call answers, and the empty
// directory stays empty; an untrusted project folder stays untrusted. On Windows (grok 2.0.15, arm64,
// cursor.com sign-in, 2026-12-10) grok finds the user's settings through USERPROFILE, not HOME: the
// empty USERPROFILE removed a user hook and 14 skills found in the profile, an empty HOME alone
// removed nothing, and the real smoke test passed with no temporary home left behind.
func grokHomeEnv(getenv func(string) string) (map[string]string, error) {
	if getenv("GROK_HOME") != "" {
		return nil, nil
	}
	realHome, err := os.UserHomeDir()
	if err != nil {
		return nil, fmt.Errorf("GROK_HOME is not set and the home directory is unknown: %w", err)
	}
	return map[string]string{"GROK_HOME": filepath.Join(realHome, ".grok")}, nil
}

// grokSelect passes c.Model unchanged. Before spawning it refuses an effort grok does not accept, and
// a model name ending in a reasoning level ("grok-4.7-high"), which grok would accept but report as the
// base name, with a hint to pass the level as Effort.
func grokSelect(c modelcall.Call) (string, error) {
	if c.Effort != "" && !slices.Contains(grokEfforts, c.Effort) {
		return "", fmt.Errorf("effort %q is not a grok-cli reasoning level (%s)", c.Effort, strings.Join(grokEfforts, ", "))
	}
	m := strings.TrimSpace(c.Model)
	for _, e := range grokEfforts {
		if base, ok := cutSuffixFold(m, "-"+e); ok && base != "" {
			return "", fmt.Errorf("model %q ends in the reasoning level %q; grok-cli takes the level separately: use Model %q with Effort %q", c.Model, e, base, e)
		}
	}
	return c.Model, nil
}

// cutSuffixFold is strings.CutSuffix with the suffix matched case-insensitively.
func cutSuffixFold(s, suffix string) (string, bool) {
	if len(s) >= len(suffix) && strings.EqualFold(s[len(s)-len(suffix):], suffix) {
		return s[:len(s)-len(suffix)], true
	}
	return s, false
}

// grokBuildSegment matches the `-build` segment of an xAI API serving name: "grok-4.7-build" (the
// name for a request of "grok-4.7") or "grok-4.7-build-fast".
var grokBuildSegment = regexp.MustCompile(`(?i)-build(?:-|$)`)

// grokEvidence is grok-cli's per-call evidence: proving only when every reported name has a `-build`
// segment, the xAI API's serving form. The echo test behind that is the rename of a base id ("grok-4.7"
// comes back as "grok-4.7-build"); a requested "-build" id such as "grok-4.7-build-fast" comes back
// unchanged, but such ids exist only in the xAI catalog (a cursor.com sign-in refuses them), so the
// segment marks a reply the xAI API named rather than one Cursor-managed inference passed back. Any
// other name, such as the unchanged "grok-4.7" a cursor.com sign-in reports, is reported: it may repeat
// the request, so it is recorded and never fails a call.
//
// Only the producers the judge weighs are checked: blank names are dropped, and a name with no output
// tokens is dropped when another has some, so a non-producing key cannot turn a proven substitution
// into a report.
func grokEvidence(cands []modelcall.Candidate) modelcall.Evidence {
	var names []string
	producing := false
	for _, c := range cands {
		producing = producing || (strings.TrimSpace(c.Model) != "" && c.Weight > 0)
	}
	for _, c := range cands {
		if m := strings.TrimSpace(c.Model); m != "" && (!producing || c.Weight > 0) {
			names = append(names, m)
		}
	}
	if len(names) == 0 {
		return modelcall.EvidenceReported
	}
	for _, m := range names {
		if !grokBuildSegment.MatchString(m) {
			return modelcall.EvidenceReported
		}
	}
	return modelcall.EvidenceProving
}

// grokCanon removes one trailing "-build" (any case), the name the xAI API reports when it serves a
// base model id: a request for "grok-4.7" is served as "grok-4.7-build". This is a documented
// equal-name alias, not a family match: a "-build" name cannot itself be requested (the CLI refuses it
// as an unknown model id), and a different model, such as "grok-4.7-build-fast", keeps its own name, so
// a substitution is still a mismatch.
func grokCanon(s string) string {
	s = strings.TrimSpace(s)
	const suffix = "-build"
	if len(s) > len(suffix) && strings.EqualFold(s[len(s)-len(suffix):], suffix) {
		return s[:len(s)-len(suffix)]
	}
	return s
}

// parseGrokPayload returns the answer from a grok `--output-format json` envelope: its `text` field,
// or `result` (documented as the same text, kept for print-mode scripts) when `text` is absent. It
// returns nil unless the turn ended normally: `stopReason` must normalize to end_turn, as
// Result.FinishReason reports it (grok documents that an
// unrecognized stop reason is not a success, and can exit 0 with "cancelled" and a partial `text`),
// the object must not be an error (`type` "error" or `is_error` true), and `modelUsage` must be
// present. A nil payload makes the caller fall back to raw stdout.
func parseGrokPayload(stdout, _ []byte, _ modelcall.Call) []byte {
	var env struct {
		Type       string                     `json:"type"`
		IsError    bool                       `json:"is_error"`
		Text       *string                    `json:"text"`
		Result     *string                    `json:"result"`
		StopReason string                     `json:"stopReason"`
		ModelUsage map[string]json.RawMessage `json:"modelUsage"`
	}
	if json.Unmarshal(stdout, &env) != nil || len(env.ModelUsage) == 0 || finish.Reason(env.StopReason) != modelcall.FinishEndTurn ||
		env.IsError || env.Type == "error" {
		return nil
	}
	answer := env.Text
	if answer == nil {
		answer = env.Result
	}
	if answer == nil || *answer == "" {
		return nil
	}
	return []byte(*answer)
}

// copilotEfforts are the levels `copilot --reasoning-effort` accepts (Copilot CLI 1.0.120 rejects any
// other value before sending anything).
var copilotEfforts = []string{"none", "minimal", "low", "medium", "high", "xhigh", "max"}

// copilotRecipe drives GitHub Copilot CLI in non-interactive mode, with the prompt on stdin.
//
// Read-only posture, measured against Copilot CLI 1.0.120. `--available-tools view,grep,glob` is
// load-bearing: it removes every other tool, including shell, file edits and MCP tools, so nothing the
// model asks for can write. Without it, a request to create and delete files was refused only because
// the headless run could not ask for approval, which COPILOT_ALLOW_ALL or a saved approval would
// change. COPILOT_ALLOW_ALL is therefore forced off (its documented "false" value); with exactly "true"
// it also trusts the working directory and loads that directory's hooks. The COPILOT_PROVIDER_*
// variables, COPILOT_PROVIDERS_CONFIG and COPILOT_OFFLINE are removed, because each would send the
// prompt to a different provider than GitHub's. Custom instructions and the built-in MCP servers are
// disabled, and the ask_user tool is off.
//
// Identity is reported, not proving. Each `--output-format json` assistant.message event names the
// model the answer is attributed to, and with `--model auto` it names the model auto routing chose
// (`mai-code-2-flash`, which the same plan refuses as an explicit --model). The names are the CLI's
// own, and no request was seen to come back under a name other than the one routed to, so the channel
// is not shown to reflect a substitution.
//
// Each call costs one premium request on the account. An empty Model passes no --model flag, so the
// CLI uses its configured default (COPILOT_MODEL, the saved setting, or auto).
func copilotRecipe() Recipe {
	return Recipe{
		Name: "copilot-cli", Detect: "copilot",
		Egress: modelcall.Egress{
			Destination: "GitHub Copilot",
			Note:        "GitHub forwards the prompt to the model's provider; a model added with your own key in Copilot's settings is sent to that provider instead",
		},
		Evidence: modelcall.EvidenceReported,
		Source:   "copilot-cli assistant.message model",
		Env:      map[string]string{"COPILOT_ALLOW_ALL": "false", "COPILOT_AUTO_UPDATE": "false"},
		UnsetEnv: []string{"COPILOT_PROVIDER_*", "COPILOT_PROVIDERS_CONFIG", "COPILOT_OFFLINE"},
		Select: func(c modelcall.Call) (string, error) {
			if c.Effort != "" && !slices.Contains(copilotEfforts, c.Effort) {
				return "", fmt.Errorf("effort %q is not a copilot-cli reasoning level (%s)", c.Effort, strings.Join(copilotEfforts, ", "))
			}
			return c.Model, nil
		},
		BuildArgs: func(c modelcall.Call, sel string) []string {
			args := withModelFlag(nil, "--model", sel)
			if c.Effort != "" {
				args = append(args, "--reasoning-effort", c.Effort)
			}
			// No -p: with the prompt on stdin, copilot runs one non-interactive turn.
			return append(args, "--output-format", "json", "--available-tools", "view,grep,glob",
				"--disable-builtin-mcps", "--no-custom-instructions", "--no-ask-user", "--no-auto-update")
		},
		PromptOnStdin: true,
		ParseIdentity: parseCopilotIdentity,
		ParsePayload:  parseCopilotPayload,
		parseUsage:    parseCopilotUsage, // output tokens only
	}
}

// copilotEvent is the part of a Copilot CLI `--output-format json` event the recipe reads.
type copilotEvent struct {
	Type     string `json:"type"`
	ExitCode *int   `json:"exitCode"`
	Data     struct {
		Model        string            `json:"model"`
		Content      string            `json:"content"`
		Phase        string            `json:"phase"`
		OutputTokens int64             `json:"outputTokens"`
		ToolRequests []json.RawMessage `json:"toolRequests"`
	} `json:"data"`
}

// copilotEvents decodes the JSON-lines event stream, skipping lines that are not events.
func copilotEvents(stdout []byte) []copilotEvent {
	var evs []copilotEvent
	for line := range strings.SplitSeq(string(stdout), "\n") {
		var ev copilotEvent
		if json.Unmarshal([]byte(strings.TrimSpace(line)), &ev) == nil && ev.Type != "" {
			evs = append(evs, ev)
		}
	}
	return evs
}

// parseCopilotIdentity returns one candidate per model named by an assistant.message event, weighted by
// the output tokens reported for it, in order of first appearance.
func parseCopilotIdentity(stdout, _ []byte, _ modelcall.Call) []modelcall.Candidate {
	var cands []modelcall.Candidate
	idx := map[string]int{}
	for _, ev := range copilotEvents(stdout) {
		m := strings.TrimSpace(ev.Data.Model)
		if ev.Type != "assistant.message" || m == "" {
			continue
		}
		i, ok := idx[m]
		if !ok {
			i = len(cands)
			idx[m] = i
			cands = append(cands, modelcall.Candidate{Model: m})
		}
		cands[i].Weight += ev.Data.OutputTokens
	}
	return cands
}

// parseCopilotPayload returns the content of the last final_answer assistant.message, only when the
// run's result event reports exit code 0 and no session.error was emitted. Otherwise it returns nil
// and the caller falls back to raw stdout.
func parseCopilotPayload(stdout, _ []byte, _ modelcall.Call) []byte {
	var answer string
	ok := false
	for _, ev := range copilotEvents(stdout) {
		switch ev.Type {
		case "assistant.message":
			if ev.Data.Phase == "final_answer" && len(ev.Data.ToolRequests) == 0 {
				answer = ev.Data.Content
			}
		case "session.error":
			return nil
		case "result":
			ok = ev.ExitCode != nil && *ev.ExitCode == 0
		}
	}
	if !ok || answer == "" {
		return nil
	}
	return []byte(answer)
}

// withModelFlag appends flag and sel when a selector was rendered. An empty selector adds nothing, so
// the CLI uses its own default model rather than receiving an empty value.
func withModelFlag(args []string, flag, sel string) []string {
	if sel == "" {
		return args
	}
	return append(args, flag, sel)
}

// stripContextSuffix drops a trailing bracketed or parenthesized parameter suffix, such as the
// context-window marker in "claude-opus-4-8[1m]". It changes syntax only, never the model named.
func stripContextSuffix(s string) string {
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

// claudeDated is the Anthropic snapshot rule: served is requested followed by "-YYYYMMDD".
var claudeDated = naming.DatedSnapshot(naming.IsCompactDate)

// claudeResolves is claude-code's Resolves rule. The `modelUsage` keys name the model the Anthropic
// API reported, which for an undated alias is its dated snapshot: a real envelope keyed its helper
// model as "claude-haiku-4-5-20251001". A request for the undated name is therefore satisfied by that
// snapshot, with any context-window suffix such as "[1m]" removed from both names first; a request for
// a snapshot is satisfied only by that snapshot.
func claudeResolves(requested, served string) bool {
	return claudeDated(stripContextSuffix(requested), stripContextSuffix(served))
}

// parseClaudePayload unwraps the model's response from a claude-code envelope's `result` field. It
// returns nil for output that is not such an envelope, and for an envelope that reports an error
// (`is_error`), whose `result` is an error message rather than an answer.
func parseClaudePayload(stdout, _ []byte, _ modelcall.Call) []byte {
	var env struct {
		Result     string                     `json:"result"`
		IsError    bool                       `json:"is_error"`
		ModelUsage map[string]json.RawMessage `json:"modelUsage"`
	}
	// Only treat it as an envelope when the claude wrapper shape is present.
	if json.Unmarshal(stdout, &env) != nil || len(env.ModelUsage) == 0 || env.Result == "" || env.IsError {
		return nil
	}
	return []byte(env.Result)
}

// parseModelUsage returns every model in a JSON envelope's `modelUsage` object, sorted by name, each
// weighted by its output tokens. claude-code and grok-cli share this shape. The envelope can list an
// auxiliary model beside the answering one, so the judge, not the parser, decides which producer
// dominates; the requested model plays no part here.
func parseModelUsage(stdout, _ []byte, _ modelcall.Call) []modelcall.Candidate {
	var env struct {
		ModelUsage map[string]struct {
			OutputTokens int64 `json:"outputTokens"`
		} `json:"modelUsage"`
	}
	if json.Unmarshal(stdout, &env) != nil || len(env.ModelUsage) == 0 {
		return nil
	}
	keys := make([]string, 0, len(env.ModelUsage))
	for k := range env.ModelUsage {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	out := make([]modelcall.Candidate, 0, len(keys))
	for _, k := range keys {
		out = append(out, modelcall.Candidate{Model: k, Weight: env.ModelUsage[k].OutputTokens})
	}
	return out
}

func devinRecipe() Recipe {
	return Recipe{
		Name: "devin-cli", Detect: "devin",
		Egress: modelcall.Egress{Destination: "the Devin CLI gateway", Note: "routes onward to the provider behind the chosen model"},
		// Devin exposes only a weak self-report, read from the identity wrapper the caller's prompt
		// requests (see Recipes).
		Evidence: modelcall.EvidenceSelfReport,
		Source:   "devin-cli self-report",
		Select:   devinSelect,
		// The CLI offers no confirmed read-only mode, so none is requested. Print mode cannot answer the
		// CLI's workspace-trust prompt, and calls run in fresh directories that are never trusted, so
		// the check is skipped for this invocation only.
		BuildArgs: func(_ modelcall.Call, sel string) []string {
			return append(withModelFlag(nil, "--model", sel), "--respect-workspace-trust", "false", "-p")
		},
		// Print mode does not read a piped stdin (devin 3000.11.3 exits "it needs a prompt"), so the
		// prompt goes in a private file the adapter passes as --prompt-file, never in argv.
		promptFileFlag: "--prompt-file",
		ParseIdentity:  parseDevinSelfReport,
		ParsePayload:   selfReportEnvelopePayload, // strip the identity wrapper before schema parsing
	}
}

// parseDevinSelfReport extracts a weak self-reported model from a Devin response (an identity wrapper
// or a bare object) and renders it with RenderDevinModel into the slug form the CLI is invoked with,
// so "Claude Opus 4.8" with "Medium" reads as "claude-opus-4-8-medium". The raw reported model is used
// when the display name cannot be rendered.
func parseDevinSelfReport(stdout, _ []byte, _ modelcall.Call) []modelcall.Candidate {
	sr, ok := parseSelfReportEnvelope(stdout)
	if !ok {
		return nil
	}
	if slug, err := RenderDevinModel(sr.Model, sr.Effort); err == nil {
		return []modelcall.Candidate{{Model: slug}}
	}
	return []modelcall.Candidate{{Model: sr.Model}}
}

// parseAgySelfReport extracts a weak self-reported model from an Agy answer (wrapper or bare) and
// joins model and effort into the display-name form `--model` takes (e.g. "Gemini 3.1 Pro" + "High" →
// "Gemini 3.1 Pro High"). It is recorded as a self-report, never compared with the request.
func parseAgySelfReport(stdout, _ []byte, _ modelcall.Call) []modelcall.Candidate {
	answer, ok := agyResponse(stdout)
	if !ok {
		return nil
	}
	sr, ok := parseSelfReportEnvelope(answer)
	if !ok {
		return nil
	}
	return []modelcall.Candidate{{Model: agyModelString(sr)}}
}

// agyStreamInput encodes the prompt as the one stream-json user message agy reads from stdin:
// {"event":"user","message":{"content":"<prompt>"}} and a newline. JSON escaping keeps a multi-line
// prompt on one line, so it is exactly one turn.
func agyStreamInput(prompt string) []byte {
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	type message struct {
		Content string `json:"content"`
	}
	// Encoding a struct of strings cannot fail.
	_ = enc.Encode(struct {
		Event   string  `json:"event"`
		Message message `json:"message"`
	}{"user", message{prompt}})
	return b.Bytes()
}

// agyResponse returns the answer from agy's stream-json output: the `response` of the last `result`
// event, only when its status is "SUCCESS". The answer is returned as is, even when it is empty or
// only whitespace. ok is false for any other output, including a later result event that is
// malformed or truncated, so an earlier success never stands in for the final one.
func agyResponse(stdout []byte) ([]byte, bool) {
	var answer string
	ok := false
	for line := range strings.SplitSeq(string(stdout), "\n") {
		line = strings.TrimSpace(line)
		var head struct {
			Event string `json:"event"`
		}
		if json.Unmarshal([]byte(line), &head) != nil {
			if strings.HasPrefix(line, "{") && strings.Contains(line, `"result"`) {
				ok = false // a truncated or corrupt result event (a plain-text line is not one)
			}
			continue
		}
		if head.Event != "result" {
			continue
		}
		var ev struct {
			Result *struct {
				Status   string  `json:"status"`
				Response *string `json:"response"`
			} `json:"result"`
		}
		if json.Unmarshal([]byte(line), &ev) != nil || ev.Result == nil {
			ok = false
			continue
		}
		ok = ev.Result.Status == "SUCCESS" && ev.Result.Response != nil
		if ok {
			answer = *ev.Result.Response
		}
	}
	if !ok {
		return nil, false
	}
	return []byte(answer), true
}

// parseAgyPayload returns the answer from agy's stream-json output, with a self-report wrapper reduced
// to its inner result. It returns nil when the turn did not succeed, so the caller falls back to raw
// stdout.
func parseAgyPayload(stdout, _ []byte, _ modelcall.Call) []byte {
	answer, ok := agyResponse(stdout)
	if !ok {
		return nil
	}
	if inner := extractWrappedResult(answer); inner != nil {
		return inner
	}
	return answer
}

// selfReportEnvelopePayload returns a self-report wrapper's inner `result` object for schema parsing,
// or nil for a bare response, so the caller falls back to raw stdout.
func selfReportEnvelopePayload(stdout, _ []byte, _ modelcall.Call) []byte {
	return extractWrappedResult(stdout)
}

func agyRecipe() Recipe {
	return Recipe{
		Name: "agy-cli", Detect: "agy",
		Egress:   modelcall.Egress{Destination: "Google (Antigravity)"},
		Evidence: modelcall.EvidenceSelfReport,
		Source:   "agy-cli self-report",
		Select:   noEffort(`agy-cli binds the reasoning tier into the model name, such as "Gemini 3.1 Pro (High)"`),
		// agy has no approval-mode flag, so no read-only mode is requested. Its self-report is read
		// from the identity wrapper the caller's prompt requests (see Recipes).
		//
		// `--print` takes the prompt only as an argument and ignores a piped stdin, so the recipe uses
		// stream-json input instead: one NDJSON user message on stdin, which runs one turn and requires
		// stream-json output (agy 1.5.23). The answer is the `response` of the final result event.
		BuildArgs: func(_ modelcall.Call, sel string) []string {
			return append(withModelFlag(nil, "--model", sel), "--input-format", "stream-json", "--output-format", "stream-json")
		},
		PromptOnStdin: true,
		stdinBody:     agyStreamInput,
		// The stdout is an event stream, so only a successful result event is an answer.
		answerInPayloadOnly: true,
		ParseIdentity:       parseAgySelfReport, // weak self-report (wrapper or bare) → display-name form
		ParsePayload:        parseAgyPayload,    // the answer, with the identity wrapper stripped
		parseUsage:          parseAgyUsage,      // tokens; agy reports no cost
		// `agy models` lists the display names `--model` accepts (variant suffixes like
		// "(High)"/"(Thinking)" encode the reasoning tier — name-bound, no separate effort).
		Discovery: &Discovery{Args: []string{"models"}, Kind: "best_effort", Parse: parseAgyModels},
	}
}

func geminiRecipe() Recipe {
	return Recipe{
		Name: "gemini-cli", Detect: "gemini",
		Egress: modelcall.Egress{Destination: "Google"},
		// The answering model is not reported, so identity stays uncaptured.
		Evidence: modelcall.EvidenceNone,
		// CI=1 is safe because no identity is read from the output. `--version` output is identical
		// under CI=1 (gemini 0.52.0).
		Env:    map[string]string{"CI": "1"},
		Select: noEffort("gemini-cli has no effort setting"),
		BuildArgs: func(_ modelcall.Call, sel string) []string {
			// --skip-trust: Gemini exits 55 with no output in an untrusted directory, and calls run in
			// fresh directories. It is safe because --approval-mode plan is read-only. No prompt
			// argument: the piped stdin is the prompt.
			return append(withModelFlag(nil, "--model", sel), "--approval-mode", "plan", "--skip-trust")
		},
		PromptOnStdin: true,
	}
}
