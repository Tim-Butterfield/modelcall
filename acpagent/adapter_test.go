package acpagent

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/Tim-Butterfield/modelcall"
	"github.com/Tim-Butterfield/modelcall/internal/acpframe"
)

// --- fake ACP agent (helper process) ---
//
// The integration tests re-exec THIS test binary with a sentinel arg ("fakeacp") so it acts as a
// minimal ACP agent over stdio — no real CLI, network, or token spend. A normal test run invokes
// TestHelperACPServer with no sentinel and it returns immediately (a no-op).
//
// Shapes, measured against real agents: `gemini --acp` answers session/new with only the legacy
// `models` block; Cursor's `agent acp` answers with BOTH the legacy block and `configOptions` (a
// "mode" option and a "model" option of type select). Option values carry "[...]" parameters.
//
// Modes: ok (legacy models only), config (configOptions + legacy), none (no model information),
// set_fails, readback_differs, drift (a config_option_update naming another model mid-prompt),
// session_error, hang_initialize, hang_session, slow_prompt, record_cwd (logs its working directory
// at initialize), noisy_stderr (writes stderr continuously), ignore_term_hang (ignores SIGTERM and
// hangs at initialize), chunk_then_error (streams a chunk, then fails the prompt), config_modes_only
// (offers its modes only as a config option of category "mode"), stop_<reason> (ends the turn with
// that stopReason).
//
// When FAKEACP_LOG is set, the agent appends one JSON line per request it receives.

func TestHelperACPServer(t *testing.T) {
	args := os.Args
	idx := -1
	for i, a := range args {
		if a == "fakeacp" {
			idx = i
			break
		}
	}
	if idx < 0 {
		return // ordinary test run — not the child; do nothing
	}
	model, answer, mode := "", "{}", "ok"
	if idx+1 < len(args) {
		model = args[idx+1]
	}
	if idx+2 < len(args) {
		answer = args[idx+2]
	}
	if idx+3 < len(args) {
		mode = args[idx+3]
	}
	runFakeACPServer(model, answer, mode)
	os.Exit(0)
}

// offered is what the fake advertises: the current model plus two others.
func offered(model string) []string {
	return []string{model, "gpt-5.6-sol[reasoning=medium]", "default[]"}
}

func modelOptionWire(current string, values []string) map[string]any {
	opts := make([]any, 0, len(values))
	for _, v := range values {
		opts = append(opts, map[string]any{"value": v, "name": v})
	}
	return map[string]any{"id": "model", "name": "Model", "category": "model", "type": "select", "currentValue": current, "options": opts}
}

func modeOptionWire() map[string]any {
	return map[string]any{"id": "mode", "name": "Mode", "category": "mode", "type": "select", "currentValue": "agent",
		"options": []any{map[string]any{"value": "agent"}, map[string]any{"value": "ask"}}}
}

func runFakeACPServer(model, answer, mode string) {
	fr := acpframe.NewFramer(acpframe.FramingNewline, os.Stdin, os.Stdout)
	logf := func(raw []byte) {
		if p := os.Getenv("FAKEACP_LOG"); p != "" {
			f, err := os.OpenFile(p, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
			if err == nil {
				_, _ = f.Write(append(raw, '\n'))
				_ = f.Close()
			}
		}
	}
	reply := func(id json.RawMessage, result any) {
		b, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": id, "result": result})
		_ = fr.WriteMessage(b)
	}
	replyErr := func(id json.RawMessage, msg string) {
		b, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": id, "error": map[string]any{"code": -32000, "message": msg}})
		_ = fr.WriteMessage(b)
	}
	notify := func(method string, params any) {
		b, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "method": method, "params": params})
		_ = fr.WriteMessage(b)
	}
	config := mode == "config" || mode == "set_fails" || mode == "readback_differs" || mode == "drift"
	replacedModels := false // mode_replaces_models: set once the session enters a read-only mode

	// stderr503_<mode>: a capacity diagnostic on stderr, then <mode>.
	if rest, ok := strings.CutPrefix(mode, "stderr503_"); ok {
		_, _ = os.Stderr.WriteString("Error: HTTP 503 Service Unavailable\n")
		mode = rest
	}
	if mode == "noisy_stderr" {
		go func() {
			for {
				_, _ = os.Stderr.WriteString("diagnostic line from a chatty agent\n")
				time.Sleep(time.Millisecond)
			}
		}()
	}
	if mode == "ignore_term_hang" {
		ignoreTerm()
	}
	for {
		raw, err := fr.ReadMessage()
		if err != nil {
			return
		}
		var m struct {
			ID     json.RawMessage `json:"id"`
			Method string          `json:"method"`
			Params struct {
				ConfigID string `json:"configId"`
				Value    string `json:"value"`
			} `json:"params"`
		}
		if json.Unmarshal(raw, &m) != nil {
			continue
		}
		logf(raw)
		switch m.Method {
		case "initialize":
			if mode == "hang_initialize" {
				time.Sleep(10 * time.Second)
				return
			}
			if mode == "ignore_term_hang" {
				time.Sleep(60 * time.Second)
				return
			}
			if mode == "late_initialize" { // answer, but only after the startup deadline
				ignoreTerm()
				time.Sleep(700 * time.Millisecond)
			}
			if mode == "record_cwd" {
				wd, _ := os.Getwd()
				b, _ := json.Marshal(map[string]any{"method": "cwd", "cwd": wd})
				logf(b)
			}
			switch mode {
			case "proto_v2":
				reply(m.ID, map[string]any{"protocolVersion": 2, "agentCapabilities": map[string]any{}})
			case "proto_missing":
				reply(m.ID, map[string]any{"agentCapabilities": map[string]any{}})
			default:
				reply(m.ID, map[string]any{"protocolVersion": 1, "agentCapabilities": map[string]any{}})
			}
		case "session/new":
			if mode == "hang_session" {
				time.Sleep(10 * time.Second)
				return
			}
			if mode == "session_error" {
				replyErr(m.ID, "account not supported")
				continue
			}
			if mode == "late_session" { // answer, but only after the startup deadline
				ignoreTerm()
				time.Sleep(700 * time.Millisecond)
			}
			if mode == "mode_replaces_models" { // ask mode offers a different model set
				reply(m.ID, map[string]any{"sessionId": "s1",
					"configOptions": []any{modeOptionWire(), modelOptionWire("model-a", []string{"model-a"})}})
				continue
			}
			if mode == "orphan_holds_stdin" {
				// Leave a process outside this group holding stdin, then stop reading and ignore
				// SIGTERM, so a large write from the adapter blocks until it closes the pipe.
				spawnOrphanHoldingStdin()
				ignoreTerm()
				reply(m.ID, map[string]any{"sessionId": "s1"})
				time.Sleep(60 * time.Second)
				return
			}
			result := map[string]any{
				"sessionId": "s1",
				"modes": map[string]any{
					"currentModeId":  "agent",
					"availableModes": []any{map[string]any{"id": "agent"}, map[string]any{"id": "ask"}, map[string]any{"id": "plan"}},
				},
			}
			if model != "" && mode != "none" {
				avail := []any{}
				for _, v := range offered(model) {
					avail = append(avail, map[string]any{"modelId": v, "name": v})
				}
				result["models"] = map[string]any{"currentModelId": model, "availableModels": avail}
				if config {
					result["configOptions"] = []any{modeOptionWire(), modelOptionWire(model, offered(model))}
				}
			}
			if mode == "mode_changes_model" {
				delete(result, "modes")
				result["configOptions"] = []any{modeOptionWire(), modelOptionWire(model, offered(model))}
			}
			if mode == "dual_mode_changes_model" { // both mode APIs; the config option must be preferred
				result["configOptions"] = []any{modeOptionWire(), modelOptionWire(model, offered(model))}
			}
			if mode == "config_modes_only" {
				delete(result, "modes")
				result["configOptions"] = []any{modeOptionWire()}
			}
			reply(m.ID, result)
		case "session/set_mode":
			if mode == "legacy_mode_update" { // the mode change also switches the model, reported as an update
				notify("session/update", map[string]any{"sessionId": "s1", "update": map[string]any{
					"sessionUpdate": "config_option_update",
					"configOptions": []any{modelOptionWire("fallback-model-1", offered(model))},
				}})
			}
			reply(m.ID, map[string]any{})
		case "session/set_model":
			reply(m.ID, map[string]any{})
		case "session/set_config_option":
			if mode == "mode_replaces_models" {
				if m.Params.ConfigID == "mode" {
					replacedModels = true
				}
				cur := "model-a"
				vals := []string{"model-a"}
				if replacedModels {
					cur, vals = "model-b", []string{"model-b"}
				}
				if m.Params.ConfigID == "model" {
					cur = m.Params.Value
				}
				reply(m.ID, map[string]any{"configOptions": []any{modeOptionWire(), modelOptionWire(cur, vals)}})
				continue
			}
			if m.Params.ConfigID == "mode" {
				// Changing the mode keeps the model, except in mode_changes_model.
				current := model
				if mode == "mode_changes_model" || mode == "dual_mode_changes_model" {
					current = "fallback-model-1"
				}
				reply(m.ID, map[string]any{"configOptions": []any{modeOptionWire(), modelOptionWire(current, offered(model))}})
				continue
			}
			if mode == "set_fails" {
				replyErr(m.ID, "cannot switch model")
				continue
			}
			readback := m.Params.Value
			if mode == "readback_differs" {
				readback = model
			}
			reply(m.ID, map[string]any{"configOptions": []any{modeOptionWire(), modelOptionWire(readback, offered(model))}})
		case "session/prompt":
			if mode == "slow_prompt" {
				time.Sleep(400 * time.Millisecond)
			}
			if mode == "slow_prompt_long" { // outlives a startup budget generous enough for slow CI runners
				time.Sleep(3500 * time.Millisecond)
			}
			if mode == "late_reply" || strings.HasPrefix(mode, "late_rpcerr:") { // reply only after the caller's deadline
				ignoreTerm()
				time.Sleep(700 * time.Millisecond)
			}
			if mode == "drift" {
				notify("session/update", map[string]any{"sessionId": "s1", "update": map[string]any{
					"sessionUpdate": "config_option_update",
					"configOptions": []any{modelOptionWire("fallback-model-1", offered(model))},
				}})
			}
			notify("session/update", map[string]any{"sessionId": "s1", "update": map[string]any{"sessionUpdate": "agent_thought_chunk", "content": map[string]any{"type": "text", "text": "thinking…"}}})
			notify("session/update", map[string]any{"sessionId": "s1", "update": map[string]any{"sessionUpdate": "agent_message_chunk", "content": map[string]any{"type": "text", "text": answer}}})
			if mode == "chunk_then_error" {
				replyErr(m.ID, "the turn failed")
				continue
			}
			if msg, ok := strings.CutPrefix(mode, "late_rpcerr:"); ok {
				replyErr(m.ID, msg)
				continue
			}
			if msg, ok := strings.CutPrefix(mode, "rpcerr:"); ok { // a provider refusal reported as an RPC error
				replyErr(m.ID, msg)
				continue
			}
			if stop, ok := strings.CutPrefix(mode, "stop_"); ok { // stop_cancelled, stop_refusal, ...
				reply(m.ID, map[string]any{"stopReason": stop})
				continue
			}
			if stop, ok := strings.CutPrefix(mode, "usage_"); ok { // usage_end_turn, usage_refusal
				// gemini 0.73.0's session/prompt response, recorded 2026-12-10.
				reply(m.ID, json.RawMessage(`{"stopReason":"`+stop+`","usage":{"inputTokens":10420,"outputTokens":2,"thoughtTokens":40,"totalTokens":10422},"_meta":{"quota":{"token_count":{"input_tokens":10420,"output_tokens":2}}}}`))
				continue
			}
			if mode == "late_reply" {
				reply(m.ID, map[string]any{"stopReason": "end_turn", "usage": map[string]any{"inputTokens": 7, "outputTokens": 3}})
				continue
			}
			reply(m.ID, map[string]any{"stopReason": "end_turn"})
		default:
			if len(m.ID) > 0 {
				replyErr(m.ID, "unknown method")
			}
		}
	}
}

// fakeAdapter builds an Adapter that launches this test binary as the fake ACP agent.
func fakeAdapter(model, answer, mode string) *Adapter {
	return &Adapter{
		Recipe: Recipe{
			Name:    "fake-acp",
			Detect:  "unused",
			ACPArgs: []string{"-test.run=TestHelperACPServer", "--", "fakeacp", model, answer, mode},
		},
		Path:    os.Args[0],
		Timeout: 30 * time.Second,
	}
}

// requestLog points the fake at a fresh request log and returns a reader of the methods it received.
func requestLog(t *testing.T) func() []map[string]any {
	t.Helper()
	p := filepath.Join(t.TempDir(), "requests.jsonl")
	t.Setenv("FAKEACP_LOG", p)
	return func() []map[string]any {
		b, _ := os.ReadFile(p)
		var out []map[string]any
		for line := range strings.SplitSeq(strings.TrimSpace(string(b)), "\n") {
			var m map[string]any
			if json.Unmarshal([]byte(line), &m) == nil {
				out = append(out, m)
			}
		}
		return out
	}
}

func methods(reqs []map[string]any) []string {
	var out []string
	for _, r := range reqs {
		out = append(out, r["method"].(string))
	}
	return out
}

func call(model string) modelcall.Call { return modelcall.Call{Model: model, Prompt: "review"} }

// A turn that ends with any stopReason but end_turn is a failed call: partial text in Stdout, no
// Payload, a non-zero exit and the reason in Stderr; a refusal is signalled.
func TestInvoke_AbnormalStopReasonFailsTheCall(t *testing.T) {
	for _, stop := range []string{"cancelled", "refusal", "max_tokens", "max_turn_requests"} {
		t.Run(stop, func(t *testing.T) {
			a := fakeAdapter("m1", `partial {"findings":[]}`, "stop_"+stop)
			res, err := a.Invoke(context.Background(), call("m1"))
			if err != nil {
				t.Fatalf("Invoke error: %v", err)
			}
			if res.ExitCode != 1 || res.Payload != nil || !strings.Contains(string(res.Stdout), "partial") {
				t.Fatalf("exit=%d payload=%q stdout=%q; want exit 1, no payload, partial stdout", res.ExitCode, res.Payload, res.Stdout)
			}
			if !strings.Contains(string(res.Stderr), `stopReason "`+stop+`"`) {
				t.Errorf("stderr %q does not name the stop reason", res.Stderr)
			}
			if want := map[bool]modelcall.Signal{true: modelcall.SignalContentRefused}[stop == "refusal"]; res.Signal != want {
				t.Errorf("signal = %q, want %q", res.Signal, want)
			}
			if res.Identity.Status() != modelcall.StatusUnknown {
				t.Errorf("status = %s, want unknown: a failed turn accepted nothing", res.Identity.Status())
			}
		})
	}
}

// The debug diagnostic is written even for a call refused before the agent starts.
func TestInvoke_DebugOnRefusal(t *testing.T) {
	var buf strings.Builder
	a := fakeAdapter("m1", "{}", "ok")
	c := call("m1")
	c.Effort = "high"
	if _, err := a.Invoke(modelcall.WithDebug(context.Background(), &buf), c); err == nil {
		t.Fatal("effort was not refused")
	}
	if !strings.Contains(buf.String(), "adapter debug: fake-acp") || !strings.Contains(buf.String(), "effort") {
		t.Errorf("no debug output for a refused call: %q", buf.String())
	}
}

func TestInvoke_ConfigOptions_SelectsAndRecordsAcceptance(t *testing.T) {
	reqs := requestLog(t)
	a := fakeAdapter("composer-2.5[fast=true]", `Searching the codebase… {"findings":[]}`, "config")
	res, err := a.Invoke(context.Background(), call("composer-2.5"))
	if err != nil {
		t.Fatalf("Invoke error: %v", err)
	}
	id := res.Identity
	if id.Status() != modelcall.StatusAccepted || id.Invoked() != "composer-2.5[fast=true]" || id.Served() != "" || id.Source() != "acp configOptions" {
		t.Errorf("identity = %s invoked=%q served=%q source=%q", id.Status(), id.Invoked(), id.Served(), id.Source())
	}
	if string(res.Payload) != `{"findings":[]}` {
		t.Errorf("Payload = %q, want the extracted JSON object", res.Payload)
	}
	ms := methods(reqs())
	if !slices.Contains(ms, "session/set_config_option") || slices.Contains(ms, "session/set_model") {
		t.Errorf("config options must be preferred over the legacy API, got %v", ms)
	}
}

func TestInvoke_Legacy_SelectsExactBase(t *testing.T) {
	reqs := requestLog(t)
	a := fakeAdapter("composer-2.5[fast=true]", `{"ok":1}`, "ok")
	res, err := a.Invoke(context.Background(), call("COMPOSER-2.5"))
	if err != nil {
		t.Fatalf("Invoke error: %v", err)
	}
	if res.Identity.Status() != modelcall.StatusAccepted || res.Identity.Invoked() != "composer-2.5[fast=true]" || res.Identity.Source() != "acp session/set_model" {
		t.Errorf("identity = %s invoked=%q source=%q", res.Identity.Status(), res.Identity.Invoked(), res.Identity.Source())
	}
	if !slices.Contains(methods(reqs()), "session/set_model") {
		t.Error("the legacy path must call session/set_model")
	}
}

// Refusals happen before the prompt is sent, for both shapes, and never pick by prefix.
func TestInvoke_RefusesUnofferedModelBeforePrompt(t *testing.T) {
	for _, mode := range []string{"config", "ok"} {
		for _, want := range []string{"gpt-5.6", "nonexistent", "composer-2.5[fast=false]"} {
			t.Run(mode+"/"+want, func(t *testing.T) {
				reqs := requestLog(t)
				a := fakeAdapter("composer-2.5[fast=true]", `{}`, mode)
				res, err := a.Invoke(context.Background(), call(want))
				if !errors.Is(err, modelcall.ErrModelUnavailable) || res.ExitCode != 2 {
					t.Fatalf("want ErrModelUnavailable with exit 2, got exit %d err %v", res.ExitCode, err)
				}
				if !strings.Contains(err.Error(), "gpt-5.6-sol[reasoning=medium]") {
					t.Errorf("the refusal must list what is available: %v", err)
				}
				if slices.Contains(methods(reqs()), "session/prompt") {
					t.Error("a refused call must not send the prompt")
				}
			})
		}
	}
}

func TestInvoke_RefusalPaths(t *testing.T) {
	for _, tc := range []struct{ mode, model string }{
		{"none", "composer-2.5"},            // the agent offers no model selection
		{"set_fails", "gpt-5.6-sol"},        // the selection request fails
		{"readback_differs", "gpt-5.6-sol"}, // the read-back names a different value
	} {
		t.Run(tc.mode, func(t *testing.T) {
			reqs := requestLog(t)
			a := fakeAdapter("composer-2.5[fast=true]", `{}`, tc.mode)
			res, err := a.Invoke(context.Background(), call(tc.model))
			if !errors.Is(err, modelcall.ErrModelUnavailable) || res.ExitCode != 2 {
				t.Fatalf("want ErrModelUnavailable with exit 2, got exit %d err %v", res.ExitCode, err)
			}
			if slices.Contains(methods(reqs()), "session/prompt") {
				t.Error("a refused call must not send the prompt")
			}
			// A refused call still records the request.
			if id := res.Identity; id.Requested() != tc.model || id.Status() != modelcall.StatusUnknown {
				t.Errorf("refused identity = %s requested=%q", id.Status(), id.Requested())
			}
		})
	}
}

// A base name that matches several offered variants is refused, listing them, before the prompt.
func TestInvoke_RefusesAmbiguousBaseName(t *testing.T) {
	for _, mode := range []string{"config", "ok"} {
		t.Run(mode, func(t *testing.T) {
			reqs := requestLog(t)
			a := fakeAdapter("gpt-5.6-sol[reasoning=high]", `{}`, mode)
			res, err := a.Invoke(context.Background(), call("gpt-5.6-sol"))
			if !errors.Is(err, modelcall.ErrModelUnavailable) || res.ExitCode != 2 {
				t.Fatalf("want ErrModelUnavailable with exit 2, got exit %d err %v", res.ExitCode, err)
			}
			for _, v := range []string{"gpt-5.6-sol[reasoning=high]", "gpt-5.6-sol[reasoning=medium]"} {
				if !strings.Contains(err.Error(), v) {
					t.Errorf("the refusal must list %q: %v", v, err)
				}
			}
			if slices.Contains(methods(reqs()), "session/prompt") {
				t.Error("a refused call must not send the prompt")
			}
		})
	}
}

// A prompt that outlives the per-call timeout wraps context.DeadlineExceeded and records the request.
func TestInvoke_PromptTimeout(t *testing.T) {
	a := fakeAdapter("m", `{}`, "slow_prompt")
	a.Timeout = 150 * time.Millisecond
	res, err := a.Invoke(context.Background(), call("m"))
	if !errors.Is(err, context.DeadlineExceeded) || res.ExitCode != 124 {
		t.Fatalf("want a deadline error with exit 124, got exit %d err %v", res.ExitCode, err)
	}
	if res.Identity.Requested() != "m" {
		t.Errorf("a timed-out call must record the request, got %q", res.Identity.Requested())
	}
}

func TestInvoke_NoModelRequested_RecordsAgentReport(t *testing.T) {
	for _, tc := range []struct {
		mode, source string
		status       modelcall.Status
	}{
		{"config", "acp configOptions", modelcall.StatusReported},
		{"ok", "acp currentModelId", modelcall.StatusReported},
		{"none", "", modelcall.StatusUnknown},
	} {
		t.Run(tc.mode, func(t *testing.T) {
			a := fakeAdapter("composer-2.5[fast=true]", `{"findings":[]}`, tc.mode)
			res, err := a.Invoke(context.Background(), call(""))
			if err != nil {
				t.Fatalf("Invoke error: %v", err)
			}
			id := res.Identity
			if id.Status() != tc.status || id.Source() != tc.source {
				t.Errorf("identity = %s source=%q, want %s %q", id.Status(), id.Source(), tc.status, tc.source)
			}
			if tc.status == modelcall.StatusReported && id.Served() != "composer-2.5[fast=true]" {
				t.Errorf("served = %q", id.Served())
			}
		})
	}
}

// An unsolicited model change during the turn is a non-proving report: recorded, never a failure.
func TestInvoke_ConfigOptionUpdate_IsReported(t *testing.T) {
	a := fakeAdapter("composer-2.5[fast=true]", `{"ok":true}`, "drift")
	res, err := a.Invoke(context.Background(), call("gpt-5.6-sol"))
	if err != nil {
		t.Fatalf("a mid-turn model change must not fail the call: %v", err)
	}
	id := res.Identity
	if id.Status() != modelcall.StatusReported || id.Served() != "fallback-model-1" || id.Source() != "acp config_option_update" || id.Invoked() != "gpt-5.6-sol[reasoning=medium]" {
		t.Errorf("identity = %s served=%q source=%q invoked=%q", id.Status(), id.Served(), id.Source(), id.Invoked())
	}
}

func TestInvoke_SessionCwdIsWorkDir(t *testing.T) {
	cwdOf := func(reqs []map[string]any) string {
		for _, r := range reqs {
			if r["method"] == "session/new" {
				return r["params"].(map[string]any)["cwd"].(string)
			}
		}
		return ""
	}
	reqs := requestLog(t)
	work := t.TempDir()
	c := call("")
	c.WorkDir = work
	if _, err := fakeAdapter("m", `{}`, "ok").Invoke(context.Background(), c); err != nil {
		t.Fatal(err)
	}
	if got := cwdOf(reqs()); got != work {
		t.Errorf("session cwd = %q, want the caller's WorkDir %q", got, work)
	}

	reqs = requestLog(t)
	if _, err := fakeAdapter("m", `{}`, "ok").Invoke(context.Background(), call("")); err != nil {
		t.Fatal(err)
	}
	got := cwdOf(reqs())
	here, _ := os.Getwd()
	if got == "" || got == here || !strings.Contains(filepath.Base(got), "modelcall-") {
		t.Errorf("an empty WorkDir must be a fresh private temp dir, got %q", got)
	}
	if _, err := os.Stat(got); !os.IsNotExist(err) {
		t.Errorf("the private session dir %q must be removed after the call", got)
	}
}

func TestInvoke_InvalidCallRefused(t *testing.T) {
	reqs := requestLog(t)
	res, err := fakeAdapter("m", `{}`, "ok").Invoke(context.Background(), modelcall.Call{Model: "m"})
	if err == nil || res.ExitCode != 2 {
		t.Fatalf("an empty prompt must be refused: %v", err)
	}
	if len(reqs()) != 0 {
		t.Error("an invalid call must not start the agent")
	}
}

func TestInvoke_SessionError(t *testing.T) {
	a := fakeAdapter("composer-2.5", `{}`, "session_error")
	if _, err := a.Invoke(context.Background(), call("composer-2.5")); err == nil {
		t.Fatal("expected an error when session/new fails (account-gated), got nil")
	}
}

func TestProbe_OK(t *testing.T) {
	for _, mode := range []string{"ok", "config"} {
		r := fakeAdapter("composer-2.5[fast=true]", `{}`, mode).Probe(context.Background())
		if !r.OK || r.Stage != "session_new" || !strings.Contains(r.Detail, "composer-2.5") {
			t.Fatalf("%s: Probe = %+v", mode, r)
		}
	}
}

func TestProbe_SessionRefused(t *testing.T) {
	if r := fakeAdapter("m", `{}`, "session_error").Probe(context.Background()); r.OK {
		t.Fatalf("Probe should fail when session/new is refused, got %+v", r)
	}
}

// TestInvoke_StartupHang_FailsFast: a stalled handshake must fail at the SHORT startup deadline, not
// hang for the full per-call Timeout.
func TestInvoke_StartupHang_FailsFast(t *testing.T) {
	for _, mode := range []string{"hang_initialize", "hang_session"} {
		t.Run(mode, func(t *testing.T) {
			a := fakeAdapter("m", `{}`, mode)
			a.StartupTimeout = 200 * time.Millisecond
			a.Timeout = 30 * time.Second
			start := time.Now()
			res, err := a.Invoke(context.Background(), call("m"))
			if err == nil {
				t.Fatal("a stalled handshake must fail")
			}
			if res.Signal != modelcall.SignalTimeout {
				t.Errorf("signal = %q, want timeout", res.Signal)
			}
			if !errors.Is(err, context.DeadlineExceeded) {
				t.Errorf("a stalled startup must wrap context.DeadlineExceeded: %v", err)
			}
			if elapsed := time.Since(start); elapsed > 5*time.Second {
				t.Errorf("startup watchdog did not fire fast: took %s", elapsed)
			}
		})
	}
}

// The agent process itself runs in the session's working directory, never the caller's.
func TestInvoke_AgentProcessRunsInWorkDir(t *testing.T) {
	reqs := requestLog(t)
	work := t.TempDir()
	c := call("")
	c.WorkDir = work
	if _, err := fakeAdapter("m", `{}`, "record_cwd").Invoke(context.Background(), c); err != nil {
		t.Fatal(err)
	}
	var got string
	for _, r := range reqs() {
		if r["method"] == "cwd" {
			got, _ = r["cwd"].(string)
		}
	}
	want, _ := filepath.EvalSymlinks(work)
	if g, _ := filepath.EvalSymlinks(got); g != want {
		t.Errorf("agent process cwd = %q, want %q", got, work)
	}
}

// A relative WorkDir names the same place as the agent's process directory and the session cwd.
func TestInvoke_RelativeWorkDir(t *testing.T) {
	reqs := requestLog(t)
	parent := t.TempDir()
	if err := os.Mkdir(filepath.Join(parent, "proj"), 0o755); err != nil {
		t.Fatal(err)
	}
	a := fakeAdapter("m", `{}`, "record_cwd")
	a.Path, _ = filepath.Abs(a.Path)
	t.Chdir(parent)
	c := call("")
	c.WorkDir = "proj"
	if _, err := a.Invoke(context.Background(), c); err != nil {
		t.Fatal(err)
	}
	want, _ := filepath.EvalSymlinks(filepath.Join(parent, "proj"))
	var procDir, sessionDir string
	for _, r := range reqs() {
		switch r["method"] {
		case "cwd":
			procDir, _ = r["cwd"].(string)
		case "session/new":
			sessionDir, _ = r["params"].(map[string]any)["cwd"].(string)
		}
	}
	if !filepath.IsAbs(sessionDir) {
		t.Errorf("session/new cwd %q must be absolute", sessionDir)
	}
	for name, d := range map[string]string{"process": procDir, "session": sessionDir} {
		if g, _ := filepath.EvalSymlinks(d); g != want {
			t.Errorf("%s dir = %q, want %q", name, d, want)
		}
	}
}

// A brace-heavy malformed reply is scanned in bounded time.
func TestExtractJSONObject_BoundedWork(t *testing.T) {
	start := time.Now()
	if got := extractJSONObject(strings.Repeat("{", 1<<20)); got != nil {
		t.Errorf("got %q", got)
	}
	if d := time.Since(start); d > 5*time.Second {
		t.Errorf("extraction took %s", d)
	}
}

// An effort the ACP protocol cannot carry is refused before the agent is started.
func TestInvoke_EffortRefused(t *testing.T) {
	reqs := requestLog(t)
	c := call("m")
	c.Effort = "high"
	res, err := fakeAdapter("m", `{}`, "ok").Invoke(context.Background(), c)
	if err == nil || res.ExitCode != 2 || !strings.Contains(err.Error(), "effort") {
		t.Fatalf("an effort must be refused: exit %d err %v", res.ExitCode, err)
	}
	if len(reqs()) != 0 {
		t.Error("a refused effort must not start the agent")
	}
}

// A chatty stderr is captured concurrently with the session without a data race (run with -race).
func TestInvoke_NoisyStderr(t *testing.T) {
	res, err := fakeAdapter("m", `{"ok":true}`, "noisy_stderr").Invoke(context.Background(), call("m"))
	if err != nil || string(res.Payload) != `{"ok":true}` {
		t.Fatalf("noisy stderr call: payload %q err %v", res.Payload, err)
	}
}

// A failed turn keeps the text the agent streamed before failing.
func TestInvoke_PromptErrorKeepsReply(t *testing.T) {
	res, err := fakeAdapter("m", `partial answer`, "chunk_then_error").Invoke(context.Background(), call("m"))
	if err == nil {
		t.Fatal("a failed turn must return an error")
	}
	if !strings.Contains(string(res.Stdout), "partial answer") {
		t.Errorf("Stdout = %q, want the streamed text kept", res.Stdout)
	}
}

// An agent that offers its modes only as a config option of category "mode" is asked for a read-only one.
func TestInvoke_ReadOnlyModeViaConfigOption(t *testing.T) {
	reqs := requestLog(t)
	if _, err := fakeAdapter("", `{}`, "config_modes_only").Invoke(context.Background(), call("")); err != nil {
		t.Fatal(err)
	}
	for _, r := range reqs() {
		if r["method"] != "session/set_config_option" {
			continue
		}
		p, _ := r["params"].(map[string]any)
		if p["configId"] == "mode" && p["value"] == "ask" {
			return
		}
	}
	t.Errorf("expected set_config_option mode=ask, got %v", methods(reqs()))
}

// A mode change that also changes the current model is reflected in the default-model report, whether
// the agent offers modes only as a config option, through both APIs, or only through the legacy API
// with a config_option_update.
func TestInvoke_ModeChangeRefreshesModel(t *testing.T) {
	for _, mode := range []string{"mode_changes_model", "dual_mode_changes_model", "legacy_mode_update"} {
		t.Run(mode, func(t *testing.T) {
			reqs := requestLog(t)
			res, err := fakeAdapter("composer-2.5[fast=true]", `{}`, mode).Invoke(context.Background(), call(""))
			if err != nil {
				t.Fatal(err)
			}
			if got := res.Identity.Served(); got != "fallback-model-1" {
				t.Errorf("served = %q, want the model reported after the mode change", got)
			}
			if mode == "dual_mode_changes_model" && slices.Contains(methods(reqs()), "session/set_mode") {
				t.Error("with both mode APIs offered, the config option must be preferred")
			}
		})
	}
}

// An agent that does not agree to protocol version 1 is refused before a session is created.
func TestInvoke_ProtocolVersionRefused(t *testing.T) {
	for _, mode := range []string{"proto_v2", "proto_missing"} {
		t.Run(mode, func(t *testing.T) {
			reqs := requestLog(t)
			_, err := fakeAdapter("m", `{}`, mode).Invoke(context.Background(), call(""))
			if err == nil || !strings.Contains(err.Error(), "protocol version") {
				t.Fatalf("want a protocol-version refusal, got %v", err)
			}
			if slices.Contains(methods(reqs()), "session/new") {
				t.Error("no session may be created with an incompatible agent")
			}
			if r := fakeAdapter("m", `{}`, mode).Probe(context.Background()); r.OK {
				t.Errorf("Probe must fail for an incompatible agent: %+v", r)
			}
		})
	}
}

// A handshake answered only after the startup deadline is a stalled startup, for Invoke and Probe.
func TestInvoke_LateHandshakeIsStall(t *testing.T) {
	for _, mode := range []string{"late_initialize", "late_session"} {
		t.Run(mode, func(t *testing.T) {
			a := fakeAdapter("m", `{}`, mode)
			a.StartupTimeout = 200 * time.Millisecond
			res, err := a.Invoke(context.Background(), call("m"))
			if !errors.Is(err, context.DeadlineExceeded) || res.Signal != modelcall.SignalTimeout {
				t.Fatalf("want a stalled startup, got signal %q err %v", res.Signal, err)
			}
			if r := a.Probe(context.Background()); r.OK {
				t.Errorf("Probe must fail for a late handshake: %+v", r)
			}
		})
	}
}

// Discovery lists the models offered in the read-only mode Invoke uses, so each one is selectable.
func TestListModels_UsesReadOnlyModeModels(t *testing.T) {
	a := fakeAdapter("", `{"ok":true}`, "mode_replaces_models")
	ms, err := a.ListModels(context.Background())
	if err != nil || len(ms) != 1 || ms[0].Arg != "model-b" {
		t.Fatalf("ListModels = %+v, %v; want the read-only mode's model-b", ms, err)
	}
	if _, err := a.Invoke(context.Background(), call(ms[0].Arg)); err != nil {
		t.Fatalf("a discovered model must be selectable: %v", err)
	}
}

// A successful response that arrives after the deadline is still a timeout.
func TestInvoke_LateReplyIsTimeout(t *testing.T) {
	a := fakeAdapter("m", `{"ok":true}`, "late_reply")
	a.Timeout = 300 * time.Millisecond
	res, err := a.Invoke(context.Background(), call("m"))
	if !errors.Is(err, context.DeadlineExceeded) || res.ExitCode != 124 {
		t.Fatalf("want a timeout, got exit %d err %v", res.ExitCode, err)
	}
	// The late response, which arrives only where the agent gets a grace period before it is killed,
	// still reports what the turn used and why it stopped.
	if !termGrace {
		return
	}
	if u := res.Usage; !u.HasInputTokens || u.InputTokens != 7 || !u.HasOutputTokens || u.OutputTokens != 3 || res.FinishReason != modelcall.FinishEndTurn {
		t.Errorf("late reply usage %+v finish %q, want 7/3 end_turn", res.Usage, res.FinishReason)
	}
}

// An RPC error that arrives after the deadline is still a timeout, but its refusal is classified. It
// can arrive only where the agent gets a grace period before it is killed; elsewhere the call is a
// plain timeout.
func TestInvoke_LateRPCErrorIsClassified(t *testing.T) {
	a := fakeAdapter("m", `{"ok":true}`, "late_rpcerr:429 Too Many Requests: rate limit exceeded")
	a.Timeout = 300 * time.Millisecond
	res, err := a.Invoke(context.Background(), call("m"))
	want := modelcall.SignalTimeout
	if termGrace {
		want = modelcall.SignalRateLimited
	}
	if !errors.Is(err, context.DeadlineExceeded) || res.ExitCode != 124 || res.Signal != want {
		t.Errorf("exit %d signal %q err %v, want 124 %s deadline", res.ExitCode, res.Signal, err, want)
	}
}

// Discovery reports a base slug only when it names exactly one offered value, and every argument it
// returns selects the value it was made from.
func TestDiscoveredArgs(t *testing.T) {
	values := []string{"composer-2.5[fast=true]", "gpt-5.6-sol[reasoning=high]", "gpt-5.6-sol[reasoning=medium]", "default[]", "x(y)[z]"}
	got := discoveredArgs(values)
	var args []string
	for _, d := range got {
		args = append(args, d.Arg)
	}
	want := []string{"composer-2.5", "gpt-5.6-sol[reasoning=high]", "gpt-5.6-sol[reasoning=medium]", "default", "x(y)[z]"}
	if !slices.Equal(args, want) {
		t.Errorf("discoveredArgs = %v, want %v", args, want)
	}
	for i, arg := range args {
		if pick, _ := matchValue(values, arg); pick != values[i] {
			t.Errorf("discovered %q selects %q, want %q", arg, pick, values[i])
		}
	}
}

// DetectACPArgs resolves a relative binary path before running it from another directory.
func TestDetectACPArgs_RelativePath(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses a POSIX shell script")
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "agent"), []byte("#!/bin/sh\necho 'usage: agent [--acp]  start an ACP server'\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Chdir(dir)
	// A generous deadline: without one, runHelp's 5s default can cut off the output under load.
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	if got := DetectACPArgs(ctx, "./agent"); len(got) == 0 {
		t.Error("a relative binary advertising --acp was not detected")
	}
}

// TestInvoke_SlowPromptNotKilled: the watchdog is disarmed after session/new, so a healthy slow prompt
// is not killed.
func TestInvoke_SlowPromptNotKilled(t *testing.T) {
	// The startup budget must cover spawning and handshaking a race-built test binary on a slow runner;
	// the prompt then sleeps past it.
	a := fakeAdapter("m", `{"ok":true}`, "slow_prompt_long")
	a.StartupTimeout = 3 * time.Second
	res, err := a.Invoke(context.Background(), call("m"))
	if err != nil {
		t.Fatalf("slow-but-healthy prompt must succeed, got: %v", err)
	}
	if string(res.Payload) != `{"ok":true}` {
		t.Errorf("expected the aggregated answer, got Payload=%q Stdout=%q", res.Payload, res.Stdout)
	}
}

func TestExtractJSONObject(t *testing.T) {
	cases := []struct{ in, want string }{
		{`{"a":1}`, `{"a":1}`},
		{"prose before\n```json\n{\"a\":1}\n```", `{"a":1}`},
		{`Searching… {"a":{"b":2},"c":"}"}`, `{"a":{"b":2},"c":"}"}`},
		{`no json here`, ``},
		{`text {"x":"a\"b"} tail`, `{"x":"a\"b"}`},
		{`The notation {x} is illustrative. {"answer":1}`, `{"answer":1}`},
	}
	for _, c := range cases {
		if got := string(extractJSONObject(c.in)); got != c.want {
			t.Errorf("extractJSONObject(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

func TestPickReadOnlyMode(t *testing.T) {
	if got := pickReadOnlyMode([]acpMode{{"agent"}, {"ask"}, {"plan"}}); got != "ask" {
		t.Errorf("prefer ask, got %q", got)
	}
	if got := pickReadOnlyMode([]acpMode{{"agent"}, {"plan"}}); got != "plan" {
		t.Errorf("fall back to plan, got %q", got)
	}
	if got := pickReadOnlyMode([]acpMode{{"agent"}, {"bypass"}}); got != "" {
		t.Errorf("no read-only mode → empty, got %q", got)
	}
}

func TestMatchValue(t *testing.T) {
	vals := []string{"default[]", "composer-2.5[fast=true]", "gpt-5.6-sol[reasoning=medium]", "Plain"}
	for want, exp := range map[string]string{
		"composer-2.5":            "composer-2.5[fast=true]",
		"composer-2.5[fast=true]": "composer-2.5[fast=true]",
		"composer-2.5[fast=no]":   "", // a parameterized request matches in full
		"gpt-5.6":                 "", // no prefix pick
		"gpt-5.6-sol":             "gpt-5.6-sol[reasoning=medium]",
		"plain":                   "Plain",
		"":                        "",
	} {
		if got, _ := matchValue(vals, want); got != exp {
			t.Errorf("matchValue(%q) = %q, want %q", want, got, exp)
		}
	}
	// A base name that matches several variants picks none and returns them all.
	variants := []string{"Gemini 3.1 Pro (High)", "Gemini 3.1 Pro (Low)", "Other"}
	if got, many := matchValue(variants, "Gemini 3.1 Pro"); got != "" || !slices.Equal(many, variants[:2]) {
		t.Errorf("ambiguous base = %q, %v", got, many)
	}
	if got, many := matchValue(variants, "Gemini 3.1 Pro (Low)"); got != "Gemini 3.1 Pro (Low)" || many != nil {
		t.Errorf("full variant = %q, %v", got, many)
	}
}

func TestConfigOptionValues_Grouped(t *testing.T) {
	var o configOption
	if err := json.Unmarshal([]byte(`{"id":"model","category":"model","type":"select","currentValue":"a",
		"options":[{"value":"a"},{"group":"g","name":"G","options":[{"value":"b"},{"value":"c"}]}]}`), &o); err != nil {
		t.Fatal(err)
	}
	if got := o.values(); !slices.Equal(got, []string{"a", "b", "c"}) {
		t.Errorf("values = %v", got)
	}
}

func TestStripParams(t *testing.T) {
	for in, want := range map[string]string{
		"composer-2.5[fast=true]": "composer-2.5",
		"gemini-3.1-pro (high)":   "gemini-3.1-pro",
		"plain":                   "plain",
		"":                        "",
		"a[b]-c":                  "a[b]-c", // only a trailing suffix is cut
		"x(y)[z]":                 "x(y)",   // one suffix at a time
		"[odd]":                   "[odd]",
	} {
		if got := stripParams(in); got != want {
			t.Errorf("stripParams(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestRegistry_BuildsFromInstances(t *testing.T) {
	instances := map[string]Instance{
		"acp-claude": {Name: "acp-claude", Detect: "claude", Path: "/opt/claude", Args: []string{"--acp"}},
		"acp-gemini": {Name: "acp-gemini", Args: []string{"--acp"}}, // no Detect → falls back to name
	}
	reg := Registry(instances, 0)
	if len(reg) != len(instances) {
		t.Fatalf("Registry size %d != instance count %d", len(reg), len(instances))
	}
	if got := reg["acp-gemini"].(*Adapter).DetectName(); got != "acp-gemini" {
		t.Errorf("empty Detect should fall back to name, got %q", got)
	}
	if got := reg["acp-claude"].(*Adapter).DetectName(); got != "claude" {
		t.Errorf("Detect = %q, want claude", got)
	}
}

func TestRegistry_Empty(t *testing.T) {
	if reg := Registry(nil, 0); len(reg) != 0 {
		t.Errorf("nil instances → empty registry, got %d", len(reg))
	}
}
