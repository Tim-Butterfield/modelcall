package shell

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
	"github.com/Tim-Butterfield/modelcall/internal/clihint"
)

// TestCodex_BannerIsNotIdentityEvidence pins that the codex banner's `model:` line, which echoes the
// requested argument even for a nonexistent model, is not treated as identity evidence. The fake binary
// reproduces that echo.
func TestCodex_BannerIsNotIdentityEvidence(t *testing.T) {
	rec := codexRecipe()
	if rec.Evidence != modelcall.EvidenceNone {
		t.Fatalf("codex Evidence = %s, want none — the banner echoes our own --model argument", rec.Evidence)
	}
	if rec.ParseIdentity != nil {
		t.Error("codex must not parse an identity: the only channel it exposes is the echoed banner")
	}
	bin := fakeBin(t, `printf 'OpenAI Codex v0.147.0\n--------\nmodel: totally-not-a-real-model-9x\nprovider: openai\n--------\n' 1>&2; echo '{"schemaVersion":1,"role":"reviewer","verdict":"approve","findings":[]}'`)
	a := New(rec, bin, time.Minute)
	res, err := a.Invoke(context.Background(), modelcall.Call{Model: "totally-not-a-real-model-9x", WorkDir: t.TempDir(), Prompt: "p"})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if res.Identity.Served() != "" || res.Identity.Status() != modelcall.StatusUnknown {
		t.Errorf("identity = %s/%q, want unknown — the echoed banner must not be read as evidence", res.Identity.Status(), res.Identity.Served())
	}
	if len(res.Stdout) == 0 {
		t.Error("an unknown identity must not suppress the response")
	}
}

// TestDevin_SelfReport pins that the display name and effort are rendered into the CLI slug, and that
// a display-name + effort self-report reads as the same slug, recorded as a self-report.
func TestDevin_SelfReport(t *testing.T) {
	rec := devinRecipe()
	if rec.Evidence != modelcall.EvidenceSelfReport {
		t.Fatalf("devin Evidence = %s, want self_report", rec.Evidence)
	}
	argvOut := filepath.Join(t.TempDir(), "argv")
	t.Setenv("MODELCALL_FAKE_ARGV", argvOut)
	bin := fakeBin(t, argvRecorder+`echo '{"model":"Claude Opus 4.8","effort":"Medium","source":"system prompt"}'`)
	res, err := New(rec, bin, time.Minute).Invoke(context.Background(), modelcall.Call{Model: "Claude Opus 4.8", Effort: "medium", Prompt: "p"})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if !slices.Contains(readArgv(t, argvOut), "claude-opus-4-8-medium") {
		t.Errorf("devin must receive the rendered slug, argv %v", readArgv(t, argvOut))
	}
	id := res.Identity
	if id.Status() != modelcall.StatusSelfReported || id.Served() != "claude-opus-4-8-medium" || id.Invoked() != "claude-opus-4-8-medium" || id.Requested() != "Claude Opus 4.8" {
		t.Errorf("identity = %s served=%q invoked=%q requested=%q", id.Status(), id.Served(), id.Invoked(), id.Requested())
	}
	// Output without a self-report captures no identity.
	bin2 := fakeBin(t, `echo '{"schemaVersion":1,"role":"reviewer","verdict":"approve","findings":[]}'`)
	res2, err := New(rec, bin2, time.Minute).Invoke(context.Background(), modelcall.Call{Model: "Claude Opus 4.8", Effort: "medium", Prompt: "p"})
	if err != nil {
		t.Fatalf("invoke2: %v", err)
	}
	if res2.Identity.Status() != modelcall.StatusUnknown || res2.Identity.Evidence() != modelcall.EvidenceNone {
		t.Errorf("ordinary output must capture no identity, got %s/%s", res2.Identity.Status(), res2.Identity.Evidence())
	}
	// An unrenderable name is refused before anything is spawned.
	res3, err := New(rec, "/nonexistent/devin", time.Minute).Invoke(context.Background(), modelcall.Call{Model: "Opus 4.8", Prompt: "p"})
	if err == nil || res3.ExitCode != 2 || res3.Signal != "" {
		t.Errorf("an ambiguous devin name must be refused before spawn: exit=%d err=%v", res3.ExitCode, err)
	}
}

// TestDevin_SelfReportWrapper pins that ParsePayload strips the identity wrapper to the inner result.
func TestDevin_SelfReportWrapper(t *testing.T) {
	rec := devinRecipe()
	inner := `{"schemaVersion":1,"role":"reviewer","phase":"semantic_iterate","summary":"s","verdict":"approve","findings":[]}`
	bin := fakeBin(t, `echo '{"modelIdentity":{"model":"Claude Opus 4.8","effort":"Medium","source":"self_report"},"result":`+inner+`}'`)
	res, err := New(rec, bin, time.Minute).Invoke(context.Background(), modelcall.Call{Model: "claude-opus-4-8-medium", Prompt: "p"})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if string(res.Payload) != inner {
		t.Errorf("ParsePayload must strip the wrapper to the inner result:\n got %q\nwant %q", res.Payload, inner)
	}
	if res.Identity.Served() != "claude-opus-4-8-medium" || res.Identity.Status() != modelcall.StatusSelfReported {
		t.Errorf("wrapper self-report = %s/%q", res.Identity.Status(), res.Identity.Served())
	}
}

// agyStream renders agy's stream-json output for a turn that ended with status and answered response:
// an init event, the agent step, and the final result event.
func agyStream(t *testing.T, status, response string) string {
	t.Helper()
	line := func(v any) string {
		b, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		return string(b) + "\n"
	}
	return line(map[string]any{"event": "init", "conversation_id": "c", "init": map[string]any{"cwd": "/tmp/x"}}) +
		line(map[string]any{"event": "step_update", "step_update": map[string]any{"step_index": 1, "state": "DONE", "step_type": "agent_response", "text_delta": response}}) +
		line(map[string]any{"event": "result", "result": map[string]any{"conversation_id": "c", "status": status, "response": response, "num_turns": 1}})
}

// fakeBinPrinting returns a fake binary that prints out verbatim, read from a file so no shell quoting
// or echo escape processing touches it.
func fakeBinPrinting(t *testing.T, out string) string {
	t.Helper()
	f := filepath.Join(t.TempDir(), "out")
	if err := os.WriteFile(f, []byte(out), 0o600); err != nil {
		t.Fatal(err)
	}
	return fakeBin(t, `cat > /dev/null; cat '`+f+`'`)
}

// TestAgy_SelfReportWrapper pins agy's wrapper handling, read from the stream-json result event, and
// that a non-matching self-report never fails the call.
func TestAgy_SelfReportWrapper(t *testing.T) {
	rec := agyRecipe()
	// A self-report is recorded, never compared, so a Normalize would be dead configuration.
	if rec.Evidence != modelcall.EvidenceSelfReport || rec.Normalize != nil {
		t.Fatalf("agy recipe = %s / normalize %v", rec.Evidence, rec.Normalize != nil)
	}
	inner := `{"schemaVersion":1,"role":"verifier","phase":"semantic_verify","summary":"s","verdict":"approve","findings":[]}`
	wrapped := `{"modelIdentity":{"model":"Gemini 3.1 Pro","effort":"High","source":"self_report"},"result":` + inner + `}`
	bin := fakeBinPrinting(t, agyStream(t, "SUCCESS", "```json\n"+wrapped+"\n```\n"))
	res, err := New(rec, bin, time.Minute).Invoke(context.Background(), modelcall.Call{Model: "Gemini 3.1 Pro (High)", Prompt: "p"})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if string(res.Payload) != inner {
		t.Errorf("ParsePayload must strip the wrapper:\n got %q\nwant %q", res.Payload, inner)
	}
	if res.Identity.Status() != modelcall.StatusSelfReported || res.Identity.Served() != "Gemini 3.1 Pro High" {
		t.Errorf("agy identity = %s/%q", res.Identity.Status(), res.Identity.Served())
	}
	// A self-report naming a different model is recorded, never a failure.
	bin2 := fakeBinPrinting(t, agyStream(t, "SUCCESS", `{"modelIdentity":{"model":"Gemini 3.5 Flash","effort":"Low"},"result":{}}`))
	res2, err := New(rec, bin2, time.Minute).Invoke(context.Background(), modelcall.Call{Model: "Gemini 3.1 Pro (High)", Prompt: "p"})
	if err != nil || res2.Identity.Status() != modelcall.StatusSelfReported {
		t.Errorf("a different self-report must not fail: %v %s", err, res2.Identity.Status())
	}
	// An answer without a wrapper is the payload as is, so the caller never has to read the event
	// stream.
	bin3 := fakeBinPrinting(t, agyStream(t, "SUCCESS", "plain answer\n"))
	res3, err := New(rec, bin3, time.Minute).Invoke(context.Background(), modelcall.Call{Model: "Gemini 3.1 Pro (High)", Prompt: "p"})
	if err != nil || string(res3.Payload) != "plain answer\n" || res3.Identity.Status() != modelcall.StatusUnknown {
		t.Errorf("plain answer: payload %q identity %s err %v", res3.Payload, res3.Identity.Status(), err)
	}
	// A turn that did not succeed has no answer and no self-report, even if its text carries one.
	bin4 := fakeBinPrinting(t, agyStream(t, "ERROR", wrapped))
	res4, err := New(rec, bin4, time.Minute).Invoke(context.Background(), modelcall.Call{Model: "Gemini 3.1 Pro (High)", Prompt: "p"})
	if err != nil || res4.Payload != nil || res4.Identity.Status() != modelcall.StatusUnknown {
		t.Errorf("failed turn: payload %q identity %s err %v", res4.Payload, res4.Identity.Status(), err)
	}
}

// TestAgy_StreamInputFixture pins the stdin message and the result parsing against agy 1.5.23's real
// stream-json output for a one-token answer (conversation ids and the tool list shortened).
func TestAgy_StreamInputFixture(t *testing.T) {
	prompt := "line one\nline \"two\" <b>&</b>\n"
	got := agyStreamInput(prompt)
	if n := strings.Count(string(got), "\n"); n != 1 || !strings.HasSuffix(string(got), "\n") {
		t.Fatalf("the message must be exactly one NDJSON line, got %d newlines: %q", n, got)
	}
	var msg struct {
		Event   string `json:"event"`
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	}
	if err := json.Unmarshal(got, &msg); err != nil || msg.Event != "user" || msg.Message.Content != prompt {
		t.Fatalf("message = %q (%v)", got, err)
	}
	captured := `{"event":"init","conversation_id":"51c4f9b3","init":{"cwd":"/var/folders/x/T/tmp.abc","tools":["view_file","grep_search"],"permission_mode":"request-review"}}
{"event":"step_update","step_update":{"conversation_id":"51c4f9b3","step_index":0,"state":"DONE","step_type":"user_input"}}
{"event":"step_update","step_update":{"conversation_id":"51c4f9b3","step_index":1,"state":"DONE","step_type":"agent_response","text_delta":"STDIN-CHECK-695417766\n","duration_seconds":2.568546,"usage":{"input_tokens":2085,"output_tokens":54,"thinking_tokens":40,"cache_read_tokens":8139,"total_tokens":2139}}}
{"event":"result","result":{"conversation_id":"51c4f9b3","status":"SUCCESS","response":"STDIN-CHECK-695417766\n","duration_seconds":2.587189,"num_turns":1,"usage":{"input_tokens":2085,"output_tokens":54,"thinking_tokens":40,"cache_read_tokens":8139,"total_tokens":2139}}}
`
	if p := parseAgyPayload([]byte(captured), nil, modelcall.Call{}); string(p) != "STDIN-CHECK-695417766\n" {
		t.Errorf("payload = %q", p)
	}
	failed := `{"event":"result","result":{"conversation_id":"d49c9a52","status":"ERROR","response":"","error":"stream input \"user\" message is missing the \"message\" field","num_turns":0,"finished_reason":"error"}}`
	if p := parseAgyPayload([]byte(failed), nil, modelcall.Call{}); p != nil {
		t.Errorf("an ERROR result must have no payload, got %q", p)
	}
}

// TestAgyResponse pins which stream-json outputs carry an answer: only a final result event with
// status SUCCESS, whose response is kept as is, even when blank.
func TestAgyResponse(t *testing.T) {
	ok := `{"event":"result","result":{"status":"SUCCESS","response":"first"}}`
	for _, tc := range []struct {
		name   string
		stream string
		want   string
		wantOK bool
	}{
		{"success", agyStream(t, "SUCCESS", "answer\n"), "answer\n", true},
		{"whitespace answer", agyStream(t, "SUCCESS", " \n"), " \n", true},
		{"empty answer", agyStream(t, "SUCCESS", ""), "", true},
		{"error", agyStream(t, "ERROR", "x"), "", false},
		{"no result", `{"event":"init"}` + "\n", "", false},
		{"no response field", `{"event":"result","result":{"status":"SUCCESS"}}`, "", false},
		{"later error wins", ok + "\n" + `{"event":"result","result":{"status":"ERROR","response":""}}`, "", false},
		{"later success wins", `{"event":"result","result":{"status":"ERROR","response":""}}` + "\n" + ok, "first", true},
		{"later malformed result", ok + "\n" + `{"event":"result","result":{"status":"SUCCESS","response":42}}`, "", false},
		{"later truncated result", ok + "\n" + `{"event":"result","result":{"stat`, "", false},
		{"non-result noise after", ok + "\n" + `{"event":"step_update"}` + "\nnot json\n", "first", true},
	} {
		got, gotOK := agyResponse([]byte(tc.stream))
		if gotOK != tc.wantOK || string(got) != tc.want || (gotOK && got == nil) {
			t.Errorf("%s: = %q, %v; want %q, %v", tc.name, got, gotOK, tc.want, tc.wantOK)
		}
	}
}

// TestWritePromptFile pins the prompt file's lifecycle on every platform: an absolute path holding the
// prompt, private to this user on Unix, and gone with its directory after cleanup.
func TestWritePromptFile(t *testing.T) {
	path, cleanup, err := writePromptFile("secret prompt")
	if err != nil {
		t.Fatal(err)
	}
	if !filepath.IsAbs(path) {
		t.Errorf("path %q is not absolute", path)
	}
	if b, rerr := os.ReadFile(path); rerr != nil || string(b) != "secret prompt" {
		t.Errorf("prompt file = %q (%v)", b, rerr)
	}
	if runtime.GOOS != "windows" {
		for p, want := range map[string]os.FileMode{path: 0o600, filepath.Dir(path): 0o700} {
			if fi, serr := os.Stat(p); serr != nil || fi.Mode().Perm() != want {
				t.Errorf("%s mode = %v (%v), want %v", p, fi.Mode().Perm(), serr, want)
			}
		}
	}
	if cerr := cleanup(); cerr != nil {
		t.Fatalf("cleanup: %v", cerr)
	}
	if _, serr := os.Stat(filepath.Dir(path)); !os.IsNotExist(serr) {
		t.Errorf("the prompt directory outlived cleanup: %v", serr)
	}
}

// TestPromptFile_RemovedOnEveryOutcome pins that devin-cli's prompt file is removed after a failed run
// and a timeout too, and that a relative TMPDIR still yields a path the CLI, running in another
// directory, can open.
func TestPromptFile_RemovedOnEveryOutcome(t *testing.T) {
	wd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	rel, err := filepath.Rel(wd, t.TempDir())
	if err != nil {
		t.Skipf("no relative path to the temp dir: %v", err)
	}
	for name, tc := range map[string]struct {
		body    string
		timeout time.Duration
	}{
		"success":  {`echo ok`, time.Minute},
		"failure":  {`echo boom >&2; exit 3`, time.Minute},
		"timeout":  {`sleep 30`, 500 * time.Millisecond},
		"readable": {`[ -r "$pf" ] || exit 9; echo ok`, time.Minute},
	} {
		t.Run(name, func(t *testing.T) {
			pathOut := filepath.Join(t.TempDir(), "path")
			t.Setenv("MODELCALL_FAKE_PATH", pathOut)
			bin := fakeBin(t, `prev=; pf=; for a in "$@"; do if [ "$prev" = "--prompt-file" ]; then pf=$a; printf '%s' "$a" > "$MODELCALL_FAKE_PATH"; fi; prev=$a; done; `+tc.body)
			work := t.TempDir()
			// Set last, so only the adapter's prompt directory is created under the relative TMPDIR.
			t.Setenv("TMPDIR", rel)
			res, _ := New(devinRecipe(), bin, tc.timeout).Invoke(context.Background(),
				modelcall.Call{Model: "Claude XYZ", Prompt: "p", WorkDir: work})
			if name == "readable" && res.ExitCode != 0 {
				t.Fatalf("the CLI could not open the prompt file from its own directory: exit %d stderr %s", res.ExitCode, res.Stderr)
			}
			p, rerr := os.ReadFile(pathOut)
			if rerr != nil || !filepath.IsAbs(string(p)) {
				t.Fatalf("prompt-file path %q (%v) is not absolute", p, rerr)
			}
			if _, serr := os.Stat(filepath.Dir(string(p))); !os.IsNotExist(serr) {
				t.Errorf("the prompt directory outlived a %s: %v", name, serr)
			}
		})
	}
}

// TestRecipes_PromptNeverInArgv pins that no built-in recipe puts the prompt in argv, where Linux
// limits one argument to 128 KiB and other users can read it in the process list. A 300 KiB prompt
// reaches every fake CLI intact.
func TestRecipes_PromptNeverInArgv(t *testing.T) {
	prompt := "BEGIN-" + strings.Repeat("x", 300<<10) + "-END"
	for name, rec := range Recipes() {
		t.Run(name, func(t *testing.T) {
			if !(rec.PromptOnStdin || rec.promptFileFlag != "") || rec.promptReachesArgv() {
				t.Fatalf("%s delivers the prompt in argv", name)
			}
			dir := t.TempDir()
			argvOut, stdinOut, pfileOut := filepath.Join(dir, "argv"), filepath.Join(dir, "stdin"), filepath.Join(dir, "pfile")
			t.Setenv("MODELCALL_FAKE_ARGV", argvOut)
			t.Setenv("MODELCALL_FAKE_STDIN", stdinOut)
			t.Setenv("MODELCALL_FAKE_PFILE", pfileOut)
			bin := fakeBin(t, argvRecorder+promptFileCopier+`cat > "$MODELCALL_FAKE_STDIN"; echo ok`)
			res, err := New(rec, bin, time.Minute).Invoke(context.Background(), modelcall.Call{Model: "Claude XYZ", Prompt: prompt})
			if err != nil || res.ExitCode != 0 {
				t.Fatalf("invoke: exit %d err %v stderr %s", res.ExitCode, err, res.Stderr)
			}
			for _, a := range readArgv(t, argvOut) {
				if strings.Contains(a, "BEGIN-") {
					t.Fatalf("the prompt reached argv")
				}
			}
			stdin, serr := os.ReadFile(stdinOut)
			if serr != nil {
				t.Fatalf("read stdin: %v", serr)
			}
			var got string
			switch {
			case rec.promptFileFlag != "":
				pfile, perr := os.ReadFile(pfileOut)
				if perr != nil {
					t.Fatalf("read prompt file: %v", perr)
				}
				got = string(pfile)
			case rec.stdinBody != nil:
				var msg struct {
					Message struct {
						Content string `json:"content"`
					} `json:"message"`
				}
				if jerr := json.Unmarshal(stdin, &msg); jerr != nil {
					t.Fatalf("decode stdin message: %v", jerr)
				}
				got = msg.Message.Content
			default:
				got = string(stdin)
			}
			if got != prompt {
				t.Errorf("the prompt did not reach the CLI intact: got %d bytes, want %d", len(got), len(prompt))
			}
		})
	}
}

// TestClaude_ResolvesDatedSnapshot pins that claude-code judges a dated snapshot in modelUsage as the
// undated model requested, as the Anthropic API reports it, and nothing looser.
func TestClaude_ResolvesDatedSnapshot(t *testing.T) {
	envelope := func(model string) string {
		return `{"type":"result","is_error":false,"result":"ok","modelUsage":{"` + model + `":{"outputTokens":12}}}`
	}
	for _, tc := range []struct {
		requested, served string
		want              modelcall.Status
	}{
		{"claude-haiku-4-5", "claude-haiku-4-5-20251001", modelcall.StatusVerified},
		{"claude-haiku-4-5[1m]", "claude-haiku-4-5-20251001[1m]", modelcall.StatusVerified},
		{"claude-haiku-4-5", "claude-haiku-4-5", modelcall.StatusVerified},
		{"claude-haiku-4-5-20251001", "claude-haiku-4-5-20251001", modelcall.StatusVerified},
		{"claude-haiku-4-5-20251001", "claude-haiku-4-5-20251001-20260101", modelcall.StatusMismatch},
		{"claude-haiku-4-5", "claude-haiku-4-5-2025100", modelcall.StatusMismatch},
		{"claude-haiku-4", "claude-haiku-4-5-20251001", modelcall.StatusMismatch},
		{"claude-opus-4-8", "claude-sonnet-5-5", modelcall.StatusMismatch},
	} {
		bin := fakeBinPrinting(t, envelope(tc.served))
		res, err := modelcall.Invoke(context.Background(), New(claudeRecipe(), bin, time.Minute),
			modelcall.Call{Model: tc.requested, Prompt: "p"})
		if got := res.Identity.Status(); got != tc.want {
			t.Errorf("%q served as %q = %s (%v), want %s", tc.requested, tc.served, got, err, tc.want)
		}
		if (tc.want == modelcall.StatusMismatch) != errors.Is(err, modelcall.ErrMismatch) {
			t.Errorf("%q served as %q: err %v", tc.requested, tc.served, err)
		}
	}
}

// argvRecorder is a fake-binary prelude that records its argv, NUL-separated, to $MODELCALL_FAKE_ARGV.
const argvRecorder = `: > "$MODELCALL_FAKE_ARGV"; for a in "$@"; do printf '%s\0' "$a" >> "$MODELCALL_FAKE_ARGV"; done; `

// readArgv reads the NUL-separated argv a fake binary recorded.
func readArgv(t *testing.T, path string) []string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read argv: %v", err)
	}
	parts := strings.Split(string(b), "\x00")
	if n := len(parts); n > 0 && parts[n-1] == "" {
		parts = parts[:n-1] // drop trailing empty after the final NUL
	}
	return parts
}

// promptDelivery is how a recipe hands the prompt to its CLI. None of them uses argv.
type promptDelivery int

const (
	viaStdin      promptDelivery = iota // the prompt as is on stdin
	viaStdinJSON                        // agy's stream-json message on stdin
	viaPromptFile                       // a private file named by the recipe's prompt-file flag
)

// recipeExpect declares, per recipe, the argv flags that must be present and how the prompt arrives.
var recipeExpect = map[string]struct {
	flags    []string
	delivery promptDelivery
}{
	"ollama":      {flags: []string{"run", "--nowordwrap"}},
	"codex-cli":   {flags: []string{"exec", "-s", "read-only", "--skip-git-repo-check", "-m"}},
	"claude-code": {flags: []string{"-p", "--permission-mode", "plan", "--disallowedTools", "--output-format", "json", "--model"}},
	"grok-cli": {flags: []string{"-m", "--output-format", "json", "--tools", "read,grep,glob", "--permission-mode", "dontAsk",
		"--disable-web-search", "--no-subagents", "--no-memory", "-p"}},
	"copilot-cli": {flags: []string{"--model", "--output-format", "json", "--available-tools", "view,grep,glob",
		"--disable-builtin-mcps", "--no-custom-instructions", "--no-ask-user", "--no-auto-update"}},
	"devin-cli":  {flags: []string{"--model", "--respect-workspace-trust", "-p", "--prompt-file"}, delivery: viaPromptFile},
	"agy-cli":    {flags: []string{"--model", "--input-format", "stream-json", "--output-format"}, delivery: viaStdinJSON},
	"gemini-cli": {flags: []string{"--model", "--approval-mode", "plan"}},
}

// promptFileCopier is a fake-binary prelude that copies the file named after --prompt-file to
// $MODELCALL_FAKE_PFILE, since the adapter removes it once the call returns.
const promptFileCopier = `prev=; for a in "$@"; do if [ "$prev" = "--prompt-file" ]; then cp "$a" "$MODELCALL_FAKE_PFILE"; fi; prev=$a; done; `

// TestShellAdapterMatrix_FakeBinary drives every shell recipe against a fake binary, checking argv
// construction, prompt delivery, output capture and that no recipe records our own argument as served.
func TestShellAdapterMatrix_FakeBinary(t *testing.T) {
	for name, rec := range Recipes() {
		exp, ok := recipeExpect[name]
		if !ok {
			t.Fatalf("no expectation declared for recipe %q", name)
		}
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			argvOut := filepath.Join(dir, "argv")
			stdinOut := filepath.Join(dir, "stdin")
			pfileOut := filepath.Join(dir, "pfile")
			t.Setenv("MODELCALL_FAKE_ARGV", argvOut)
			t.Setenv("MODELCALL_FAKE_STDIN", stdinOut)
			t.Setenv("MODELCALL_FAKE_PFILE", pfileOut)
			bin := fakeBin(t, argvRecorder+promptFileCopier+`cat > "$MODELCALL_FAKE_STDIN"; echo "diagnostic line" 1>&2; echo '{"schemaVersion":1,"ok":true}'`)
			model := "Claude XYZ" // a devin-renderable display name; the others pass it through
			want := model
			if name == "devin-cli" {
				want = "claude-xyz"
			}
			call := modelcall.Call{Model: model, Prompt: "PROMPT-MARKER"}
			res, err := New(rec, bin, time.Minute).Invoke(context.Background(), call)
			if err != nil {
				t.Fatalf("invoke: %v", err)
			}
			if res.ExitCode != 0 || !strings.Contains(string(res.Stdout), `"ok":true`) || !strings.Contains(string(res.Stderr), "diagnostic line") {
				t.Errorf("result = exit %d stdout %q stderr %q", res.ExitCode, res.Stdout, res.Stderr)
			}
			argv := readArgv(t, argvOut)
			if !slices.Contains(argv, want) {
				t.Errorf("model selector %q not passed in argv: %v", want, argv)
			}
			for _, a := range argv {
				if strings.Contains(a, call.Prompt) {
					t.Errorf("the prompt reached argv: %v", argv)
				}
			}
			stdin, _ := os.ReadFile(stdinOut)
			switch exp.delivery {
			case viaStdin:
				if string(stdin) != call.Prompt {
					t.Errorf("prompt must arrive on stdin as is: %q", stdin)
				}
			case viaStdinJSON:
				var msg struct {
					Event   string `json:"event"`
					Message struct {
						Content string `json:"content"`
					} `json:"message"`
				}
				if json.Unmarshal(stdin, &msg) != nil || msg.Event != "user" || msg.Message.Content != call.Prompt {
					t.Errorf("prompt must arrive as one stream-json user message: %q", stdin)
				}
			case viaPromptFile:
				b, rerr := os.ReadFile(pfileOut)
				if rerr != nil || string(b) != call.Prompt {
					t.Errorf("prompt file = %q (%v), want the prompt", b, rerr)
				}
				if len(stdin) != 0 {
					t.Errorf("a prompt-file recipe sent stdin %q", stdin)
				}
				// The file is private to the call and gone once it returns.
				i := slices.Index(argv, "--prompt-file")
				if i < 0 || i+1 >= len(argv) {
					t.Fatalf("no prompt-file path in argv: %v", argv)
				}
				if _, serr := os.Stat(argv[i+1]); !os.IsNotExist(serr) {
					t.Errorf("prompt file %s outlived the call: %v", argv[i+1], serr)
				}
			}
			for _, f := range exp.flags {
				if !slices.Contains(argv, f) {
					t.Errorf("missing recipe flag %q in argv: %v", f, argv)
				}
			}
			// No caller WorkDir → no directory grant flags.
			if slices.Contains(argv, "--add-dir") || slices.Contains(argv, "--workspace") {
				t.Errorf("a directory flag was added without a caller WorkDir: %v", argv)
			}
			id := res.Identity
			if id.Served() == model {
				t.Errorf("%s recorded our own argument as served", name)
			}
			if name == "ollama" && (id.Status() != modelcall.StatusAccepted || id.Invoked() != model) {
				t.Errorf("ollama identity = %s invoked=%q, want accepted", id.Status(), id.Invoked())
			}
		})
	}
}

// TestShell_EffortArg pins that codex-cli passes a separable effort only when set, that devin-cli never
// adds a separate effort flag, and that recipes with no effort setting refuse one before spawning.
func TestShell_EffortArg(t *testing.T) {
	argvOut := filepath.Join(t.TempDir(), "argv")
	t.Setenv("MODELCALL_FAKE_ARGV", argvOut)
	bin := fakeBin(t, argvRecorder+`echo '{}'`)
	recipes := Recipes()

	if _, err := New(recipes["codex-cli"], bin, time.Minute).Invoke(context.Background(), modelcall.Call{Model: "gpt-5.5", Effort: "high", Prompt: "P"}); err != nil {
		t.Fatal(err)
	}
	argv := readArgv(t, argvOut)
	if !slices.Contains(argv, "-c") || !slices.Contains(argv, "model_reasoning_effort=high") {
		t.Errorf("codex effort not passed: %v", argv)
	}
	if _, err := New(recipes["codex-cli"], bin, time.Minute).Invoke(context.Background(), modelcall.Call{Model: "gpt-5.5", Prompt: "P"}); err != nil {
		t.Fatal(err)
	}
	for _, a := range readArgv(t, argvOut) {
		if strings.HasPrefix(a, "model_reasoning_effort=") {
			t.Errorf("codex added an effort arg when effort was unset: %v", a)
		}
	}
	if _, err := New(recipes["devin-cli"], bin, time.Minute).Invoke(context.Background(), modelcall.Call{Model: "Claude M", Effort: "high", Prompt: "P"}); err != nil {
		t.Fatal(err)
	}
	for _, a := range readArgv(t, argvOut) {
		if strings.Contains(a, "model_reasoning_effort") || strings.HasPrefix(a, "effort=") || a == "--effort" {
			t.Errorf("devin-cli must not add a separate effort flag: %v", a)
		}
	}
	for _, name := range []string{"agy-cli", "ollama", "gemini-cli"} {
		_ = os.Remove(argvOut)
		res, err := New(recipes[name], bin, time.Minute).Invoke(context.Background(), modelcall.Call{Model: "m", Effort: "high", Prompt: "P"})
		if err == nil || res.ExitCode != 2 {
			t.Errorf("%s must refuse an effort: exit %d err %v", name, res.ExitCode, err)
		}
		if _, serr := os.Stat(argvOut); serr == nil {
			t.Errorf("%s spawned the CLI despite refusing the effort", name)
		}
	}
	// grok-cli passes each level it accepts and refuses any other before spawning.
	for _, e := range grokEfforts {
		if _, err := New(recipes["grok-cli"], bin, time.Minute).Invoke(context.Background(), modelcall.Call{Model: "grok-4.7", Effort: e, Prompt: "P"}); err != nil {
			t.Fatal(err)
		}
		argv := readArgv(t, argvOut)
		if i := slices.Index(argv, "--reasoning-effort"); i < 0 || i+1 >= len(argv) || argv[i+1] != e {
			t.Errorf("grok effort %q not passed: %v", e, argv)
		}
	}
	for _, e := range []string{"turbo", "minimal", "none", "High"} {
		_ = os.Remove(argvOut)
		res, err := New(recipes["grok-cli"], bin, time.Minute).Invoke(context.Background(), modelcall.Call{Model: "grok-4.7", Effort: e, Prompt: "P"})
		if err == nil || res.ExitCode != 2 || !strings.Contains(err.Error(), "effort") {
			t.Errorf("grok must refuse effort %q before spawning: exit %d err %v", e, res.ExitCode, err)
		}
		if _, serr := os.Stat(argvOut); serr == nil {
			t.Errorf("grok spawned the CLI despite refusing effort %q", e)
		}
	}
}

func claudeFixture(t *testing.T, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", "claude", name, "stdout.txt"))
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	return b
}

func TestClaude_EnvelopeCandidates(t *testing.T) {
	got := parseModelUsage(claudeFixture(t, "real-envelope-opus-4-8"), nil, modelcall.Call{})
	if len(got) != 1 || got[0].Model != "claude-opus-4-8[1m]" {
		t.Errorf("claude envelope candidates = %+v, want [claude-opus-4-8[1m]]", got)
	}
	if parseModelUsage([]byte(`{"schemaVersion":1,"ok":true}`), nil, modelcall.Call{}) != nil {
		t.Error("non-envelope output must yield no candidates")
	}
	// Every modelUsage key is a candidate, sorted, weighted by output tokens; the request plays no part.
	multi := []byte(`{"modelUsage":{"claude-sonnet-5":{"outputTokens":400},"claude-haiku-4-5-20251001":{"outputTokens":12}}}`)
	for _, req := range []string{"", "haiku", "claude-sonnet-5"} {
		got := parseModelUsage(multi, nil, modelcall.Call{Model: req})
		want := []modelcall.Candidate{{Model: "claude-haiku-4-5-20251001", Weight: 12}, {Model: "claude-sonnet-5", Weight: 400}}
		if !slices.Equal(got, want) {
			t.Errorf("request %q: candidates = %+v, want %+v", req, got, want)
		}
	}
}

func TestClaude_SelectorAndWorkDirFlags(t *testing.T) {
	r := claudeRecipe()
	with := r.BuildArgs(modelcall.Call{Prompt: "p", Model: "claude-opus-4-8", WorkDir: "/x"}, "claude-opus-4-8")
	for _, f := range []string{"-p", "--permission-mode", "plan", "--disallowedTools", "--output-format", "json", "--model", "claude-opus-4-8", "--add-dir", "/x"} {
		if !slices.Contains(with, f) {
			t.Errorf("claude recipe missing %q: %v", f, with)
		}
	}
	without := r.BuildArgs(modelcall.Call{Prompt: "p"}, "")
	if slices.Contains(without, "--model") || slices.Contains(without, "--add-dir") {
		t.Errorf("claude recipe must omit --model and --add-dir when unset, got %v", without)
	}
}

func TestClaude_Normalize(t *testing.T) {
	for in, want := range map[string]string{
		"claude-opus-4-8[1m]": "claude-opus-4-8", "gemini-3.1-pro (high)": "gemini-3.1-pro",
		"claude-opus-4-8": "claude-opus-4-8", "[odd]": "[odd]",
	} {
		if got := stripContextSuffix(in); got != want {
			t.Errorf("stripContextSuffix(%q) = %q, want %q", in, got, want)
		}
	}
}

// claudeRun invokes the claude recipe over a fake binary that prints stdout.
func claudeRun(t *testing.T, stdout []byte, c modelcall.Call) (modelcall.Result, error) {
	t.Helper()
	p := filepath.Join(t.TempDir(), "envelope.json")
	if err := os.WriteFile(p, stdout, 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("MODELCALL_FAKE_OUT", p)
	bin := fakeBin(t, `cat > /dev/null; cat "$MODELCALL_FAKE_OUT"`)
	c.Prompt = "p"
	return New(claudeRecipe(), bin, time.Minute).Invoke(context.Background(), c)
}

// Each claude fixture's expected-identity.json is replayed through the recipe, so the recorded
// expectation cannot drift from the judge.
func TestClaude_FixtureExpectations(t *testing.T) {
	dirs, err := filepath.Glob(filepath.Join("testdata", "claude", "*", "expected-identity.json"))
	if err != nil || len(dirs) == 0 {
		t.Fatalf("no claude fixture expectations found: %v", err)
	}
	for _, p := range dirs {
		name := filepath.Base(filepath.Dir(p))
		t.Run(name, func(t *testing.T) {
			raw, err := os.ReadFile(p)
			if err != nil {
				t.Fatal(err)
			}
			var want struct {
				RequestedModel, Evidence, ExpectedActual, ExpectedStatus string
			}
			if err := json.Unmarshal(raw, &want); err != nil {
				t.Fatal(err)
			}
			res, err := claudeRun(t, claudeFixture(t, name), modelcall.Call{Model: want.RequestedModel})
			if err != nil {
				t.Fatal(err)
			}
			id := res.Identity
			if id.Served() != want.ExpectedActual || id.Status().String() != want.ExpectedStatus || id.Evidence().String() != want.Evidence {
				t.Errorf("got served %q status %s evidence %s, want %q %s %s",
					id.Served(), id.Status(), id.Evidence(), want.ExpectedActual, want.ExpectedStatus, want.Evidence)
			}
		})
	}
}

func TestClaude_JudgedEndToEnd(t *testing.T) {
	opusAlias := func(s string) bool { return strings.Contains(s, "opus") }
	review := claudeFixture(t, "real-review-envelope-haiku-opus")

	// The haiku helper and the answering opus model: opus dominates, so the opus selector verifies.
	res, err := claudeRun(t, review, modelcall.Call{Model: "opus", Match: modelcall.MatchSelector, Accept: opusAlias})
	if err != nil || res.Identity.Status() != modelcall.StatusVerified || res.Identity.Served() != "claude-opus-4-8[1m]" {
		t.Fatalf("review envelope: %v %s %q", err, res.Identity.Status(), res.Identity.Served())
	}
	if p := string(res.Payload); !strings.Contains(p, `"verdict": "approve"`) || strings.Contains(p, "modelUsage") {
		t.Errorf("payload should be the unwrapped result, got %s", p)
	}
	// Exact with the documented [1m] suffix stripped on both sides.
	res, err = claudeRun(t, claudeFixture(t, "real-envelope-opus-4-8"), modelcall.Call{Model: "claude-opus-4-8"})
	if err != nil || !res.Identity.Verified() {
		t.Fatalf("exact with suffix: %v %s", err, res.Identity.Status())
	}
	// The measured substitution: a haiku request served by sonnet is a proven mismatch.
	sub := []byte(`{"result":"ok","modelUsage":{"claude-sonnet-5-5":{"outputTokens":40}}}`)
	res, err = claudeRun(t, sub, modelcall.Call{Model: "claude-haiku-4-5"})
	if !errors.Is(err, modelcall.ErrMismatch) || res.Identity.Served() != "claude-sonnet-5-5" || string(res.Payload) != "ok" {
		t.Fatalf("substitution: err=%v served=%q payload=%q", err, res.Identity.Served(), res.Payload)
	}
	// A short answer where the auxiliary model out-tokens the requested one is ambiguous, never verified
	// and never failed.
	short := []byte(`{"result":"ok","modelUsage":{"claude-haiku-4-5-20251001":{"outputTokens":12},"claude-opus-5":{"outputTokens":4}}}`)
	res, err = claudeRun(t, short, modelcall.Call{Model: "opus", Match: modelcall.MatchSelector, Accept: opusAlias})
	if err != nil || res.Identity.Status() != modelcall.StatusAmbiguous {
		t.Fatalf("short response: %v %s", err, res.Identity.Status())
	}
}

func TestClaude_PayloadUnwrap(t *testing.T) {
	reviewerJSON := `{"schemaVersion":1,"role":"reviewer","phase":"semantic_iterate","verdict":"approve","findings":[]}`
	envelope := `{"type":"result","result":` + jsonQuote(reviewerJSON) + `,"modelUsage":{"claude-opus-4-8[1m]":{"inputTokens":1}}}`
	if got := parseClaudePayload([]byte(envelope), nil, modelcall.Call{}); string(got) != reviewerJSON {
		t.Errorf("unwrapped payload = %q, want %q", got, reviewerJSON)
	}
	if parseClaudePayload([]byte(reviewerJSON), nil, modelcall.Call{}) != nil {
		t.Error("plain JSON must not be treated as an envelope")
	}
}

func jsonQuote(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}

func lineRecipe(ev modelcall.Evidence) Recipe {
	return Recipe{
		Name: "idtest", Detect: "x", Evidence: ev, Source: "idtest line",
		BuildArgs: func(c modelcall.Call, _ string) []string { return []string{c.Prompt} },
		ParseIdentity: func(stdout, _ []byte, _ modelcall.Call) []modelcall.Candidate {
			for line := range strings.SplitSeq(string(stdout), "\n") {
				if m, ok := strings.CutPrefix(strings.TrimSpace(line), "model="); ok {
					return []modelcall.Candidate{{Model: m}}
				}
			}
			return nil
		},
	}
}

func TestShell_IdentityJudged(t *testing.T) {
	bin := fakeBin(t, `echo "model=model-XYZ"`)
	res, err := New(lineRecipe(modelcall.EvidenceProving), bin, time.Minute).Invoke(context.Background(), modelcall.Call{Model: "model-XYZ", Prompt: "p"})
	if err != nil || !res.Identity.Verified() || res.Identity.Source() != "idtest line" {
		t.Errorf("verified: %v %s %q", err, res.Identity.Status(), res.Identity.Source())
	}
	bin2 := fakeBin(t, `echo "model=some-other-model"`)
	res2, err := New(lineRecipe(modelcall.EvidenceProving), bin2, time.Minute).Invoke(context.Background(), modelcall.Call{Model: "model-XYZ", Prompt: "p"})
	var me *modelcall.MismatchError
	if !errors.As(err, &me) || res2.Identity.Served() != "some-other-model" || res2.ExitCode != 0 || len(res2.Stdout) == 0 {
		t.Errorf("mismatch: err=%v served=%q", err, res2.Identity.Served())
	}
	// The same claim at a non-proving tier is recorded, never failed.
	res3, err := New(lineRecipe(modelcall.EvidenceReported), bin2, time.Minute).Invoke(context.Background(), modelcall.Call{Model: "model-XYZ", Prompt: "p"})
	if err != nil || res3.Identity.Status() != modelcall.StatusReported {
		t.Errorf("reported: %v %s", err, res3.Identity.Status())
	}
}

// fakeBin writes an executable /bin/sh script and returns its path.
func fakeBin(t *testing.T, body string) string {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("fake /bin/sh binaries are POSIX; exec mechanics are verify-on-windows")
	}
	p := filepath.Join(t.TempDir(), "fakebin")
	if err := os.WriteFile(p, []byte("#!/bin/sh\n"+body+"\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	return p
}

func testRecipe() Recipe {
	return Recipe{
		Name: "fake", Detect: "definitely-not-on-path-xyz",
		BuildArgs: func(modelcall.Call, string) []string { return nil },
	}
}

func TestShell_RefusesInvalidCallBeforeSpawn(t *testing.T) {
	marker := filepath.Join(t.TempDir(), "ran")
	t.Setenv("MODELCALL_FAKE_RAN", marker)
	bin := fakeBin(t, `touch "$MODELCALL_FAKE_RAN"`)
	for name, c := range map[string]modelcall.Call{
		"empty prompt": {Model: "m"},
		"exact+accept": {Model: "m", Prompt: "p", Accept: func(string) bool { return true }},
	} {
		res, err := New(testRecipe(), bin, time.Second).Invoke(context.Background(), c)
		if err == nil || res.ExitCode != 2 || res.Signal != "" {
			t.Errorf("%s: res=%+v err=%v", name, res, err)
		}
	}
	if _, err := os.Stat(marker); err == nil {
		t.Error("an invalid call spawned the CLI")
	}
}

func TestShell_NormalOutput(t *testing.T) {
	bin := fakeBin(t, `echo '{"ok":true}'`)
	res, err := New(testRecipe(), bin, time.Second).Invoke(context.Background(), modelcall.Call{Model: "m1", Prompt: "hi"})
	if err != nil {
		t.Fatalf("invoke: %v", err)
	}
	if res.ExitCode != 0 || !strings.Contains(string(res.Stdout), "ok") || res.Signal != "" {
		t.Errorf("result = %+v", res)
	}
	if res.Identity.Status() != modelcall.StatusUnknown || res.Identity.Requested() != "m1" {
		t.Errorf("identity = %s requested %q", res.Identity.Status(), res.Identity.Requested())
	}
}

func TestShell_NonZeroExitClassifiedByCode(t *testing.T) {
	bin := fakeBin(t, `echo "You are not signed in" 1>&2; exit 3`)
	res, err := New(testRecipe(), bin, time.Second).Invoke(context.Background(), modelcall.Call{Model: "m1", Prompt: "p"})
	if err != nil {
		t.Fatalf("non-zero exit should not be a Go error: %v", err)
	}
	if res.ExitCode != 3 || !strings.Contains(string(res.Stderr), "signed in") {
		t.Errorf("exit = %d stderr %q", res.ExitCode, res.Stderr)
	}
	if res.Signal != modelcall.SignalLoginRequired {
		t.Errorf("signal = %q, want login_required", res.Signal)
	}
}

// The prompt echo is removed before classifying, so workspace text in the prompt cannot set a signal.
func TestShell_SignalIgnoresPromptEcho(t *testing.T) {
	bin := fakeBin(t, `cat 1>&2; exit 1`)
	rec := testRecipe()
	rec.PromptOnStdin = true
	res, err := New(rec, bin, time.Second).Invoke(context.Background(), modelcall.Call{Model: "m1", Prompt: "please log in to continue"})
	if err != nil || res.ExitCode != 1 {
		t.Fatalf("exit=%d err=%v", res.ExitCode, err)
	}
	if res.Signal != "" {
		t.Errorf("an echoed prompt set signal %q", res.Signal)
	}
}

func TestShell_Timeout(t *testing.T) {
	bin := fakeBin(t, `sleep 5`)
	res, err := New(testRecipe(), bin, 100*time.Millisecond).Invoke(context.Background(), modelcall.Call{Model: "m1", Prompt: "p"})
	if err == nil {
		t.Fatal("expected a timeout error")
	}
	if res.ExitCode != 124 || res.Signal != clihint.Timeout {
		t.Errorf("exit = %d signal %q, want 124 timeout", res.ExitCode, res.Signal)
	}
	if !errors.Is(err, context.DeadlineExceeded) || !strings.Contains(err.Error(), "timed out after") {
		t.Errorf("a timeout must wrap context.DeadlineExceeded: %v", err)
	}
	if res.Identity.Requested() != "m1" || res.Identity.Status() != modelcall.StatusUnknown {
		t.Errorf("a timed-out call must record the request: %s %q", res.Identity.Status(), res.Identity.Requested())
	}
	// The caller's own earlier deadline is not reported as the adapter's timeout.
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	_, err = New(testRecipe(), bin, time.Minute).Invoke(ctx, modelcall.Call{Model: "m1", Prompt: "p"})
	if !errors.Is(err, context.DeadlineExceeded) || strings.Contains(err.Error(), "timed out after") {
		t.Errorf("caller deadline: %v", err)
	}
}

// An empty Model passes no model flag, so the CLI uses its default; ollama, which has none, refuses
// before spawning.
func TestShell_EmptyModelOmitsFlag(t *testing.T) {
	argvOut := filepath.Join(t.TempDir(), "argv")
	t.Setenv("MODELCALL_FAKE_ARGV", argvOut)
	bin := fakeBin(t, argvRecorder+`echo '{}'`)
	for name, rec := range Recipes() {
		res, err := New(rec, bin, time.Minute).Invoke(context.Background(), modelcall.Call{Prompt: "P"})
		if name == "ollama" {
			if err == nil || res.ExitCode != 2 || !strings.Contains(err.Error(), "no default model") {
				t.Errorf("ollama with no model: exit %d err %v", res.ExitCode, err)
			}
			continue
		}
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		for _, a := range readArgv(t, argvOut) {
			if a == "" || a == "-m" || a == "--model" {
				t.Errorf("%s: an empty model produced a model flag or empty argument: %v", name, readArgv(t, argvOut))
				break
			}
		}
	}
}

// A refused call still records the request; a failed ollama run records no acceptance.
func TestShell_FailureIdentity(t *testing.T) {
	res, err := New(testRecipe(), "/no/such/bin", time.Second).Invoke(context.Background(), modelcall.Call{Model: "m1", Prompt: "p"})
	if err == nil || res.ExitCode != 127 || res.Identity.Requested() != "m1" || res.Identity.Invoked() != "m1" {
		t.Errorf("missing binary: exit %d err %v requested %q", res.ExitCode, err, res.Identity.Requested())
	}
	bin := fakeBin(t, `echo "Error: model 'nope' not found" 1>&2; exit 1`)
	res, err = New(ollamaRecipe(), bin, time.Second).Invoke(context.Background(), modelcall.Call{Model: "nope", Prompt: "p"})
	if err != nil || res.ExitCode != 1 {
		t.Fatalf("exit %d err %v", res.ExitCode, err)
	}
	if res.Identity.Status() != modelcall.StatusUnknown || res.Identity.Evidence() != modelcall.EvidenceNone {
		t.Errorf("a failed ollama run = %s/%s, want unknown/none", res.Identity.Status(), res.Identity.Evidence())
	}
}

func TestShell_ContextCancel(t *testing.T) {
	bin := fakeBin(t, `sleep 5`)
	ctx, cancel := context.WithCancel(context.Background())
	go func() { time.Sleep(50 * time.Millisecond); cancel() }()
	res, err := New(testRecipe(), bin, time.Minute).Invoke(ctx, modelcall.Call{Model: "m1", Prompt: "p"})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected a cancellation error, got %v", err)
	}
	if res.ExitCode != 125 {
		t.Errorf("exit code = %d, want 125 (cancelled)", res.ExitCode)
	}
}

func TestShell_AvailabilityAndPath(t *testing.T) {
	bin := fakeBin(t, `echo hi`)
	if ok, _ := New(testRecipe(), bin, 0).Available(); !ok {
		t.Error("configured path should be available")
	}
	if ok, _ := New(testRecipe(), "", 0).Available(); ok {
		t.Error("a bogus Detect name should not be available")
	}
	if ok, _ := New(testRecipe(), "/no/such/binary", 0).Available(); ok {
		t.Error("a missing configured path should not be available")
	}
}

func TestShell_PathDiagnostics(t *testing.T) {
	if runtime.GOOS != "windows" {
		p := filepath.Join(t.TempDir(), "noexec")
		if err := os.WriteFile(p, []byte("#!/bin/sh\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if ok, detail := New(testRecipe(), p, 0).Available(); ok || !strings.Contains(detail, "not executable") {
			t.Errorf("non-executable: ok=%v detail=%q", ok, detail)
		}
	}
	if ok, detail := New(testRecipe(), t.TempDir(), 0).Available(); ok || !strings.Contains(detail, "directory") {
		t.Errorf("directory: ok=%v detail=%q", ok, detail)
	}
	if ok, detail := New(testRecipe(), "/no/such/bin", 0).Available(); ok || !strings.Contains(detail, "not found") {
		t.Errorf("missing: ok=%v detail=%q", ok, detail)
	}
	if ok, detail := New(testRecipe(), "", 0).Available(); ok || !strings.Contains(detail, "not found on PATH") {
		t.Errorf("PATH-missing: ok=%v detail=%q", ok, detail)
	}
}

func TestShell_Probe(t *testing.T) {
	bin := fakeBin(t, `echo "fakecli 1.2.3"`)
	if r := New(testRecipe(), bin, time.Minute).Probe(context.Background()); !r.OK || !strings.Contains(r.Detail, "probe ok") {
		t.Errorf("probe ok: %+v", r)
	}
	if r := New(testRecipe(), "/no/such/bin", time.Minute).Probe(context.Background()); r.OK {
		t.Error("probe of a missing binary should fail")
	}
}

func TestShell_Probe_BothStreams(t *testing.T) {
	bin := fakeBin(t, `echo "ver 9.9 (stdout)"; echo "warn (stderr)" 1>&2`)
	r := New(testRecipe(), bin, time.Minute).Probe(context.Background())
	if !r.OK || !strings.Contains(r.Detail, "ver 9.9") {
		t.Errorf("probe both streams: %+v", r)
	}
}

func TestShell_Probe_ClassifiesTrust(t *testing.T) {
	bin := fakeBin(t, `echo "Not inside a trusted directory" 1>&2; exit 1`)
	r := New(testRecipe(), bin, time.Minute).Probe(context.Background())
	if r.OK || r.Signal != modelcall.SignalFolderTrust {
		t.Errorf("expected a failed probe classified folder_trust, got %+v", r)
	}
}

func TestRecipes_CoverDocumentedAdapters(t *testing.T) {
	r := Recipes()
	documented := []string{"ollama", "codex-cli", "claude-code", "grok-cli", "devin-cli", "agy-cli", "gemini-cli", "copilot-cli"}
	if len(r) != len(documented) {
		t.Errorf("Recipes() has %d recipes, the documented set has %d", len(r), len(documented))
	}
	// There is deliberately no Cursor recipe: Cursor's terminal agent is being replaced by grok.
	if _, ok := r["cursor-cli"]; ok {
		t.Error("cursor-cli must not be a built-in recipe")
	}
	if _, ok := EgressFor("cursor-cli"); ok {
		t.Error("EgressFor must not know a cursor-cli adapter")
	}
	for _, name := range documented {
		rec, ok := r[name]
		if !ok || rec.Detect == "" || rec.BuildArgs == nil {
			t.Errorf("recipe %q missing or incomplete", name)
		}
		// A recipe that claims parsed evidence must have a parser, and one without a parser must not
		// claim more than acceptance.
		if rec.ParseIdentity == nil && rec.Evidence != modelcall.EvidenceNone && rec.Evidence != modelcall.EvidenceAccepted {
			t.Errorf("recipe %q declares %s evidence with no parser", name, rec.Evidence)
		}
	}
}

func TestPreviewArgs_UsesSelect(t *testing.T) {
	p := New(devinRecipe(), "", 0).PreviewArgs("Claude Opus 4.8", "high")
	if !slices.Contains(p, "claude-opus-4-8-high") || p[0] != "devin" {
		t.Errorf("devin preview = %v", p)
	}
	p = New(claudeRecipe(), "", 0).PreviewArgs("opus", "")
	if !slices.Contains(p, "opus") || p[len(p)-1] != "<prompt>" || p[len(p)-2] != "<" {
		t.Errorf("claude preview = %v", p)
	}
}
