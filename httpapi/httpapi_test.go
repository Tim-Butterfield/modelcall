package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/Tim-Butterfield/modelcall"
)

const testKey = "sk-test-secret-0123456789"

// newTestAdapter returns the openrouter recipe pointed at a local server running h.
func newTestAdapter(t *testing.T, h http.HandlerFunc) *Adapter {
	t.Helper()
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
	r := OpenRouter()
	r.BaseURL = srv.URL
	a := New(r, 5*time.Second)
	a.Getenv = func(k string) string {
		if k == r.KeyEnv {
			return testKey
		}
		return ""
	}
	return a
}

func completionBody(model, content string) string {
	b, _ := json.Marshal(map[string]any{
		"model": model, "provider": "Upstream",
		"choices": []any{map[string]any{"finish_reason": "stop", "message": map[string]any{"role": "assistant", "content": content}}},
		"usage":   map[string]any{"prompt_tokens": 12, "completion_tokens": 3, "cost": 0.0001},
	})
	return string(b)
}

func call(model string) modelcall.Call {
	return modelcall.Call{Model: model, Effort: "high", Prompt: "say ok"}
}

func TestInvokeNormalCall(t *testing.T) {
	var got map[string]any
	var auth string
	a := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/chat/completions" || r.Method != http.MethodPost {
			t.Errorf("request = %s %s", r.Method, r.URL.Path)
		}
		auth = r.Header.Get("Authorization")
		_ = json.NewDecoder(r.Body).Decode(&got)
		io.WriteString(w, completionBody("vendor/model-a", `{"ok":true}`))
	})
	res, err := a.Invoke(context.Background(), call("vendor/model-a"))
	if err != nil || res.ExitCode != 0 {
		t.Fatalf("Invoke = %v, exit %d, stderr %s", err, res.ExitCode, res.Stderr)
	}
	if string(res.Payload) != `{"ok":true}` {
		t.Errorf("Payload = %q", res.Payload)
	}
	if res.Identity.Served() != "vendor/model-a" || !res.Identity.Verified() || res.Identity.Provider() != "Upstream" {
		t.Errorf("identity = %q/%s", res.Identity.Served(), res.Identity.Status())
	}
	if auth != "Bearer "+testKey {
		t.Errorf("Authorization header = %q", auth)
	}
	if got["model"] != "vendor/model-a" {
		t.Errorf("body model = %v", got["model"])
	}
	if eff := got["reasoning"].(map[string]any)["effort"]; eff != "high" {
		t.Errorf("body reasoning effort = %v", eff)
	}
	if dc := got["provider"].(map[string]any)["data_collection"]; dc != "deny" {
		t.Errorf("body provider.data_collection = %v, want deny", dc)
	}
	msgs := got["messages"].([]any)
	if len(msgs) != 1 || msgs[0].(map[string]any)["content"] != "say ok" {
		t.Errorf("body messages = %v", msgs)
	}
	if !strings.Contains(string(res.Stderr), `provider="Upstream"`) || !strings.Contains(string(res.Stderr), "cost=") {
		t.Errorf("Stderr does not record who served the call: %q", res.Stderr)
	}
	for _, b := range [][]byte{res.Stdout, res.Stderr, res.Payload} {
		if bytes.Contains(b, []byte(testKey)) {
			t.Fatal("the API key leaked into the result")
		}
	}
}

func TestInvokeOmitsReasoningWithoutEffort(t *testing.T) {
	var got map[string]any
	a := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&got)
		io.WriteString(w, completionBody("m", "x"))
	})
	c := call("m")
	c.Effort = ""
	if _, err := a.Invoke(context.Background(), c); err != nil {
		t.Fatal(err)
	}
	if _, ok := got["reasoning"]; ok {
		t.Errorf("reasoning sent without an effort: %v", got["reasoning"])
	}
}

// The adapter reports the model the service names, never the one requested; under an exact match a
// different served model is a proven mismatch, returned with the full result.
func TestInvokeReportsServedModelOnMismatch(t *testing.T) {
	a := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, completionBody("vendor/other-model", "x"))
	})
	res, err := a.Invoke(context.Background(), call("vendor/requested"))
	if !errors.Is(err, modelcall.ErrMismatch) {
		t.Fatalf("want a mismatch, got %v", err)
	}
	if res.Identity.Served() != "vendor/other-model" || res.Identity.Evidence() != modelcall.EvidenceProving || string(res.Payload) != "x" {
		t.Errorf("identity = %q/%s payload %q, want the served model as proving evidence", res.Identity.Served(), res.Identity.Evidence(), res.Payload)
	}
	// A router selector with no constraint records what it routed to.
	c := call("openrouter/free")
	c.Match = modelcall.MatchSelector
	res, err = a.Invoke(context.Background(), c)
	if err != nil || res.Identity.Status() != modelcall.StatusObserved || res.Identity.Served() != "vendor/other-model" {
		t.Errorf("router: %v %s %q", err, res.Identity.Status(), res.Identity.Served())
	}
}

func TestInvokeUsage(t *testing.T) {
	a := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, completionBody("m", "x"))
	})
	res, err := a.Invoke(context.Background(), call("m"))
	if err != nil {
		t.Fatal(err)
	}
	u := res.Usage
	if !u.HasInputTokens || u.InputTokens != 12 || !u.HasOutputTokens || u.OutputTokens != 3 || !u.HasCost || u.CostUSD != 0.0001 {
		t.Errorf("usage = %+v", u)
	}
	b := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"model":"m","choices":[{"message":{"content":"x"}}],"usage":{"completion_tokens":5}}`)
	})
	res, _ = b.Invoke(context.Background(), call("m"))
	if u := res.Usage; u.HasInputTokens || u.HasCost || !u.HasOutputTokens || u.OutputTokens != 5 {
		t.Errorf("partial usage = %+v; absent counts must be flagged unknown", u)
	}
}

// The Messages API's input_tokens excludes the cache; Usage counts the whole prompt.
func TestDecodeMessagesUsageIncludesCache(t *testing.T) {
	for _, tc := range []struct {
		name, body string
		want       modelcall.Usage
	}{
		{"cache added", `{"type":"message","model":"m","content":[{"type":"text","text":"x"}],"usage":{"input_tokens":2,"cache_creation_input_tokens":17901,"cache_read_input_tokens":11509,"output_tokens":5,"speed":"fast"}}`,
			modelcall.Usage{InputTokens: 29412, HasInputTokens: true, OutputTokens: 5, HasOutputTokens: true,
				CacheReadTokens: 11509, HasCacheReadTokens: true, CacheWriteTokens: 17901, HasCacheWriteTokens: true, Speed: "fast"}},
		{"no cache fields", `{"type":"message","model":"m","usage":{"input_tokens":18,"output_tokens":4}}`,
			modelcall.Usage{InputTokens: 18, HasInputTokens: true, OutputTokens: 4, HasOutputTokens: true}},
		{"cache without input is not the prompt", `{"type":"message","model":"m","usage":{"cache_read_input_tokens":9,"output_tokens":1}}`,
			modelcall.Usage{OutputTokens: 1, HasOutputTokens: true, CacheReadTokens: 9, HasCacheReadTokens: true}},
	} {
		ans, err := decodeMessages([]byte(tc.body))
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if ans.usage != tc.want {
			t.Errorf("%s: usage = %+v, want %+v", tc.name, ans.usage, tc.want)
		}
	}
}

func TestInvokeNoModelInResponseIsNoEvidence(t *testing.T) {
	a := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, completionBody("", "x"))
	})
	res, _ := a.Invoke(context.Background(), call("m"))
	if res.Identity.Served() != "" || res.Identity.Evidence() != modelcall.EvidenceNone {
		t.Errorf("identity = %q/%s, want none", res.Identity.Served(), res.Identity.Evidence())
	}
}

// hangingAdapter returns an adapter whose server never answers. The handler is released when the test
// ends: the server cannot see a cancelled client while the request is in flight, and its Close waits
// for the handler. The release cleanup is registered after the server's, so it runs first.
func hangingAdapter(t *testing.T) *Adapter {
	t.Helper()
	release := make(chan struct{})
	a := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		select {
		case <-r.Context().Done():
		case <-release:
		}
	})
	t.Cleanup(func() { close(release) })
	return a
}

func TestInvokeTimeout(t *testing.T) {
	a := hangingAdapter(t)
	a.Timeout = 50 * time.Millisecond
	res, err := a.Invoke(context.Background(), call("m"))
	if !errors.Is(err, context.DeadlineExceeded) || res.ExitCode != 124 || !strings.Contains(err.Error(), "timed out after") {
		t.Fatalf("Invoke = %v, exit %d; want a timeout with exit 124", err, res.ExitCode)
	}
	if res.Identity.Requested() != "m" {
		t.Errorf("a timed-out call must record the request, got %q", res.Identity.Requested())
	}
	// The caller's own earlier deadline is not reported as the adapter's timeout.
	a.Timeout = time.Minute
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	_, err = a.Invoke(ctx, call("m"))
	if !errors.Is(err, context.DeadlineExceeded) || strings.Contains(err.Error(), "timed out after") {
		t.Fatalf("caller deadline: Invoke = %v", err)
	}
}

func TestInvokeCancel(t *testing.T) {
	a := hangingAdapter(t)
	ctx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(50*time.Millisecond, cancel)
	res, err := a.Invoke(ctx, call("m"))
	if !errors.Is(err, context.Canceled) || res.ExitCode != 125 {
		t.Fatalf("Invoke = %v, exit %d; want context.Canceled with exit 125", err, res.ExitCode)
	}
}

func TestInvokeHTTPError(t *testing.T) {
	a := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		io.WriteString(w, `{"error":{"message":"nosuch/model is not a valid model ID","code":400}}`)
	})
	res, err := a.Invoke(context.Background(), call("nosuch/model"))
	if err != nil || res.ExitCode != 1 {
		t.Fatalf("Invoke = %v, exit %d; want exit 1 for the caller to classify", err, res.ExitCode)
	}
	if !strings.Contains(string(res.Stderr), "HTTP 400") || !strings.Contains(string(res.Stderr), "not a valid model ID") {
		t.Errorf("Stderr = %q", res.Stderr)
	}
	if res.Identity.Served() != "" {
		t.Errorf("a failed call reported identity %q", res.Identity.Served())
	}
}

func TestInvokeErrorObjectWithStatusOK(t *testing.T) {
	a := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"error":{"message":"Provider returned error","code":429}}`)
	})
	res, _ := a.Invoke(context.Background(), call("m"))
	if res.ExitCode != 1 || !strings.Contains(string(res.Stderr), "Provider returned error") {
		t.Fatalf("exit %d, stderr %q", res.ExitCode, res.Stderr)
	}
	// The object's code is the upstream status, so it is classified though the HTTP status is 200.
	if res.Signal != modelcall.SignalRateLimited {
		t.Errorf("Signal = %q, want %q", res.Signal, modelcall.SignalRateLimited)
	}
}

func TestInvokeErrorObjectCodeClassified(t *testing.T) {
	for body, want := range map[string]modelcall.Signal{
		`{"error":{"message":"denied","code":"401"}}`:          modelcall.SignalLoginRequired,
		`{"error":{"message":"denied","code":402}}`:            modelcall.SignalQuotaExhausted,
		`{"error":{"message":"busy","code":529}}`:              modelcall.SignalOverloaded,
		`{"error":{"message":"busy","code":503}}`:              modelcall.SignalOverloaded,
		`{"error":{"message":"bad","code":"invalid_request"}}`: "",
		`{"error":{"message":"bad","code":42}}`:                "",
		`{"error":{"message":"bad","code":429.5}}`:             "",
	} {
		a := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, body) })
		res, _ := a.Invoke(context.Background(), call("m"))
		if res.ExitCode != 1 || res.Signal != want {
			t.Errorf("%s: exit %d, Signal %q, want %q", body, res.ExitCode, res.Signal, want)
		}
	}
}

func TestInvokeEmptyAnswer(t *testing.T) {
	a := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"model":"m","choices":[{"finish_reason":"length","message":{"content":null,"reasoning":"thinking"}}]}`)
	})
	res, _ := a.Invoke(context.Background(), call("m"))
	if res.ExitCode != 1 || len(res.Payload) != 0 {
		t.Fatalf("exit %d, payload %q; want exit 1 and no payload", res.ExitCode, res.Payload)
	}
	if !strings.Contains(string(res.Stderr), `cut off`) || !strings.Contains(string(res.Stderr), `stop reason "length"`) {
		t.Errorf("Stderr = %q", res.Stderr)
	}
}

func TestInvokeNotJSON(t *testing.T) {
	a := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, "<html>gateway</html>")
	})
	res, _ := a.Invoke(context.Background(), call("m"))
	if res.ExitCode != 1 || !strings.Contains(string(res.Stdout), "gateway") {
		t.Fatalf("exit %d, stdout %q; want exit 1 with the body kept", res.ExitCode, res.Stdout)
	}
}

func TestInvokeRefusesBeforeSending(t *testing.T) {
	sent := false
	a := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) { sent = true })
	res, err := a.Invoke(context.Background(), call(""))
	if err == nil || res.ExitCode != 2 {
		t.Errorf("empty model: Invoke = %v, exit %d; want a refusal with exit 2", err, res.ExitCode)
	}
	a.Getenv = func(string) string { return "" }
	res, err = a.Invoke(context.Background(), call("m"))
	if err == nil || res.ExitCode != 127 || !strings.Contains(string(res.Stderr), "OPENROUTER_API_KEY") {
		t.Errorf("missing key: Invoke = %v, exit %d, stderr %q", err, res.ExitCode, res.Stderr)
	}
	if res.Identity.Requested() != "m" || res.Identity.Status() != modelcall.StatusUnknown {
		t.Errorf("a refused call must record the request: %s %q", res.Identity.Status(), res.Identity.Requested())
	}
	if sent {
		t.Error("a refused call reached the service")
	}
}

func TestAvailable(t *testing.T) {
	a := New(OpenRouter(), 0)
	a.Getenv = func(string) string { return "" }
	if ok, why := a.Available(); ok || !strings.Contains(why, "OPENROUTER_API_KEY") {
		t.Errorf("Available without a key = %v, %q", ok, why)
	}
	a.Getenv = func(string) string { return testKey }
	if ok, why := a.Available(); !ok || strings.Contains(why, testKey) {
		t.Errorf("Available with a key = %v, %q", ok, why)
	}
}

func TestProbe(t *testing.T) {
	status := http.StatusOK
	a := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/key" || r.Method != http.MethodGet {
			t.Errorf("probe request = %s %s; a probe must not call a model", r.Method, r.URL.Path)
		}
		w.WriteHeader(status)
		io.WriteString(w, `{"data":{}}`)
	})
	if p := a.Probe(context.Background()); !p.OK {
		t.Errorf("Probe = %+v", p)
	}
	status = http.StatusUnauthorized
	if p := a.Probe(context.Background()); p.OK || p.Signal != modelcall.SignalLoginRequired {
		t.Errorf("Probe on 401 = %+v, want login_required", p)
	}
}

func TestListModels(t *testing.T) {
	a := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"data":[{"id":"z/plain","supported_parameters":["max_tokens"]},{"id":"a/thinker","supported_parameters":["reasoning"]}]}`)
	})
	ms, err := a.ListModels(context.Background())
	if err != nil || len(ms) != 2 {
		t.Fatalf("ListModels = %v, %v", ms, err)
	}
	// The listing says a model takes a reasoning parameter, not which levels, so no Efforts are claimed.
	if ms[0].Arg != "a/thinker" || ms[0].Efforts != nil || ms[1].Efforts != nil {
		t.Errorf("ListModels = %+v", ms)
	}
}

func TestPreviewArgsHidesKey(t *testing.T) {
	a := New(OpenRouter(), 0)
	a.Getenv = func(string) string { return testKey }
	p := strings.Join(a.PreviewArgs("vendor/m", "low"), " ")
	if !strings.Contains(p, `"model":"vendor/m"`) || !strings.Contains(p, "<prompt>") || strings.Contains(p, testKey) {
		t.Errorf("PreviewArgs = %q", p)
	}
}

func TestDebugOmitsKey(t *testing.T) {
	a := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, completionBody("m", "x"))
	})
	var buf bytes.Buffer
	if _, err := a.Invoke(modelcall.WithDebug(context.Background(), &buf), call("m")); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(buf.String(), "adapter debug: openrouter") || strings.Contains(buf.String(), testKey) {
		t.Errorf("debug output = %q", buf.String())
	}
}

func TestRecipesAndEgress(t *testing.T) {
	if got := strings.Join(Names(), ","); got != "anthropic,openai,openrouter" {
		t.Errorf("Names = %v", got)
	}
	eg, ok := EgressFor("openrouter")
	if !ok || eg.Local || eg.Destination != "OpenRouter" || eg.Note == "" {
		t.Errorf("EgressFor = %+v, %v", eg, ok)
	}
	if _, ok := EgressFor("claude-code"); ok {
		t.Error("EgressFor claimed a name it does not own")
	}
	if _, ok := Registry(0)["openrouter"]; !ok {
		t.Error("Registry is missing openrouter")
	}
}
