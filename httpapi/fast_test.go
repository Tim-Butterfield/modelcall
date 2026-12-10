package httpapi

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/Tim-Butterfield/modelcall"
)

// recipeAt points r at a local server running h, with the test key.
func recipeAt(t *testing.T, r Recipe, h http.HandlerFunc) *Adapter {
	t.Helper()
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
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

// A Fast call sends the recipe's FastFields, and only a Fast call does.
func TestFast_SendsFastFields(t *testing.T) {
	for _, tc := range []struct {
		recipe   Recipe
		field    string
		value    string
		response string
	}{
		{Anthropic(), "speed", "fast", `{"type":"message","model":"m","stop_reason":"end_turn","content":[{"type":"text","text":"ok"}],"usage":{"input_tokens":3,"output_tokens":1,"speed":"fast"}}`},
		{OpenAI(), "service_tier", "priority", `{"model":"m","service_tier":"priority","choices":[{"finish_reason":"stop","message":{"content":"ok"}}],"usage":{"prompt_tokens":3,"completion_tokens":1}}`},
	} {
		var got map[string]any
		a := recipeAt(t, tc.recipe, func(w http.ResponseWriter, r *http.Request) {
			got = nil
			_ = json.NewDecoder(r.Body).Decode(&got)
			io.WriteString(w, tc.response)
		})
		res, err := a.Invoke(context.Background(), modelcall.Call{Model: "m", Prompt: "p", Fast: true})
		if err != nil || res.ExitCode != 0 {
			t.Fatalf("%s: exit %d err %v", tc.recipe.Name, res.ExitCode, err)
		}
		if got[tc.field] != tc.value {
			t.Errorf("%s: body %s = %v, want %q", tc.recipe.Name, tc.field, got[tc.field], tc.value)
		}
		if res.Usage.Speed != "fast" || res.FinishReason != modelcall.FinishEndTurn {
			t.Errorf("%s: speed %q finish %q, want fast end_turn", tc.recipe.Name, res.Usage.Speed, res.FinishReason)
		}
		if _, err := a.Invoke(context.Background(), modelcall.Call{Model: "m", Prompt: "p"}); err != nil {
			t.Fatal(err)
		}
		if _, sent := got[tc.field]; sent {
			t.Errorf("%s: a normal call sent %s", tc.recipe.Name, tc.field)
		}
	}
	if Anthropic().FastFields["speed"] != "fast" || OpenAI().FastFields["service_tier"] != "priority" {
		t.Error("preset FastFields changed")
	}
}

// A recipe without FastFields refuses a Fast call before anything is sent.
func TestFast_RefusedWithoutFastFields(t *testing.T) {
	for _, r := range []Recipe{OpenRouter(), OpenAICompatible("local", "http://127.0.0.1:1/v1")} {
		sent := false
		a := recipeAt(t, r, func(w http.ResponseWriter, _ *http.Request) { sent = true })
		res, err := a.Invoke(context.Background(), modelcall.Call{Model: "m", Prompt: "p", Fast: true})
		if err == nil || res.ExitCode != modelcall.ExitCodeRefused || !strings.Contains(err.Error(), "FastFields") || sent {
			t.Errorf("%s: exit %d err %v sent %v; want a refusal before sending", r.Name, res.ExitCode, err, sent)
		}
	}
}

// Chat completions report cached prompt tokens and reasoning tokens inside their totals, the served
// tier as a speed, and the finish reason.
func TestChatCompletionsBreakdown(t *testing.T) {
	ans, err := decodeChatCompletions([]byte(`{"model":"m","service_tier":"default","choices":[{"finish_reason":"length","message":{"content":"cut"}}],
		"usage":{"prompt_tokens":100,"completion_tokens":50,"prompt_tokens_details":{"cached_tokens":64},"completion_tokens_details":{"reasoning_tokens":30}}}`))
	if err != nil {
		t.Fatal(err)
	}
	want := modelcall.Usage{InputTokens: 100, HasInputTokens: true, OutputTokens: 50, HasOutputTokens: true,
		CacheReadTokens: 64, HasCacheReadTokens: true, ReasoningTokens: 30, HasReasoningTokens: true, Speed: "standard"}
	if ans.usage != want || ans.finish != "length" {
		t.Errorf("usage %+v finish %q, want %+v length", ans.usage, ans.finish, want)
	}
	// A null tier (allowed by OpenAI's schema) leaves the answer and usage intact and reports no speed.
	ans, err = decodeChatCompletions([]byte(`{"model":"m","service_tier":null,"choices":[{"finish_reason":"stop","message":{"content":"ok"}}],"usage":{"prompt_tokens":3,"completion_tokens":1}}`))
	if err != nil || ans.text == nil || *ans.text != "ok" || !ans.usage.HasInputTokens || ans.usage.Speed != "" {
		t.Errorf("null service_tier: %+v err %v", ans, err)
	}
	// OpenRouter adds cache writes to the prompt details; a zero is reported, an absent one is not.
	ans, _ = decodeChatCompletions([]byte(`{"model":"m","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":0,"cache_write_tokens":7}}}`))
	if u := ans.usage; !u.HasCacheWriteTokens || u.CacheWriteTokens != 7 || !u.HasCacheReadTokens || u.CacheReadTokens != 0 {
		t.Errorf("cache write: %+v", u)
	}
	// Details that are absent stay unreported; an unknown tier reports no speed.
	ans, _ = decodeChatCompletions([]byte(`{"model":"m","service_tier":"flex","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1,"prompt_tokens_details":{}}}`))
	if u := ans.usage; u.HasCacheReadTokens || u.HasCacheWriteTokens || u.HasReasoningTokens || u.Speed != "" {
		t.Errorf("absent details reported: %+v", u)
	}
}

// usage.speed is kept only as "fast" or "standard": any other string the service sends is dropped,
// so a reflected key cannot reach Usage, which the byte redaction never covers.
func TestDecodeMessagesSpeedIsChecked(t *testing.T) {
	for raw, want := range map[string]string{"fast": "fast", " Standard ": "standard", "sk-test-secret-0123456789": "", "turbo": ""} {
		ans, err := decodeMessages([]byte(`{"type":"message","model":"m","usage":{"input_tokens":1,"output_tokens":1,"speed":"` + raw + `"}}`))
		if err != nil {
			t.Fatal(err)
		}
		if ans.usage.Speed != want {
			t.Errorf("speed %q decoded as %q, want %q", raw, ans.usage.Speed, want)
		}
	}
}

// The HTTP status and the error text are ranked together, and the error object's type and code are
// classified even when its message does not repeat them.
func TestInvokeStatusAndTextRankedTogether(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		body   string
		want   modelcall.Signal
	}{
		{"503 with quota text is capacity", 503, `{"error":{"message":"quota exceeded for this project"}}`, modelcall.SignalOverloaded},
		{"429 with used-up quota is a quota", 429, `{"error":{"message":"You exceeded your current quota, please check your plan"}}`, modelcall.SignalQuotaExhausted},
		{"429 with context text is a rate limit", 429, `{"error":{"message":"prompt is too long: 215000 tokens"}}`, modelcall.SignalRateLimited},
		{"500 overloaded_error type", 500, `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`, modelcall.SignalOverloaded},
		{"400 context_length_exceeded code", 400, `{"error":{"message":"Too many tokens.","type":"invalid_request_error","code":"context_length_exceeded"}}`, modelcall.SignalContextTooLong},
		{"500 rate_limit_error type", 500, `{"error":{"type":"rate_limit_error","message":"slow down"}}`, modelcall.SignalRateLimited},
		{"429 spend limit is a quota", 429, `{"error":{"message":"Your project reached its enforced monthly spend limit.","type":"insufficient_quota","code":"project_spend_limit_exceeded"}}`, modelcall.SignalQuotaExhausted},
		{"429 insufficient_quota type only", 429, `{"error":{"message":"No.","type":"insufficient_quota"}}`, modelcall.SignalQuotaExhausted},
		{"500 with upstream code 429", 500, `{"error":{"message":"upstream failed","code":429}}`, modelcall.SignalRateLimited},
		{"429 with upstream code 503", 429, `{"error":{"message":"upstream failed","code":"503"}}`, modelcall.SignalOverloaded},
	} {
		a := newTestAdapter(t, func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(tc.status)
			io.WriteString(w, tc.body)
		})
		res, _ := a.Invoke(context.Background(), call("m"))
		if res.Signal != tc.want {
			t.Errorf("%s: signal %q, want %q (stderr %s)", tc.name, res.Signal, tc.want, res.Stderr)
		}
	}
}

// The served line prints only the counts the service reported.
func TestServedLineOmitsUnreportedCounts(t *testing.T) {
	out := int64(5)
	cost := 0.01
	line := servedLine(answer{model: "m", usage: usageFrom(nil, &out, &cost)})
	if strings.Contains(line, "prompt_tokens") || !strings.Contains(line, "completion_tokens=5") || !strings.Contains(line, "cost=0.01") {
		t.Errorf("servedLine = %q", line)
	}
	if line := servedLine(answer{model: "m"}); strings.Contains(line, "tokens") || strings.Contains(line, "cost") {
		t.Errorf("servedLine with no usage = %q", line)
	}
}

// An error identifier supplied only as a code is classified.
func TestInvokeIdentifierInCode(t *testing.T) {
	a := newTestAdapter(t, func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(500)
		io.WriteString(w, `{"error":{"message":"slow down","code":"rate_limit_error"}}`)
	})
	if res, _ := a.Invoke(context.Background(), call("m")); res.Signal != modelcall.SignalRateLimited {
		t.Errorf("signal %q, want rate_limited (%s)", res.Signal, res.Stderr)
	}
}

// A failed probe is classified as a failed call is.
func TestProbeStatusAndTextRankedTogether(t *testing.T) {
	for _, tc := range []struct {
		status int
		body   string
		want   modelcall.Signal
	}{
		{429, `{"error":{"message":"You exceeded your current quota, please check your plan"}}`, modelcall.SignalQuotaExhausted},
		{500, `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`, modelcall.SignalOverloaded},
		{401, `{"error":{"message":"bad key"}}`, modelcall.SignalLoginRequired},
	} {
		a := newTestAdapter(t, func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(tc.status)
			io.WriteString(w, tc.body)
		})
		if pr := a.Probe(context.Background()); pr.OK || pr.Signal != tc.want {
			t.Errorf("probe %d: OK=%v signal %q, want %q (%s)", tc.status, pr.OK, pr.Signal, tc.want, pr.Detail)
		}
	}
}

// A failed response keeps the usage and stop reason it reported: the call may still have been billed.
func TestInvokeFailedResponseKeepsUsage(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		body   string
	}{
		{"error object with status 200", 200, `{"model":"m","error":{"message":"upstream failed","code":502},"choices":[{"finish_reason":"length","message":{"content":"x"}}],"usage":{"prompt_tokens":9,"completion_tokens":4,"cost":0.002}}`},
		{"non-200 with usage", 500, `{"model":"m","error":{"message":"upstream failed"},"choices":[{"finish_reason":"length"}],"usage":{"prompt_tokens":9,"completion_tokens":4,"cost":0.002}}`},
	} {
		a := newTestAdapter(t, func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(tc.status)
			io.WriteString(w, tc.body)
		})
		res, _ := a.Invoke(context.Background(), call("m"))
		u := res.Usage
		if res.ExitCode != 1 || !u.HasCost || u.CostUSD != 0.002 || u.InputTokens != 9 || u.OutputTokens != 4 || res.FinishReason != modelcall.FinishLength {
			t.Errorf("%s: exit %d usage %+v finish %q", tc.name, res.ExitCode, u, res.FinishReason)
		}
	}
	// A body that is not JSON reports nothing.
	a := newTestAdapter(t, func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(502)
		io.WriteString(w, "bad gateway")
	})
	res, _ := a.Invoke(context.Background(), call("m"))
	if res.Usage != (modelcall.Usage{}) || res.FinishReason != "" {
		t.Errorf("non-JSON failure reported usage %+v finish %q", res.Usage, res.FinishReason)
	}
}

// Failure follows the normalized stop reason, so FinishReason and the exit code never disagree.
func TestInvokeStopReasonSpellings(t *testing.T) {
	for raw, want := range map[string]struct {
		exit   int
		reason modelcall.FinishReason
		sig    modelcall.Signal
	}{
		"MAX_TOKENS":     {1, modelcall.FinishLength, ""},
		" Length ":       {1, modelcall.FinishLength, ""},
		"Refusal":        {1, modelcall.FinishRefusal, modelcall.SignalContentRefused},
		"Content_Filter": {1, modelcall.FinishContentFilter, modelcall.SignalContentRefused},
		"STOP":           {0, modelcall.FinishEndTurn, ""},
		"tool_calls":     {1, modelcall.FinishOther, ""},
		"pause_turn":     {1, modelcall.FinishOther, ""},
		"cancelled":      {1, modelcall.FinishCanceled, ""},
		"eos_token":      {0, modelcall.FinishOther, ""},
	} {
		a := newTestAdapter(t, func(w http.ResponseWriter, _ *http.Request) {
			io.WriteString(w, `{"model":"m","choices":[{"finish_reason":"`+raw+`","message":{"content":"text"}}]}`)
		})
		res, _ := a.Invoke(context.Background(), call("m"))
		if res.ExitCode != want.exit || res.FinishReason != want.reason || res.Signal != want.sig || (want.exit == 1) != (res.Payload == nil) {
			t.Errorf("%q: exit %d finish %q signal %q payload %q", raw, res.ExitCode, res.FinishReason, res.Signal, res.Payload)
		}
	}
}

// A cut-off answer is a failed call whose FinishReason says why.
func TestInvokeFinishReasonOnFailure(t *testing.T) {
	a := newTestAdapter(t, func(w http.ResponseWriter, _ *http.Request) {
		io.WriteString(w, `{"model":"m","choices":[{"finish_reason":"length","message":{"content":"partial"}}]}`)
	})
	res, _ := a.Invoke(context.Background(), call("m"))
	if res.ExitCode != 1 || res.FinishReason != modelcall.FinishLength {
		t.Errorf("exit %d finish %q, want 1 length", res.ExitCode, res.FinishReason)
	}
}
