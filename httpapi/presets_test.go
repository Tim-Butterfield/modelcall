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
	"github.com/Tim-Butterfield/modelcall/internal/naming"
)

// presetAdapter points recipe r at a local server running h, with the test key in r's variable.
func presetAdapter(t *testing.T, r Recipe, h http.HandlerFunc) *Adapter {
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

// messagesBody is an Anthropic Messages response in the shape measured against the live API.
func messagesBody(model, stop string, blocks ...map[string]any) string {
	b, _ := json.Marshal(map[string]any{
		"type": "message", "role": "assistant", "model": model, "stop_reason": stop, "stop_details": nil,
		"content": blocks, "usage": map[string]any{"input_tokens": 18, "output_tokens": 4},
	})
	return string(b)
}

func text(s string) map[string]any { return map[string]any{"type": "text", "text": s} }

func TestAnthropic_Request(t *testing.T) {
	var got map[string]any
	var path, apiKey, version, auth string
	a := presetAdapter(t, Anthropic(), func(w http.ResponseWriter, r *http.Request) {
		path, apiKey, version, auth = r.URL.Path, r.Header.Get("x-api-key"), r.Header.Get("anthropic-version"), r.Header.Get("Authorization")
		_ = json.NewDecoder(r.Body).Decode(&got)
		io.WriteString(w, messagesBody("claude-haiku-5-5", "end_turn",
			map[string]any{"type": "thinking", "thinking": "", "signature": "sig"}, text("O"), text("K")))
	})
	var dbg bytes.Buffer
	res, err := a.Invoke(modelcall.WithDebug(context.Background(), &dbg), modelcall.Call{Model: "claude-haiku-5-5", Effort: "low", Prompt: "say ok"})
	if err != nil || res.ExitCode != 0 {
		t.Fatalf("Invoke = %v, exit %d, stderr %s", err, res.ExitCode, res.Stderr)
	}
	if path != "/messages" || apiKey != testKey || version != AnthropicVersion || auth != "" {
		t.Errorf("path %q x-api-key set=%v version %q Authorization %q", path, apiKey == testKey, version, auth)
	}
	if got["max_tokens"] != float64(16000) || got["output_config"].(map[string]any)["effort"] != "low" || got["model"] != "claude-haiku-5-5" {
		t.Errorf("body = %v", got)
	}
	if string(res.Payload) != "OK" {
		t.Errorf("Payload = %q, want the text blocks joined without the thinking block", res.Payload)
	}
	if !res.Identity.Verified() || res.Usage.InputTokens != 18 || res.Usage.OutputTokens != 4 || res.Usage.HasCost {
		t.Errorf("identity %s usage %+v", res.Identity.Status(), res.Usage)
	}
	if strings.Contains(dbg.String(), testKey) || !strings.Contains(dbg.String(), `X-Api-Key="(withheld)"`) {
		t.Errorf("debug output does not withhold the key: %s", dbg.String())
	}
}

func TestAnthropic_AliasResolvesToSnapshot(t *testing.T) {
	a := presetAdapter(t, Anthropic(), func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, messagesBody("claude-haiku-4-5-20251001", "end_turn", text("OK")))
	})
	res, err := a.Invoke(context.Background(), modelcall.Call{Model: "claude-haiku-4-5", Prompt: "p"})
	if err != nil || !res.Identity.Verified() || res.Identity.Served() != "claude-haiku-4-5-20251001" {
		t.Fatalf("alias: %v %s %q", err, res.Identity.Status(), res.Identity.Served())
	}
	// A request for a snapshot is not satisfied by another one.
	res, err = a.Invoke(context.Background(), modelcall.Call{Model: "claude-haiku-4-5-20250101", Prompt: "p"})
	if !errors.Is(err, modelcall.ErrMismatch) {
		t.Fatalf("snapshot: %v %s", err, res.Identity.Status())
	}
}

func TestAnthropic_StopReasons(t *testing.T) {
	for _, tc := range []struct {
		stop string
		sig  modelcall.Signal
	}{{"max_tokens", ""}, {"refusal", modelcall.SignalContentRefused}} {
		t.Run(tc.stop, func(t *testing.T) {
			a := presetAdapter(t, Anthropic(), func(w http.ResponseWriter, r *http.Request) {
				io.WriteString(w, messagesBody("claude-haiku-5-5", tc.stop, text("1 2 3")))
			})
			res, err := a.Invoke(context.Background(), modelcall.Call{Model: "claude-haiku-5-5", Prompt: "p"})
			if err != nil || res.ExitCode != 1 || res.Payload != nil || res.Signal != tc.sig {
				t.Fatalf("err %v exit %d payload %q signal %q", err, res.ExitCode, res.Payload, res.Signal)
			}
			if !strings.Contains(string(res.Stderr), tc.stop) || !strings.Contains(string(res.Stdout), "1 2 3") {
				t.Errorf("stderr %q stdout %q", res.Stderr, res.Stdout)
			}
			if res.Identity.Served() != "claude-haiku-5-5" {
				t.Errorf("served = %q: a failed turn still records who the service says answered", res.Identity.Served())
			}
		})
	}
}

func TestAnthropic_ErrorShapes(t *testing.T) {
	for _, tc := range []struct {
		status int
		body   string
		sig    modelcall.Signal
		want   string
	}{
		{404, `{"type":"error","error":{"type":"not_found_error","message":"model: claude-nonexistent-9"},"request_id":"req_1"}`, "", "model: claude-nonexistent-9"},
		{401, `{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}`, modelcall.SignalLoginRequired, "invalid x-api-key"},
		{429, `{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}`, modelcall.SignalRateLimited, "slow down"},
		{529, `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`, modelcall.SignalOverloaded, "Overloaded"},
	} {
		a := presetAdapter(t, Anthropic(), func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(tc.status)
			io.WriteString(w, tc.body)
		})
		res, err := a.Invoke(context.Background(), modelcall.Call{Model: "claude-haiku-5-5", Prompt: "p"})
		if err != nil || res.ExitCode != 1 || !strings.Contains(string(res.Stderr), tc.want) {
			t.Errorf("HTTP %d: err %v exit %d stderr %q", tc.status, err, res.ExitCode, res.Stderr)
		}
		if tc.sig != "" && res.Signal != tc.sig {
			t.Errorf("HTTP %d: signal %q, want %q", tc.status, res.Signal, tc.sig)
		}
	}
}

func TestAnthropic_ListModelsAsksForTheLargestPage(t *testing.T) {
	var query string
	a := presetAdapter(t, Anthropic(), func(w http.ResponseWriter, r *http.Request) {
		query = r.URL.RawQuery
		io.WriteString(w, `{"data":[{"id":"claude-haiku-5-5"},{"id":"claude-opus-5-5"}],"has_more":false}`)
	})
	models, err := a.ListModels(context.Background())
	if err != nil || len(models) != 2 || query != "limit=1000" {
		t.Fatalf("models %v err %v query %q", models, err, query)
	}
}

func TestOpenAI_AliasResolvesToSnapshot(t *testing.T) {
	var got map[string]any
	a := presetAdapter(t, OpenAI(), func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&got)
		io.WriteString(w, completionBody("gpt-5.4-nano-2026-03-17", "OK"))
	})
	res, err := a.Invoke(context.Background(), modelcall.Call{Model: "gpt-5.4-nano", Effort: "low", Prompt: "p"})
	if err != nil || !res.Identity.Verified() || res.Identity.Served() != "gpt-5.4-nano-2026-03-17" {
		t.Fatalf("%v %s %q", err, res.Identity.Status(), res.Identity.Served())
	}
	if got["reasoning_effort"] != "low" {
		t.Errorf("body = %v", got)
	}
	res, err = a.Invoke(context.Background(), modelcall.Call{Model: "gpt-5.4-mini", Prompt: "p"})
	if !errors.Is(err, modelcall.ErrMismatch) {
		t.Errorf("a different model's snapshot: %v %s", err, res.Identity.Status())
	}
}

// TestPresets_DatedRequestIsExact pins, through each preset's own wiring, that a request for a dated
// snapshot is satisfied only by that snapshot: not by a further-dated name, the undated alias or
// another snapshot.
func TestPresets_DatedRequestIsExact(t *testing.T) {
	for _, tc := range []struct {
		name    string
		preset  Recipe
		body    func(model string) string
		request string
		served  []string // each must be a mismatch
		exact   string
	}{
		{"anthropic", Anthropic(), func(m string) string { return messagesBody(m, "end_turn", text("OK")) }, "claude-haiku-4-5-20251001",
			[]string{"claude-haiku-4-5-20251001-20260101", "claude-haiku-4-5", "claude-haiku-4-5-20260101"}, "claude-haiku-4-5-20251001"},
		{"openai", OpenAI(), func(m string) string { return completionBody(m, "OK") }, "gpt-5.4-nano-2026-03-17",
			[]string{"gpt-5.4-nano-2026-03-17-2026-04-01", "gpt-5.4-nano", "gpt-5.4-nano-2026-04-01"}, "gpt-5.4-nano-2026-03-17"},
	} {
		for _, served := range append(tc.served, tc.exact) {
			a := presetAdapter(t, tc.preset, func(w http.ResponseWriter, r *http.Request) {
				io.WriteString(w, tc.body(served))
			})
			res, err := a.Invoke(context.Background(), modelcall.Call{Model: tc.request, Prompt: "p"})
			if served == tc.exact {
				if err != nil || !res.Identity.Verified() {
					t.Errorf("%s: exact snapshot %q: %v %s", tc.name, served, err, res.Identity.Status())
				}
			} else if !errors.Is(err, modelcall.ErrMismatch) {
				t.Errorf("%s: %q served as %q: %v %s, want a mismatch", tc.name, tc.request, served, err, res.Identity.Status())
			}
		}
	}
}

func TestOpenRouter_DottedSpelling(t *testing.T) {
	a := presetAdapter(t, OpenRouter(), func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, completionBody("anthropic/claude-haiku-5.5", "OK"))
	})
	res, err := a.Invoke(context.Background(), modelcall.Call{Model: "anthropic/claude-haiku-5-5", Prompt: "p"})
	if err != nil || !res.Identity.Verified() {
		t.Fatalf("%v %s", err, res.Identity.Status())
	}
	res, err = a.Invoke(context.Background(), modelcall.Call{Model: "anthropic/claude-haiku-5-6", Prompt: "p"})
	if !errors.Is(err, modelcall.ErrMismatch) {
		t.Errorf("another version: %v %s", err, res.Identity.Status())
	}
}

func TestChatCompletions_StopReasons(t *testing.T) {
	for _, tc := range []struct {
		finish string
		sig    modelcall.Signal
	}{{"length", ""}, {"content_filter", modelcall.SignalContentRefused}} {
		a := presetAdapter(t, OpenAI(), func(w http.ResponseWriter, r *http.Request) {
			b, _ := json.Marshal(map[string]any{"model": "gpt-5.4-nano", "choices": []any{
				map[string]any{"finish_reason": tc.finish, "message": map[string]any{"content": "partial"}}}})
			w.Write(b)
		})
		res, err := a.Invoke(context.Background(), modelcall.Call{Model: "gpt-5.4-nano", Prompt: "p"})
		if err != nil || res.ExitCode != 1 || res.Payload != nil || res.Signal != tc.sig {
			t.Errorf("%s: err %v exit %d payload %q signal %q", tc.finish, err, res.ExitCode, res.Payload, res.Signal)
		}
	}
}

func TestResolveRules(t *testing.T) {
	ant, oai := naming.DatedSnapshot(naming.IsCompactDate), naming.DatedSnapshot(naming.IsDashedDate)
	for _, tc := range []struct {
		name string
		rule func(string, string) bool
		req  string
		srv  string
		want bool
	}{
		{"anthropic snapshot", ant, "claude-haiku-4-5", "claude-haiku-4-5-20251001", true},
		{"anthropic wrong date shape", ant, "claude-haiku-4-5", "claude-haiku-4-5-2025-10-01", false},
		{"anthropic other model", ant, "claude-haiku-4", "claude-haiku-4-5-20251001", false},
		{"anthropic dated request is exact", ant, "claude-haiku-4-5-20251001", "claude-haiku-4-5-20251001-20260101", false},
		{"openai snapshot", oai, "gpt-5.4-nano", "gpt-5.4-nano-2026-03-17", true},
		{"openai not a date", oai, "gpt-5.4", "gpt-5.4-nano-2026-03", false},
		{"openai case", oai, "GPT-5.4-nano", "gpt-5.4-nano-2026-03-17", true},
		{"openrouter dots", openRouterSpelling, "anthropic/claude-haiku-5-5", "anthropic/claude-haiku-5.5", true},
		{"openrouter keeps word dashes", openRouterSpelling, "openai/gpt-5.4-nano", "openai/gpt-5.4.nano", false},
		{"openrouter dated slug differs", openRouterSpelling, "x/model-5", "x/model-5-20250101", false},
	} {
		if got := tc.rule(tc.req, tc.srv); got != tc.want {
			t.Errorf("%s: %q -> %q = %v, want %v", tc.name, tc.req, tc.srv, got, tc.want)
		}
	}
}
