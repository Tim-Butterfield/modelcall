package httpapi

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/Tim-Butterfield/modelcall"
)

// A redirect to a destination the request could not have been sent to directly is refused, so neither
// the key nor the prompt follows it.
func TestRedirectRules(t *testing.T) {
	var followed bool
	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		followed = true
		_, _ = io.WriteString(w, completionBody("m", "ok"))
	}))
	defer target.Close()
	// httptest listens on 127.0.0.1; name the same server by a non-loopback host so the redirect
	// target is plain http to a remote-looking address.
	remote := strings.Replace(target.URL, "127.0.0.1", "example.invalid", 1)

	for _, tc := range []struct {
		name  string
		keyed bool
	}{{"keyed request to plain http", true}, {"keyless request to a non-loopback host", false}} {
		t.Run(tc.name, func(t *testing.T) {
			followed = false
			a := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) {
				http.Redirect(w, r, remote+r.URL.Path, http.StatusTemporaryRedirect)
			})
			if !tc.keyed {
				a.Recipe.KeyEnv = ""
			}
			c := call("m")
			c.Effort = ""
			res, err := a.Invoke(context.Background(), c)
			if err == nil || !strings.Contains(err.Error(), "refusing redirect") || res.ExitCode != 1 {
				t.Fatalf("redirect must be refused: exit %d err %v", res.ExitCode, err)
			}
			if followed {
				t.Fatal("the redirect was followed")
			}
			if st, _, gerr := a.get(context.Background(), "/models", a.key()); gerr == nil || st != 0 {
				t.Fatalf("a GET must refuse the same redirect: status %d err %v", st, gerr)
			}
		})
	}
}

// A redirect to another host is refused even over https, where the transport rules alone would admit
// it: net/http would forward the x-api-key header and the prompt body.
func TestRedirectToAnotherHostRefused(t *testing.T) {
	a := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "https://example.invalid"+r.URL.Path, http.StatusTemporaryRedirect)
	})
	c := call("m")
	c.Effort = ""
	res, err := a.Invoke(context.Background(), c)
	if err == nil || !strings.Contains(err.Error(), "not the host the request was sent to") || res.ExitCode != 1 {
		t.Fatalf("a cross-host redirect must be refused: exit %d err %v", res.ExitCode, err)
	}
}

// A redirect that keeps to the rules is followed, and a configured client's own policy still applies.
func TestRedirectAllowedAndClientPolicyKept(t *testing.T) {
	a := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/chat/completions" {
			http.Redirect(w, r, "/v2/chat/completions", http.StatusTemporaryRedirect)
			return
		}
		_, _ = io.WriteString(w, completionBody("anthropic/claude-sonnet-5.5", "ok"))
	})
	res, err := a.Invoke(context.Background(), call("anthropic/claude-sonnet-5.5"))
	if err != nil || string(res.Payload) != "ok" {
		t.Fatalf("a loopback redirect must be followed: %v %q", err, res.Payload)
	}

	policy := errors.New("client policy says no")
	custom := &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return policy }}
	a.Client = custom
	if _, err := a.Invoke(context.Background(), call("anthropic/claude-sonnet-5.5")); !errors.Is(err, policy) {
		t.Fatalf("the configured client's redirect policy must still apply, got %v", err)
	}
	if custom.CheckRedirect == nil || a.Client != custom {
		t.Fatal("the configured client must not be modified")
	}
}

// A key the service reflects back never reaches the result, the error, a probe or a listing.
func TestReflectedKeyIsRedacted(t *testing.T) {
	reflect := func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = io.WriteString(w, `{"error":{"message":"bad key `+strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")+`"}}`)
	}
	a := newTestAdapter(t, reflect)
	var dbg strings.Builder
	res, err := a.Invoke(modelcall.WithDebug(context.Background(), &dbg), call("m"))
	for name, s := range map[string]string{
		"stdout": string(res.Stdout), "stderr": string(res.Stderr), "debug": dbg.String(),
	} {
		if strings.Contains(s, testKey) {
			t.Errorf("%s leaks the key: %s", name, s)
		}
	}
	if err != nil && strings.Contains(err.Error(), testKey) {
		t.Errorf("error leaks the key: %v", err)
	}
	if !strings.Contains(string(res.Stdout), "[redacted]") {
		t.Errorf("stdout should show where the key was redacted: %s", res.Stdout)
	}
	if p := a.Probe(context.Background()); strings.Contains(p.Detail, testKey) {
		t.Errorf("probe leaks the key: %s", p.Detail)
	}
	if _, lerr := a.ListModels(context.Background()); lerr == nil || strings.Contains(lerr.Error(), testKey) {
		t.Errorf("listing leaks the key or did not fail: %v", lerr)
	}
}

// A key reflected in a successful response's identity fields or in a listing's model IDs is redacted
// from the Identity, a MismatchError, the debug output and the discovered arguments.
func TestReflectedKeyInIdentityIsRedacted(t *testing.T) {
	a := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) {
		tok := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
		if r.URL.Path == "/models" {
			_, _ = io.WriteString(w, `{"data":[{"id":"m-`+tok+`"}]}`)
			return
		}
		_, _ = io.WriteString(w, completionBody("served-"+tok, "ok"))
	})
	a.Recipe.Evidence = modelcall.EvidenceProving
	var dbg strings.Builder
	res, err := a.Invoke(modelcall.WithDebug(context.Background(), &dbg), call("m"))
	var me *modelcall.MismatchError
	if !errors.As(err, &me) {
		t.Fatalf("want a mismatch, got %v", err)
	}
	idJSON, _ := json.Marshal(res.Identity)
	for name, s := range map[string]string{
		"served": res.Identity.Served(), "identity json": string(idJSON), "debug": dbg.String(),
		"mismatch": me.Identity.Served(), "error": err.Error(),
	} {
		if strings.Contains(s, testKey) {
			t.Errorf("%s leaks the key: %s", name, s)
		}
	}
	ms, lerr := a.ListModels(context.Background())
	if lerr != nil || len(ms) != 1 || strings.Contains(ms[0].Arg, testKey) {
		t.Errorf("listing leaks the key: %+v %v", ms, lerr)
	}
}

// Probe and ListModels send and redact with one key snapshot, even when every lookup returns another.
func TestRotatingKeyIsTheOneRedacted(t *testing.T) {
	a := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = io.WriteString(w, `{"error":{"message":"bad key `+strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")+`"}}`)
	})
	n := 0
	var issued []string
	a.Getenv = func(string) string {
		n++
		k := fmt.Sprintf("sk-rotating-%04d-secret", n)
		issued = append(issued, k)
		return k
	}
	p := a.Probe(context.Background())
	_, lerr := a.ListModels(context.Background())
	for _, k := range issued {
		if strings.Contains(p.Detail, k) || (lerr != nil && strings.Contains(lerr.Error(), k)) {
			t.Errorf("key %s leaked: probe %q list %v", k, p.Detail, lerr)
		}
	}
}

// Setting the effort keeps a recipe field's sibling keys and never modifies the recipe's own map.
func TestEffortMergesIntoNestedField(t *testing.T) {
	r := OpenRouter()
	r.Fields = map[string]any{"reasoning": map[string]any{"exclude": true}}
	a := New(r, 0)
	body := a.requestBody(modelcall.Call{Model: "m", Effort: "high", Prompt: "p"})
	reasoning, _ := body["reasoning"].(map[string]any)
	if reasoning["exclude"] != true || reasoning["effort"] != "high" {
		t.Fatalf("reasoning = %v, want exclude kept and effort set", reasoning)
	}
	if orig := r.Fields["reasoning"].(map[string]any); len(orig) != 1 {
		t.Fatalf("the recipe's Fields were modified: %v", orig)
	}
}

// The HTTP client's own Timeout is a timeout, not an ordinary request failure.
func TestClientTimeoutIsTimeout(t *testing.T) {
	a := hangingAdapter(t)
	a.Timeout = 10 * time.Second
	a.Client = &http.Client{Timeout: 100 * time.Millisecond}
	res, err := a.Invoke(context.Background(), call("m"))
	if res.ExitCode != 124 || res.Signal != modelcall.SignalTimeout || !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("client timeout = exit %d signal %q err %v, want 124 timeout DeadlineExceeded", res.ExitCode, res.Signal, err)
	}
}

// An Adapter built without New, with no Timeout, uses the default rather than timing out at once.
func TestZeroTimeoutUsesDefault(t *testing.T) {
	a := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, completionBody("m", "ok"))
	})
	a.Timeout = 0
	if res, err := a.Invoke(context.Background(), call("m")); err != nil || res.ExitCode != 0 {
		t.Fatalf("zero Timeout must use the default: exit %d err %v", res.ExitCode, err)
	}
}
