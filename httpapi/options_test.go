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

// recordServer serves a fixed completion (or model listing on GET /models) and records the last
// request's headers and path per method.
type recorded struct {
	headers http.Header
	path    string
	count   int
	body    map[string]any
}

func recordServer(t *testing.T, model string) (*httptest.Server, *recorded) {
	t.Helper()
	rec := &recorded{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rec.count++
		rec.headers = r.Header.Clone()
		rec.path = r.URL.Path
		if r.Method == http.MethodGet {
			io.WriteString(w, `{"data":[{"id":"`+model+`"}]}`)
			return
		}
		rec.body = nil
		_ = json.NewDecoder(r.Body).Decode(&rec.body)
		io.WriteString(w, completionBody(model, "x"))
	}))
	t.Cleanup(srv.Close)
	return srv, rec
}

func withKey(a *Adapter) *Adapter {
	a.Getenv = func(k string) string {
		if k == a.Recipe.KeyEnv {
			return testKey
		}
		return ""
	}
	return a
}

func TestAttributionAndUserAgentHeaders(t *testing.T) {
	cases := []struct {
		name           string
		generic        bool
		opts           []Option
		referer, title string
		ua             string
	}{
		{name: "openrouter default", referer: "https://github.com/Tim-Butterfield/modelcall", title: "modelcall", ua: DefaultUserAgent},
		{name: "openrouter override", opts: []Option{WithAttribution(Attribution{Referer: "https://example.com/app", Title: "app"}), WithUserAgent("app/1.2")},
			referer: "https://example.com/app", title: "app", ua: "app/1.2"},
		{name: "openrouter title only", opts: []Option{WithAttribution(Attribution{Title: "app"})}, title: "app", ua: DefaultUserAgent},
		{name: "openrouter without attribution", opts: []Option{WithoutAttribution()}, ua: DefaultUserAgent},
		{name: "empty user agent keeps default", opts: []Option{WithUserAgent("")}, referer: "https://github.com/Tim-Butterfield/modelcall", title: "modelcall", ua: DefaultUserAgent},
		{name: "generic ignores attribution", generic: true, opts: []Option{WithAttribution(Attribution{Referer: "https://example.com/app", Title: "app"})}, ua: DefaultUserAgent},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv, rec := recordServer(t, "m")
			r := OpenRouter()
			if tc.generic {
				r = OpenAICompatible("local", srv.URL)
			}
			r.BaseURL = srv.URL
			a := withKey(New(r, 5*time.Second, tc.opts...))
			c := call("m")
			if tc.generic {
				c.Effort = "" // a generic recipe takes no effort
			}
			if _, err := a.Invoke(context.Background(), c); err != nil && !tc.generic {
				t.Fatal(err)
			}
			h := rec.headers
			if got := h.Get("HTTP-Referer"); got != tc.referer {
				t.Errorf("HTTP-Referer = %q, want %q", got, tc.referer)
			}
			if got := h.Get("X-OpenRouter-Title"); got != tc.title {
				t.Errorf("X-OpenRouter-Title = %q, want %q", got, tc.title)
			}
			if got := h.Get("X-Title"); got != tc.title {
				t.Errorf("X-Title = %q, want %q", got, tc.title)
			}
			if got := h.Get("User-Agent"); got != tc.ua {
				t.Errorf("User-Agent = %q, want %q", got, tc.ua)
			}
		})
	}
}

// Probes and listings carry the User-Agent and, for a keyed recipe, the key, but never attribution.
func TestProbeAndListHeaders(t *testing.T) {
	srv, rec := recordServer(t, "m")
	r := OpenRouter()
	r.BaseURL = srv.URL
	a := withKey(New(r, 0, WithUserAgent("app/1")))
	for _, run := range []func(){
		func() { a.Probe(context.Background()) },
		func() { _, _ = a.ListModels(context.Background()) },
	} {
		run()
		h := rec.headers
		if h.Get("User-Agent") != "app/1" || h.Get("Authorization") != "Bearer "+testKey {
			t.Errorf("%s: User-Agent %q, Authorization set %v", rec.path, h.Get("User-Agent"), h.Get("Authorization") != "")
		}
		if h.Get("HTTP-Referer") != "" || h.Get("X-OpenRouter-Title") != "" || h.Get("X-Title") != "" {
			t.Errorf("%s sent attribution: %v", rec.path, h)
		}
	}
}

func TestKeylessLoopback(t *testing.T) {
	srv, rec := recordServer(t, "llama3")
	a := New(OpenAICompatible("local", srv.URL+"/"), 5*time.Second)
	a.Getenv = func(string) string { t.Error("a keyless recipe read the environment"); return "" }
	if ok, why := a.Available(); !ok || !strings.Contains(why, "keyless loopback endpoint") {
		t.Errorf("Available = %v, %q", ok, why)
	}
	c := call("llama3")
	c.Effort = "" // a generic recipe takes no effort
	res, err := a.Invoke(context.Background(), c)
	if err != nil || res.ExitCode != 0 || rec.path != "/chat/completions" {
		t.Fatalf("Invoke = %v, exit %d, path %q", err, res.ExitCode, rec.path)
	}
	if rec.headers.Get("Authorization") != "" {
		t.Error("a keyless call sent an Authorization header")
	}
	id := res.Identity
	if id.Evidence() != modelcall.EvidenceReported || id.Verified() || id.Served() != "llama3" || id.Provider() != "Upstream" || id.Source() != "local response.model" {
		t.Errorf("identity = served %q provider %q evidence %s source %q status %s", id.Served(), id.Provider(), id.Evidence(), id.Source(), id.Status())
	}
	if ms, err := a.ListModels(context.Background()); err != nil || len(ms) != 1 || ms[0].Arg != "llama3" {
		t.Errorf("ListModels = %v, %v", ms, err)
	}
	if _, kind := a.DiscoveryMechanism(); kind != "local" {
		t.Errorf("discovery kind = %q, want local", kind)
	}
	if p := a.Probe(context.Background()); !p.OK || rec.path != "/models" || !strings.Contains(p.Detail, srv.URL) {
		t.Errorf("Probe = %+v, path %q", p, rec.path)
	}
}

// countingTransport counts round trips and never reaches the network.
type countingTransport struct{ n int }

func (c *countingTransport) RoundTrip(*http.Request) (*http.Response, error) {
	c.n++
	return nil, errors.New("unexpected request")
}

func TestKeylessNonLoopbackRefusedBeforeSend(t *testing.T) {
	ct := &countingTransport{}
	a := New(OpenAICompatible("remote", "http://models.example.com/v1"), 0, WithHTTPClient(&http.Client{Transport: ct}))
	if ok, why := a.Available(); ok || !strings.Contains(why, "loopback") {
		t.Errorf("Available = %v, %q", ok, why)
	}
	res, err := a.Invoke(context.Background(), call("m"))
	if err == nil || res.ExitCode != 2 {
		t.Errorf("Invoke = %v, exit %d; want a refusal with exit 2", err, res.ExitCode)
	}
	if p := a.Probe(context.Background()); p.OK {
		t.Errorf("Probe = %+v", p)
	}
	if _, err := a.ListModels(context.Background()); err == nil {
		t.Error("ListModels succeeded for a refused recipe")
	}
	if ct.n != 0 {
		t.Errorf("%d requests were sent for a refused recipe", ct.n)
	}
}

// A generic recipe with no EffortParam refuses a call that requests an effort, before sending; one
// that names an EffortParam sends it at that path.
func TestEffortParam(t *testing.T) {
	ct := &countingTransport{}
	a := New(OpenAICompatible("local", "http://127.0.0.1:1/v1"), 0, WithHTTPClient(&http.Client{Transport: ct}))
	res, err := a.Invoke(context.Background(), call("m"))
	if err == nil || res.ExitCode != 2 || !strings.Contains(err.Error(), "EffortParam") || ct.n != 0 {
		t.Fatalf("Invoke = %v, exit %d, %d requests; want a refusal before sending", err, res.ExitCode, ct.n)
	}
	if res.Identity.Requested() != "m" || res.Identity.Status() != modelcall.StatusUnknown {
		t.Errorf("a refused call must record the request: %s %q", res.Identity.Status(), res.Identity.Requested())
	}
	srv, rec := recordServer(t, "m")
	r := OpenAICompatible("local", srv.URL)
	r.EffortParam = "reasoning_effort"
	if _, err := New(r, 5*time.Second).Invoke(context.Background(), call("m")); err != nil {
		t.Fatal(err)
	}
	if rec.body["reasoning_effort"] != "high" {
		t.Errorf("body = %v, want reasoning_effort=high", rec.body)
	}
}

// A key is never sent in plain text to a non-loopback address.
func TestKeyOverPlainHTTPRefused(t *testing.T) {
	ct := &countingTransport{}
	r := OpenAICompatible("remote", "http://models.example.com/v1")
	r.KeyEnv = "REMOTE_KEY"
	a := New(r, 0, WithHTTPClient(&http.Client{Transport: ct}))
	a.Getenv = func(string) string { return testKey }
	c := call("m")
	c.Effort = ""
	if res, err := a.Invoke(context.Background(), c); err == nil || res.ExitCode != 2 || !strings.Contains(err.Error(), "plain text") {
		t.Errorf("Invoke = %v, exit %d; want a refusal", err, res.ExitCode)
	}
	if ok, why := a.Available(); ok || !strings.Contains(why, "plain text") {
		t.Errorf("Available = %v, %q", ok, why)
	}
	if p := a.Probe(context.Background()); p.OK || p.Signal != "" {
		t.Errorf("Probe = %+v", p)
	}
	if _, err := a.ListModels(context.Background()); err == nil {
		t.Error("ListModels succeeded")
	}
	if ct.n != 0 {
		t.Errorf("%d requests were sent", ct.n)
	}
	r.BaseURL = "https://models.example.com/v1"
	if ok, _ := withKey(New(r, 0)).Available(); !ok {
		t.Error("a key over https must be allowed")
	}
}

func TestProbeWithoutProbePath(t *testing.T) {
	ct := &countingTransport{}
	r := OpenAICompatible("local", "http://127.0.0.1:1/v1")
	r.ProbePath = ""
	p := New(r, 0, WithHTTPClient(&http.Client{Transport: ct})).Probe(context.Background())
	if !p.OK || !strings.Contains(p.Detail, "no probe configured") || ct.n != 0 {
		t.Errorf("Probe = %+v after %d requests", p, ct.n)
	}
}

func TestOpenAICompatibleRecipe(t *testing.T) {
	for _, base := range []string{"http://127.0.0.1:11434/v1", "http://localhost:1234/v1", "http://[::1]:8080/v1"} {
		r := OpenAICompatible("x", base)
		if !r.Egress.Local || r.Egress.Destination != "this machine" || r.KeyEnv != "" || r.ProbePath != "/models" ||
			r.Evidence != modelcall.EvidenceReported || !r.Attribution.isZero() || r.Fields != nil {
			t.Errorf("OpenAICompatible(%q) = %+v", base, r)
		}
	}
	if r := OpenAICompatible("x", "https://api.example.com/v1"); r.Egress != (modelcall.Egress{}) {
		t.Errorf("non-loopback egress = %+v, want unknown", r.Egress)
	}
	if r := OpenRouter(); r.Evidence != modelcall.EvidenceProving || r.ProbePath != "/key" || r.Attribution.isZero() {
		t.Errorf("OpenRouter = %+v", r)
	}
}

// The key never reaches debug output, an error or a result, on success or on failure.
func TestKeyNeverLeaks(t *testing.T) {
	for _, status := range []int{http.StatusOK, http.StatusUnauthorized} {
		a := newTestAdapter(t, func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(status)
			io.WriteString(w, completionBody("m", "x"))
		})
		var buf bytes.Buffer
		res, err := a.Invoke(modelcall.WithDebug(context.Background(), &buf), call("m"))
		if !strings.Contains(buf.String(), `Authorization="(withheld)"`) || !strings.Contains(buf.String(), `User-Agent="modelcall"`) {
			t.Errorf("debug headers line missing: %q", buf.String())
		}
		for _, b := range [][]byte{buf.Bytes(), res.Stdout, res.Stderr, res.Payload} {
			if bytes.Contains(b, []byte(testKey)) {
				t.Fatalf("status %d: the API key leaked", status)
			}
		}
		if err != nil && strings.Contains(err.Error(), testKey) {
			t.Fatalf("status %d: the API key leaked into the error", status)
		}
		if p := a.Probe(context.Background()); strings.Contains(p.Detail, testKey) {
			t.Fatal("the API key leaked into the probe detail")
		}
	}
}
