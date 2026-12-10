// Package httpapi is the HTTP model adapter: it sends a call to a model server according to a Recipe
// (key lookup, request body, headers, timeout and cancellation, response capture, identity
// extraction). It speaks the OpenAI chat-completions protocol and Anthropic's Messages API. Anthropic,
// OpenAI and OpenRouter are built-in presets; any other chat-completions server, such as a local
// Ollama or LM Studio, is reached through OpenAICompatible.
//
// A response that did not end its turn normally (cut off at the token limit, refused, filtered) is a
// failed call with ExitCode 1: its text is kept in Stdout but is not the Payload, and a refusal sets
// Signal to modelcall.SignalContentRefused.
//
// It is the only modelcall package that imports net/http, and only as a client, so an importer of any
// other package pulls in no HTTP stack.
//
// There is no process and no workspace: the prompt is the whole of what the model sees, and the model
// can read and write nothing, so there is nothing for a read-only flag to restrict.
//
// Headers: every request (chat, probe, model listing) sends a User-Agent, "modelcall" unless
// WithUserAgent says otherwise. Only a chat-completions request to a recipe that declares an
// Attribution sends the attribution headers; probes and listings never do.
//
// Transport: requests use Adapter.Client, http.DefaultClient unless WithHTTPClient says otherwise, so
// the HTTPS_PROXY, HTTP_PROXY and NO_PROXY environment variables apply through its default transport.
// The API key is read through Adapter.Getenv (os.Getenv by default) and is sent only over https or to
// a loopback address; any other plain-http BaseURL is refused before anything is sent. A redirect is
// followed only to the same host (host and port) the request was sent to, and only if the request
// could have been sent there directly (a keyed request to plain http on a non-loopback host, or a
// keyless request to a non-loopback host, is refused); the client's own redirect policy, if any, still
// applies to the rest. A response body, error or
// diagnostic that reflects the key back has it replaced with "[redacted]".
package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/Tim-Butterfield/modelcall"
	"github.com/Tim-Butterfield/modelcall/internal/clihint"
	"github.com/Tim-Butterfield/modelcall/internal/finish"
	"github.com/Tim-Butterfield/modelcall/internal/proc"
)

// Protocol is the wire protocol a Recipe's server speaks.
type Protocol string

// Protocols.
const (
	// ProtocolChatCompletions is the OpenAI chat-completions protocol: POST {BaseURL}/chat/completions
	// with the key as a bearer token. It is the zero value.
	ProtocolChatCompletions Protocol = ""
	// ProtocolAnthropicMessages is Anthropic's Messages API: POST {BaseURL}/messages with the key in an
	// x-api-key header and the AnthropicVersion header. Fields must set "max_tokens", which the API
	// requires.
	ProtocolAnthropicMessages Protocol = "anthropic-messages"
)

// AnthropicVersion is the anthropic-version header sent with ProtocolAnthropicMessages.
const AnthropicVersion = "2026-10-21"

// Recipe describes how to reach one model server.
type Recipe struct {
	Name  string // adapter name, e.g. "openrouter"
	Title string // the service's display name, e.g. "OpenRouter"
	// Protocol is the server's wire protocol; the zero value is chat completions.
	Protocol Protocol
	// Evidence is the kind of evidence the response's `model` field is for this service.
	Evidence modelcall.Evidence
	// Source names the evidence channel for the record, such as "openrouter response.model".
	Source string
	// Resolves is passed to the judge as modelcall.Observation.Resolves: it says when the served name
	// the service reports is its own name for the requested one, such as a dated snapshot of an
	// undated alias. Nil means only equal names match under MatchExact.
	Resolves func(requested, served string) bool
	// Egress says where a call's content goes.
	Egress modelcall.Egress
	// BaseURL is the API root; the adapter appends /chat/completions (/messages under
	// ProtocolAnthropicMessages), /models and ProbePath.
	BaseURL string
	// KeyEnv names the environment variable holding the API key, sent as a bearer token (an x-api-key
	// header under ProtocolAnthropicMessages). The key is
	// read on every call and never written to a result, an error or debug output. Empty means the
	// server takes no key, which the adapter allows only for a loopback BaseURL (127.0.0.1, ::1,
	// localhost): a keyless call to any other host is refused before anything is sent.
	KeyEnv string
	// ProbePath is the readiness probe's GET path relative to BaseURL, such as "/key" or "/models".
	// Empty means the recipe has no probe.
	ProbePath string
	// Fields are extra top-level request fields sent with every call, such as a routing or
	// data-retention policy. The fields the call itself sets (model, messages, and the EffortParam
	// leaf) take precedence; the effort is merged into an existing object along its path, so sibling
	// fields such as reasoning.exclude are kept. Fields is never modified.
	Fields map[string]any
	// EffortParam is the dotted request-body path that carries Call.Effort, such as
	// "reasoning.effort" (OpenRouter sends {"reasoning":{"effort":…}}). Empty means the server takes
	// no effort: a call with a non-empty Effort is refused before anything is sent, rather than sent
	// without it.
	EffortParam string
	// FastFields are the top-level request fields that carry Call.Fast, such as {"speed": "fast"}
	// (Anthropic) or {"service_tier": "priority"} (OpenAI); they are sent only with a Fast call and
	// take precedence over Fields. Empty means the server has no fast mode: a Fast call is refused
	// before anything is sent, rather than sent at normal speed.
	FastFields map[string]any
	// Attribution is the default app attribution an adapter built with New sends with chat-completions
	// requests; the zero value means none. Only a recipe that declares one sends attribution at all
	// (see WithAttribution).
	Attribution Attribution
}

// Attribution identifies the calling application to a service that lists apps by their traffic, as
// OpenRouter does. It is sent as the HTTP-Referer header (Referer) and the X-OpenRouter-Title and
// legacy X-Title headers (Title). OpenRouter creates an app entry only for a Referer; a Title alone
// is sent but does not create one.
type Attribution struct {
	Referer string // the application's URL
	Title   string // the application's display name
}

func (a Attribution) isZero() bool { return a.Referer == "" && a.Title == "" }

// DefaultUserAgent is the User-Agent sent when no WithUserAgent option is given.
const DefaultUserAgent = "modelcall"

// Adapter runs a Recipe. Build one with New, which applies the recipe's default attribution and the
// options; an Adapter built as a struct literal sends no attribution headers.
type Adapter struct {
	// Recipe is the server description the adapter runs.
	Recipe Recipe
	// Timeout bounds one call; a value <= 0 means a 600-second default.
	Timeout time.Duration
	// Client is the HTTP client; nil means http.DefaultClient, whose transport honors the
	// HTTPS_PROXY, HTTP_PROXY and NO_PROXY environment variables. Prefer WithHTTPClient. The adapter
	// never modifies it: each request runs on a shallow copy that adds the redirect rules.
	Client *http.Client
	// Getenv is the key source: it is called with Recipe.KeyEnv on every call, probe and listing to
	// read the API key. Nil means os.Getenv; set it to supply the key from a secret store or another
	// source instead of the process environment.
	Getenv func(string) string

	attribution Attribution // effective attribution; sent only when Recipe.Attribution is non-zero
	userAgent   string
}

// Option configures an Adapter built by New or Registry.
type Option func(*Adapter)

// WithAttribution replaces the recipe's default attribution. It takes effect only for a recipe that
// declares an attribution (the OpenRouter preset); for any other recipe it is ignored and no
// attribution header is sent. Empty fields are not sent; a Title without a Referer is allowed but
// does not create an OpenRouter app entry.
func WithAttribution(a Attribution) Option {
	return func(ad *Adapter) { ad.attribution = a }
}

// WithoutAttribution sends no attribution headers, even for a recipe that declares a default.
func WithoutAttribution() Option {
	return func(ad *Adapter) { ad.attribution = Attribution{} }
}

// WithUserAgent sets the User-Agent sent with every request. An empty value keeps DefaultUserAgent.
func WithUserAgent(ua string) Option {
	return func(ad *Adapter) {
		if ua = strings.TrimSpace(ua); ua != "" {
			ad.userAgent = ua
		}
	}
}

// WithKeySource sets Adapter.Getenv: the function called with Recipe.KeyEnv on every call, probe and
// listing to read the API key. Use it to read keys from a secret store or from variables named
// differently from the presets' defaults; nil keeps os.Getenv. To change only which variable is read,
// set KeyEnv on the recipe instead, so messages about a missing key name the right variable.
func WithKeySource(get func(name string) string) Option {
	return func(ad *Adapter) { ad.Getenv = get }
}

// WithHTTPClient sets the HTTP client requests are sent with; nil keeps http.DefaultClient.
func WithHTTPClient(c *http.Client) Option {
	return func(ad *Adapter) { ad.Client = c }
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

// New builds an HTTP adapter for r. A timeout <= 0 means 600 seconds.
func New(r Recipe, timeout time.Duration, opts ...Option) *Adapter {
	if timeout <= 0 {
		timeout = defaultTimeout
	}
	a := &Adapter{Recipe: r, Timeout: timeout, attribution: r.Attribution, userAgent: DefaultUserAgent}
	for _, o := range opts {
		if o != nil {
			o(a)
		}
	}
	return a
}

// Registry builds one adapter per built-in recipe, keyed by adapter name, applying opts to each.
func Registry(timeout time.Duration, opts ...Option) map[string]modelcall.Adapter {
	recipes := Recipes()
	reg := make(map[string]modelcall.Adapter, len(recipes))
	for name, r := range recipes {
		reg[name] = New(r, timeout, opts...)
	}
	return reg
}

// Names returns the recipe names, sorted.
func Names() []string {
	names := make([]string, 0, len(Recipes()))
	for n := range Recipes() {
		names = append(names, n)
	}
	sort.Strings(names)
	return names
}

// EgressFor reports where a named adapter's content goes. ok is false for a name this package does
// not own.
func EgressFor(adapter string) (modelcall.Egress, bool) {
	r, ok := Recipes()[adapter]
	if !ok {
		return modelcall.Egress{}, false
	}
	return r.Egress, true
}

// Name returns the adapter's registry key.
func (a *Adapter) Name() string { return a.Recipe.Name }

func (a *Adapter) key() string {
	if a.Recipe.KeyEnv == "" {
		return ""
	}
	get := a.Getenv
	if get == nil {
		get = os.Getenv
	}
	return strings.TrimSpace(get(a.Recipe.KeyEnv))
}

// client returns a shallow copy of the configured client (http.DefaultClient when none) whose
// redirect policy first applies the adapter's transport rules (see redirectRefusal), then the
// configured client's own policy, or the net/http default of at most 10 redirects.
func (a *Adapter) client() *http.Client {
	base := a.Client
	if base == nil {
		base = http.DefaultClient
	}
	c := *base
	next := base.CheckRedirect
	c.CheckRedirect = func(req *http.Request, via []*http.Request) error {
		// A model API has no reason to redirect to another host, and net/http forwards custom headers
		// such as x-api-key, and a 307/308's body (the prompt), across hosts.
		if len(via) > 0 && !strings.EqualFold(req.URL.Host, via[0].URL.Host) {
			return fmt.Errorf("refusing redirect: %s is not the host the request was sent to (%s)", req.URL.Redacted(), via[0].URL.Host)
		}
		if why := a.redirectRefusal(req.URL); why != "" {
			return fmt.Errorf("refusing redirect: %s", why)
		}
		if next != nil {
			return next(req, via)
		}
		if len(via) >= 10 {
			return errors.New("stopped after 10 redirects")
		}
		return nil
	}
	return &c
}

// redirectRefusal returns why a request may not follow a redirect to u, or "" when it may: a keyless
// recipe only to a loopback address, a keyed one only over https or to a loopback address — the rules
// that admit a BaseURL.
func (a *Adapter) redirectRefusal(u *url.URL) string {
	if isLoopbackHost(u.Hostname()) {
		return ""
	}
	if a.Recipe.KeyEnv == "" {
		return fmt.Sprintf("%s is not a loopback address and this recipe is keyless", u.Redacted())
	}
	if !strings.EqualFold(u.Scheme, "https") {
		return fmt.Sprintf("%s is not https and not a loopback address; the API key is never sent in plain text", u.Redacted())
	}
	return ""
}

// isLoopback reports whether baseURL's host is localhost or a loopback IP address.
func isLoopback(baseURL string) bool {
	u, err := url.Parse(baseURL)
	if err != nil {
		return false
	}
	return isLoopbackHost(u.Hostname())
}

// isLoopbackHost reports whether h is localhost or a loopback IP address.
func isLoopbackHost(h string) bool {
	if strings.EqualFold(h, "localhost") {
		return true
	}
	ip := net.ParseIP(h)
	return ip != nil && ip.IsLoopback()
}

// redact replaces every occurrence of key in b with "[redacted]". An empty key changes nothing.
func redact(b []byte, key string) []byte {
	if key == "" || len(b) == 0 || !bytes.Contains(b, []byte(key)) {
		return b
	}
	return bytes.ReplaceAll(b, []byte(key), []byte("[redacted]"))
}

// redactString is redact for a string.
func redactString(s, key string) string {
	if key == "" {
		return s
	}
	return strings.ReplaceAll(s, key, "[redacted]")
}

// redactedError keeps an error's chain (errors.Is and errors.As still see the sentinel it wraps) while
// its message has the key replaced.
type redactedError struct {
	msg string
	err error
}

func (e *redactedError) Error() string { return e.msg }
func (e *redactedError) Unwrap() error { return e.err }

// redactErr returns err with the key removed from its message, or err itself when the message does not
// contain the key.
func redactErr(err error, key string) error {
	if err == nil || key == "" || !strings.Contains(err.Error(), key) {
		return err
	}
	return &redactedError{msg: redactString(err.Error(), key), err: err}
}

// keylessRefusal returns why a keyless recipe may not be used, or "" when it may (or is not keyless).
func (a *Adapter) keylessRefusal() string {
	if a.Recipe.KeyEnv != "" || isLoopback(a.Recipe.BaseURL) {
		return ""
	}
	return fmt.Sprintf("the recipe names no key variable and %s is not a loopback address; a keyless endpoint is allowed only on 127.0.0.1, ::1 or localhost", a.Recipe.BaseURL)
}

// plaintextKeyRefusal returns why a key may not be sent to the recipe's BaseURL, or "" when it may:
// a key travels only over https, or over plain http to a loopback address.
func (a *Adapter) plaintextKeyRefusal() string {
	if a.Recipe.KeyEnv == "" || isLoopback(a.Recipe.BaseURL) {
		return ""
	}
	if u, err := url.Parse(a.Recipe.BaseURL); err == nil && strings.EqualFold(u.Scheme, "https") {
		return ""
	}
	return fmt.Sprintf("%s is not https and not a loopback address; the API key in %s is never sent in plain text", a.Recipe.BaseURL, a.Recipe.KeyEnv)
}

// Available reports whether the adapter can be used: the API key is set and BaseURL is https or a
// loopback address, or the recipe is keyless and its BaseURL is a loopback address. It makes no
// request; Probe contacts the server.
func (a *Adapter) Available() (bool, string) {
	if why := a.keylessRefusal(); why != "" {
		return false, why
	}
	if why := a.plaintextKeyRefusal(); why != "" {
		return false, why
	}
	if a.Recipe.KeyEnv == "" {
		return true, "keyless loopback endpoint " + a.Recipe.BaseURL
	}
	if a.key() == "" {
		return false, fmt.Sprintf("%s is not set; export your %s API key in the environment this process runs in", a.Recipe.KeyEnv, a.Recipe.Title)
	}
	return true, fmt.Sprintf("API key found in %s", a.Recipe.KeyEnv)
}

// probeTimeout bounds a readiness probe or a model listing.
const probeTimeout = 15 * time.Second

// Probe implements modelcall.Prober with a GET of the recipe's ProbePath, with the key when the recipe
// has one. It sends no prompt and spends nothing; success proves the server answered (and accepted the
// key), not that a given model will answer. A recipe with no ProbePath reports OK without contacting
// the server, saying so in Detail.
func (a *Adapter) Probe(ctx context.Context) modelcall.ProbeResult {
	if ok, why := a.Available(); !ok {
		sig := modelcall.SignalLoginRequired
		if a.Recipe.KeyEnv == "" || a.plaintextKeyRefusal() != "" {
			sig = ""
		}
		return modelcall.ProbeResult{OK: false, Stage: "resolve", Signal: sig, Detail: why}
	}
	if a.Recipe.ProbePath == "" {
		return modelcall.ProbeResult{OK: true, Stage: "resolve", Detail: fmt.Sprintf("no probe configured; %s was not contacted", a.Recipe.BaseURL)}
	}
	stage := "auth"
	if a.Recipe.KeyEnv == "" {
		stage = "connect"
	}
	target := a.Recipe.BaseURL + a.Recipe.ProbePath
	key := a.key() // one snapshot: the key sent is the key redacted
	if a.Recipe.KeyEnv != "" && key == "" {
		return modelcall.ProbeResult{OK: false, Stage: "resolve", Signal: modelcall.SignalLoginRequired, Detail: a.Recipe.KeyEnv + " is not set"}
	}
	status, body, err := a.get(ctx, a.Recipe.ProbePath, key)
	if err != nil {
		return modelcall.ProbeResult{OK: false, Stage: stage, Detail: redactString(fmt.Sprintf("probe of %s failed: %v", target, err), key)}
	}
	if status != http.StatusOK {
		detail := redactString(fmt.Sprintf("probe of %s failed: HTTP %d: %s", target, status, errorMessage(body)), key)
		// Classified as a call's failure is: the status ranked with the error's message, type and code.
		sig := clihint.Stronger(clihint.ForFailure(clihint.Failure{Stderr: detail, ExitCode: 1, Adapter: a.Recipe.Name}), signalFor(status))
		return modelcall.ProbeResult{OK: false, Stage: stage, Signal: sig, Detail: detail}
	}
	if a.Recipe.KeyEnv == "" {
		return modelcall.ProbeResult{OK: true, Stage: stage, Detail: fmt.Sprintf("probe ok: %s answered", target)}
	}
	return modelcall.ProbeResult{OK: true, Stage: stage, Detail: fmt.Sprintf("probe ok: %s accepted the key in %s", target, a.Recipe.KeyEnv)}
}

// DiscoveryMechanism implements modelcall.Lister. The kind is "local" for a loopback BaseURL and
// "remote" otherwise.
func (a *Adapter) DiscoveryMechanism() (string, string) {
	kind := "remote"
	if isLoopback(a.Recipe.BaseURL) {
		kind = "local"
	}
	return "GET " + a.Recipe.BaseURL + a.modelsPath(), kind
}

// ListModels implements modelcall.Lister with the server's model listing, which spends nothing.
func (a *Adapter) ListModels(ctx context.Context) ([]modelcall.DiscoveredModel, error) {
	if ok, why := a.Available(); !ok {
		return nil, fmt.Errorf("discovery unavailable: %s", why)
	}
	key := a.key() // one snapshot: the key sent is the key redacted
	if a.Recipe.KeyEnv != "" && key == "" {
		return nil, fmt.Errorf("discovery unavailable: %s is not set", a.Recipe.KeyEnv)
	}
	status, body, err := a.get(ctx, a.modelsPath(), key)
	if err != nil {
		return nil, errors.New(redactString(fmt.Sprintf("discovery request failed: %v", err), key))
	}
	if status != http.StatusOK {
		return nil, errors.New(redactString(fmt.Sprintf("discovery request failed: HTTP %d: %s", status, errorMessage(body)), key))
	}
	models, err := parseModels(body, key)
	if err != nil {
		return nil, fmt.Errorf("discovery output not recognized (the service's format may have changed): %v", err)
	}
	if len(models) == 0 {
		return nil, fmt.Errorf("discovery returned no models")
	}
	return models, nil
}

// parseModels reads a model listing. It records no Efforts: a listing can say that a model takes a
// reasoning parameter, but not which levels it accepts. The key is redacted from every model ID.
func parseModels(body []byte, key string) ([]modelcall.DiscoveredModel, error) {
	var doc struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &doc); err != nil {
		return nil, err
	}
	if doc.Data == nil {
		return nil, fmt.Errorf("no data array in output")
	}
	out := make([]modelcall.DiscoveredModel, 0, len(doc.Data))
	for _, m := range doc.Data {
		if m.ID == "" {
			continue
		}
		out = append(out, modelcall.DiscoveredModel{Arg: redactString(m.ID, key)})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Arg < out[j].Arg })
	return out, nil
}

// PreviewArgs implements modelcall.ArgPreviewer with the request line and body fields a call would send,
// the prompt shown as "<prompt>". The key is never shown.
func (a *Adapter) PreviewArgs(model, effort string) []string {
	var body bytes.Buffer
	enc := json.NewEncoder(&body)
	enc.SetEscapeHTML(false) // show "<prompt>", not "<prompt>"
	_ = enc.Encode(a.requestBody(modelcall.Call{Model: model, Effort: effort, Prompt: "<prompt>"}))
	return []string{"POST", a.Recipe.BaseURL + a.chatPath(), strings.TrimSpace(body.String())}
}

var (
	_ modelcall.Adapter      = (*Adapter)(nil)
	_ modelcall.Prober       = (*Adapter)(nil)
	_ modelcall.Lister       = (*Adapter)(nil)
	_ modelcall.ArgPreviewer = (*Adapter)(nil)
)

func (a *Adapter) requestBody(c modelcall.Call) map[string]any {
	body := make(map[string]any, len(a.Recipe.Fields)+3)
	for k, v := range a.Recipe.Fields {
		body[k] = v
	}
	if c.Fast {
		for k, v := range a.Recipe.FastFields {
			body[k] = v
		}
	}
	body["model"] = c.Model
	body["messages"] = []map[string]string{{"role": "user", "content": c.Prompt}}
	if c.Effort != "" && a.Recipe.EffortParam != "" {
		setPath(body, strings.Split(a.Recipe.EffortParam, "."), c.Effort)
	}
	return body
}

// setPath sets v at the dotted path in m. Each intermediate object is copied (keeping its other
// fields) or created when the path names a non-object, so maps shared with Recipe.Fields are never
// modified.
func setPath(m map[string]any, path []string, v string) {
	for _, k := range path[:len(path)-1] {
		next := map[string]any{}
		if old, ok := m[k].(map[string]any); ok {
			for ok2, ov := range old {
				next[ok2] = ov
			}
		}
		m[k] = next
		m = next
	}
	m[path[len(path)-1]] = v
}

// answer is what the adapter reads from a response, whatever its protocol.
type answer struct {
	model    string          // the service's report of the model that answered
	provider string          // the upstream provider, when the service names one
	text     *string         // the answer text; nil when the response carried none
	finish   string          // the stop reason as the service spells it
	usage    modelcall.Usage // token counts and cost, each flagged when present
	err      *apiError       // an error object in a 200 response
}

type apiError struct {
	Message string `json:"message"`
	Type    string `json:"type"`
	Code    any    `json:"code"`
}

// describe renders the error's message with its type and code quoted, as the error object carries
// them, so the classifier sees an identifier such as "overloaded_error" or "context_length_exceeded"
// even when the message does not repeat it.
func (e *apiError) describe() string {
	msg := e.Message
	var ids []string
	if t := strings.TrimSpace(e.Type); t != "" {
		ids = append(ids, fmt.Sprintf("type %q", t))
	}
	if n := statusCode(e.Code); n != 0 {
		// A numeric code is the upstream status, which the classifier ranks like the HTTP status.
		ids = append(ids, fmt.Sprintf("code %d", n))
	} else if c, ok := e.Code.(string); ok && strings.TrimSpace(c) != "" {
		ids = append(ids, fmt.Sprintf("code %q", strings.TrimSpace(c)))
	}
	if len(ids) > 0 {
		msg += " (" + strings.Join(ids, ", ") + ")"
	}
	return strings.TrimSpace(msg)
}

// decode reads a response body in the recipe's protocol.
func (a *Adapter) decode(body []byte) (answer, error) {
	if a.Recipe.Protocol == ProtocolAnthropicMessages {
		return decodeMessages(body)
	}
	return decodeChatCompletions(body)
}

// decodeChatCompletions reads a chat-completions response: the first choice is the answer.
func decodeChatCompletions(body []byte) (answer, error) {
	var r struct {
		Model       string `json:"model"`
		Provider    string `json:"provider"`
		ServiceTier string `json:"service_tier"`
		Choices     []struct {
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Content *string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Usage *struct {
			PromptTokens        *int64   `json:"prompt_tokens"`
			CompletionTokens    *int64   `json:"completion_tokens"`
			Cost                *float64 `json:"cost"`
			PromptTokensDetails *struct {
				CachedTokens     *int64 `json:"cached_tokens"`
				CacheWriteTokens *int64 `json:"cache_write_tokens"` // OpenRouter
			} `json:"prompt_tokens_details"`
			CompletionTokensDetails *struct {
				ReasoningTokens *int64 `json:"reasoning_tokens"`
			} `json:"completion_tokens_details"`
		} `json:"usage"`
		Error *apiError `json:"error"`
	}
	if err := json.Unmarshal(body, &r); err != nil {
		return answer{}, err
	}
	ans := answer{model: r.Model, provider: r.Provider, err: r.Error}
	if len(r.Choices) > 0 {
		ans.text, ans.finish = r.Choices[0].Message.Content, r.Choices[0].FinishReason
	}
	if u := r.Usage; u != nil {
		// prompt_tokens already includes cached_tokens; completion_tokens includes reasoning_tokens.
		ans.usage = usageFrom(u.PromptTokens, u.CompletionTokens, u.Cost)
		if d := u.PromptTokensDetails; d != nil {
			if d.CachedTokens != nil {
				ans.usage.CacheReadTokens, ans.usage.HasCacheReadTokens = *d.CachedTokens, true
			}
			if d.CacheWriteTokens != nil {
				ans.usage.CacheWriteTokens, ans.usage.HasCacheWriteTokens = *d.CacheWriteTokens, true
			}
		}
		if d := u.CompletionTokensDetails; d != nil && d.ReasoningTokens != nil {
			ans.usage.ReasoningTokens, ans.usage.HasReasoningTokens = *d.ReasoningTokens, true
		}
	}
	ans.usage.Speed = tierSpeed(r.ServiceTier)
	return ans, nil
}

// tierSpeed reads the service_tier a chat-completions response reports as a speed: "priority" (and
// its alias "fast") is OpenAI's fast mode, and "default" is normal speed. Any other tier, such as the
// slower "flex", and a missing one, report no speed.
func tierSpeed(tier string) string {
	switch strings.ToLower(strings.TrimSpace(tier)) {
	case "priority", "fast":
		return "fast"
	case "default":
		return "standard"
	}
	return ""
}

// decodeMessages reads an Anthropic Messages response: the answer is its text blocks joined; thinking
// and other blocks are not part of it.
func decodeMessages(body []byte) (answer, error) {
	var r struct {
		Type       string `json:"type"`
		Model      string `json:"model"`
		StopReason string `json:"stop_reason"`
		Content    []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"content"`
		Usage *struct {
			InputTokens  *int64 `json:"input_tokens"`
			CacheWrite   *int64 `json:"cache_creation_input_tokens"`
			CacheRead    *int64 `json:"cache_read_input_tokens"`
			OutputTokens *int64 `json:"output_tokens"`
			Speed        string `json:"speed"`
		} `json:"usage"`
		Error *struct {
			Type    string `json:"type"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &r); err != nil {
		return answer{}, err
	}
	ans := answer{model: r.Model, finish: r.StopReason}
	if r.Error != nil {
		ans.err = &apiError{Message: r.Error.Message, Type: r.Error.Type}
	}
	var text strings.Builder
	found := false
	for _, b := range r.Content {
		if b.Type == "text" {
			text.WriteString(b.Text)
			found = true
		}
	}
	if found {
		s := text.String()
		ans.text = &s
	}
	if u := r.Usage; u != nil {
		// input_tokens excludes the cache; the prompt the model processed adds cache writes and reads,
		// matching Chat Completions' prompt_tokens, which already includes cached tokens.
		in := u.InputTokens
		if in != nil {
			n := *in
			for _, c := range []*int64{u.CacheWrite, u.CacheRead} {
				if c != nil {
					n += *c
				}
			}
			in = &n
		}
		ans.usage = usageFrom(in, u.OutputTokens, nil)
		if u.CacheRead != nil {
			ans.usage.CacheReadTokens, ans.usage.HasCacheReadTokens = *u.CacheRead, true
		}
		if u.CacheWrite != nil {
			ans.usage.CacheWriteTokens, ans.usage.HasCacheWriteTokens = *u.CacheWrite, true
		}
		// usage.speed is "fast" or "standard", the speed that served the call; anything else is not
		// kept, since a string the service sent could carry a reflected key the redaction never sees.
		ans.usage.Speed = finish.Speed(u.Speed)
	}
	return ans, nil
}

// usageFrom builds a Usage, flagging each count that was present.
func usageFrom(in, out *int64, cost *float64) modelcall.Usage {
	var u modelcall.Usage
	if in != nil {
		u.InputTokens, u.HasInputTokens = *in, true
	}
	if out != nil {
		u.OutputTokens, u.HasOutputTokens = *out, true
	}
	if cost != nil {
		u.CostUSD, u.HasCost = *cost, true
	}
	return u
}

// maxCapture bounds a response body so a runaway reply cannot exhaust memory.
const maxCapture = 32 << 20 // 32 MiB

// Invoke sends the call and judges the served model with modelcall.Finish. Following the shell
// adapter's conventions, a refused or failed call is reported through Result.ExitCode for the caller
// to classify: modelcall.ExitCodeRefused for a call refused before sending (a keyless recipe whose
// BaseURL is not a loopback address, a key that would travel over plain http to a non-loopback
// address, or an Effort the recipe has no EffortParam for), modelcall.ExitCodeNotFound for a missing
// key, 1 for an HTTP or service error or an empty answer, modelcall.ExitCodeTimeout plus an error
// wrapping context.DeadlineExceeded for a timeout (the adapter's, the caller's, or the HTTP client's
// own), and modelcall.ExitCodeCanceled plus context.Canceled for a cancellation. A failed or refused valid
// call still records the request in an Identity with StatusUnknown. The raw response body is always
// kept in Stdout for audit, with the API key redacted should the service reflect it; the answer text
// is Payload. Call.WorkDir is ignored: there is no process and nothing to read.
func (a *Adapter) Invoke(ctx context.Context, c modelcall.Call) (res modelcall.Result, err error) {
	start := time.Now()
	status := 0
	var sent http.Header
	key := ""
	defer func() {
		if w := modelcall.DebugWriter(ctx); w != nil {
			a.emitDebug(w, c, sent, status, res, err, time.Since(start))
		}
	}()
	// Registered after the debug block so it runs first: nothing the service reflected back can carry
	// the key into the result, the error or the debug output.
	defer func() {
		res.Stdout, res.Stderr, res.Payload = redact(res.Stdout, key), redact(res.Stderr, key), redact(res.Payload, key)
		err = redactErr(err, key)
	}()

	if verr := c.Validate(); verr != nil {
		return modelcall.Result{ExitCode: modelcall.ExitCodeRefused, Stderr: []byte(verr.Error())}, verr
	}
	refuse := func(code int, sig modelcall.Signal, e error) (modelcall.Result, error) {
		return unjudged(c, modelcall.Result{ExitCode: code, Stderr: []byte(e.Error()), Signal: sig}), e
	}
	// An empty model would let the service pick the account's default model: a silent selection.
	if strings.TrimSpace(c.Model) == "" {
		return refuse(modelcall.ExitCodeRefused, "", fmt.Errorf("%s: refusing to call without a model; the service would choose a model itself", a.Recipe.Name))
	}
	if c.Effort != "" && a.Recipe.EffortParam == "" {
		return refuse(modelcall.ExitCodeRefused, "", fmt.Errorf("%s: refusing to call: effort %q was requested but this recipe has no EffortParam, so the server would never receive it", a.Recipe.Name, c.Effort))
	}
	if c.Fast && len(a.Recipe.FastFields) == 0 {
		return refuse(modelcall.ExitCodeRefused, "", fmt.Errorf("%s: refusing to call: fast mode was requested but this recipe has no FastFields, so the call would run at normal speed", a.Recipe.Name))
	}
	if why := a.keylessRefusal(); why != "" {
		return refuse(modelcall.ExitCodeRefused, "", fmt.Errorf("%s: refusing to call: %s", a.Recipe.Name, why))
	}
	if why := a.plaintextKeyRefusal(); why != "" {
		return refuse(modelcall.ExitCodeRefused, "", fmt.Errorf("%s: refusing to call: %s", a.Recipe.Name, why))
	}
	key = a.key()
	if a.Recipe.KeyEnv != "" && key == "" {
		_, why := a.Available()
		return refuse(modelcall.ExitCodeNotFound, modelcall.SignalLoginRequired, fmt.Errorf("%s: %s", a.Recipe.Name, why))
	}

	parent := ctx
	ctx, cancel := context.WithTimeout(ctx, a.timeout())
	defer cancel()
	reqBody, merr := json.Marshal(a.requestBody(c))
	if merr != nil {
		return refuse(modelcall.ExitCodeRefused, "", merr)
	}
	req, rerr := http.NewRequestWithContext(ctx, http.MethodPost, a.Recipe.BaseURL+a.chatPath(), bytes.NewReader(reqBody))
	if rerr != nil {
		return refuse(modelcall.ExitCodeRefused, "", rerr)
	}
	a.setHeaders(req, key)
	req.Header.Set("Content-Type", "application/json")
	at := a.effectiveAttribution()
	if at.Referer != "" {
		req.Header.Set("HTTP-Referer", at.Referer)
	}
	if at.Title != "" {
		req.Header.Set("X-OpenRouter-Title", at.Title)
		req.Header.Set("X-Title", at.Title)
	}
	sent = req.Header.Clone()

	resp, derr := a.client().Do(req)
	truncated := false
	if derr == nil {
		status = resp.StatusCode
		// One byte past the cap tells a body that was cut off from one that ended exactly there.
		res.Stdout, derr = io.ReadAll(io.LimitReader(resp.Body, maxCapture+1))
		if truncated = len(res.Stdout) > maxCapture; truncated {
			res.Stdout = res.Stdout[:maxCapture]
		}
		_ = resp.Body.Close()
	}
	if ctx.Err() == context.DeadlineExceeded {
		res.ExitCode = modelcall.ExitCodeTimeout
		res.Signal = modelcall.SignalTimeout
		return unjudged(c, res), proc.DeadlineError(a.Recipe.Name, parent, a.timeout())
	}
	if errors.Is(ctx.Err(), context.Canceled) {
		res.ExitCode = modelcall.ExitCodeCanceled
		return unjudged(c, res), context.Canceled // run-level cancellation
	}
	if derr != nil && isTimeout(derr) {
		// The HTTP client's own Timeout fired before the adapter's deadline.
		res.ExitCode = modelcall.ExitCodeTimeout
		res.Signal = modelcall.SignalTimeout
		res.Stderr = []byte(fmt.Sprintf("%s: the HTTP client timed out: %v", a.Recipe.Name, derr))
		return unjudged(c, res), fmt.Errorf("%s: the HTTP client timed out: %w", a.Recipe.Name, errors.Join(context.DeadlineExceeded, derr))
	}
	if derr != nil {
		res.ExitCode = 1
		res.Stderr = []byte(fmt.Sprintf("%s: request failed: %v", a.Recipe.Name, derr))
		return unjudged(c, res), fmt.Errorf("%s: request failed: %w", a.Recipe.Name, derr)
	}

	ans, perr := a.decode(res.Stdout)
	// The identity fields reach the Identity, a MismatchError and the debug output, none of which the
	// deferred byte redaction covers, so a key the service reflected there is removed here.
	ans.model, ans.provider = redactString(ans.model, key), redactString(ans.provider, key)
	if perr == nil {
		// Kept for every decoded response, including an error: a failed call may still have been billed,
		// and its stop reason says why it failed.
		res.Usage = ans.usage
		res.FinishReason = finish.Reason(ans.finish)
	}
	switch {
	case status != http.StatusOK:
		res.ExitCode = 1
		res.Stderr = []byte(fmt.Sprintf("%s: HTTP %d: %s", a.Recipe.Name, status, errorMessage(res.Stdout)))
		return a.finish(c, res, status, nil)
	case perr != nil && truncated:
		res.ExitCode = 1
		res.Stderr = []byte(fmt.Sprintf("%s: response body exceeded %d bytes and was truncated", a.Recipe.Name, maxCapture))
		return a.finish(c, res, status, nil)
	case perr != nil:
		res.ExitCode = 1
		res.Stderr = []byte(fmt.Sprintf("%s: response is not JSON: %v", a.Recipe.Name, perr))
		return a.finish(c, res, status, nil)
	case ans.err != nil:
		// Some upstream failures arrive with status 200 and an error object.
		res.ExitCode = 1
		res.Stderr = []byte(fmt.Sprintf("%s: service error %v: %s", a.Recipe.Name, ans.err.Code, ans.err.describe()))
		// The object's numeric code is the upstream status; the HTTP 200 says nothing about the failure.
		if code := statusCode(ans.err.Code); code != 0 {
			return a.finish(c, res, code, nil)
		}
		return a.finish(c, res, status, nil)
	}

	res.Stderr = []byte(servedLine(ans))
	// A turn that did not end normally (cut off at the token limit, refused, filtered) is a failed
	// call: any text is partial, so it is kept in Stdout but is not the Payload.
	if why, sig := a.stopFailure(ans.finish); why != "" {
		res.ExitCode = 1
		res.Stderr = fmt.Appendf(res.Stderr, "%s: %s (stop reason %q)\n", a.Recipe.Name, why, ans.finish)
		out, ferr := a.finish(c, res, status, &ans)
		out.Signal = clihint.Stronger(out.Signal, sig)
		return out, ferr
	}
	if ans.text == nil || strings.TrimSpace(*ans.text) == "" {
		res.ExitCode = 1
		res.Stderr = fmt.Appendf(res.Stderr, "%s: the response carried no answer text (stop reason %q)\n", a.Recipe.Name, ans.finish)
		return a.finish(c, res, status, &ans)
	}
	res.Payload = []byte(*ans.text)
	return a.finish(c, res, status, &ans)
}

// stopFailure says why a response's stop reason makes the call a failure, with the signal to report,
// or "" for a normal end of turn.
// It reads the normalized reason, so a spelling that FinishReason reports as a failure is one here.
func (a *Adapter) stopFailure(raw string) (string, modelcall.Signal) {
	switch finish.Reason(raw) {
	case modelcall.FinishLength:
		return "the answer was cut off at the output token limit", ""
	case modelcall.FinishCanceled:
		return "the turn was cancelled", ""
	case modelcall.FinishTurnLimit:
		return "the turn hit its request limit", ""
	case modelcall.FinishOther:
		// A turn paused for tools (modelcall sends none) or for continuation is unfinished. Any other
		// spelling a compatible server invents is left as success, so an unknown word never fails an
		// answered call.
		switch strings.ToLower(strings.TrimSpace(raw)) {
		case "tool_use", "tool_calls", "function_call", "pause_turn":
			return "the turn stopped unfinished, waiting for a tool or a continuation", ""
		}
	case modelcall.FinishContentFilter:
		return "the service filtered the answer", modelcall.SignalContentRefused
	case modelcall.FinishRefusal:
		return "the model declined the request", modelcall.SignalContentRefused
	}
	return "", ""
}

// finish classifies a failed response and hands the response's identity evidence to the judge. The
// response's `model` field is the service's report of the model that answered: a request for a router
// or an undated alias comes back naming the model or snapshot it resolved to, so the field is not an
// echo of the request.
func (a *Adapter) finish(c modelcall.Call, res modelcall.Result, status int, ans *answer) (modelcall.Result, error) {
	if res.ExitCode != 0 {
		res.Signal = clihint.ForFailure(clihint.Failure{
			Stderr: string(res.Stderr), Stdout: string(res.Stdout), Prompt: c.Prompt,
			ExitCode: res.ExitCode, Adapter: a.Recipe.Name,
		})
		// The status and the text are ranked together, so a 503 whose message mentions a quota is
		// still capacity, and a 429 whose message says the quota is used up is a quota.
		res.Signal = clihint.Stronger(res.Signal, signalFor(status))
	}
	obs := modelcall.Observation{Invoked: c.Model, Evidence: a.Recipe.Evidence, Source: a.Recipe.Source, Resolves: a.Recipe.Resolves}
	if ans != nil {
		obs.Provider = ans.provider
		obs.Candidates = []modelcall.Candidate{{Model: ans.model}}
	}
	return modelcall.Finish(c, res, obs)
}

// unjudged records the request on a call that failed or was refused before a response: Finish with no
// evidence, so Requested, Match and Invoked are populated and the status is unknown. The caller returns
// the call's own error unchanged.
func unjudged(c modelcall.Call, res modelcall.Result) modelcall.Result {
	out, _ := modelcall.Finish(c, res, modelcall.Observation{})
	return out
}

// isTimeout reports whether err is a timeout: one wrapping context.DeadlineExceeded, or a net.Error
// that says it timed out (as an http.Client Timeout does).
func isTimeout(err error) bool {
	if errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	var ne net.Error
	return errors.As(err, &ne) && ne.Timeout()
}

// servedLine records, for the audit, who the service says served the call and what it used.
func servedLine(ans answer) string {
	var b strings.Builder
	fmt.Fprintf(&b, "served: model=%q provider=%q", ans.model, ans.provider)
	// Only the counts the service reported are printed: a missing one is unknown, not zero.
	u := ans.usage
	if u.HasInputTokens {
		fmt.Fprintf(&b, " prompt_tokens=%d", u.InputTokens)
	}
	if u.HasOutputTokens {
		fmt.Fprintf(&b, " completion_tokens=%d", u.OutputTokens)
	}
	if u.HasCost {
		fmt.Fprintf(&b, " cost=%g", u.CostUSD)
	}
	b.WriteString("\n")
	return b.String()
}

// get sends a bounded GET of path with key, the one key snapshot the caller also redacts with.
func (a *Adapter) get(ctx context.Context, path, key string) (int, []byte, error) {
	ctx, cancel := context.WithTimeout(ctx, probeTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, a.Recipe.BaseURL+path, nil)
	if err != nil {
		return 0, nil, err
	}
	a.setHeaders(req, key)
	resp, err := a.client().Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxCapture))
	return resp.StatusCode, body, err
}

// setHeaders sets the headers every request carries: the User-Agent, and the key when there is one
// (a bearer token, or x-api-key with the anthropic-version header under ProtocolAnthropicMessages).
func (a *Adapter) setHeaders(req *http.Request, key string) {
	ua := a.userAgent
	if ua == "" {
		ua = DefaultUserAgent
	}
	req.Header.Set("User-Agent", ua)
	if a.Recipe.Protocol == ProtocolAnthropicMessages {
		req.Header.Set("anthropic-version", AnthropicVersion)
		if key != "" {
			req.Header.Set("x-api-key", key)
		}
		return
	}
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
}

// chatPath is the path, relative to BaseURL, that a call is sent to.
func (a *Adapter) chatPath() string {
	if a.Recipe.Protocol == ProtocolAnthropicMessages {
		return "/messages"
	}
	return "/chat/completions"
}

// modelsPath is the model-listing path, relative to BaseURL. Anthropic pages its listing, 20 models
// by default, so the largest page is asked for.
func (a *Adapter) modelsPath() string {
	if a.Recipe.Protocol == ProtocolAnthropicMessages {
		return "/models?limit=1000"
	}
	return "/models"
}

// effectiveAttribution is the attribution a chat-completions request sends: none for a recipe that
// declares no default, otherwise the default as replaced or removed by the options.
func (a *Adapter) effectiveAttribution() Attribution {
	if a.Recipe.Attribution.isZero() {
		return Attribution{}
	}
	return a.attribution
}

// errorMessage returns a service error body's message, or the start of the body when it has none.
func errorMessage(body []byte) string {
	var e struct {
		Error *apiError `json:"error"`
	}
	if json.Unmarshal(body, &e) == nil && e.Error != nil && (e.Error.Message != "" || e.Error.Type != "") {
		return e.Error.describe()
	}
	s := strings.TrimSpace(string(body))
	if len(s) > 300 {
		s = s[:300] + "…"
	}
	if s == "" {
		return "(empty body)"
	}
	return s
}

// statusCode returns an error object's code as an HTTP status when it is a number or a numeric string
// in the HTTP status range, and 0 otherwise (a symbolic code such as "invalid_api_key").
func statusCode(code any) int {
	var n int
	switch v := code.(type) {
	case float64:
		if v != float64(int(v)) {
			return 0
		}
		n = int(v)
	case string:
		i, err := strconv.Atoi(strings.TrimSpace(v))
		if err != nil {
			return 0
		}
		n = i
	default:
		return 0
	}
	if n < 100 || n > 599 {
		return 0
	}
	return n
}

// signalFor classifies an HTTP status as a blocker signal.
func signalFor(status int) modelcall.Signal {
	switch status {
	case http.StatusUnauthorized, http.StatusForbidden:
		return modelcall.SignalLoginRequired
	case http.StatusPaymentRequired:
		return modelcall.SignalQuotaExhausted
	case http.StatusTooManyRequests:
		return modelcall.SignalRateLimited
	case http.StatusServiceUnavailable, 529: // 529 is Anthropic's "overloaded"
		return modelcall.SignalOverloaded
	}
	return ""
}

// headerLine renders request headers for debug output, sorted, with the key-bearing Authorization and
// x-api-key values withheld.
func headerLine(h http.Header) string {
	names := make([]string, 0, len(h))
	for n := range h {
		names = append(names, n)
	}
	sort.Strings(names)
	parts := make([]string, 0, len(names))
	for _, n := range names {
		v := strings.Join(h.Values(n), ", ")
		if strings.EqualFold(n, "Authorization") || strings.EqualFold(n, "X-Api-Key") {
			v = "(withheld)"
		}
		parts = append(parts, fmt.Sprintf("%s=%q", n, v))
	}
	return strings.Join(parts, " ")
}

// debugCap bounds how much of the response the debug block prints.
const debugCap = 4 << 10

func (a *Adapter) emitDebug(w io.Writer, c modelcall.Call, sent http.Header, status int, res modelcall.Result, err error, dur time.Duration) {
	id := res.Identity
	fmt.Fprintf(w, "\n── adapter debug: %s ──\n", a.Recipe.Name)
	fmt.Fprintf(w, "  request:  POST %s%s model=%q effort=%q fast=%t prompt=%d bytes\n", a.Recipe.BaseURL, a.chatPath(), c.Model, c.Effort, c.Fast, len(c.Prompt))
	if sent != nil {
		fmt.Fprintf(w, "  headers:  %s\n", headerLine(sent))
	}
	fmt.Fprintf(w, "  status:   HTTP %d   exit %d   (%s)\n", status, res.ExitCode, dur.Round(time.Millisecond))
	if err != nil {
		fmt.Fprintf(w, "  error:    %v\n", err)
	}
	fmt.Fprintf(w, "  identity: served=%q provider=%q evidence=%s status=%s\n", id.Served(), id.Provider(), id.Evidence(), id.Status())
	fmt.Fprintf(w, "  stderr:   %s\n", strings.TrimSpace(string(res.Stderr)))
	body := string(res.Stdout)
	if len(body) > debugCap {
		body = body[:debugCap] + "…(truncated)"
	}
	fmt.Fprintf(w, "  response (%d bytes): %s\n──\n", len(res.Stdout), body)
}
