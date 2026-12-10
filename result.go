package modelcall

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
)

// Identity is the judged identity of one call: what was requested, what was sent, what the evidence
// says served it, and the verdict. Its fields are unexported so that only Finish can construct a
// judged Identity; the zero Identity has StatusUnknown.
type Identity struct {
	requested  string
	invoked    string
	served     string
	candidates []Candidate
	provider   string
	source     string
	match      Match
	evidence   Evidence
	status     Status
}

// Requested returns Call.Model as the caller named it.
func (id Identity) Requested() string { return id.requested }

// Invoked returns the selector actually sent to the executor (Call.Model unless the adapter rendered or
// resolved it). It is recorded only, never judged.
func (id Identity) Invoked() string { return id.invoked }

// Served returns the model the evidence names as having served the call: the dominant or heaviest
// candidate. It is empty when nothing was observed or when the executor only accepted our selector.
func (id Identity) Served() string { return id.served }

// Candidates returns a copy of every served-model claim the evidence carried.
func (id Identity) Candidates() []Candidate { return slices.Clone(id.candidates) }

// Provider returns the serving host when the executor reported one.
func (id Identity) Provider() string { return id.provider }

// Source names the channel the evidence came from.
func (id Identity) Source() string { return id.source }

// Match returns the match mode the call was judged under.
func (id Identity) Match() Match { return id.match }

// Evidence returns the kind of evidence behind the verdict.
func (id Identity) Evidence() Evidence { return id.evidence }

// Status returns the verdict.
func (id Identity) Status() Status { return id.status }

// Verified reports whether proving evidence satisfied the constraint (Status is StatusVerified).
func (id Identity) Verified() bool { return id.status == StatusVerified }

// MarshalJSON encodes the identity as an object with the keys requested, invoked, served, candidates,
// provider, source, match, evidence and status; empty strings and lists are omitted.
func (id Identity) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Requested  string      `json:"requested,omitempty"`
		Invoked    string      `json:"invoked,omitempty"`
		Served     string      `json:"served,omitempty"`
		Candidates []Candidate `json:"candidates,omitempty"`
		Provider   string      `json:"provider,omitempty"`
		Source     string      `json:"source,omitempty"`
		Match      Match       `json:"match"`
		Evidence   Evidence    `json:"evidence"`
		Status     Status      `json:"status"`
	}{id.requested, id.invoked, id.served, id.candidates, id.provider, id.source, id.match, id.evidence, id.status})
}

// ErrIdentityDecode is returned when JSON is decoded into an Identity.
var ErrIdentityDecode = errors.New("modelcall: an Identity is encode-only: only Finish constructs a judged Identity, " +
	"so decode a stored identity into your own struct with the keys MarshalJSON writes")

// UnmarshalJSON always returns ErrIdentityDecode. The encoding is a stable record, not a way to
// recreate a verdict: decoding one into an Identity would let any JSON assert a judgement that Finish
// never made, and leaving it silently zero would lose the stored verdict.
func (id *Identity) UnmarshalJSON([]byte) error { return ErrIdentityDecode }

// Usage is the token and cost accounting an executor reported. A zero count whose Has flag is false
// means unknown, not zero, and each field is reported or not on its own: an executor may report
// tokens but no cost, or input but no output. Never read a missing cost as free.
//
// Where the relationship is known (the shell and HTTP adapters), InputTokens is the whole prompt the
// model processed, including any cache reads and writes, which CacheReadTokens and CacheWriteTokens
// break out. ACP agents' counts are kept exactly as the agent reports them, because agents differ on
// whether cached and reasoning tokens are inside their totals. ReasoningTokens are the tokens spent
// reasoning; whether OutputTokens includes them varies by executor (see the README's usage table).
type Usage struct {
	InputTokens     int64   `json:"inputTokens"`     // prompt tokens; meaningful only when HasInputTokens
	OutputTokens    int64   `json:"outputTokens"`    // completion tokens; meaningful only when HasOutputTokens
	CostUSD         float64 `json:"costUSD"`         // reported cost in US dollars; meaningful only when HasCost
	HasInputTokens  bool    `json:"hasInputTokens"`  // the executor reported InputTokens
	HasOutputTokens bool    `json:"hasOutputTokens"` // the executor reported OutputTokens
	HasCost         bool    `json:"hasCost"`         // the executor reported CostUSD

	CacheReadTokens     int64 `json:"cacheReadTokens"`     // input tokens read from the prompt cache; meaningful only when HasCacheReadTokens
	CacheWriteTokens    int64 `json:"cacheWriteTokens"`    // input tokens written to the prompt cache; meaningful only when HasCacheWriteTokens
	ReasoningTokens     int64 `json:"reasoningTokens"`     // tokens spent reasoning; meaningful only when HasReasoningTokens
	HasCacheReadTokens  bool  `json:"hasCacheReadTokens"`  // the executor reported CacheReadTokens
	HasCacheWriteTokens bool  `json:"hasCacheWriteTokens"` // the executor reported CacheWriteTokens
	HasReasoningTokens  bool  `json:"hasReasoningTokens"`  // the executor reported ReasoningTokens

	// Speed is the serving speed the executor reported for the call: "fast" or "standard". Empty
	// means it reported none, which is the only way to tell whether Call.Fast was honoured.
	Speed string `json:"speed,omitempty"`
}

// FinishReason says why the model stopped, normalized across executors. Empty means the executor did
// not report a reason. New values may appear, so consumers must tolerate values they do not recognize.
type FinishReason string

// Recognized finish reasons.
const (
	// FinishEndTurn means the model ended its answer normally.
	FinishEndTurn FinishReason = "end_turn"
	// FinishLength means the answer was cut off at the output token limit.
	FinishLength FinishReason = "length"
	// FinishTurnLimit means an agent stopped at its limit on turns or model requests.
	FinishTurnLimit FinishReason = "turn_limit"
	// FinishRefusal means the model declined the request. A refusal is always a failed call (exit
	// code 1, no Payload, SignalContentRefused unless the output names a stronger signal), even where
	// the CLI exits 0.
	FinishRefusal FinishReason = "refusal"
	// FinishContentFilter means the service filtered the answer.
	FinishContentFilter FinishReason = "content_filter"
	// FinishCanceled means the turn was cancelled before it ended.
	FinishCanceled FinishReason = "cancelled"
	// FinishOther means the executor reported a reason none of the others describe, such as a pause
	// for a tool call.
	FinishOther FinishReason = "other"
)

// Signal is an advisory, heuristic classification of why a call failed, such as a missing login. It is
// derived from the executor's own output and may be empty. New values may appear, so consumers must
// tolerate values they do not recognize.
//
// The signals fall into groups an orchestrator can act on. The provider is unavailable to this
// account for now, so another executor may succeed: SignalRateLimited (soon), SignalOverloaded (now
// or soon) and SignalQuotaExhausted (not until the window resets). The request itself needs something
// more: SignalContextTooLong (a model with a larger context window, or a shorter prompt) and
// SignalContentRefused (the content was declined, which another provider may or may not accept). The
// executor needs a person to fix its setup: SignalLoginRequired, SignalFolderTrust, SignalModelInvalid
// and SignalUpdatePrompt. SignalTimeout says only that the deadline fired.
type Signal string

// Recognized signals.
const (
	// SignalLoginRequired means the executor is not authenticated.
	SignalLoginRequired Signal = "login_required"
	// SignalFolderTrust means the executor refused an untrusted or non-repository directory.
	SignalFolderTrust Signal = "folder_trust"
	// SignalModelInvalid means the requested model is unknown or unsupported for the account.
	SignalModelInvalid Signal = "model_invalid"
	// SignalUpdatePrompt means the executor wants to update and may block on it.
	SignalUpdatePrompt Signal = "update_prompt"
	// SignalQuotaExhausted means the provider refused because a usage window, plan quota or credit is
	// used up; the same account is unlikely to succeed until it resets.
	SignalQuotaExhausted Signal = "quota_exhausted"
	// SignalRateLimited means the provider refused on a short-term request or token rate limit (an
	// HTTP 429 or the provider's rate-limit error); the same executor may succeed after a short wait.
	SignalRateLimited Signal = "rate_limited"
	// SignalOverloaded means the provider refused for lack of capacity (Anthropic's overloaded_error
	// or 529, xAI's "Error: High Load", an HTTP 503); it is not about this account.
	SignalOverloaded Signal = "overloaded"
	// SignalContextTooLong means the prompt is longer than the model's context window.
	SignalContextTooLong Signal = "context_too_long"
	// SignalContentRefused means the provider's service declined the request's content (for example xAI's
	// `permission-denied: I'm sorry, I can't help with that request`), or the model ended its turn with
	// a refusal (FinishRefusal, or a service's content filter). It is not an authentication failure,
	// though it may arrive with an HTTP 403.
	SignalContentRefused Signal = "content_refused"
	// SignalTimeout means the call was killed by its watchdog and the output matched nothing else.
	SignalTimeout Signal = "timeout"
)

// Exit codes the built-in adapters report for outcomes that are not the executor's own exit status.
// They follow shell conventions. A code an executor itself returns is passed through unchanged, so a
// CLI that exits 124 is not thereby a timeout: only an error wrapping context.DeadlineExceeded, or
// Signal SignalTimeout, says the adapter's deadline fired.
const (
	// ExitCodeRefused means the call was refused before anything was sent: an invalid Call, a selector
	// or effort the adapter cannot pass, or an argument the executor would misread.
	ExitCodeRefused = 2
	// ExitCodeTimeout means the call's deadline fired; the error wraps context.DeadlineExceeded.
	ExitCodeTimeout = 124
	// ExitCodeCanceled means the caller's context was cancelled; the error is context.Canceled.
	ExitCodeCanceled = 125
	// ExitCodeNotFound means the executor could not be reached before sending: its binary is not
	// found, or its API key is not set.
	ExitCodeNotFound = 127
)

// Result is the outcome of one call.
//
// A non-zero ExitCode is reported with a nil error; the caller classifies it. An error means the call
// could not be completed (refused before anything was sent with ExitCodeRefused, could not start,
// timed out with ExitCodeTimeout, cancelled with ExitCodeCanceled) or that proving evidence showed a
// model violating the constraint.
// With a *MismatchError the Result is fully populated: output, payload, usage and identity.
type Result struct {
	// Stdout is the executor's raw output, always kept for audit.
	Stdout []byte
	// Stderr is the executor's diagnostic output.
	Stderr []byte
	// ExitCode is the executor's exit status, or the adapter's equivalent.
	ExitCode int
	// Payload is the semantic content when the executor wraps it in an envelope; callers parse Payload
	// when present, else Stdout. The built-in adapters set it only for a call that completed normally.
	// For shell and httpapi it is the whole unwrapped answer; for acpagent it is the first JSON object
	// found in the agent's reply (a fenced or prose-wrapped object included), and nil when the reply
	// holds none.
	Payload []byte
	// Identity is the judged identity, set by Finish.
	Identity Identity
	// Usage is the reported token and cost accounting.
	Usage Usage
	// Signal classifies a failed call (non-zero exit, timeout, refusal) when the built-in adapters can
	// tell; it is empty otherwise.
	Signal Signal
	// FinishReason is why the model stopped, when the executor reported it; empty otherwise. It is set
	// for failed calls too, such as an answer cut off at the token limit.
	FinishReason FinishReason
}

// ErrMismatch is wrapped by every *MismatchError.
var ErrMismatch = errors.New("modelcall: served model violates the requested model constraint")

// ErrModelUnavailable reports that the executor does not offer the requested model, so the call was
// refused before the prompt was sent.
var ErrModelUnavailable = errors.New("modelcall: requested model is not available from this executor")

// MismatchError reports that proving evidence showed the call was served by a model that violates the
// requested constraint. It unwraps to ErrMismatch.
type MismatchError struct {
	Identity Identity // the judged identity of the violating call
}

// Error names the requested and served models, the evidence source and the match mode.
func (e *MismatchError) Error() string {
	id := e.Identity
	var b strings.Builder
	fmt.Fprintf(&b, "modelcall: requested model %q (match %s) but %s shows %q served the call",
		id.requested, id.match, sourceOr(id.source), id.served)
	if id.match == MatchExact && id.served != "" && !strings.EqualFold(id.served, id.requested) {
		b.WriteString("; if the requested name is an alias or family the executor resolves, use MatchSelector with an Accept predicate")
	}
	return b.String()
}

// Unwrap returns ErrMismatch.
func (e *MismatchError) Unwrap() error { return ErrMismatch }

func sourceOr(s string) string {
	if s == "" {
		return "the evidence"
	}
	return s
}
