package modelcall

import (
	"errors"
	"fmt"
	"strings"
)

// Match says how strictly Call.Model must name the model that serves the call.
//
// Compare Match values by equality only; the numeric values are not an order.
type Match uint8

const (
	// MatchExact means Model names one concrete model. Proving evidence that another model served the
	// call is a mismatch. It is the zero value.
	MatchExact Match = iota
	// MatchSelector means Model is an alias, family, router or fallback selector the executor resolves.
	// Any served model is provenance unless Call.Accept constrains it.
	MatchSelector
)

var matchNames = [...]string{MatchExact: "exact", MatchSelector: "selector"}

// String returns the fixed lowercase name of m ("exact" or "selector").
func (m Match) String() string { return enumName(matchNames[:], int(m), "Match") }

// MarshalText implements encoding.TextMarshaler with the name String returns.
func (m Match) MarshalText() ([]byte, error) { return enumMarshal(matchNames[:], int(m), "Match") }

// UnmarshalText implements encoding.TextUnmarshaler. An unknown name is an error.
func (m *Match) UnmarshalText(b []byte) error {
	i, err := enumParse(matchNames[:], string(b), "Match")
	if err == nil {
		*m = Match(i)
	}
	return err
}

// Call is one model invocation request.
type Call struct {
	// Model is the requested model or selector, as the caller names it. Empty asks for the executor's
	// default model; an adapter whose executor has no safe default may refuse an empty Model.
	Model string
	// Match says how Model must relate to the served model.
	Match Match
	// Accept constrains the served model under MatchSelector: it reports whether a served model name
	// satisfies the caller. It is valid only with MatchSelector; nil records the served model and
	// enforces nothing. It must be pure and safe for concurrent use; a panic inside it is recovered by
	// Finish and reported as an error.
	Accept func(served string) bool `json:"-"`
	// Effort is the requested reasoning effort. Its meaning is adapter-specific, and it is never
	// verified.
	Effort string
	// Fast asks for the executor's faster serving mode for this call, which usually costs more, such as
	// Anthropic's fast mode or OpenAI's priority tier. An adapter with no way to pass it refuses the
	// call before anything is sent, as it does an Effort it cannot pass. It is requested, not verified:
	// Result.Usage.Speed reports the speed that served the call where the executor says.
	Fast bool
	// Prompt is the full text sent to the model. It must not be empty.
	Prompt string
	// WorkDir is the directory the executor runs in and may read. Empty means a fresh private temporary
	// directory created for this call and removed after it, never the caller's working directory.
	WorkDir string
}

// Validate reports whether c is a well-formed request. It rejects an Accept predicate under MatchExact,
// an unknown Match value, an empty Prompt, and a Model or Effort that is not empty but holds only
// whitespace (empty asks for the default; whitespace alone asks for nothing). Its errors are plain
// errors, never a mismatch.
func (c Call) Validate() error {
	if c.Model != "" && strings.TrimSpace(c.Model) == "" {
		return errors.New("modelcall: invalid call: Model holds only whitespace")
	}
	if c.Effort != "" && strings.TrimSpace(c.Effort) == "" {
		return errors.New("modelcall: invalid call: Effort holds only whitespace")
	}
	switch c.Match {
	case MatchExact:
		if c.Accept != nil {
			return errors.New("modelcall: invalid call: Accept is only valid with MatchSelector")
		}
	case MatchSelector:
	default:
		return fmt.Errorf("modelcall: invalid call: unknown Match value %d", c.Match)
	}
	if c.Prompt == "" {
		return errors.New("modelcall: invalid call: empty Prompt")
	}
	return nil
}

// Evidence is the kind of signal an adapter observed about which model served a call.
//
// Compare Evidence values by equality only; the numeric values are not an order.
type Evidence uint8

const (
	// EvidenceNone means nothing usable was observed.
	EvidenceNone Evidence = iota
	// EvidenceAccepted means the executor accepted the selector we sent and reported nothing else, so
	// no served model is known.
	EvidenceAccepted
	// EvidenceSelfReport means the model named itself. It is never compared for failure.
	EvidenceSelfReport
	// EvidenceReported means the executor or service reported a model through a channel not shown to
	// reflect substitution. It is never compared for failure.
	EvidenceReported
	// EvidenceProving means a channel shown to reflect the model that actually produced the output,
	// such as a usage envelope keyed by the producing model.
	EvidenceProving
)

var evidenceNames = [...]string{
	EvidenceNone: "none", EvidenceAccepted: "accepted", EvidenceSelfReport: "self_report",
	EvidenceReported: "reported", EvidenceProving: "proving",
}

// String returns the fixed lowercase name of e.
func (e Evidence) String() string { return enumName(evidenceNames[:], int(e), "Evidence") }

// MarshalText implements encoding.TextMarshaler with the name String returns.
func (e Evidence) MarshalText() ([]byte, error) {
	return enumMarshal(evidenceNames[:], int(e), "Evidence")
}

// UnmarshalText implements encoding.TextUnmarshaler. An unknown name is an error.
func (e *Evidence) UnmarshalText(b []byte) error {
	i, err := enumParse(evidenceNames[:], string(b), "Evidence")
	if err == nil {
		*e = Evidence(i)
	}
	return err
}

// Candidate is one served-model claim in an observation.
type Candidate struct {
	// Model is the claimed served model.
	Model string `json:"model"`
	// Weight is the claim's share of the work, such as the output tokens that model produced, when the
	// executor reports it; 0 means unknown.
	Weight int64 `json:"weight,omitempty"`
}

// Observation is the identity evidence an adapter gathered for one call, handed to Finish.
type Observation struct {
	// Invoked is the selector actually sent after adapter rendering or resolution. Empty means
	// Call.Model. It is recorded only, never judged.
	Invoked string
	// Candidates are the served-model claims. A single claim is one entry; Weight is the output tokens
	// when known.
	Candidates []Candidate
	// Provider is the serving host when the executor reports one. It is recorded, never compared.
	Provider string
	// Source names the channel the evidence came from, such as "claude-code modelUsage".
	Source string
	// Evidence is the kind of evidence the candidates are.
	Evidence Evidence
	// Normalize is a lossless normalization applied to both the requested and the served name before
	// an exact comparison; nil means none. It may remove syntax that does not name a different model,
	// such as a context-window suffix, or map an equal-name alias the executor is documented to report
	// for the model requested, such as grok's "-build" serving name. It must never merge two models
	// that can be requested separately. It must be pure and safe for concurrent use.
	Normalize func(string) string `json:"-"`
	// Resolves reports whether served is a name the executor reports for requested under its own
	// documented naming: a dated snapshot of an undated alias ("gpt-5.4-nano" served as
	// "gpt-5.4-nano-2026-03-17"), or the executor's own spelling of the same id. It is one-way: a
	// served name that resolves from the request satisfies it under MatchExact, but a request for a
	// snapshot is never satisfied by the alias or by another snapshot. Nil means none. It interprets
	// the executor's naming only and adds no certainty about what served the call. It must be pure and
	// safe for concurrent use.
	Resolves func(requested, served string) bool `json:"-"`
}

// Status is the judge's verdict on a call's identity.
//
// Compare Status values by equality only; the numeric values are not an order.
type Status uint8

const (
	// StatusUnknown means nothing usable was observed. It is the zero value.
	StatusUnknown Status = iota
	// StatusAccepted means the executor accepted our selector; Identity.Served is empty.
	StatusAccepted
	// StatusSelfReported means the model named itself. It is never compared for failure.
	StatusSelfReported
	// StatusReported means a non-proving executor or service report. It is never compared for failure.
	StatusReported
	// StatusVerified means proving evidence satisfies the constraint.
	StatusVerified
	// StatusObserved means proving evidence with nothing to judge it against: a selector with no Accept
	// predicate, or an empty Model.
	StatusObserved
	// StatusAmbiguous means proving evidence lists several producing models and the constraint cannot be
	// settled either way.
	StatusAmbiguous
	// StatusMismatch means proving evidence violates the constraint. It is always accompanied by a
	// *MismatchError.
	StatusMismatch
)

var statusNames = [...]string{
	StatusUnknown: "unknown", StatusAccepted: "accepted", StatusSelfReported: "self_reported",
	StatusReported: "reported", StatusVerified: "verified", StatusObserved: "observed",
	StatusAmbiguous: "ambiguous", StatusMismatch: "mismatch",
}

// String returns the fixed lowercase name of s.
func (s Status) String() string { return enumName(statusNames[:], int(s), "Status") }

// MarshalText implements encoding.TextMarshaler with the name String returns.
func (s Status) MarshalText() ([]byte, error) { return enumMarshal(statusNames[:], int(s), "Status") }

// UnmarshalText implements encoding.TextUnmarshaler. An unknown name is an error.
func (s *Status) UnmarshalText(b []byte) error {
	i, err := enumParse(statusNames[:], string(b), "Status")
	if err == nil {
		*s = Status(i)
	}
	return err
}

func enumName(names []string, i int, typ string) string {
	if i >= 0 && i < len(names) {
		return names[i]
	}
	return fmt.Sprintf("%s(%d)", typ, i)
}

func enumMarshal(names []string, i int, typ string) ([]byte, error) {
	if i >= 0 && i < len(names) {
		return []byte(names[i]), nil
	}
	return nil, fmt.Errorf("modelcall: invalid %s value %d", typ, i)
}

func enumParse(names []string, s, typ string) (int, error) {
	for i, n := range names {
		if n == s {
			return i, nil
		}
	}
	return 0, fmt.Errorf("modelcall: unknown %s %q (want one of %s)", typ, s, strings.Join(names, ", "))
}
