package modelcall

import (
	"context"
	"time"
)

// Adapter runs calls against one executor.
type Adapter interface {
	// Name returns the adapter's stable registry key, such as "claude-code".
	Name() string
	// Available reports whether the executor can be reached, with a human-readable detail. It must not
	// do I/O beyond local lookups (a binary on PATH, an environment variable): no model call, no network.
	Available() (ok bool, detail string)
	// Invoke runs one call. ctx cancellation must terminate an in-flight call. Implementations must
	// refuse an invalid Call (see Call.Validate) before sending anything, and must end every completed
	// call with Finish, returning its result and error, so the identity on the Result is judged by the
	// one shared judge.
	Invoke(ctx context.Context, c Call) (Result, error)
}

// Egress says where an adapter's content goes.
type Egress struct {
	// Destination names the party that receives the content ("Anthropic", "OpenAI"). Empty when
	// unknown, which is not the same as none.
	Destination string
	// Local is true when the adapter hands the content only to a process on this machine. It
	// describes that immediate destination, not the whole path: a local server can forward a call
	// further (an Ollama cloud model, say), and Note says so where that is possible. It is a separate
	// field so code can check it without matching Destination strings.
	Local bool
	// Note carries the qualification a destination needs when naming one party would overstate it —
	// a gateway that routes onward, or a CLI whose destination is whatever the operator pointed it
	// at. Empty when the destination stands on its own.
	Note string
}

// DiscoveredModel is one model surfaced by an adapter's model-discovery mechanism (for example an
// `ollama list` tag, a bundled-catalog slug or a display name).
type DiscoveredModel struct {
	Arg           string   // the model name to configure and invoke with
	DefaultEffort string   // the mechanism's reported default effort ("" = none reported)
	Efforts       []string // supported efforts when the mechanism reports them (nil = none reported)
}

// Lister is the optional model-discovery capability. Discovery runs only a listing command or request,
// never a model invocation.
type Lister interface {
	// ListModels runs the adapter's discovery mechanism and parses its output.
	ListModels(ctx context.Context) ([]DiscoveredModel, error)
	// DiscoveryMechanism names the mechanism for honest display: the command shape (for example
	// "ollama list") and its kind ("local", "bundled", "best_effort", "remote", "acp").
	DiscoveryMechanism() (command, kind string)
}

// ArgPreviewer is the optional capability to render the invocation for a (model, effort) choice,
// built from the same recipe real calls use. For a CLI the result starts with the binary name, and the
// prompt position is the placeholder "<prompt>".
type ArgPreviewer interface {
	// PreviewArgs renders the invocation for model and effort without running it.
	PreviewArgs(model, effort string) []string
}

// ProbeResult is the typed outcome of an adapter readiness probe: a machine-readable Signal (empty when
// none) kept separate from the human Detail, plus the Stage reached.
type ProbeResult struct {
	OK     bool   // the adapter handshaked or responded to a safe probe
	Stage  string // how far it got (resolve, spawn, initialize, session_new, version, invoke, ...)
	Signal Signal // classified blocker, or ""
	Detail string // human-readable detail, for display, not for machine decisions
}

// Prober is the optional capability of a safe readiness probe that spends no model tokens: a bounded
// `<bin> --version` for a CLI, a handshake for an ACP agent, a key check for a hosted API.
type Prober interface {
	// Probe runs the readiness probe and reports how far it got.
	Probe(ctx context.Context) ProbeResult
}

// DeepProbeSpec parameterizes a deep probe: the model and effort a real call would pass, and an
// optional timeout.
type DeepProbeSpec struct {
	Model  string // model a real call would pass
	Effort string // effort a real call would pass ("" = none)
	// Timeout bounds the whole deep probe; 0 means the adapter's own default.
	Timeout time.Duration
}

// DeepProber is the optional capability of checking that an executor does real work where calls run.
// A deep probe performs one bounded real invocation in a representative isolated directory and
// classifies the outcome. It spends tokens, so callers must keep it behind an explicit opt-in. It never
// answers an interactive prompt.
type DeepProber interface {
	// ProbeDeep performs the one bounded real invocation described by spec and classifies it.
	ProbeDeep(ctx context.Context, spec DeepProbeSpec) ProbeResult
}
