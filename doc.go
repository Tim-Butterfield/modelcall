// Package modelcall invokes a model through an executor (a provider CLI, a hosted or local model API,
// or an agent speaking the Agent Client Protocol) and judges the executor's report of which model
// answered against the model that was asked for. It is not an orchestrator, a router, a retry layer or
// a sandbox: it runs one call and records who served it, no more confidently than the executor's report
// allows. It cannot guarantee which model served a call.
//
// # Flow
//
// A caller describes one request as a [Call] and passes it to [Invoke] with an [Adapter]. Invoke
// validates the call before anything is sent ([Call.Validate]) and runs the adapter. The adapter runs
// the executor, gathers an [Observation] of identity evidence, and ends with [Finish], the single judge,
// which records an opaque [Identity] on the [Result]. Invoke is the recommended entry point: it also
// turns a [StatusMismatch] into a [*MismatchError] even when a custom adapter forgets to.
//
// # Choosing Match and Accept
//
// The requested model is not proof of the served model. [MatchExact], the zero value, means
// Call.Model names one concrete model; proving evidence naming any other model is a mismatch.
// [MatchSelector] means Call.Model is an alias, family, router or fallback selector that the executor
// resolves; whatever serves it is recorded, and nothing is enforced unless Call.Accept says which
// served names satisfy the caller. Accept is a predicate the caller writes, such as
// strings.Contains(served, "opus"); this package holds no model catalog. An empty Model with no Accept
// asks for the executor's default and is unconstrained.
//
// Only [EvidenceProving] can produce [StatusVerified], [StatusObserved], [StatusAmbiguous] or
// [StatusMismatch]. An executor that only accepted the selector yields [StatusAccepted] with no served
// model; a model naming itself yields [StatusSelfReported]; any other report yields [StatusReported];
// no usable evidence yields [StatusUnknown]. None of those ever fails a call. Effort is requested,
// never verified. Call.Fast is requested too, and refused before sending where the executor has no
// way to carry it; Usage.Speed reports the speed that served the call only where the executor says.
//
// # Usage and finish reason
//
// Result.Usage holds only what the executor reported: each count and the cost has its own Has flag,
// and an unreported field is never zero by assumption. Result.FinishReason says why the model stopped
// (end_turn, length, refusal, ...) where the executor reports it, and is empty otherwise.
//
// # Errors
//
// A non-zero exit is not an error: it is reported in Result.ExitCode with a nil error, for the caller
// to classify, and Result.Signal may carry a heuristic hint such as [SignalLoginRequired] or
// [SignalRateLimited]. A refusal is always a non-zero exit with no Payload, even where the executor
// itself exits 0; on the HTTP and ACP adapters so is any other turn that did not end normally, such
// as an answer cut off at the token limit. An error
// means the call could not be completed (refused before sending with [ExitCodeRefused], could not
// start, timed out with [ExitCodeTimeout], cancelled with [ExitCodeCanceled]), or that proving
// evidence violated the constraint: a [*MismatchError], which wraps [ErrMismatch] and comes with a
// fully populated Result. An executor that does not offer
// the requested model may refuse the call before the prompt is sent with an error wrapping
// [ErrModelUnavailable]. The built-in adapters wrap context.DeadlineExceeded in a timeout's error and
// record the request in the Identity of a call that failed or was refused after validation.
//
// # JSON
//
// Only [Identity] (with its [Candidate] claims), [Usage] and the enums [Match], [Evidence] and [Status]
// have a stable JSON form. An Identity is encode-only: decoding into one returns [ErrIdentityDecode],
// because only [Finish] may construct a judged Identity. [Result], [Call] and [ProbeResult] have no
// stable JSON form; an application that records them encodes the fields it needs itself.
//
// # Working directory
//
// Call.WorkDir is the directory the executor runs in and may read. Empty means a fresh private
// temporary directory created for the call and removed after it, never the caller's working
// directory. This package does not sandbox the executor: it runs as the calling user, with the
// caller's environment (including credentials) and filesystem access. Read-only and plan modes are
// requested from the executor on its command line or protocol, not enforced.
//
// # Adapters
//
// The built-in adapters live in subpackages: shell (provider CLIs driven by a recipe), httpapi
// (hosted and local model APIs, with Anthropic, OpenAI and OpenRouter presets) and acpagent (experimental:
// any ACP agent over stdio). Package modelcalltest provides a scripted fake adapter and a conformance
// check for custom adapters.
package modelcall
