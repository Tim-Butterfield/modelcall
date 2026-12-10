// Package modelcalltest provides a scripted fake modelcall.Adapter and a conformance check, for tests
// of code that calls models and for tests of custom adapters.
//
// A caller's tests use Adapter to script what an executor returns — output, exit status and the
// identity evidence it observed — without a real CLI, network or spend. Every completed call passes
// through modelcall.Finish, so the scripted evidence is judged exactly as a real adapter's would be:
// scripting proving evidence of a different model yields a *modelcall.MismatchError.
//
// An author of a custom adapter runs it against a fake executor and passes each outcome to CheckResult,
// which asserts the invariants every adapter must keep.
package modelcalltest

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"

	"github.com/Tim-Butterfield/modelcall"
)

// Response is what a scripted call returns before judging.
type Response struct {
	Stdout   []byte           // copied to Result.Stdout
	Stderr   []byte           // copied to Result.Stderr
	ExitCode int              // copied to Result.ExitCode
	Payload  []byte           // copied to Result.Payload
	Usage    modelcall.Usage  // copied to Result.Usage
	Signal   modelcall.Signal // copied to Result.Signal
	// FinishReason is copied to Result.FinishReason.
	FinishReason modelcall.FinishReason
	// Observation is the identity evidence handed to modelcall.Finish.
	Observation modelcall.Observation
}

// Adapter is a scripted fake modelcall.Adapter. It is safe for concurrent use.
type Adapter struct {
	// AdapterName is returned by Name; empty means "modelcalltest".
	AdapterName string
	// Respond scripts each call. A non-nil error is returned as is, with the response's output and
	// no judged identity, as for a call that could not be completed. Nil responds with an empty
	// response and no evidence.
	Respond func(ctx context.Context, c modelcall.Call) (Response, error)

	mu    sync.Mutex
	calls []modelcall.Call
}

// Name returns AdapterName, or "modelcalltest".
func (a *Adapter) Name() string {
	if a.AdapterName == "" {
		return "modelcalltest"
	}
	return a.AdapterName
}

// Available always reports true.
func (a *Adapter) Available() (bool, string) { return true, "scripted test adapter" }

// Invoke validates c, records it, runs Respond and judges the response with modelcall.Finish.
func (a *Adapter) Invoke(ctx context.Context, c modelcall.Call) (modelcall.Result, error) {
	if err := c.Validate(); err != nil {
		return modelcall.Result{ExitCode: modelcall.ExitCodeRefused, Stderr: []byte(err.Error())}, err
	}
	a.mu.Lock()
	a.calls = append(a.calls, c)
	a.mu.Unlock()
	var resp Response
	var err error
	if a.Respond != nil {
		resp, err = a.Respond(ctx, c)
	}
	res := modelcall.Result{
		Stdout: resp.Stdout, Stderr: resp.Stderr, ExitCode: resp.ExitCode, Payload: resp.Payload,
		Usage: resp.Usage, Signal: resp.Signal, FinishReason: resp.FinishReason,
	}
	if err != nil {
		return res, err // every field of the response is kept; no identity is judged
	}
	return modelcall.Finish(c, res, resp.Observation)
}

// Calls returns a copy of every valid call received, in order.
func (a *Adapter) Calls() []modelcall.Call {
	a.mu.Lock()
	defer a.mu.Unlock()
	return append([]modelcall.Call(nil), a.calls...)
}

var _ modelcall.Adapter = (*Adapter)(nil)

// CheckResult asserts the invariants every adapter's outcome must keep for call c:
//
//   - a call that returned no error was judged by modelcall.Finish: its identity records c's Model
//     and Match, and an Invoked selector whenever c names a Model;
//   - the identity status is StatusMismatch exactly when err wraps modelcall.ErrMismatch, and then err
//     is a non-nil *modelcall.MismatchError whose identity is a mismatch;
//   - an accepted selector records no served model;
//   - the served model never equals the requested one unless the evidence is a self-report, a report
//     or proving evidence, so an adapter cannot confirm a call with its own argument.
func CheckResult(t testing.TB, c modelcall.Call, res modelcall.Result, err error) {
	t.Helper()
	id := res.Identity
	if err == nil {
		if id.Requested() != c.Model || id.Match() != c.Match || (c.Model != "" && id.Invoked() == "") {
			t.Errorf("modelcalltest: a completed call's identity (requested %q, match %s, invoked %q) does not record call "+
				"(model %q, match %s); the adapter must return the result of modelcall.Finish",
				id.Requested(), id.Match(), id.Invoked(), c.Model, c.Match)
		}
	}
	isMismatch := errors.Is(err, modelcall.ErrMismatch)
	if (id.Status() == modelcall.StatusMismatch) != isMismatch {
		t.Errorf("modelcalltest: identity status %s but errors.Is(err, ErrMismatch) = %v (err %v)", id.Status(), isMismatch, err)
	}
	if isMismatch {
		var me *modelcall.MismatchError
		if !errors.As(err, &me) || me == nil || me.Identity.Status() != modelcall.StatusMismatch {
			t.Errorf("modelcalltest: a mismatch must be reported as a non-nil *modelcall.MismatchError carrying the mismatched identity, got %T", err)
		}
	}
	if id.Status() == modelcall.StatusAccepted && id.Served() != "" {
		t.Errorf("modelcalltest: an accepted selector recorded served model %q", id.Served())
	}
	switch id.Evidence() {
	case modelcall.EvidenceSelfReport, modelcall.EvidenceReported, modelcall.EvidenceProving:
	default:
		if id.Served() != "" && strings.EqualFold(strings.TrimSpace(id.Served()), strings.TrimSpace(c.Model)) {
			t.Errorf("modelcalltest: served model %q equals the request under %s evidence", id.Served(), id.Evidence())
		}
	}
}
