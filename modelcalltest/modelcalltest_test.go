package modelcalltest_test

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/Tim-Butterfield/modelcall"
	"github.com/Tim-Butterfield/modelcall/modelcalltest"
)

// recordingTB captures CheckResult failures without failing the outer test.
type recordingTB struct {
	testing.TB
	failed []string
}

func (r *recordingTB) Helper() {}
func (r *recordingTB) Errorf(format string, args ...any) {
	r.failed = append(r.failed, fmt.Sprintf(format, args...))
}

func proving(models ...string) modelcall.Observation {
	o := modelcall.Observation{Evidence: modelcall.EvidenceProving, Source: "test"}
	for _, m := range models {
		o.Candidates = append(o.Candidates, modelcall.Candidate{Model: m})
	}
	return o
}

func TestAdapter_JudgesScriptedEvidence(t *testing.T) {
	a := &modelcalltest.Adapter{Respond: func(_ context.Context, c modelcall.Call) (modelcalltest.Response, error) {
		served := c.Model
		if c.Model == "wants-other" {
			served = "other"
		}
		return modelcalltest.Response{Stdout: []byte("out"), Observation: proving(served)}, nil
	}}
	c := modelcall.Call{Model: "m-1", Prompt: "p"}
	res, err := modelcall.Invoke(context.Background(), a, c)
	if err != nil || !res.Identity.Verified() || string(res.Stdout) != "out" {
		t.Fatalf("verified: %v %s", err, res.Identity.Status())
	}
	modelcalltest.CheckResult(t, c, res, err)

	c2 := modelcall.Call{Model: "wants-other", Prompt: "p"}
	res, err = modelcall.Invoke(context.Background(), a, c2)
	if !errors.Is(err, modelcall.ErrMismatch) || res.Identity.Served() != "other" {
		t.Fatalf("mismatch: %v %q", err, res.Identity.Served())
	}
	modelcalltest.CheckResult(t, c2, res, err)

	if got := len(a.Calls()); got != 2 || a.Name() != "modelcalltest" {
		t.Errorf("calls %d name %q", got, a.Name())
	}
	// Invalid calls are refused and not recorded.
	if _, err := a.Invoke(context.Background(), modelcall.Call{Model: "m"}); err == nil || len(a.Calls()) != 2 {
		t.Error("an invalid call must be refused before Respond")
	}
}

func TestAdapter_RespondError(t *testing.T) {
	boom := errors.New("boom")
	a := &modelcalltest.Adapter{AdapterName: "x", Respond: func(context.Context, modelcall.Call) (modelcalltest.Response, error) {
		return modelcalltest.Response{ExitCode: 124, Signal: modelcall.SignalTimeout, Payload: []byte("partial"),
			Usage: modelcall.Usage{InputTokens: 7, HasInputTokens: true}}, boom
	}}
	res, err := a.Invoke(context.Background(), modelcall.Call{Model: "m", Prompt: "p"})
	if err != boom || res.ExitCode != 124 || res.Signal != modelcall.SignalTimeout || res.Identity.Status() != modelcall.StatusUnknown {
		t.Fatalf("res=%+v err=%v", res, err)
	}
	if string(res.Payload) != "partial" || !res.Usage.HasInputTokens || res.Usage.InputTokens != 7 {
		t.Fatalf("a partial payload and usage must survive the error: %+v", res)
	}
}

// CheckResult catches an adapter that breaks the contract.
func TestCheckResult_CatchesViolations(t *testing.T) {
	c := modelcall.Call{Model: "m", Prompt: "p"}
	mismatched, merr := modelcall.Finish(c, modelcall.Result{}, proving("x"))
	verified, _ := modelcall.Finish(c, modelcall.Result{}, proving("m"))

	cases := map[string]struct {
		res  modelcall.Result
		err  error
		fail bool
	}{
		"ok verified":           {verified, nil, false},
		"ok mismatch":           {mismatched, merr, false},
		"swallowed mismatch":    {mismatched, nil, true},
		"mismatch error, no id": {verified, merr, true},
		"plain wrapped":         {mismatched, fmt.Errorf("wrapped: %w", modelcall.ErrMismatch), true},
		"Finish never called":   {modelcall.Result{Stdout: []byte("ok")}, nil, true},
		"typed nil mismatch":    {mismatched, (*modelcall.MismatchError)(nil), true},
	}
	for name, tc := range cases {
		r := &recordingTB{TB: t}
		modelcalltest.CheckResult(r, c, tc.res, tc.err)
		if (len(r.failed) > 0) != tc.fail {
			t.Errorf("%s: failures %v, want fail=%v", name, r.failed, tc.fail)
		}
	}
}
