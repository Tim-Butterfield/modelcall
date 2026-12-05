package modelcall_test

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/Tim-Butterfield/modelcall"
)

type cands = []modelcall.Candidate

func accept(v bool) func(string) bool { return func(string) bool { return v } }
func acceptOnly(m string) func(string) bool {
	return func(s string) bool { return s == m }
}
func acceptPanics(string) bool { panic("boom") }

// TestFinish_TruthTable pins the judge rule by rule.
func TestFinish_TruthTable(t *testing.T) {
	single := cands{{Model: "m-1", Weight: 10}}
	other := cands{{Model: "x-2", Weight: 10}}
	multiOtherHeavy := cands{{Model: "m-1", Weight: 5}, {Model: "x-2", Weight: 900}}
	multiReqHeavy := cands{{Model: "m-1", Weight: 900}, {Model: "x-2", Weight: 5}}

	cases := []struct {
		name     string
		model    string
		match    modelcall.Match
		accept   func(string) bool
		ev       modelcall.Evidence
		cands    cands
		norm     func(string) string
		want     modelcall.Status
		served   string
		wantEv   modelcall.Evidence
		mismatch bool
		plainErr bool
	}{
		// No evidence.
		{name: "none/single", model: "m-1", ev: modelcall.EvidenceNone, cands: single, want: modelcall.StatusUnknown, wantEv: modelcall.EvidenceNone},
		{name: "none/selector-false", model: "m", match: modelcall.MatchSelector, accept: accept(false), ev: modelcall.EvidenceNone, cands: other, want: modelcall.StatusUnknown, wantEv: modelcall.EvidenceNone},
		{name: "proving/no-candidates", model: "m-1", ev: modelcall.EvidenceProving, want: modelcall.StatusUnknown, wantEv: modelcall.EvidenceNone},
		{name: "proving/blank-candidate-dropped", model: "m-1", ev: modelcall.EvidenceProving, cands: cands{{Model: "  ", Weight: 9}}, want: modelcall.StatusUnknown, wantEv: modelcall.EvidenceNone},
		{name: "self_report/no-candidates", model: "m-1", ev: modelcall.EvidenceSelfReport, want: modelcall.StatusUnknown, wantEv: modelcall.EvidenceNone},
		// Accepted never records a served model.
		{name: "accepted/single", model: "m-1", ev: modelcall.EvidenceAccepted, cands: single, want: modelcall.StatusAccepted, wantEv: modelcall.EvidenceAccepted},
		{name: "accepted/none", model: "m-1", ev: modelcall.EvidenceAccepted, want: modelcall.StatusAccepted, wantEv: modelcall.EvidenceAccepted},
		{name: "accepted/selector-false", model: "m", match: modelcall.MatchSelector, accept: accept(false), ev: modelcall.EvidenceAccepted, cands: other, want: modelcall.StatusAccepted, wantEv: modelcall.EvidenceAccepted},
		// Self-reports and reports never fail.
		{name: "self_report/exact-other", model: "m-1", ev: modelcall.EvidenceSelfReport, cands: other, want: modelcall.StatusSelfReported, served: "x-2", wantEv: modelcall.EvidenceSelfReport},
		{name: "self_report/multi-heaviest", model: "m-1", ev: modelcall.EvidenceSelfReport, cands: multiOtherHeavy, want: modelcall.StatusSelfReported, served: "x-2", wantEv: modelcall.EvidenceSelfReport},
		{name: "self_report/accept-panics-not-called", model: "m", match: modelcall.MatchSelector, accept: acceptPanics, ev: modelcall.EvidenceSelfReport, cands: other, want: modelcall.StatusSelfReported, served: "x-2", wantEv: modelcall.EvidenceSelfReport},
		{name: "reported/exact-other", model: "m-1", ev: modelcall.EvidenceReported, cands: other, want: modelcall.StatusReported, served: "x-2", wantEv: modelcall.EvidenceReported},
		{name: "reported/selector-false", model: "m", match: modelcall.MatchSelector, accept: accept(false), ev: modelcall.EvidenceReported, cands: multiOtherHeavy, want: modelcall.StatusReported, served: "x-2", wantEv: modelcall.EvidenceReported},
		// Proving, exact.
		{name: "proving/exact/single-match", model: "m-1", ev: modelcall.EvidenceProving, cands: single, want: modelcall.StatusVerified, served: "m-1", wantEv: modelcall.EvidenceProving},
		{name: "proving/exact/case-and-space", model: " M-1 ", ev: modelcall.EvidenceProving, cands: single, want: modelcall.StatusVerified, served: "m-1", wantEv: modelcall.EvidenceProving},
		{name: "proving/exact/single-other", model: "m-1", ev: modelcall.EvidenceProving, cands: other, want: modelcall.StatusMismatch, served: "x-2", wantEv: modelcall.EvidenceProving, mismatch: true},
		{name: "proving/exact/multi-other-dominant", model: "m-1", ev: modelcall.EvidenceProving, cands: multiOtherHeavy, want: modelcall.StatusAmbiguous, served: "x-2", wantEv: modelcall.EvidenceProving},
		{name: "proving/exact/multi-requested-dominant", model: "m-1", ev: modelcall.EvidenceProving, cands: multiReqHeavy, want: modelcall.StatusVerified, served: "m-1", wantEv: modelcall.EvidenceProving},
		{name: "proving/exact/tie-one-satisfies", model: "m-1", ev: modelcall.EvidenceProving, cands: cands{{Model: "m-1", Weight: 5}, {Model: "x-2", Weight: 5}}, want: modelcall.StatusAmbiguous, served: "m-1", wantEv: modelcall.EvidenceProving},
		{name: "proving/exact/tie-none-satisfies", model: "m-1", ev: modelcall.EvidenceProving, cands: cands{{Model: "a", Weight: 5}, {Model: "b", Weight: 5}}, want: modelcall.StatusMismatch, served: "a", wantEv: modelcall.EvidenceProving, mismatch: true},
		{name: "proving/exact/unweighted-multi", model: "m-1", ev: modelcall.EvidenceProving, cands: cands{{Model: "x-2"}, {Model: "m-1"}}, want: modelcall.StatusAmbiguous, served: "x-2", wantEv: modelcall.EvidenceProving},
		{name: "proving/exact/zero-weight-producer-ignored", model: "m-1", ev: modelcall.EvidenceProving, cands: cands{{Model: "m-1", Weight: 0}, {Model: "x-2", Weight: 40}}, want: modelcall.StatusMismatch, served: "x-2", wantEv: modelcall.EvidenceProving, mismatch: true},
		// A requested key that produced nothing cannot mask a mismatch by the model that did.
		{name: "proving/exact/zero-output-requested-key", model: "requested", ev: modelcall.EvidenceProving, cands: cands{{Model: "requested", Weight: 0}, {Model: "other", Weight: 900}}, want: modelcall.StatusMismatch, served: "other", wantEv: modelcall.EvidenceProving, mismatch: true},
		{name: "proving/selector/zero-output-accepted-key", model: "m", match: modelcall.MatchSelector, accept: acceptOnly("requested"), ev: modelcall.EvidenceProving, cands: cands{{Model: "requested", Weight: 0}, {Model: "other", Weight: 900}}, want: modelcall.StatusMismatch, served: "other", wantEv: modelcall.EvidenceProving, mismatch: true},
		{name: "proving/exact/normalize", model: "claude-opus-4-8", ev: modelcall.EvidenceProving, cands: cands{{Model: "claude-opus-4-8[1m]", Weight: 3}},
			norm: func(s string) string { return strings.TrimSuffix(s, "[1m]") }, want: modelcall.StatusVerified, served: "claude-opus-4-8[1m]", wantEv: modelcall.EvidenceProving},
		// The multiset blocker: the requested model is present but not the dominant producer.
		{name: "proving/exact/haiku-vs-sonnet", model: "haiku", ev: modelcall.EvidenceProving, cands: cands{{Model: "sonnet", Weight: 900}, {Model: "haiku", Weight: 12}}, want: modelcall.StatusAmbiguous, served: "sonnet", wantEv: modelcall.EvidenceProving},
		{name: "proving/exact/empty-model-single", model: "", ev: modelcall.EvidenceProving, cands: other, want: modelcall.StatusObserved, served: "x-2", wantEv: modelcall.EvidenceProving},
		{name: "proving/exact/empty-model-multi", model: "", ev: modelcall.EvidenceProving, cands: multiOtherHeavy, want: modelcall.StatusAmbiguous, served: "x-2", wantEv: modelcall.EvidenceProving},
		// Proving, selector.
		{name: "proving/selector/nil-single", model: "opus", match: modelcall.MatchSelector, ev: modelcall.EvidenceProving, cands: other, want: modelcall.StatusObserved, served: "x-2", wantEv: modelcall.EvidenceProving},
		{name: "proving/selector/nil-multi", model: "opus", match: modelcall.MatchSelector, ev: modelcall.EvidenceProving, cands: multiOtherHeavy, want: modelcall.StatusAmbiguous, served: "x-2", wantEv: modelcall.EvidenceProving},
		{name: "proving/selector/nil-one-producer", model: "opus", match: modelcall.MatchSelector, ev: modelcall.EvidenceProving, cands: cands{{Model: "a", Weight: 0}, {Model: "b", Weight: 7}}, want: modelcall.StatusObserved, served: "b", wantEv: modelcall.EvidenceProving},
		{name: "proving/selector/true-single", model: "opus", match: modelcall.MatchSelector, accept: accept(true), ev: modelcall.EvidenceProving, cands: other, want: modelcall.StatusVerified, served: "x-2", wantEv: modelcall.EvidenceProving},
		{name: "proving/selector/true-multi", model: "opus", match: modelcall.MatchSelector, accept: accept(true), ev: modelcall.EvidenceProving, cands: multiOtherHeavy, want: modelcall.StatusVerified, served: "x-2", wantEv: modelcall.EvidenceProving},
		{name: "proving/selector/false-single", model: "opus", match: modelcall.MatchSelector, accept: accept(false), ev: modelcall.EvidenceProving, cands: other, want: modelcall.StatusMismatch, served: "x-2", wantEv: modelcall.EvidenceProving, mismatch: true},
		{name: "proving/selector/false-multi", model: "opus", match: modelcall.MatchSelector, accept: accept(false), ev: modelcall.EvidenceProving, cands: multiOtherHeavy, want: modelcall.StatusMismatch, served: "x-2", wantEv: modelcall.EvidenceProving, mismatch: true},
		{name: "proving/selector/minor-satisfies", model: "m", match: modelcall.MatchSelector, accept: acceptOnly("m-1"), ev: modelcall.EvidenceProving, cands: multiOtherHeavy, want: modelcall.StatusAmbiguous, served: "x-2", wantEv: modelcall.EvidenceProving},
		{name: "proving/selector/empty-model-with-accept", model: "", match: modelcall.MatchSelector, accept: acceptOnly("x-2"), ev: modelcall.EvidenceProving, cands: other, want: modelcall.StatusVerified, served: "x-2", wantEv: modelcall.EvidenceProving},
		{name: "proving/selector/panic-single", model: "m", match: modelcall.MatchSelector, accept: acceptPanics, ev: modelcall.EvidenceProving, cands: other, want: modelcall.StatusAmbiguous, served: "x-2", wantEv: modelcall.EvidenceProving, plainErr: true},
		{name: "proving/selector/panic-multi", model: "m", match: modelcall.MatchSelector, accept: acceptPanics, ev: modelcall.EvidenceProving, cands: multiOtherHeavy, want: modelcall.StatusAmbiguous, served: "x-2", wantEv: modelcall.EvidenceProving, plainErr: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			c := modelcall.Call{Model: tc.model, Match: tc.match, Accept: tc.accept, Prompt: "p"}
			in := modelcall.Result{Stdout: []byte("out"), Payload: []byte("pay"), ExitCode: 0, Usage: modelcall.Usage{OutputTokens: 3, HasOutputTokens: true}}
			res, err := modelcall.Finish(c, in, modelcall.Observation{Candidates: tc.cands, Evidence: tc.ev, Source: "test", Normalize: tc.norm})
			id := res.Identity
			if id.Status() != tc.want || id.Served() != tc.served || id.Evidence() != tc.wantEv {
				t.Fatalf("status/served/evidence = %s/%q/%s, want %s/%q/%s", id.Status(), id.Served(), id.Evidence(), tc.want, tc.served, tc.wantEv)
			}
			if got := errors.Is(err, modelcall.ErrMismatch); got != tc.mismatch {
				t.Fatalf("errors.Is(err, ErrMismatch) = %v, want %v (err %v)", got, tc.mismatch, err)
			}
			if tc.mismatch {
				var me *modelcall.MismatchError
				if !errors.As(err, &me) || me.Identity.Status() != modelcall.StatusMismatch {
					t.Fatalf("a mismatch must return *MismatchError carrying the identity, got %#v", err)
				}
			}
			if tc.plainErr && (err == nil || errors.Is(err, modelcall.ErrMismatch) || !strings.Contains(err.Error(), "Accept panicked")) {
				t.Fatalf("a panicking Accept must yield a plain error, got %v", err)
			}
			if !tc.mismatch && !tc.plainErr && err != nil {
				t.Fatalf("unexpected error %v", err)
			}
			// The Result is fully populated alongside any verdict, including a mismatch.
			if string(res.Stdout) != "out" || string(res.Payload) != "pay" || !res.Usage.HasOutputTokens {
				t.Fatalf("Finish must keep the raw result, got %+v", res)
			}
			if id.Requested() != tc.model || id.Invoked() != tc.model || id.Source() != "test" || id.Match() != tc.match {
				t.Fatalf("recorded request fields wrong: %+v", id)
			}
			if id.Status() == modelcall.StatusAccepted && (id.Served() != "" || len(id.Candidates()) != 0) {
				t.Fatal("an accepted selector must never be recorded as served")
			}
			if id.Verified() != (id.Status() == modelcall.StatusVerified) {
				t.Fatal("Verified() must equal Status()==StatusVerified")
			}
		})
	}
}

// Every Evidence × Match × Accept × candidate-shape combination keeps the two invariants that do not
// depend on the details: a mismatch status comes with ErrMismatch and only then, and an accepted
// selector never names a served model.
func TestFinish_Invariants(t *testing.T) {
	accepts := map[string]func(string) bool{"nil": nil, "true": accept(true), "false": accept(false), "panic": acceptPanics}
	shapes := map[string]cands{
		"none": nil, "single-req": {{Model: "m-1", Weight: 3}}, "single-other": {{Model: "x-2", Weight: 3}},
		"multi": {{Model: "m-1", Weight: 3}, {Model: "x-2", Weight: 30}},
	}
	for ev := modelcall.EvidenceNone; ev <= modelcall.EvidenceProving; ev++ {
		for _, match := range []modelcall.Match{modelcall.MatchExact, modelcall.MatchSelector} {
			for an, acc := range accepts {
				for sn, cs := range shapes {
					c := modelcall.Call{Model: "m-1", Match: match, Accept: acc, Prompt: "p"}
					res, err := modelcall.Finish(c, modelcall.Result{}, modelcall.Observation{Evidence: ev, Candidates: cs})
					label := ev.String() + "/" + match.String() + "/" + an + "/" + sn
					if match == modelcall.MatchExact && acc != nil {
						if err == nil || errors.Is(err, modelcall.ErrMismatch) || res.Identity.Status() != modelcall.StatusUnknown {
							t.Errorf("%s: an exact call with Accept must fail validation, got %v", label, err)
						}
						continue
					}
					if (res.Identity.Status() == modelcall.StatusMismatch) != errors.Is(err, modelcall.ErrMismatch) {
						t.Errorf("%s: status %s with err %v", label, res.Identity.Status(), err)
					}
					if res.Identity.Status() == modelcall.StatusAccepted && res.Identity.Served() != "" {
						t.Errorf("%s: accepted with served %q", label, res.Identity.Served())
					}
					if ev != modelcall.EvidenceProving && err != nil {
						t.Errorf("%s: non-proving evidence must never fail, got %v", label, err)
					}
				}
			}
		}
	}
}

func TestFinish_NormalizePanicNamed(t *testing.T) {
	_, err := modelcall.Finish(modelcall.Call{Model: "m-1", Prompt: "p"}, modelcall.Result{}, modelcall.Observation{
		Evidence: modelcall.EvidenceProving, Candidates: []modelcall.Candidate{{Model: "m-1", Weight: 1}},
		Normalize: func(string) string { panic("boom") },
	})
	if err == nil || !strings.Contains(err.Error(), "Normalize panicked") {
		t.Fatalf("a panicking Normalize must be named, got %v", err)
	}
}

func TestFinish_InvokedAndProvider(t *testing.T) {
	c := modelcall.Call{Model: "Claude Opus 4.8", Effort: "medium", Prompt: "p"}
	res, err := modelcall.Finish(c, modelcall.Result{}, modelcall.Observation{
		Invoked: "claude-opus-4-8-medium", Provider: "Upstream", Evidence: modelcall.EvidenceSelfReport,
		Candidates: []modelcall.Candidate{{Model: "claude-opus-4-8-medium"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Identity.Invoked() != "claude-opus-4-8-medium" || res.Identity.Requested() != "Claude Opus 4.8" || res.Identity.Provider() != "Upstream" {
		t.Fatalf("identity = %+v", res.Identity)
	}
	// Candidates returns a copy.
	cs := res.Identity.Candidates()
	cs[0].Model = "mutated"
	if res.Identity.Candidates()[0].Model == "mutated" {
		t.Fatal("Candidates must return a copy")
	}
}

func TestCall_Validate(t *testing.T) {
	ok := modelcall.Call{Model: "m", Prompt: "p"}
	if err := ok.Validate(); err != nil {
		t.Fatalf("valid call rejected: %v", err)
	}
	for name, c := range map[string]modelcall.Call{
		"exact+accept":  {Model: "m", Prompt: "p", Accept: accept(true)},
		"empty prompt":  {Model: "m"},
		"unknown match": {Model: "m", Prompt: "p", Match: modelcall.Match(9)},
		"blank model":   {Model: "   ", Prompt: "p"},
		"blank effort":  {Model: "m", Effort: "\t", Prompt: "p"},
	} {
		err := c.Validate()
		if err == nil || errors.Is(err, modelcall.ErrMismatch) {
			t.Errorf("%s: Validate = %v, want a plain error", name, err)
		}
	}
	if err := (modelcall.Call{Model: "m", Prompt: "p", Match: modelcall.MatchSelector, Accept: accept(true)}).Validate(); err != nil {
		t.Errorf("selector+accept rejected: %v", err)
	}
	// Finish refuses an invalid call and leaves the result untouched.
	in := modelcall.Result{ExitCode: 7}
	res, err := modelcall.Finish(modelcall.Call{Model: "m"}, in, modelcall.Observation{Evidence: modelcall.EvidenceProving, Candidates: []modelcall.Candidate{{Model: "x"}}})
	if err == nil || res.ExitCode != 7 || res.Identity.Status() != modelcall.StatusUnknown {
		t.Errorf("Finish on an invalid call = %+v, %v", res, err)
	}
}

func TestEnumText(t *testing.T) {
	type textEnum interface {
		String() string
		MarshalText() ([]byte, error)
	}
	pin := map[textEnum]string{
		modelcall.MatchExact: "exact", modelcall.MatchSelector: "selector",
		modelcall.EvidenceNone: "none", modelcall.EvidenceAccepted: "accepted", modelcall.EvidenceSelfReport: "self_report",
		modelcall.EvidenceReported: "reported", modelcall.EvidenceProving: "proving",
		modelcall.StatusUnknown: "unknown", modelcall.StatusAccepted: "accepted", modelcall.StatusSelfReported: "self_reported",
		modelcall.StatusReported: "reported", modelcall.StatusVerified: "verified", modelcall.StatusObserved: "observed",
		modelcall.StatusAmbiguous: "ambiguous", modelcall.StatusMismatch: "mismatch",
	}
	for v, want := range pin {
		if v.String() != want {
			t.Errorf("String() = %q, want %q", v.String(), want)
		}
		b, err := v.MarshalText()
		if err != nil || string(b) != want {
			t.Errorf("MarshalText() = %q, %v; want %q", b, err, want)
		}
	}
	// Round trip through JSON.
	for _, s := range []modelcall.Status{modelcall.StatusUnknown, modelcall.StatusVerified, modelcall.StatusMismatch, modelcall.StatusAmbiguous} {
		b, _ := json.Marshal(s)
		var back modelcall.Status
		if err := json.Unmarshal(b, &back); err != nil || back != s {
			t.Errorf("status round trip %s: %v %v", s, back, err)
		}
	}
	var m modelcall.Match
	if err := m.UnmarshalText([]byte("selector")); err != nil || m != modelcall.MatchSelector {
		t.Errorf("Match.UnmarshalText = %v, %v", m, err)
	}
	var e modelcall.Evidence
	if err := e.UnmarshalText([]byte("self_report")); err != nil || e != modelcall.EvidenceSelfReport {
		t.Errorf("Evidence.UnmarshalText = %v, %v", e, err)
	}
	if err := m.UnmarshalText([]byte("alias")); err == nil {
		t.Error("an unknown Match name must be an error")
	}
	if err := e.UnmarshalText([]byte("envelope")); err == nil {
		t.Error("an unknown Evidence name must be an error")
	}
	var s modelcall.Status
	if err := s.UnmarshalText([]byte("Verified")); err == nil {
		t.Error("names are lowercase and exact")
	}
	if _, err := modelcall.Status(99).MarshalText(); err == nil {
		t.Error("an out-of-range value must not marshal")
	}
}

func TestIdentity_JSON(t *testing.T) {
	b, err := json.Marshal(modelcall.Identity{})
	if err != nil || string(b) != `{"match":"exact","evidence":"none","status":"unknown"}` {
		t.Fatalf("zero identity JSON = %s, %v", b, err)
	}
	res, _ := modelcall.Finish(modelcall.Call{Model: "m-1", Prompt: "p"}, modelcall.Result{}, modelcall.Observation{
		Evidence: modelcall.EvidenceProving, Source: "src", Provider: "prov",
		Candidates: []modelcall.Candidate{{Model: "m-1", Weight: 4}},
	})
	b, err = json.Marshal(res.Identity)
	if err != nil {
		t.Fatal(err)
	}
	want := `{"requested":"m-1","invoked":"m-1","served":"m-1","candidates":[{"model":"m-1","weight":4}],"provider":"prov","source":"src","match":"exact","evidence":"proving","status":"verified"}`
	if string(b) != want {
		t.Fatalf("identity JSON =\n%s\nwant\n%s", b, want)
	}
}

func TestMismatchError_Message(t *testing.T) {
	_, err := modelcall.Finish(modelcall.Call{Model: "haiku", Prompt: "p"}, modelcall.Result{}, modelcall.Observation{
		Evidence: modelcall.EvidenceProving, Source: "claude-code modelUsage",
		Candidates: []modelcall.Candidate{{Model: "claude-sonnet-5-5", Weight: 9}},
	})
	if !errors.Is(err, modelcall.ErrMismatch) {
		t.Fatalf("want a mismatch, got %v", err)
	}
	msg := err.Error()
	for _, want := range []string{`"haiku"`, `"claude-sonnet-5-5"`, "claude-code modelUsage", "exact", "MatchSelector with an Accept predicate"} {
		if !strings.Contains(msg, want) {
			t.Errorf("message %q lacks %q", msg, want)
		}
	}
	_, err = modelcall.Finish(modelcall.Call{Model: "opus", Match: modelcall.MatchSelector, Accept: accept(false), Prompt: "p"}, modelcall.Result{}, modelcall.Observation{
		Evidence: modelcall.EvidenceProving, Candidates: []modelcall.Candidate{{Model: "x"}},
	})
	if strings.Contains(err.Error(), "use MatchSelector") {
		t.Errorf("the selector hint is only for exact calls: %v", err)
	}
}

// scripted is a minimal in-test adapter.
type scripted struct {
	called bool
	res    modelcall.Result
	err    error
}

func (s *scripted) Name() string              { return "scripted" }
func (s *scripted) Available() (bool, string) { return true, "" }
func (s *scripted) Invoke(context.Context, modelcall.Call) (modelcall.Result, error) {
	s.called = true
	return s.res, s.err
}

func TestInvoke(t *testing.T) {
	// Validation happens before the adapter is touched.
	a := &scripted{}
	res, err := modelcall.Invoke(context.Background(), a, modelcall.Call{Model: "m"})
	if err == nil || a.called || res.ExitCode != 2 || !strings.Contains(string(res.Stderr), "empty Prompt") {
		t.Fatalf("invalid call: res=%+v err=%v called=%v", res, err, a.called)
	}
	// A mismatch an adapter judged but did not return is still returned as an error.
	judged, _ := modelcall.Finish(modelcall.Call{Model: "m", Prompt: "p"}, modelcall.Result{Stdout: []byte("x")}, modelcall.Observation{
		Evidence: modelcall.EvidenceProving, Candidates: []modelcall.Candidate{{Model: "other"}},
	})
	a = &scripted{res: judged}
	res, err = modelcall.Invoke(context.Background(), a, modelcall.Call{Model: "m", Prompt: "p"})
	var me *modelcall.MismatchError
	if !errors.As(err, &me) || string(res.Stdout) != "x" {
		t.Fatalf("Invoke must surface a swallowed mismatch: %v", err)
	}
	// A mismatch returned with an unrelated error keeps both in the chain.
	unrelated := errors.New("adapter cleanup failed")
	a = &scripted{res: judged, err: unrelated}
	_, err = modelcall.Invoke(context.Background(), a, modelcall.Call{Model: "m", Prompt: "p"})
	if !errors.Is(err, modelcall.ErrMismatch) || !errors.As(err, &me) || !errors.Is(err, unrelated) {
		t.Fatalf("a mismatch beside an unrelated error must carry both: %v", err)
	}
	// An adapter that already returned the mismatch error is not wrapped again.
	own := &modelcall.MismatchError{Identity: judged.Identity}
	a = &scripted{res: judged, err: own}
	if _, err = modelcall.Invoke(context.Background(), a, modelcall.Call{Model: "m", Prompt: "p"}); err != own {
		t.Fatalf("an adapter's own *MismatchError must pass through unchanged, got %v", err)
	}
	// Other outcomes pass through untouched.
	boom := errors.New("boom")
	a = &scripted{res: modelcall.Result{ExitCode: 3}, err: boom}
	if res, err = modelcall.Invoke(context.Background(), a, modelcall.Call{Model: "m", Prompt: "p"}); err != boom || res.ExitCode != 3 {
		t.Fatalf("passthrough = %+v, %v", res, err)
	}
}
