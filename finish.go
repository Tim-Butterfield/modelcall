package modelcall

import (
	"context"
	"errors"
	"fmt"
	"strings"
)

// Finish is the single identity judge. An adapter calls it last, with the call it ran, the raw result
// and the evidence it observed; Finish records the judged Identity on the result and returns it.
//
// The rules, in order:
//
//   - Requested, match, provider, source and evidence are copied from c and obs; Invoked is obs.Invoked,
//     or c.Model when that is empty. Candidates with an empty model are dropped.
//   - EvidenceAccepted yields StatusAccepted with no served model: the executor accepting our selector
//     says nothing about what served it, and our own selector is never recorded as served.
//   - Any other kind of evidence with no candidates yields EvidenceNone and StatusUnknown. A parse
//     failure therefore never fails a call.
//   - EvidenceSelfReport yields StatusSelfReported and EvidenceReported yields StatusReported, with the
//     heaviest candidate as served. Neither ever fails.
//   - EvidenceProving is judged. Under MatchExact a candidate satisfies the request when both names,
//     passed through obs.Normalize, trimmed and lower-cased, are equal, or when obs.Resolves reports
//     that the served name is the executor's name for the requested one (both trimmed); under
//     MatchSelector when Accept returns true. With no constraint (an empty Model and no Accept, or MatchSelector with no Accept)
//     one producing candidate yields StatusObserved and several yield StatusAmbiguous. With a
//     constraint the producers are the candidates with a positive weight, or all of them when none is
//     weighted; if a unique heaviest producer satisfies the request the result is StatusVerified; if
//     no producer satisfies it the result is StatusMismatch and Finish returns a *MismatchError, so
//     a zero-weight candidate never masks a mismatch when another candidate is weighted; otherwise
//     it is StatusAmbiguous.
//
// A verdict judges the executor's report against the request; it cannot establish more than that
// report does.
//
// A panic inside Accept, obs.Normalize or obs.Resolves is recovered: the result is StatusAmbiguous
// and Finish returns a plain error naming the function that panicked.
// If c is invalid (see Call.Validate) Finish returns res unchanged with that error.
func Finish(c Call, res Result, obs Observation) (Result, error) {
	if verr := c.Validate(); verr != nil {
		return res, verr
	}
	id := Identity{
		requested: c.Model, invoked: obs.Invoked, provider: obs.Provider, source: obs.Source,
		match: c.Match, evidence: obs.Evidence,
	}
	if id.invoked == "" {
		id.invoked = c.Model
	}
	var cands []Candidate
	for _, cd := range obs.Candidates {
		if m := strings.TrimSpace(cd.Model); m != "" {
			cands = append(cands, Candidate{Model: m, Weight: cd.Weight})
		}
	}

	switch {
	case obs.Evidence == EvidenceAccepted:
		id.status = StatusAccepted
	case len(cands) == 0 || obs.Evidence > EvidenceProving || obs.Evidence == EvidenceNone:
		id.evidence, id.status = EvidenceNone, StatusUnknown
	case obs.Evidence == EvidenceSelfReport:
		id.candidates, id.served, id.status = cands, heaviest(cands), StatusSelfReported
	case obs.Evidence == EvidenceReported:
		id.candidates, id.served, id.status = cands, heaviest(cands), StatusReported
	default: // EvidenceProving
		id.candidates = cands
		var mismatch bool
		var perr error
		id.served, id.status, mismatch, perr = judge(c, cands, obs.Normalize, obs.Resolves)
		if perr != nil {
			res.Identity = id
			return res, perr
		}
		if mismatch {
			res.Identity = id
			return res, &MismatchError{Identity: id}
		}
	}
	res.Identity = id
	return res, nil
}

// judge applies the proving-evidence rules to non-empty candidates.
func judge(c Call, cands []Candidate, normalize func(string) string, resolves func(string, string) bool) (served string, st Status, mismatch bool, err error) {
	// fn names the caller-supplied function that is running, so a recovered panic names its source.
	fn := "Normalize"
	if c.Match == MatchSelector {
		fn = "Accept"
	}
	defer func() {
		if r := recover(); r != nil {
			served, st, mismatch = heaviest(cands), StatusAmbiguous, false
			err = fmt.Errorf("modelcall: %s panicked: %v", fn, r)
		}
	}()
	producers := producersOf(cands)
	if (c.Model == "" && c.Accept == nil) || (c.Match == MatchSelector && c.Accept == nil) {
		if len(producers) == 1 {
			return producers[0].Model, StatusObserved, false, nil
		}
		return heaviest(cands), StatusAmbiguous, false, nil
	}
	sat := func(m string) bool {
		if c.Match == MatchSelector {
			return c.Accept(m)
		}
		fn = "Normalize"
		if norm(m, normalize) == norm(c.Model, normalize) {
			return true
		}
		if resolves == nil {
			return false
		}
		fn = "Resolves"
		return resolves(strings.TrimSpace(c.Model), strings.TrimSpace(m))
	}
	dom, hasDom := dominant(producers)
	if hasDom && sat(dom.Model) {
		return dom.Model, StatusVerified, false, nil
	}
	// Only producers can satisfy the request: a candidate that produced nothing must not mask a
	// mismatch by the models that did.
	anySat := false
	for _, cd := range producers {
		if sat(cd.Model) {
			anySat = true
			break
		}
	}
	if !anySat {
		if hasDom {
			return dom.Model, StatusMismatch, true, nil
		}
		return heaviest(cands), StatusMismatch, true, nil
	}
	return heaviest(cands), StatusAmbiguous, false, nil
}

// norm applies the observation's normalization, then trims and lower-cases.
func norm(s string, normalize func(string) string) string {
	s = strings.TrimSpace(s)
	if normalize != nil {
		s = normalize(s)
	}
	return strings.ToLower(strings.TrimSpace(s))
}

// producersOf returns the candidates with a positive weight, or all of them when none is weighted.
func producersOf(cands []Candidate) []Candidate {
	var out []Candidate
	for _, cd := range cands {
		if cd.Weight > 0 {
			out = append(out, cd)
		}
	}
	if len(out) == 0 {
		return cands
	}
	return out
}

// dominant returns the unique heaviest producer; ok is false when the maximum weight is shared.
func dominant(producers []Candidate) (Candidate, bool) {
	if len(producers) == 1 {
		return producers[0], true
	}
	best, count := Candidate{}, 0
	for _, p := range producers {
		switch {
		case count == 0 || p.Weight > best.Weight:
			best, count = p, 1
		case p.Weight == best.Weight:
			count++
		}
	}
	return best, count == 1
}

// heaviest returns the candidate with the greatest weight, the first one on a tie.
func heaviest(cands []Candidate) string {
	if len(cands) == 0 {
		return ""
	}
	best := cands[0]
	for _, cd := range cands[1:] {
		if cd.Weight > best.Weight {
			best = cd
		}
	}
	return best.Model
}

// Invoke is the recommended entry point for callers. It validates c before anything is sent (an
// invalid call returns ExitCode 2 and the validation error), runs a.Invoke, and guarantees that the
// error carries a *MismatchError whenever the judged identity is StatusMismatch: it supplies one when
// the adapter returned no error, and joins one to an unrelated adapter error, so errors.Is(err,
// ErrMismatch) and errors.As(err, **MismatchError) both hold.
func Invoke(ctx context.Context, a Adapter, c Call) (Result, error) {
	if err := c.Validate(); err != nil {
		return Result{ExitCode: ExitCodeRefused, Stderr: []byte(err.Error())}, err
	}
	res, err := a.Invoke(ctx, c)
	if res.Identity.Status() != StatusMismatch {
		return res, err
	}
	if me := (*MismatchError)(nil); errors.As(err, &me) && me != nil {
		return res, err
	}
	mismatch := &MismatchError{Identity: res.Identity}
	if err == nil {
		return res, mismatch
	}
	return res, errors.Join(mismatch, err)
}
