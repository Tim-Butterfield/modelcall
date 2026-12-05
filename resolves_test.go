package modelcall

import (
	"errors"
	"strings"
	"testing"
)

// datedSnapshot is a Resolves rule of the OpenAI shape: served is requested plus "-YYYY-MM-DD".
func datedSnapshot(requested, served string) bool {
	rest, ok := strings.CutPrefix(served, requested+"-")
	return ok && len(rest) == len("2026-03-17") && rest[4] == '-' && rest[7] == '-'
}

func TestFinish_Resolves(t *testing.T) {
	cases := []struct {
		name, requested, served string
		want                    Status
	}{
		{"alias served as its snapshot", "gpt-5.4-nano", "gpt-5.4-nano-2026-03-17", StatusVerified},
		{"exact name still verifies", "gpt-5.4-nano", "gpt-5.4-nano", StatusVerified},
		{"snapshot request is not satisfied by the alias", "gpt-5.4-nano-2026-03-17", "gpt-5.4-nano", StatusMismatch},
		{"snapshot request is not satisfied by another snapshot", "gpt-5.4-nano-2026-03-17", "gpt-5.4-nano-2026-09-01", StatusMismatch},
		{"a different model is still a mismatch", "gpt-5.4-nano", "gpt-5.4-mini-2026-03-17", StatusMismatch},
		{"a longer name sharing the prefix is not a snapshot", "gpt-5.4", "gpt-5.4-nano-2026", StatusMismatch},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res, err := Finish(Call{Model: tc.requested, Prompt: "p"}, Result{}, Observation{
				Evidence: EvidenceProving, Candidates: []Candidate{{Model: tc.served}}, Resolves: datedSnapshot,
			})
			if got := res.Identity.Status(); got != tc.want {
				t.Fatalf("status = %s, want %s", got, tc.want)
			}
			if (tc.want == StatusMismatch) != errors.Is(err, ErrMismatch) {
				t.Errorf("err = %v for status %s", err, tc.want)
			}
			if res.Identity.Served() != tc.served {
				t.Errorf("served = %q, want the reported %q", res.Identity.Served(), tc.served)
			}
		})
	}
}

// Resolves applies only under MatchExact; a selector is judged by Accept alone.
func TestFinish_ResolvesIgnoredForSelector(t *testing.T) {
	res, err := Finish(Call{Model: "gpt-5.4-nano", Match: MatchSelector, Prompt: "p", Accept: func(string) bool { return false }},
		Result{}, Observation{Evidence: EvidenceProving, Candidates: []Candidate{{Model: "gpt-5.4-nano-2026-03-17"}}, Resolves: datedSnapshot})
	if res.Identity.Status() != StatusMismatch || !errors.Is(err, ErrMismatch) {
		t.Fatalf("status = %s, err = %v; want Accept's mismatch", res.Identity.Status(), err)
	}
}

func TestFinish_ResolvesPanicRecovered(t *testing.T) {
	res, err := Finish(Call{Model: "m", Prompt: "p"}, Result{}, Observation{
		Evidence: EvidenceProving, Candidates: []Candidate{{Model: "other"}},
		Resolves: func(string, string) bool { panic("boom") },
	})
	if res.Identity.Status() != StatusAmbiguous || err == nil || !strings.Contains(err.Error(), "Resolves panicked") {
		t.Fatalf("status = %s, err = %v", res.Identity.Status(), err)
	}
}
