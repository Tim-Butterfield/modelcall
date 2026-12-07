package naming

import "testing"

func TestDatedSnapshot(t *testing.T) {
	ant, oai := DatedSnapshot(IsCompactDate), DatedSnapshot(IsDashedDate)
	for _, tc := range []struct {
		name string
		rule func(string, string) bool
		req  string
		srv  string
		want bool
	}{
		{"compact snapshot", ant, "claude-haiku-4-5", "claude-haiku-4-5-20251001", true},
		{"compact case and space", ant, " Claude-Haiku-4-5 ", "claude-haiku-4-5-20251001", true},
		{"compact wrong date shape", ant, "claude-haiku-4-5", "claude-haiku-4-5-2025-10-01", false},
		{"compact seven digits", ant, "claude-haiku-4-5", "claude-haiku-4-5-2025100", false},
		{"compact trailing text", ant, "claude-haiku-4-5", "claude-haiku-4-5-20251001-x", false},
		{"compact other model", ant, "claude-haiku-4", "claude-haiku-4-5-20251001", false},
		// A request for a snapshot is satisfied only by that snapshot.
		{"compact dated request", ant, "claude-haiku-4-5-20251001", "claude-haiku-4-5-20251001-20260101", false},
		{"dashed snapshot", oai, "gpt-5.4-nano", "gpt-5.4-nano-2026-03-17", true},
		{"dashed not a date", oai, "gpt-5.4", "gpt-5.4-nano-2026-03", false},
		{"dashed case", oai, "GPT-5.4-nano", "gpt-5.4-nano-2026-03-17", true},
		{"dashed dated request", oai, "gpt-5.4-nano-2026-03-17", "gpt-5.4-nano-2026-03-17-2026-04-01", false},
		// A request dated in the other format is a snapshot too.
		{"compact rule, dashed-dated request", ant, "model-2026-01-01", "model-2026-01-01-20260201", false},
		{"dashed rule, compact-dated request", oai, "model-20260101", "model-20260101-2026-02-01", false},
		// The predicates check shape, not the calendar.
		{"compact shape only", ant, "claude-haiku-4-5", "claude-haiku-4-5-20261340", true},
	} {
		if got := tc.rule(tc.req, tc.srv); got != tc.want {
			t.Errorf("%s: %q -> %q = %v, want %v", tc.name, tc.req, tc.srv, got, tc.want)
		}
	}
}
