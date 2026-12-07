// Package naming holds the model-naming rules the built-in adapters share when they tell the judge
// that a served name is the executor's own name for the requested model (modelcall.Observation's
// Resolves).
package naming

import "strings"

// DatedSnapshot returns a Resolves rule: served is requested followed by "-" and a date isDate accepts,
// compared without regard to case. It is one-way, as Resolves requires: a request that already ends in
// a date, in either format this package knows, names a snapshot, and only that snapshot (an equal
// name, which the judge accepts on its own) satisfies it, so the rule never resolves a dated request
// to a further-dated name.
func DatedSnapshot(isDate func(string) bool) func(requested, served string) bool {
	return func(requested, served string) bool {
		req := strings.ToLower(strings.TrimSpace(requested))
		if hasDateSuffix(req, IsCompactDate) || hasDateSuffix(req, IsDashedDate) {
			return false
		}
		rest, ok := strings.CutPrefix(strings.ToLower(strings.TrimSpace(served)), req+"-")
		return ok && isDate(rest)
	}
}

// hasDateSuffix reports whether s ends in "-" followed by a date isDate accepts.
func hasDateSuffix(s string, isDate func(string) bool) bool {
	for i := len(s) - 1; i >= 0; i-- {
		if s[i] == '-' && isDate(s[i+1:]) {
			return true
		}
	}
	return false
}

// The date predicates check the shape of a snapshot suffix, not the calendar: the provider names the
// snapshot, and the rule only recognizes the form it uses.

// IsCompactDate reports whether s is a YYYYMMDD date, Anthropic's snapshot suffix.
func IsCompactDate(s string) bool { return len(s) == 8 && allDigits(s) }

// IsDashedDate reports whether s is a YYYY-MM-DD date, OpenAI's snapshot suffix.
func IsDashedDate(s string) bool {
	return len(s) == 10 && s[4] == '-' && s[7] == '-' && allDigits(s[:4]+s[5:7]+s[8:])
}

func allDigits(s string) bool {
	for _, r := range s {
		if r < '0' || r > '9' {
			return false
		}
	}
	return s != ""
}
