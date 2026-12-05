package shell

import (
	"encoding/json"
	"strings"
)

// This file parses weak self-reports. The caller's prompt asks the model to answer with the identity
// wrapper `{"modelIdentity":{"model":…,"effort":…,"source":…},"result":…}` around the caller's own
// result; a bare object whose keys are only model, effort and source is also read. Every field is
// model-generated and never authoritative.

// selfReport is one parsed self-report; raw preserves the object text for auditing.
type selfReport struct {
	Model  string
	Effort string
	Raw    string
}

// selfReportKeys are the only keys a bare self-report object may carry.
var selfReportKeys = map[string]bool{"model": true, "effort": true, "source": true}

// parseSelfReportJSON reads obj, one JSON object, as a bare self-report: it must carry a non-empty
// `model` and no key other than model, effort and source, so an ordinary answer that happens to have
// a `model` field is not read as the model naming itself.
func parseSelfReportJSON(obj []byte) (selfReport, bool) {
	var keys map[string]json.RawMessage
	if json.Unmarshal(obj, &keys) != nil {
		return selfReport{}, false
	}
	for k := range keys {
		if !selfReportKeys[k] {
			return selfReport{}, false
		}
	}
	var sr struct {
		Model  string `json:"model"`
		Effort string `json:"effort"`
	}
	if json.Unmarshal(obj, &sr) != nil || strings.TrimSpace(sr.Model) == "" {
		return selfReport{}, false
	}
	return selfReport{Model: strings.TrimSpace(sr.Model), Effort: strings.TrimSpace(sr.Effort), Raw: string(obj)}, true
}

// firstJSONObject extracts the one top-level JSON object in output that may surround it with ```
// fences or prose. Every '{' outside an object already found starts a candidate; a candidate that is
// not a balanced, valid JSON object (prose such as "{placeholder}") is skipped, and the text inside a
// valid object, fences in its strings included, is never rescanned. It does not repair JSON, and
// returns nil when there is no valid object or when there are two or more anywhere in the output. The
// scan work is bounded by selfReportWork bytes inspected; past that it returns nil.
func firstJSONObject(raw []byte) []byte {
	s := string(raw)
	budget := selfReportWork
	var found []byte
	for off := 0; off < len(s); {
		i := strings.IndexByte(s[off:], '{')
		if i < 0 {
			break
		}
		start := off + i
		end := balancedEnd(s, start, &budget)
		if budget < 0 {
			return nil
		}
		if end > 0 && json.Valid([]byte(s[start:end])) {
			if found != nil {
				return nil // a second object: ambiguous
			}
			found = []byte(s[start:end])
			off = end
			continue
		}
		off = start + 1
	}
	return found
}

// selfReportWork bounds the bytes firstJSONObject inspects in all.
const selfReportWork = 16 << 20

// balancedEnd returns the index just past the brace-balanced span of s beginning at the '{' at start,
// or 0 when it never closes. Each byte inspected is charged to *budget. It is string-aware, so braces
// inside string literals do not unbalance the scan.
func balancedEnd(s string, start int, budget *int) int {
	depth, inStr, esc := 0, false, false
	for i := start; i < len(s); i++ {
		if *budget--; *budget < 0 {
			return 0
		}
		c := s[i]
		if inStr {
			switch {
			case esc:
				esc = false
			case c == '\\':
				esc = true
			case c == '"':
				inStr = false
			}
			continue
		}
		switch c {
		case '"':
			inStr = true
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				return i + 1
			}
		}
	}
	return 0
}

// parseSelfReportEnvelope extracts a weak self-report from either an identity wrapper
// `{"modelIdentity":{model,effort,source}, "result":…}` or a bare object whose keys are a subset of
// model, effort and source, tolerating fences and prose. ok is false when no model is present.
func parseSelfReportEnvelope(stdout []byte) (selfReport, bool) {
	obj := firstJSONObject(stdout)
	if obj == nil {
		return selfReport{}, false
	}
	var wrap struct {
		Identity struct {
			Model  string `json:"model"`
			Effort string `json:"effort"`
			Source string `json:"source"`
		} `json:"modelIdentity"`
	}
	if json.Unmarshal(obj, &wrap) == nil && strings.TrimSpace(wrap.Identity.Model) != "" {
		return selfReport{Model: strings.TrimSpace(wrap.Identity.Model), Effort: strings.TrimSpace(wrap.Identity.Effort), Raw: string(obj)}, true
	}
	return parseSelfReportJSON(obj)
}

// extractWrappedResult returns the inner `result` object from a self-report wrapper, or nil for any
// other response, so the caller falls back to raw stdout. The wrapper must carry both the identity
// and the result.
func extractWrappedResult(stdout []byte) []byte {
	obj := firstJSONObject(stdout)
	if obj == nil {
		return nil
	}
	var wrap struct {
		Identity json.RawMessage `json:"modelIdentity"`
		Result   json.RawMessage `json:"result"`
	}
	if json.Unmarshal(obj, &wrap) != nil || len(wrap.Identity) == 0 || len(wrap.Result) == 0 {
		return nil
	}
	return wrap.Result
}

// agyModelString joins a self-reported model and effort into one string (model "Gemini 3.1 Pro" +
// effort "High" → "Gemini 3.1 Pro High"), close to the display name `--model` takes. A self-report is
// recorded, never compared, so no canonical form is needed.
func agyModelString(sr selfReport) string { return strings.TrimSpace(sr.Model + " " + sr.Effort) }
