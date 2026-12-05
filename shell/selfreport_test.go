package shell

import (
	"testing"
)

// TestParseSelfReportJSON proves the bare self-report parser: it reads an object whose keys are only
// model, effort and source, and nothing else: an ordinary answer with a `model` field is not a
// self-report.
func TestParseSelfReportJSON(t *testing.T) {
	sr, ok := parseSelfReportJSON([]byte(`{"model":"Claude Opus 4.8","effort":"Medium","source":"self_report"}`))
	if !ok || sr.Model != "Claude Opus 4.8" || sr.Effort != "Medium" {
		t.Fatalf("parseSelfReportJSON = %+v,%v", sr, ok)
	}
	if _, ok := parseSelfReportJSON([]byte(`{"result":"hello","model":"Claude Opus 4.8","effort":"Medium"}`)); ok {
		t.Error("an object with keys beyond model/effort/source must not be read as a self-report")
	}
	if _, ok := parseSelfReportJSON([]byte(`{"model":"Tesla","year":2020}`)); ok {
		t.Error("an answer that merely has a model field must not be read as a self-report")
	}
	if _, ok := parseSelfReportJSON([]byte(`{"schemaVersion":1,"role":"reviewer","verdict":"approve","findings":[]}`)); ok {
		t.Error("a result without a model field must not be read as a self-report")
	}
	if _, ok := parseSelfReportJSON([]byte(`not json at all`)); ok {
		t.Error("non-JSON must not parse as a self-report")
	}
}

// parseSelfReportEnvelope reads both the wrapped form ({modelIdentity, result}) and the bare object,
// tolerates fences, and does not read a result with no identity as a self-report.
func TestParseSelfReportEnvelope(t *testing.T) {
	sr, ok := parseSelfReportEnvelope([]byte(`{"modelIdentity":{"model":"Gemini 3.1 Pro","effort":"High","source":"self_report"},"result":{"schemaVersion":1}}`))
	if !ok || sr.Model != "Gemini 3.1 Pro" || sr.Effort != "High" {
		t.Fatalf("wrapper: %+v,%v", sr, ok)
	}
	sr, ok = parseSelfReportEnvelope([]byte(`prose {"model":"Claude Opus 4.8","effort":"Medium"} tail`))
	if !ok || sr.Model != "Claude Opus 4.8" {
		t.Fatalf("bare: %+v,%v", sr, ok)
	}
	if _, ok := parseSelfReportEnvelope([]byte(`{"model":"Tesla","price":1}`)); ok {
		t.Error("a bare object with other keys must not read as a self-report")
	}
	sr, ok = parseSelfReportEnvelope([]byte("```json\n{\"modelIdentity\":{\"model\":\"X\"},\"result\":{}}\n```"))
	if !ok || sr.Model != "X" {
		t.Fatalf("fenced wrapper: %+v,%v", sr, ok)
	}
	if _, ok := parseSelfReportEnvelope([]byte(`{"schemaVersion":1,"role":"reviewer","verdict":"approve","findings":[]}`)); ok {
		t.Error("a bare result (no identity) must not read as a self-report")
	}
}

// TestExtractWrappedResult proves the payload strip: a wrapper yields the inner result bytes; a bare
// result yields nil (fall back to stdout).
func TestExtractWrappedResult(t *testing.T) {
	if got := extractWrappedResult([]byte(`{"modelIdentity":{"model":"X"},"result":{"schemaVersion":1,"verdict":"approve"}}`)); string(got) != `{"schemaVersion":1,"verdict":"approve"}` {
		t.Errorf("wrapped result = %q", got)
	}
	if got := extractWrappedResult([]byte("```\n{\"modelIdentity\":{\"model\":\"X\"},\"result\":{\"a\":1}}\n```")); string(got) != `{"a":1}` {
		t.Errorf("fenced wrapped result = %q", got)
	}
	if got := extractWrappedResult([]byte(`{"schemaVersion":1,"verdict":"approve"}`)); got != nil {
		t.Errorf("a bare result must not be treated as a wrapper, got %q", got)
	}
	// A second top-level object is rejected, as it is for a bare result.
	if got := extractWrappedResult([]byte(`{"modelIdentity":{"model":"X"},"result":{"a":1}} {"extra":true}`)); got != nil {
		t.Errorf("a second top-level object must be rejected, got %q", got)
	}
}
