package modelcall

import (
	"encoding/json"
	"errors"
	"testing"
)

// An encoded Identity cannot be decoded back into one: that would forge a verdict Finish never made.
func TestIdentity_DecodeRefused(t *testing.T) {
	res, err := Finish(Call{Model: "m", Prompt: "p"}, Result{}, Observation{Evidence: EvidenceProving, Candidates: []Candidate{{Model: "m"}}})
	if err != nil || !res.Identity.Verified() {
		t.Fatalf("setup: %v %s", err, res.Identity.Status())
	}
	b, err := json.Marshal(res.Identity)
	if err != nil {
		t.Fatal(err)
	}
	var id Identity
	if err := json.Unmarshal(b, &id); !errors.Is(err, ErrIdentityDecode) {
		t.Fatalf("Unmarshal error = %v, want ErrIdentityDecode", err)
	}
	if id.Status() != StatusUnknown {
		t.Errorf("decoded status = %s, want the zero identity", id.Status())
	}
	var rec struct {
		Status string `json:"status"`
		Served string `json:"served"`
	}
	if err := json.Unmarshal(b, &rec); err != nil || rec.Status != "verified" || rec.Served != "m" {
		t.Errorf("own-struct decode = %+v, %v", rec, err)
	}
}
