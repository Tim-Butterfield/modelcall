package shell

import (
	"strings"
	"testing"

	"github.com/Tim-Butterfield/modelcall"
)

func TestRenderDevinModel(t *testing.T) {
	cases := []struct {
		model, effort, want string
		wantErr             bool
	}{
		{"Claude Opus 4.8", "medium", "claude-opus-4-8-medium", false},
		{"GPT-5.4", "Medium Thinking", "gpt-5-4-medium", false},
		{"Gemini 3.1 Pro", "High Thinking", "gemini-3-1-pro-high", false},
		{"Claude Opus 4.8", "", "claude-opus-4-8", false},               // effort optional
		{"claude-opus-4-8-medium", "", "claude-opus-4-8-medium", false}, // an already-rendered slug is stable
		{"Opus 4.8", "medium", "", true},                                // ambiguous: no brand prefix, never auto-add "Claude"
		{"", "medium", "", true},                                        // empty
		{"Claude Opus 4.8", "ultra", "", true},                          // bad effort
		{"-", "medium", "", true},                                       // separator-only must error, not panic
		{"---", "", "", true},                                           // separator-only must error, not panic
	}
	for _, c := range cases {
		got, err := RenderDevinModel(c.model, c.effort)
		if c.wantErr {
			if err == nil {
				t.Errorf("RenderDevinModel(%q,%q) = %q, want error", c.model, c.effort, got)
			}
			continue
		}
		if err != nil {
			t.Errorf("RenderDevinModel(%q,%q) unexpected error: %v", c.model, c.effort, err)
			continue
		}
		if got != c.want {
			t.Errorf("RenderDevinModel(%q,%q) = %q, want %q", c.model, c.effort, got, c.want)
		}
		if strings.ContainsAny(got, " .") {
			t.Errorf("rendered Devin model %q must contain no spaces or periods", got)
		}
	}
}

func TestDevinSelect(t *testing.T) {
	cases := []struct {
		model, effort, want string
		wantErr             bool
	}{
		{"gpt-5.4-medium", "", "gpt-5.4-medium", false},                // a CLI slug is passed verbatim
		{"composer-2", "", "composer-2", false},                        // verbatim, no brand check
		{"Claude Opus 4.8", "medium", "claude-opus-4-8-medium", false}, // display name + effort rendered
		{"Claude Opus 4.8", "", "claude-opus-4-8", false},              // display name rendered
		{"claude-opus-4-8", "medium", "claude-opus-4-8-medium", false}, // effort forces rendering
		{"", "", "", false},        // CLI default: no model flag
		{"", "medium", "", true},   // effort with no model
		{"Opus 4.8", "", "", true}, // display name without a brand
	}
	for _, c := range cases {
		got, err := devinSelect(modelcall.Call{Model: c.model, Effort: c.effort, Prompt: "p"})
		if (err != nil) != c.wantErr || got != c.want {
			t.Errorf("devinSelect(%q,%q) = %q, %v; want %q (err %v)", c.model, c.effort, got, err, c.want, c.wantErr)
		}
	}
}

func TestRenderDevinModel_AmbiguousErrorMentionsFullName(t *testing.T) {
	_, err := RenderDevinModel("Opus 4.8", "medium")
	if err == nil || !strings.Contains(err.Error(), "full display model name") {
		t.Errorf("ambiguous error should guide to the full display name, got: %v", err)
	}
}
