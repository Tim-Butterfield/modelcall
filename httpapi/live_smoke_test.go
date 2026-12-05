package httpapi

import (
	"context"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/Tim-Butterfield/modelcall"
)

// TestPresets_LiveSmoke re-checks each hosted preset's measured behaviour against the real service. It
// is opt-in and billed (a few short calls to the cheapest models): set MODELCALL_<NAME>_MODEL to run a
// preset, with its key in MODELCALL_<NAME>_API_KEY, or, for OpenRouter, OPENROUTER_API_KEY. The keys are
// read through WithKeySource, so the presets' standard variables, which other tools also read, need
// not be set.
//
//	MODELCALL_ANTHROPIC_MODEL=claude-haiku-5-5  MODELCALL_ANTHROPIC_ALIAS=claude-haiku-4-5
//	MODELCALL_OPENAI_MODEL=gpt-5.4-nano
//	MODELCALL_OPENROUTER_MODEL=anthropic/claude-haiku-5-5
//
// Each runs a call that must come back verified with the exact answer. An *_ALIAS variable adds a call
// to an undated alias that the service must report as a dated snapshot, verified through the preset's
// Resolves rule.
func TestPresets_LiveSmoke(t *testing.T) {
	for _, p := range []struct {
		name, keyVar string
		recipe       Recipe
		effort       string
	}{
		{"ANTHROPIC", "MODELCALL_ANTHROPIC_API_KEY", Anthropic(), "low"},
		{"OPENAI", "MODELCALL_OPENAI_API_KEY", OpenAI(), "low"},
		{"OPENROUTER", "OPENROUTER_API_KEY", OpenRouter(), ""},
	} {
		t.Run(p.recipe.Name, func(t *testing.T) {
			model := os.Getenv("MODELCALL_" + p.name + "_MODEL")
			if model == "" {
				t.Skip("set MODELCALL_" + p.name + "_MODEL to run this billed check")
			}
			key := os.Getenv(p.keyVar)
			if key == "" {
				t.Fatalf("%s is not set", p.keyVar)
			}
			a := New(p.recipe, 2*time.Minute, WithKeySource(func(name string) string {
				if name == p.recipe.KeyEnv {
					return key
				}
				return ""
			}))
			check := func(model, effort string, wantSnapshot bool) {
				t.Helper()
				res, err := modelcall.Invoke(context.Background(), a, modelcall.Call{
					Model: model, Effort: effort, Prompt: "Reply with exactly: PINEAPPLE-42",
				})
				t.Logf("%s: exit %d status %s served %q stderr %s", model, res.ExitCode, res.Identity.Status(), res.Identity.Served(), strings.TrimSpace(string(res.Stderr)))
				if err != nil || res.ExitCode != 0 {
					t.Fatalf("%s: err %v exit %d", model, err, res.ExitCode)
				}
				if !res.Identity.Verified() || res.Identity.Evidence() != modelcall.EvidenceProving {
					t.Errorf("%s: status %s evidence %s, want verified proving evidence", model, res.Identity.Status(), res.Identity.Evidence())
				}
				if wantSnapshot && res.Identity.Served() == model {
					t.Errorf("%s: the alias came back unresolved; the echo test no longer holds", model)
				}
				if !strings.Contains(string(res.Payload), "PINEAPPLE-42") {
					t.Errorf("%s: payload %q", model, res.Payload)
				}
				if !res.Usage.HasOutputTokens {
					t.Errorf("%s: no usage reported", model)
				}
			}
			check(model, p.effort, false)
			if alias := os.Getenv("MODELCALL_" + p.name + "_ALIAS"); alias != "" {
				check(alias, "", true)
			}
		})
	}
}
