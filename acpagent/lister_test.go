package acpagent

import (
	"context"
	"testing"

	"github.com/Tim-Butterfield/modelcall"
)

// The generic ACP adapter satisfies the optional modelcall.Lister capability.
func TestAdapter_ImplementsLister(t *testing.T) {
	var _ modelcall.Lister = (*Adapter)(nil)
}

func TestListModels_ReadsAdvertisedModels(t *testing.T) {
	for _, mode := range []string{"ok", "config"} {
		a := fakeAdapter("gemini-3.5-flash", `{"findings":[]}`, mode)
		models, err := a.ListModels(context.Background())
		if err != nil {
			t.Fatalf("%s: ListModels error: %v", mode, err)
		}
		if len(models) != 3 || models[0].Arg != "gemini-3.5-flash" || models[1].Arg != "gpt-5.6-sol" || models[2].Arg != "default" {
			t.Errorf("%s: ListModels = %+v", mode, models)
		}
	}
	cmd, kind := fakeAdapter("m", `{}`, "ok").DiscoveryMechanism()
	if cmd == "" || kind != "acp" {
		t.Errorf("DiscoveryMechanism = (%q, %q), want a non-empty command + kind \"acp\"", cmd, kind)
	}
}

func TestListModels_NoModelsAdvertised_IsAnError(t *testing.T) {
	a := fakeAdapter("", `{"findings":[]}`, "ok")
	if _, err := a.ListModels(context.Background()); err == nil {
		t.Error("a session advertising no selectable models must return an error")
	}
}
