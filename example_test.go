package modelcall_test

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/Tim-Butterfield/modelcall"
	"github.com/Tim-Butterfield/modelcall/modelcalltest"
)

// servedBy returns a scripted adapter whose executor reports, as proving evidence, that model served
// every call. A real adapter (shell, httpapi, acpagent) gathers the same evidence from the executor.
func servedBy(model string) modelcall.Adapter {
	return &modelcalltest.Adapter{
		AdapterName: "scripted",
		Respond: func(context.Context, modelcall.Call) (modelcalltest.Response, error) {
			return modelcalltest.Response{
				Stdout: []byte("hello"),
				Observation: modelcall.Observation{
					Evidence:   modelcall.EvidenceProving,
					Source:     "scripted usage envelope",
					Candidates: []modelcall.Candidate{{Model: model, Weight: 120}},
				},
			}, nil
		},
	}
}

// An exact request: proving evidence that the named model served the call verifies it.
func ExampleInvoke() {
	a := servedBy("claude-opus-4-8")
	res, err := modelcall.Invoke(context.Background(), a, modelcall.Call{
		Model:  "claude-opus-4-8", // MatchExact is the zero value
		Prompt: "Say hello.",
	})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Println(res.ExitCode, string(res.Stdout))
	fmt.Println(res.Identity.Status(), res.Identity.Evidence(), res.Identity.Served())
	// Output:
	// 0 hello
	// verified proving claude-opus-4-8
}

// A family alias: the executor resolves "opus" to a concrete model, and the caller's own Accept
// predicate says which served names satisfy the request.
func ExampleInvoke_selector() {
	a := servedBy("claude-opus-4-8")
	res, err := modelcall.Invoke(context.Background(), a, modelcall.Call{
		Model:  "opus",
		Match:  modelcall.MatchSelector,
		Accept: func(served string) bool { return strings.Contains(served, "opus") },
		Prompt: "Say hello.",
	})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Println(res.Identity.Requested(), "->", res.Identity.Served(), res.Identity.Status())

	// Without Accept, a selector records what served it and enforces nothing.
	res, _ = modelcall.Invoke(context.Background(), a, modelcall.Call{
		Model: "opus", Match: modelcall.MatchSelector, Prompt: "Say hello.",
	})
	fmt.Println(res.Identity.Served(), res.Identity.Status())
	// Output:
	// opus -> claude-opus-4-8 verified
	// claude-opus-4-8 observed
}

// Proving evidence that another model served an exact request fails the call with a *MismatchError.
// The Result is still fully populated, so the output and the judged identity can be recorded.
func ExampleMismatchError() {
	a := servedBy("claude-sonnet-5-5")
	res, err := modelcall.Invoke(context.Background(), a, modelcall.Call{
		Model:  "claude-haiku-4-5",
		Prompt: "Say hello.",
	})
	fmt.Println(errors.Is(err, modelcall.ErrMismatch))
	var me *modelcall.MismatchError
	if errors.As(err, &me) {
		fmt.Println(me.Identity.Requested(), "served by", me.Identity.Served())
	}
	fmt.Println(res.Identity.Status(), string(res.Stdout))
	// Output:
	// true
	// claude-haiku-4-5 served by claude-sonnet-5-5
	// mismatch hello
}
