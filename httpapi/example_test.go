package httpapi_test

import (
	"context"
	"fmt"
	"time"

	"github.com/Tim-Butterfield/modelcall"
	"github.com/Tim-Butterfield/modelcall/httpapi"
)

// A local OpenAI-compatible server (Ollama, LM Studio, vLLM, llama.cpp) needs no key when it listens on
// a loopback address. Its response's model field is recorded as a report, never as proof.
func ExampleOpenAICompatible() {
	a := httpapi.New(httpapi.OpenAICompatible("local", "http://127.0.0.1:11434/v1"), 2*time.Minute)
	res, err := modelcall.Invoke(context.Background(), a, modelcall.Call{
		Model:  "llama3.2",
		Prompt: "Say hello.",
	})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	if res.ExitCode != 0 {
		fmt.Printf("exit %d: %s\n", res.ExitCode, res.Stderr)
		return
	}
	fmt.Println(string(res.Payload), res.Identity.Status())
}

// The Anthropic preset reads ANTHROPIC_API_KEY by default. An application that keeps its key under
// another name sets KeyEnv on the recipe; one that keeps it elsewhere, such as a secret store, supplies
// it with WithKeySource. A request for an undated alias is satisfied by the dated snapshot the service
// reports for it.
func ExampleWithKeySource() {
	r := httpapi.Anthropic()
	r.KeyEnv = "MYAPP_ANTHROPIC_KEY" // read this variable instead
	a := httpapi.New(r, 2*time.Minute)

	// Or supply the key from anywhere; the function is called with r.KeyEnv on every call.
	b := httpapi.New(httpapi.Anthropic(), 2*time.Minute, httpapi.WithKeySource(func(string) string {
		return lookupSecret("anthropic")
	}))

	res, err := modelcall.Invoke(context.Background(), b, modelcall.Call{
		Model: "claude-haiku-4-5", Effort: "low", Prompt: "Say hello.",
	})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Println(res.Identity.Status(), res.Identity.Served()) // e.g. verified claude-haiku-4-5-20251001
	_ = a
}

// lookupSecret stands in for an application's secret store.
func lookupSecret(string) string { return "" }

// The OpenRouter preset reads OPENROUTER_API_KEY and sends the library's default app attribution.
// An application replaces it with its own, or sends none.
func ExampleWithAttribution() {
	a := httpapi.New(httpapi.OpenRouter(), 0,
		httpapi.WithAttribution(httpapi.Attribution{Referer: "https://example.com/myapp", Title: "myapp"}),
		httpapi.WithUserAgent("myapp/1.0"),
	)
	quiet := httpapi.New(httpapi.OpenRouter(), 0, httpapi.WithoutAttribution())
	_, _ = a, quiet
}
