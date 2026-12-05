package httpapi

import (
	"strings"

	"github.com/Tim-Butterfield/modelcall"
)

// Recipes returns the built-in hosted-API recipes, freshly built on each call: "anthropic", "openai"
// and "openrouter". Any other server speaking the OpenAI chat-completions protocol is reached with a
// recipe from OpenAICompatible instead.
func Recipes() map[string]Recipe {
	return map[string]Recipe{
		"anthropic":  Anthropic(),
		"openai":     OpenAI(),
		"openrouter": OpenRouter(),
	}
}

// Anthropic returns the preset for Anthropic's Messages API: the key in ANTHROPIC_API_KEY (sent as
// x-api-key), a readiness probe that lists models, the response's model field as proving evidence,
// Call.Effort sent as {"output_config":{"effort":…}}, and max_tokens 16000, which the API requires.
//
// The model field is the service's report of the model that answered: a request for the undated alias
// claude-haiku-4-5 came back as claude-haiku-4-5-20251001, so the field is not an echo of the request.
// A request for an undated alias is therefore satisfied by a dated snapshot of it ("-YYYYMMDD"); a
// request for a snapshot is satisfied only by that snapshot. Current models have no dated ids and come
// back as requested.
//
// The key variable is ANTHROPIC_API_KEY, which Claude Code also reads; a caller that runs both may
// supply the key from another variable or a secret store through Adapter.Getenv.
func Anthropic() Recipe {
	return Recipe{
		Name: "anthropic", Title: "Anthropic",
		Protocol: ProtocolAnthropicMessages,
		Evidence: modelcall.EvidenceProving,
		Source:   "anthropic response.model",
		Resolves: datedSuffix(isCompactDate),
		Egress:   modelcall.Egress{Destination: "Anthropic"},
		BaseURL:  "https://api.anthropic.com/v1", KeyEnv: "ANTHROPIC_API_KEY",
		ProbePath:   "/models",
		EffortParam: "output_config.effort",
		Fields:      map[string]any{"max_tokens": 16000},
	}
}

// OpenAI returns the preset for OpenAI's chat-completions API: the key in OPENAI_API_KEY, a readiness
// probe that lists models, the response's model field as proving evidence, and Call.Effort sent as
// reasoning_effort.
//
// The model field is the service's report of the model that answered: a request for the undated alias
// gpt-5.4-nano came back as gpt-5.4-nano-2026-03-17, so the field is not an echo of the request. A
// request for an undated alias is therefore satisfied by a dated snapshot of it ("-YYYY-MM-DD"); a
// request for a snapshot is satisfied only by that snapshot. A router alias such as chat-latest comes
// back under its own name, so the field cannot say which model served it.
//
// The key variable is OPENAI_API_KEY, which other OpenAI tools also read; a caller may supply the key
// from another variable or a secret store through Adapter.Getenv.
func OpenAI() Recipe {
	return Recipe{
		Name: "openai", Title: "OpenAI",
		Evidence: modelcall.EvidenceProving,
		Source:   "openai response.model",
		Resolves: datedSuffix(isDashedDate),
		Egress:   modelcall.Egress{Destination: "OpenAI"},
		BaseURL:  "https://api.openai.com/v1", KeyEnv: "OPENAI_API_KEY",
		ProbePath:   "/models",
		EffortParam: "reasoning_effort",
	}
}

// datedSuffix returns a Resolves rule: served is requested followed by "-" and a date isDate accepts.
func datedSuffix(isDate func(string) bool) func(requested, served string) bool {
	return func(requested, served string) bool {
		rest, ok := strings.CutPrefix(strings.ToLower(served), strings.ToLower(requested)+"-")
		return ok && isDate(rest)
	}
}

// isCompactDate reports whether s is a YYYYMMDD date, Anthropic's snapshot suffix.
func isCompactDate(s string) bool { return len(s) == 8 && allDigits(s) }

// isDashedDate reports whether s is a YYYY-MM-DD date, OpenAI's snapshot suffix.
func isDashedDate(s string) bool {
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

// openRouterSpelling is OpenRouter's Resolves rule: OpenRouter accepts a version written with dashes
// and reports its own dotted spelling (anthropic/claude-haiku-5-5 came back as
// anthropic/claude-haiku-5.5), so the two names match when they differ only in "." or "-" between
// digits.
func openRouterSpelling(requested, served string) bool {
	return versionDots(requested) == versionDots(served)
}

// versionDots lower-cases s and writes every "-" between two digits as ".".
func versionDots(s string) string {
	b := []byte(strings.ToLower(s))
	for i := 1; i+1 < len(b); i++ {
		if b[i] == '-' && isDigit(b[i-1]) && isDigit(b[i+1]) {
			b[i] = '.'
		}
	}
	return string(b)
}

func isDigit(c byte) bool { return c >= '0' && c <= '9' }

// OpenRouter returns the OpenRouter preset: the key in OPENROUTER_API_KEY, a readiness probe at /key,
// the response's model field treated as proving evidence, a request that OpenRouter route only to
// providers that do not collect prompts, Call.Effort sent as {"reasoning":{"effort":…}}, and the
// library's default app attribution (see Attribution).
func OpenRouter() Recipe {
	return Recipe{
		Name: "openrouter", Title: "OpenRouter",
		// The response's `model` field is OpenRouter's report of the model that answered: a request
		// for a router (`openrouter/free`, `openrouter/auto`) came back naming the model it routed
		// to, so the field is not an echo of the request. A version written with dashes matches
		// OpenRouter's dotted spelling of it; a dated slug or a `:variant` suffix stays a difference
		// under an exact match, and callers that accept such variants use a selector.
		Evidence: modelcall.EvidenceProving,
		Source:   "openrouter response.model",
		Resolves: openRouterSpelling,
		Egress: modelcall.Egress{
			Destination: "OpenRouter",
			Note:        "a gateway: OpenRouter forwards content to the upstream provider hosting the requested model; the request asks it to use only providers that do not retain or train on prompts",
		},
		BaseURL:     "https://openrouter.ai/api/v1",
		KeyEnv:      "OPENROUTER_API_KEY",
		ProbePath:   "/key",
		EffortParam: "reasoning.effort",
		Fields: map[string]any{
			// Route only to providers that do not store or train on prompts. Many free models
			// are refused under this policy.
			"provider": map[string]any{"data_collection": "deny"},
		},
		Attribution: Attribution{
			Referer: "https://github.com/Tim-Butterfield/modelcall",
			Title:   "modelcall",
		},
	}
}

// OpenAICompatible returns a recipe for any server that speaks the OpenAI chat-completions protocol
// at baseURL (for example a local Ollama or LM Studio server at http://127.0.0.1:11434/v1).
//
// The response's model field is recorded as reported evidence, not proving: such a server echoes the
// model it loaded, and no particular server has been shown to name the model that actually answered.
// The readiness probe lists models at /models. KeyEnv is empty, so the recipe is keyless, which the
// adapter allows only for a loopback baseURL (127.0.0.1, ::1, localhost); set KeyEnv on the returned
// recipe for a server that needs a key. Egress is local for a loopback baseURL and unknown otherwise;
// set it on the returned recipe when the destination is known. The recipe carries no attribution and
// no extra request fields. EffortParam is empty because the protocol defines no common effort field,
// so a call with an Effort is refused before sending; set EffortParam on the returned recipe (for
// example "reasoning_effort") for a server known to take one.
func OpenAICompatible(name, baseURL string) Recipe {
	baseURL = strings.TrimRight(strings.TrimSpace(baseURL), "/")
	r := Recipe{
		Name: name, Title: name,
		Evidence:  modelcall.EvidenceReported,
		Source:    name + " response.model",
		BaseURL:   baseURL,
		ProbePath: "/models",
	}
	if isLoopback(baseURL) {
		r.Egress = modelcall.Egress{Local: true, Destination: "this machine",
			Note: "the local server may itself forward a call to a remote service (for example an Ollama cloud model)"}
	}
	return r
}
