package clihint

import (
	"strings"
	"testing"
)

// Availability refusals are classified from providers' own wording into three signals an orchestrator
// treats differently: a used-up quota (another executor, or wait for the reset), a short-term rate limit
// (wait briefly or use another executor) and provider capacity (another executor now).
func TestAvailability_ClassifiedFromWhatProvidersActuallySay(t *testing.T) {
	for _, tc := range []struct {
		name, stderr string
		want         Signal
	}{
		{"claude usage window", "Claude usage limit reached. Your limit will reset at 3:00 PM.", QuotaExhausted},
		{"codex usage limit", "You've hit your usage limit. Upgrade to Pro or try again in 2 days.", QuotaExhausted},
		{"quota wording", "You have exceeded your current quota, please check your plan and billing details.", QuotaExhausted},
		{"credits", "You are out of credits. Add credits to continue.", QuotaExhausted},
		{"payment required", "request failed with status code 402", QuotaExhausted},
		{"anthropic api error type", `{"type":"error","error":{"type":"rate_limit_error","message":"Number of requests has exceeded your rate limit"}}`, RateLimited},
		{"openai 429", "Error: 429 Too Many Requests", RateLimited},
		{"http status form", "request failed with status code 429", RateLimited},
		{"retry-after", "rate limit exceeded, retry after 60s", RateLimited},
		{"anthropic overloaded", `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`, Overloaded},
		{"gemini overloaded", "The model is overloaded. Please try again later.", Overloaded},
		{"http 503", "request failed with status code 503", Overloaded},
		{"HTTP status line 503", "Error: HTTP 503 Service Unavailable", Overloaded},
		{"claude API Error 529", "API Error: 529 upstream failure", Overloaded},
		{"HTTP status line 429", "Error: HTTP 429", RateLimited},
		{"HTTP/1.1 402", "HTTP/1.1 402 Payment Required", QuotaExhausted},
		{"httpapi type rendering", `anthropic: HTTP 500: Overloaded (type "overloaded_error")`, Overloaded},
		{"agy quota", "Individual quota reached.", QuotaExhausted},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := ForFailure(Failure{Stderr: tc.stderr, ExitCode: 1}); got != tc.want {
				t.Errorf("signal = %q, want %q\n  from: %s", got, tc.want, tc.stderr)
			}
		})
	}
}

// claude-code reports the upstream HTTP status in `api_error_status`. Workspace text cannot plant a
// status the provider set, so it is matched structurally.
func TestAvailability_FromTheStructuredEnvelope(t *testing.T) {
	for status, want := range map[string]Signal{"429": RateLimited, "529": Overloaded, "402": QuotaExhausted} {
		env := `{"is_error":true,"api_error_status":` + status + `,"result":"upstream request failed","type":"result"}`
		if got := ForFailure(Failure{Stdout: env, ExitCode: 1}); got != want {
			t.Errorf("status %s: signal = %q, want %q", status, got, want)
		}
	}
	// A successful envelope carries api_error_status: null and classifies as nothing.
	ok := `{"is_error":false,"api_error_status":null,"result":"{\"findings\":[]}","type":"result"}`
	if got := ForFailure(Failure{Stdout: ok, ExitCode: 0}); got != "" {
		t.Errorf("a successful envelope classified as %q", got)
	}
}

// Each CLI reports a structured status: codex in an `ERROR: {...,"status":N}` envelope and gemini as
// `code: N` in its error object. The fixtures are observed wire shapes with the status set to 429.
func TestAvailability_FromEachCLIsOwnStructuredStatus(t *testing.T) {
	for _, tc := range []struct{ name, stderr, stdout string }{
		{
			name:   "codex ERROR envelope on stderr",
			stderr: `ERROR: {"type":"error","status":429,"error":{"type":"rate_limit_error","message":"Rate limit reached for this account."}}`,
		},
		{
			name:   "gemini error object in its node dump",
			stderr: "    at retryWithBackoff (file:///…/chunk.js:307231:31)\nAn unexpected critical error occurred:[object Object] {\n  code: 429\n}",
		},
		{
			name:   "claude api_error_status in its json envelope",
			stdout: `{"is_error":true,"terminal_reason":"api_error","api_error_status":429,"result":"upstream request failed","type":"result"}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := ForFailure(Failure{Stderr: tc.stderr, Stdout: tc.stdout, ExitCode: 1}); got != RateLimited {
				t.Errorf("signal = %q, want %q — the provider reported the status itself", got, RateLimited)
			}
		})
	}
	// A 429 whose message says the quota is used up is a quota, not a passing rate limit.
	gemini := "[GoogleGenerativeAI Error]: 429 Too Many Requests: Quota exceeded for metric generate_content_requests_per_day"
	if got := ForFailure(Failure{Stderr: gemini, ExitCode: 1}); got != QuotaExhausted {
		t.Errorf("a 429 quota refusal classified as %q, want %q", got, QuotaExhausted)
	}
}

// grok-cli exits 1 with xAI's capacity refusal on stderr, which carries the gRPC status
// `resource_exhausted` that Google's CLIs use for a quota. The capacity wording outranks the status.
func TestAvailability_GrokHighLoadResourceExhausted(t *testing.T) {
	for _, tc := range []struct {
		name, stderr string
		want         Signal
	}{
		{"grok-cli observed stderr", "Error: High Load: [resource_exhausted] Error", Overloaded},
		{"high load alone", "Error: High Load", Overloaded},
		{"grpc status alone", "request failed: [resource_exhausted]", QuotaExhausted},
		// With a 429 or a rate-limit message, the status is not taken as a used-up quota.
		{"google status form with 429", `{"status":"RESOURCE_EXHAUSTED","error_code":429}`, RateLimited},
		{"resource_exhausted rate limit", "Error: 429 RESOURCE_EXHAUSTED: rate limit exceeded, retry after 1s", RateLimited},
		{"resource_exhausted with quota wording", "RESOURCE_EXHAUSTED: Quota exceeded for this project", QuotaExhausted},
		// Google reports its per-minute rate limits as a quota; that is a rate limit, a daily one is not.
		{"google per-minute quota", "429 Quota exceeded for quota metric 'Generate Content API requests per minute' and limit 'GenerateContent request limit per minute for a region'", RateLimited},
		{"google per-minute with reason", `{"code":429,"status":"RESOURCE_EXHAUSTED","message":"Quota exceeded for metric generate_content_requests_per_minute","reason":"RATE_LIMIT_EXCEEDED"}`, RateLimited},
		{"google per-day quota", "429 Quota exceeded for metric generate_content_requests_per_day", QuotaExhausted},
		{"gemini free-tier per-minute quotaId with billing advice",
			`{"error":{"code":429,"message":"You exceeded your current quota, please check your plan and billing details. * Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 10","status":"RESOURCE_EXHAUSTED","details":[{"@type":"type.googleapis.com/google.rpc.QuotaFailure","violations":[{"quotaMetric":"generativelanguage.googleapis.com/generate_content_free_tier_requests","quotaId":"GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]},{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"39s"}]}}`,
			RateLimited},
		{"gemini per-day quotaId", `{"error":{"code":429,"message":"Quota exceeded for metric: x","status":"RESOURCE_EXHAUSTED","details":[{"violations":[{"quotaId":"GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}}`, QuotaExhausted},
		// Claude's exhausted credit and subscription windows.
		{"claude credit balance", "Credit balance is too low", QuotaExhausted},
		{"claude weekly limit with 429", `{"is_error":true,"api_error_status":429,"result":"You've hit your weekly limit · resets Mon 9am"}`, QuotaExhausted},
		{"claude session limit", "You've hit your session limit · resets 3pm", QuotaExhausted},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := ForFailure(Failure{Stderr: tc.stderr, ExitCode: 1, Adapter: "grok-cli"}); got != tc.want {
				t.Errorf("signal = %q, want %q\n  from: %s", got, tc.want, tc.stderr)
			}
		})
	}
	// The words without the error prefix, or the status spelled as prose, are not a refusal.
	for _, text := range []string{
		"the service stays responsive under high load",
		"High load on the database is expected during the nightly batch.",
		"the pool's resources were exhausted by the test",
	} {
		if got := ForFailure(Failure{Stderr: text, ExitCode: 1, Adapter: "grok-cli"}); got != "" {
			t.Errorf("classified prose as %q:\n  %s", got, text)
		}
	}
}

// The matchers do not fire on text that merely discusses limits, statuses or context size. Reviewed
// source can reach them when echo subtraction is imperfect, and matching those words would misreport a
// real failure.
func TestAvailability_DoesNotFireOnOurOwnVocabulary(t *testing.T) {
	for _, text := range []string{
		"// QuotaExhausted — the provider refused because a usage window, plan quota or credit is used up.",
		"the rate limit signal is classified from captured output, never predicted in advance",
		"see docs/adapters.md for how a rate limit is surfaced to the caller",
		"const maxRetries = 429 // arbitrary",
		"line 429: unexpected token",
		"line 503: unexpected token",
		"quota accounting is deliberately absent from this repo",
		"the overloaded constructor takes two arguments",
		"keep the prompt short; a prompt that is too long gets truncated",
		"the maximum context length depends on the model",
		// Error identifiers named in prose or comments, not carried by an error object.
		"// OpenAI's context_length_exceeded code means the prompt is too big",
		"// Anthropic's overloaded_error and 529 are capacity refusals",
		"retry on a rate_limit_error after a short wait",
		"If the server is overloaded, retry later.",
		"when the model is overloaded the CLI prints a hint",
		"// HTTP 429 or the provider rate-limit error",
		"Retry HTTP 503 responses later.",
		`The error type is "rate_limit_error".`,
		`a "context_length_exceeded" code means the prompt is too big`,
		"If the prompt is too long, trim it.",
		"You're approaching your weekly limit.",
		"Watch your credit balance in the console.",
		// A window description with no refusal is not a rate limit.
		"| `rate_limited` | a short-term request or token rate limit (an HTTP 429, a `rate_limit_error`, or a quota named per minute or per second, as Google reports its rate limits) | wait briefly, or fall back |",
		"// a quota counted per minute resets quickly",
	} {
		if got := ForFailure(Failure{Stderr: text, ExitCode: 1}); got != "" {
			t.Errorf("classified our own prose as %q:\n  %s", got, text)
		}
	}
}

// A prompt longer than the context window, in each provider's wording.
func TestContextTooLong(t *testing.T) {
	for _, text := range []string{
		`{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 215000 tokens > 200000 maximum"}}`,
		`{"error":{"message":"This model's maximum context length is 128000 tokens. However, your messages resulted in 150000 tokens.","type":"invalid_request_error","code":"context_length_exceeded"}}`,
		"The input token count (1234567) exceeds the maximum number of tokens allowed (1048576).",
		"Prompt is too long", // claude-code print mode, with no counts
	} {
		if got := ForFailure(Failure{Stderr: text, ExitCode: 1}); got != ContextTooLong {
			t.Errorf("signal = %q, want %q\n  from: %s", got, ContextTooLong, text)
		}
	}
	// The same message in claude-code's error envelope on stdout.
	env := `{"type":"result","is_error":true,"api_error_status":400,"result":"Prompt is too long"}`
	if got := ForFailure(Failure{Stdout: env, ExitCode: 1}); got != ContextTooLong {
		t.Errorf("envelope: signal = %q, want %q", got, ContextTooLong)
	}
}

// TestAvailability_OutranksTheOtherSignals: a provider that is refusing to serve makes every other
// classification moot, and acting on one of them sends the user to debug a fault that is not there.
// The measured case for this is codex, which prints its whole prompt to stderr — so a refusal arrives
// mixed with whatever vocabulary the reviewed source happens to contain.
func TestAvailability_OutranksTheOtherSignals(t *testing.T) {
	mixed := strings.Join([]string{
		"warning: a new version is available, please update",
		"error: quota exceeded for this billing period",
	}, "\n")
	if got := ForFailure(Failure{Stderr: mixed, ExitCode: 1}); got != QuotaExhausted {
		t.Errorf("signal = %q, want %q — quota must win", got, QuotaExhausted)
	}
	all := Classify(mixed, "")
	if len(all) < 2 || all[0] != QuotaExhausted {
		t.Errorf("Classify = %v, want quota first with the update nudge still recorded", all)
	}
	// Capacity outranks quota, and quota outranks a rate limit.
	if got := First("Error: High Load\nrate limit exceeded, retry after 5s\nquota exceeded", ""); got != Overloaded {
		t.Errorf("First = %q, want %q", got, Overloaded)
	}
	if got := First("rate limit exceeded, retry after 5s\nquota exceeded", ""); got != QuotaExhausted {
		t.Errorf("First = %q, want %q", got, QuotaExhausted)
	}
}

// Stronger ranks a signal derived elsewhere (an HTTP status) against the text's by the same precedence.
func TestStronger(t *testing.T) {
	for _, tc := range []struct{ a, b, want Signal }{
		{QuotaExhausted, Overloaded, Overloaded},
		{QuotaExhausted, RateLimited, QuotaExhausted},
		{ContextTooLong, RateLimited, RateLimited},
		{ContentRefused, LoginRequired, ContentRefused},
		{"", LoginRequired, LoginRequired},
		{UpdatePrompt, "", UpdatePrompt},
		{Timeout, ModelInvalid, ModelInvalid},
		{"", "", ""},
	} {
		if got := Stronger(tc.a, tc.b); got != tc.want {
			t.Errorf("Stronger(%q, %q) = %q, want %q", tc.a, tc.b, got, tc.want)
		}
		if got := Stronger(tc.b, tc.a); got != tc.want {
			t.Errorf("Stronger(%q, %q) = %q, want %q", tc.b, tc.a, got, tc.want)
		}
	}
}

// agy-cli reports a failed turn in its stream-json result event; that event's error is the CLI's own.
func TestAgyResultError(t *testing.T) {
	quota := `{"event":"step_update","step_update":{"text_delta":"quota exceeded in the model's prose"}}
{"event":"result","result":{"conversation_id":"c","status":"ERROR","response":"","error":"Individual quota reached.","num_turns":1,"finished_reason":"error"}}`
	if got := ForFailure(Failure{Stdout: quota, ExitCode: 1, Adapter: "agy-cli"}); got != QuotaExhausted {
		t.Errorf("agy quota result: signal = %q, want %q", got, QuotaExhausted)
	}
	// A successful result, and model text in step updates, are never scanned.
	ok := `{"event":"step_update","step_update":{"text_delta":"Error: High Load"}}
{"event":"result","result":{"status":"SUCCESS","response":"Error: High Load"}}`
	if got := ForFailure(Failure{Stdout: ok, ExitCode: 1, Adapter: "agy-cli"}); got != "" {
		t.Errorf("agy success result classified as %q", got)
	}
}
