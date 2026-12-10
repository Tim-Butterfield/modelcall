package clihint

import "testing"

// ForFailure is the one derivation behind both the human hint and the recorded signal: a text match
// wins, a watchdog kill with no match is a timeout, and anything else is unclassified.
func TestForFailure(t *testing.T) {
	const deadline = -1 // marks a case whose adapter deadline fired (ExitCode 124, TimedOut)
	cases := []struct {
		name           string
		stderr, stdout string
		exit           int
		want           Signal
	}{
		{"text match beats timeout", "Error: not logged in\n", "", deadline, LoginRequired},
		{"bare timeout", "", "", deadline, Timeout},
		{"timeout with unrelated noise", "connection reset\n", "", deadline, Timeout},
		{"a CLI's own exit 124 is not a timeout", "", "", 124, ""},
		{"non-timeout, no signal", "segmentation fault\n", "", 139, ""},
		{"folder trust", "please run with --skip-git-repo-check\n", "", 1, FolderTrust},
		{"model invalid", "unknown model \"gpt-9\"\n", "", 1, ModelInvalid},
		{"clean exit, nothing", "", "", 0, ""},
		// grok-cli's {"type":"error","message":…} envelope on stdout is read even with empty stderr.
		{"type:error envelope", "", `{"type":"error","message":"Couldn't set model 'grok-4': Invalid params: \"unknown model id\"."}`, 1, ModelInvalid},
		// grok 2.0 under a cursor.com sign-in, for an id that sign-in does not offer.
		{"type:error envelope, cannot use this model", "", `{"type":"error","message":"Couldn't create session: Invalid params: \"Cannot use this model: grok-4.7-build-fast. Available models: default, grok-4.7-low\""}`, 1, ModelInvalid},
		{"cannot use this model on stderr", "Error: Couldn't create session: Invalid params: \"Cannot use this model: grok-4.7-build-fast. Available models: default\"\n", "", 1, ModelInvalid},
		{"prose without an id is not a refusal", "I cannot use this model.\n", "", 1, ""},
		{"prose with a colon is not a refusal", "I cannot use this model: sorry\n", "", 1, ""},
		{"no model list is not a refusal", "Cannot use this model: grok-4.7-build-fast\n", "", 1, ""},
		{"type:error envelope, quota", "", `{"type":"error","message":"Usage limit reached; try again in 3 hours"}`, 1, QuotaExhausted},
		{"non-error type ignored", "", `{"type":"result","message":"unknown model mentioned in an answer"}`, 1, ""},
		// copilot-cli's JSON-lines stream: only session.error events are read, never the answer text.
		{"event stream session.error", "", "{\"type\":\"session.start\",\"data\":{}}\n{\"type\":\"session.error\",\"data\":{\"message\":\"Execution failed: Model \\\"x-9\\\" is not available.\"}}\n{\"type\":\"result\",\"exitCode\":1}", 1, ModelInvalid},
		{"event stream answer ignored", "", "{\"type\":\"assistant.message\",\"data\":{\"content\":\"please log in to see unknown model\"}}\n{\"type\":\"result\",\"exitCode\":1}", 1, ""},
		// xAI's service-side content refusal, with its HTTP 403, is not a login problem.
		{"content refusal", "Error: Internal error: {\n  \"message\": \"API error (status 403 Forbidden): permission-denied: I'm sorry, I can't help with that request.\",\n  \"http_status\": 403\n}\n", "", 1, ContentRefused},
		{"content refusal, curly apostrophes", "permission-denied: I’m sorry, I can’t help with that request.\n", "", 1, ContentRefused},
		{"model prose apology is not a refusal", "I'm sorry, I can't help with that request.\n", "", 1, ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f := Failure{Stderr: tc.stderr, Stdout: tc.stdout, ExitCode: tc.exit}
			if tc.exit == deadline {
				f.ExitCode, f.TimedOut = 124, true
			}
			got := ForFailure(f)
			if got != tc.want {
				t.Errorf("ForFailure = %q, want %q", got, tc.want)
			}
		})
	}
}

// A prompt echoed to stderr is not evidence. codex echoes the prompt, and a prompt that embeds source
// mentioning "trusted" would otherwise classify an unsupported-model failure as folder trust. The
// fixture is a large echo with the adapter's real error at the end.
func TestForFailure_TheEchoedPromptIsNotEvidence(t *testing.T) {
	prompt := `You are a reviewer. Review the artifact(s) below.

	// TrustedRoots are the OUT-OF-BAND trusted roots of a surface whose caller is NOT a
	// human: the ACP surface's --root directories, established before any request arrived.
	trust, err := scope.New(req.TrustedRoots...)
	// do you trust this folder? is a question the CLI asks, not us`

	stderr := "OpenAI Codex v0.147.0\n--------\nmodel: gpt-5-codex\n--------\nuser\n" + prompt +
		"\n\nERROR: {\"type\":\"error\",\"error\":{\"message\":\"The 'gpt-5-codex' model is not supported on your account.\"}}\n"

	// Without the prompt the echo still misleads, so the test keeps covering the case if the matchers
	// change.
	if got := ForFailure(Failure{Stderr: stderr, ExitCode: 1}); got != FolderTrust {
		t.Fatalf("precondition: unsubtracted classification = %q, want %q (the echo should still mislead)", got, FolderTrust)
	}
	// With it, the adapter's own error is what gets classified.
	if got := ForFailure(Failure{Stderr: stderr, Prompt: prompt, ExitCode: 1}); got != ModelInvalid {
		t.Errorf("ForFailure with the prompt subtracted = %q, want %q — the real error is the only evidence left", got, ModelInvalid)
	}
}

// TestForFailure_EchoSubtractionKeepsTheAdaptersOwnLines: subtraction must not swallow a genuine
// signal that merely resembles the prompt's neighbourhood. Only exact (trimmed) lines go.
func TestForFailure_EchoSubtractionKeepsTheAdaptersOwnLines(t *testing.T) {
	prompt := "review this\nnot logged in is a phrase in the reviewed source\n"
	stderr := "review this\nError: you are not signed in\n"
	if got := ForFailure(Failure{Stderr: stderr, Prompt: prompt, ExitCode: 1}); got != LoginRequired {
		t.Errorf("ForFailure = %q, want %q — the adapter's own line was dropped along with the echo", got, LoginRequired)
	}
}

// The envelope is parsed before the echo is removed: a prompt with a lone brace line must not break a
// multi-line JSON envelope, and a prompt echoed inside the envelope's message is still removed.
func TestForFailure_EnvelopeAndEcho(t *testing.T) {
	braced := "Review:\n{\n  \"a\": 1\n}"
	envelope := "{\n  \"is_error\": true,\n  \"result\": \"authentication required\"\n}\n"
	if got := ForFailure(Failure{Stdout: envelope, Prompt: braced, ExitCode: 1}); got != LoginRequired {
		t.Errorf("multi-line envelope with a braced prompt = %q, want %q", got, LoginRequired)
	}
	echoed := `{"is_error":true,"result":"Request failed for prompt:\nYou are not signed in"}`
	if got := ForFailure(Failure{Stdout: echoed, Prompt: "You are not signed in", ExitCode: 1}); got != "" {
		t.Errorf("prompt echoed inside the envelope = %q, want no signal", got)
	}
}

// TestForFailure_NoPromptIsUnchanged: a version probe sends nothing, so nothing is subtracted.
func TestForFailure_NoPromptIsUnchanged(t *testing.T) {
	if got := ForFailure(Failure{Stderr: "Error: not logged in\n", ExitCode: 1}); got != LoginRequired {
		t.Errorf("ForFailure = %q, want %q", got, LoginRequired)
	}
}

// TestTimeoutSignalIsCodeShaped keeps the persisted vocabulary machine-readable.
func TestTimeoutSignalIsCodeShaped(t *testing.T) {
	for _, s := range []Signal{FolderTrust, LoginRequired, ModelInvalid, UpdatePrompt, QuotaExhausted, RateLimited, Overloaded, ContextTooLong, ContentRefused, Timeout} {
		for _, r := range string(s) {
			if !(r >= 'a' && r <= 'z') && r != '_' {
				t.Errorf("Signal %q is not code-shaped", s)
				break
			}
		}
	}
}
