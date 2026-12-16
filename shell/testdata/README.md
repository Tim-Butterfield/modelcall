# Recorded executor output

Each `real-*` directory holds the output of one real CLI run. The tests replay it offline, so no CLI,
network access or sign-in is needed. A test either parses the recorded `stdout.txt` directly, or runs
the recipe against a stand-in binary that prints the recording. For claude-code the stand-in prints
`stdout.txt` only. For copilot-cli and grok-cli it also prints `stderr.txt` and exits with
`exit-code.txt`. The stand-in is a shell script, so those tests are skipped on Windows.

- `notes.md` says how the output was captured. Most also give the CLI version and the date, and say
  what was removed.
- `argv.txt`, where present, is the command line that produced the recording. Some recordings
  predate the current recipe, so it can differ from what the recipe runs today.
- `expected-identity.json`, where present, is the request and the identity the recording should
  produce. `TestClaude_FixtureExpectations` checks each one.

Any session, request or message ids, working directories, account data or reasoning text in a
recording were removed before committing. Some recordings were also trimmed to fewer fields. Nothing
was added or rewritten.

Most other test responses, inline in the tests, are synthetic. A few are recorded real output, some
of it shortened, and a comment or test-case label beside each names the CLI version it came from: for
example the agy stream in
`TestAgy_StreamInputFixture` and
`TestAgyUsage`, the gemini and copilot ACP usage in `acpagent`'s tests, and the `grok models` listing
in `shell/discovery_test.go`.

## Replayed against a different request

Several tests replay a recording against a request other than the one that produced it, to check a
rule against real output. The "Replayed differently" column lists them. The files themselves are never
changed. The two claude-code refusal tests swap the envelope's `stop_reason` in a copy they make in
memory.

## claude-code

| Capture | What it records | Replayed by | Replayed differently |
|---|---|---|---|
| `claude/real-envelope-opus-4-8` | An envelope whose `modelUsage` names one model, `claude-opus-4-8[1m]`, from a call with no `--model`. It was trimmed to a few fields and has no `usage` or cost. | `TestClaude_EnvelopeCandidates`, `TestClaude_JudgedEndToEnd`, `TestClaude_FixtureExpectations`, `TestClaudeUsage` | Replayed for exact requests for `claude-opus-4-8` and `claude-opus-4-8[1m]`: both verify |
| `claude/real-envelope-usage-opus-5-5` | An envelope with full usage and cost, from claude 2.1.341, from a call with the default model. | `TestClaudeUsage`, `TestClaude_InvokeUsage`, `TestFinish_RecordedEnvelopes`, `TestClaude_RefusalIsAFailedCall`, `TestClaude_RefusalProbeDeep` | The two refusal tests request `claude-opus-5-5`, with `stop_reason` changed from `end_turn` to `refusal` in their copy |
| `claude/real-review-envelope-haiku-opus` | An envelope whose `modelUsage` names two models: a small haiku helper and the opus model that answered. | `TestClaude_JudgedEndToEnd`, `TestClaude_FixtureExpectations` | Replayed for the selector `opus` and for an exact `claude-opus-4-8[1m]`: the answering model dominates, so both verify |

## copilot-cli

| Capture | What it records | Replayed by | Replayed differently |
|---|---|---|---|
| `copilot/real-answer-auto` | `--model auto`, routed to `mai-code-2-flash`, from Copilot CLI 1.0.120. | `TestCopilot_RealAnswer`, `TestCopilotUsage` | Also replayed for an exact `gpt-5.4` request: reported evidence never fails a call |
| `copilot/real-error-unknown-model` | An unknown model refused before the prompt was sent, exit 1. | `TestCopilot_UnknownModel` | — |

## grok-cli

| Capture | What it records | Replayed by | Replayed differently |
|---|---|---|---|
| `grok/real-envelope-4-7-build` | A `grok-4.7` request, reported as served by `grok-4.7-build`, from grok 1.0.96. | `TestGrok_RealEnvelopeVerifies`, `TestGrok_SubstitutionIsAMismatch`, `TestGrok_EvidenceHookNeverStrengthens` | Replayed for a `grok-4.6` request: a mismatch, or, where the test declares the recipe's evidence below proving, only recorded. Also replayed with no model requested: `observed` |
| `grok/real-envelope-build-fast` | A `grok-4.7-build-fast` request, reported under the same name. | `TestGrok_SubstitutionIsAMismatch` | Replayed for a `grok-4.7` request: a different model, so a mismatch |
| `grok/real-cancelled-turn` | A turn that exited 0 with `stopReason` `cancelled` and partial text. | `TestGrok_CancelledTurnHasNoPayload`, `TestFinish_RecordedEnvelopes` | — |
| `grok/real-error-unknown-model` | A model id not in the catalog, exit 1. | `TestGrok_ErrorSignals` | — |
| `grok/real-error-content-refusal` | The service refused the prompt's content with HTTP 403. Transcribed from a terminal log. | `TestGrok_ErrorSignals` | — |
| `grok/real-cursor-envelope-4-7` | A `grok-4.7` request under a cursor.com sign-in, from grok 2.0.15. The reply names `grok-4.7` unchanged. | `TestGrok_CursorEnvelopeIsReported`, `TestGrokUsage_Fixtures`, `TestFinish_RecordedEnvelopes`, `TestGrok_EvidenceHookNeverStrengthens`, `TestGrok_HomeRemovalFailureIsReported` | Replayed for a `grok-4.6` request and with no model requested: still `reported` (or the weaker grade a test declares for the recipe), never a failure |
| `grok/real-cursor-envelope-4-7-high` | A request for the name `grok-4.7-high`, under a cursor.com sign-in. | `TestGrok_CursorEnvelopeIsReported` | The recipe now refuses that name before anything runs (`TestGrok_EffortSuffixedModelRefused`), so the recording is replayed as `grok-4.7` with `Effort` `high` |
| `grok/real-cursor-error-cannot-use-model` | `grok-4.7-build-fast` refused because the cursor.com sign-in does not offer it, exit 1. | `TestGrok_CursorCannotUseModel` | — |

`TestGrokUsage_Fixtures` also checks every grok recording that carries usage: its input and output
tokens must add up to the envelope's own `total_tokens`.

The [Grok identity case study](../../docs/grok-identity-case-study.md) explains how these grok
recordings shaped modelcall's identity rules.
