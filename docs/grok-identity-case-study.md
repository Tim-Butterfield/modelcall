# Case study: which Grok model answered?

modelcall records which model served each call, as the executor reports it, against what was
requested. A report is only worth as much as the channel it comes through: an executor that echoes
back the `--model` argument it was given has said nothing about the model that answered.

The grok CLI shows how much the channel matters. Its JSON output names the serving model in the same
field every time. Under one sign-in that name came from xAI's API and could prove which model served
the call. Under another, the same field named the requested model unchanged, which cannot be told
apart from the request repeated back. This page describes what was measured
and how it shaped modelcall's identity rules. Every recording mentioned here is in
[`shell/testdata/grok/`](../shell/testdata/grok/), indexed in
[`shell/testdata/README.md`](../shell/testdata/README.md). The tests named check each claim offline,
with `go test ./shell/`.

## 1. A serving name that differs from the request

With grok 1.0.96 signed in to a grok.com account, a request for `grok-4.7` came back with
`modelUsage` naming `grok-4.7-build`. Grok's debug log showed the CLI had sent `grok-4.7`, so the
`-build` name came from xAI's API, not from the argument.

That makes the field **proving** evidence: it can show a substitution. modelcall treats `-build` as
the serving form of the base id. A request for `grok-4.7` served by `grok-4.7-build` is `verified`.
The rule never merges two models a caller could request separately, because a `-build` name cannot
itself be requested.

- Recording: `real-envelope-4-7-build`
- Test: `TestGrok_RealEnvelopeVerifies`

## 2. A different model is still a mismatch

`grok-4.7-build-fast` is a separate model that a caller can request. Its recording came from a request
for that model. Replayed against a request for `grok-4.7`, it is a **mismatch**: `Invoke` returns a
`*MismatchError`, and the result keeps the answer, usage and identity so the caller can record what
happened. Only the exact `-build` serving form is folded into the base id; `-build-fast` keeps its
name.

- Recording: `real-envelope-build-fast`
- Test: `TestGrok_SubstitutionIsAMismatch`

This is a replay of a real response under a different request. No live call has been seen to
substitute one Grok model for another.

## 3. The same field, a weaker channel

With grok 2.0.15 signed in through cursor.com, calls go through Cursor-managed inference. A request
for `grok-4.7` came back with `modelUsage` naming `grok-4.7`, the requested id unchanged. That could be
the serving model, or the request repeated. Nothing in the output tells the two apart.

So the same field gets a weaker grade there: **reported**. A reported name is recorded but never fails
a call, even when it differs from the request. The recipe tells the two cases apart by the name's form:
a reply is proving only when every model that produced output has a `-build` segment in its name
(or, when no model reports any output, every model named does).

- Recording: `real-cursor-envelope-4-7`
- Tests: `TestGrok_CursorEnvelopeIsReported` replays the recording. `TestGrok_Evidence` checks the
  naming rule on constructed lists of names.

## 4. Exit status 0 is not an answer

grok can exit 0 after a cancelled turn, with partial text in its output. modelcall takes the text as
the answer only when the turn's `stopReason` is `end_turn`. For a cancelled turn the raw output is
kept, there is no answer, and the identity is still judged.

- Recording: `real-cancelled-turn`
- Test: `TestGrok_CancelledTurnHasNoPayload`

## 5. A model name that carries an effort

Under the cursor.com sign-in, grok accepted `grok-4.7-high` as a model name and reported `grok-4.7`.
The effort was folded into the name. The `grok-cli` recipe now refuses a name ending in an effort
level before anything runs, with a hint to pass the base id and the level as `Effort`. That keeps the
effort an explicit, recorded part of the request.

- Recording: `real-cursor-envelope-4-7-high`
- Tests: `TestGrok_EffortSuffixedModelRefused` shows the name refused before anything runs.
  `TestGrok_CursorEnvelopeIsReported` replays the recording as `grok-4.7` with `Effort` `high`.

## What it changed in modelcall

- **Evidence is graded per channel, not per executor.** One CLI field can be proving under one
  sign-in and only reported under another. The [README](../README.md#what-each-built-in-adapter-can-establish)
  records the grade for each adapter.
- **Only proving evidence fails a call.** A reported name is kept for the record and never blocks
  the answer.
- **Name rules never merge two requestable models.** Normalization folds only a serving form back
  into the id it was requested as.
- **A recipe can weaken its evidence, never strengthen it.** A recipe declared below proving keeps
  that grade even for a reply that would otherwise be proving
  (`TestGrok_EvidenceHookNeverStrengthens`).
- **Exit status 0 alone is not an answer.** Because grok can exit 0 after a cancelled turn, the
  `grok-cli` recipe takes the answer only from a turn whose `stopReason` is `end_turn`.
  `Result.FinishReason` records why the model stopped wherever the executor reports it; the README's
  finish-reason table lists those adapters.

## Limits

- Proving here means the name came back from xAI's API rather than from modelcall's own argument. It
  is still the provider's own report, not an independent check of the model.
- The measurements are from grok 1.0.96 and 2.0.15. A later version may behave differently. An opt-in,
  billed smoke test (`MODELCALL_GROK_MODEL`, see the README's Development section) re-checks the recipe
  against the installed grok.
