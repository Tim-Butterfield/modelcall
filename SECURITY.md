# Security policy

## Supported versions

modelcall is pre-1.0. Security fixes are made on the latest release only; upgrade to it before
reporting.

## Reporting a vulnerability

Report a vulnerability privately through GitHub: on the repository's **Security** tab, choose
**Report a vulnerability**. Please do not open a public issue, pull request or discussion for it.

Include the affected version, the adapter involved (`shell` recipe, `httpapi`, `acpagent`), and a
minimal reproduction. You can expect an acknowledgement within a week.

## Scope

In scope: a way to make modelcall break a guarantee it documents as **enforced** (see "Authority
boundaries" in the [README](README.md)), for example

- an API key sent over plain HTTP to a non-loopback address, leaked into a result, error or debug
  output, or sent on a redirect to another host or to a destination the request could not have been
  sent to directly;
- a call run in the caller's working directory when no `WorkDir` was given;
- a prompt exposed in argv by a built-in recipe, or a `devin-cli` prompt file readable by another user
  (on Windows, beyond what the user's temporary directory allows) or left behind after the call
  without a report in `Result.Stderr`;
- a proven model mismatch reported as verified.

Out of scope: anything the README lists as requested from the executor or dependent on outside
configuration. modelcall does not sandbox the process it starts, so a provider CLI or agent that
ignores its own read-only, plan or allowlist mode is a problem to report to that CLI's maintainers.
