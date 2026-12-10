//go:build !unix

package acpagent

// ignoreTerm does nothing: there is no SIGTERM to ignore on this platform.
func ignoreTerm() {}

// termGrace is false: the agent is killed at the deadline with no grace period, so a reply it sends
// after the deadline never arrives.
const termGrace = false

// spawnOrphanHoldingStdin does nothing on this platform; the test that needs it is Unix-only.
func spawnOrphanHoldingStdin() {}
