//go:build !unix

package acpagent

// ignoreTerm does nothing: there is no SIGTERM to ignore on this platform.
func ignoreTerm() {}

// spawnOrphanHoldingStdin does nothing on this platform; the test that needs it is Unix-only.
func spawnOrphanHoldingStdin() {}
