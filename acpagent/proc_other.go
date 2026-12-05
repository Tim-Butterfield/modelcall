//go:build !unix && !windows

package acpagent

import (
	"os"
	"syscall"
)

// sysProcAttr requests no process group: this platform has none to request.
func sysProcAttr() *syscall.SysProcAttr { return nil }

// killProcessGroup terminates the child process only; this platform has no process groups.
func killProcessGroup(p *os.Process) error {
	if p == nil {
		return nil
	}
	return p.Kill()
}

// forceKillProcessGroup is killProcessGroup.
func forceKillProcessGroup(p *os.Process) error { return killProcessGroup(p) }
