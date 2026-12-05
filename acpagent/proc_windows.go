//go:build windows

package acpagent

import (
	"os"
	"syscall"
)

// createNewProcessGroup (CREATE_NEW_PROCESS_GROUP) puts the child in its own console process group,
// detached from this process's console control events.
const createNewProcessGroup = 0x00000200

func sysProcAttr() *syscall.SysProcAttr {
	return &syscall.SysProcAttr{CreationFlags: createNewProcessGroup}
}

// killProcessGroup terminates the child process only: on Windows, Kill does not terminate the
// processes the child started.
func killProcessGroup(p *os.Process) error {
	if p == nil {
		return nil
	}
	return p.Kill()
}

// forceKillProcessGroup is killProcessGroup: Windows has no gentler request to escalate from.
func forceKillProcessGroup(p *os.Process) error { return killProcessGroup(p) }
