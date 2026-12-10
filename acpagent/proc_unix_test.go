//go:build unix

package acpagent

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"os/signal"
	"strings"
	"syscall"
	"testing"
	"time"
)

// ignoreTerm makes the fake agent ignore the termination request, as a wedged agent would.
func ignoreTerm() { signal.Ignore(syscall.SIGTERM) }

// termGrace is true: the agent gets SIGTERM and a grace period before it is killed, so a reply it
// sends during that period still arrives.
const termGrace = true

// spawnOrphanHoldingStdin starts a short-lived process in its own session that inherits stdin and never
// reads it, as a detached descendant of a real agent might; a process-group kill does not reach it.
func spawnOrphanHoldingStdin() {
	cmd := exec.Command("sleep", "15")
	cmd.Stdin = os.Stdin
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	_ = cmd.Start()
}

// A protocol write blocked on a pipe that a surviving descendant holds is interrupted once the agent is
// stopped, so the call still returns.
func TestInvoke_BlockedWriteIsInterrupted(t *testing.T) {
	a := fakeAdapter("", `{}`, "orphan_holds_stdin")
	a.Timeout = 500 * time.Millisecond
	c := call("")
	c.Prompt = strings.Repeat("x", 4<<20) // far larger than a pipe buffer
	start := time.Now()
	res, err := a.Invoke(context.Background(), c)
	if err == nil || res.ExitCode != 124 {
		t.Fatalf("want a timeout, got exit %d err %v", res.ExitCode, err)
	}
	if elapsed := time.Since(start); elapsed > killGrace+5*time.Second {
		t.Fatalf("a write blocked on a held pipe was not interrupted: took %s", elapsed)
	}
}

// An agent that ignores SIGTERM is force-killed after the grace period, so a stalled handshake still
// returns promptly with a deadline error.
func TestInvoke_IgnoredTermIsForceKilled(t *testing.T) {
	a := fakeAdapter("m", `{}`, "ignore_term_hang")
	a.StartupTimeout = 200 * time.Millisecond
	start := time.Now()
	res, err := a.Invoke(context.Background(), call("m"))
	if !errors.Is(err, context.DeadlineExceeded) || res.Signal == "" {
		t.Fatalf("want a deadline error with a signal, got signal %q err %v", res.Signal, err)
	}
	if elapsed := time.Since(start); elapsed > killGrace+5*time.Second {
		t.Fatalf("a SIGTERM-ignoring agent was not force-killed: took %s", elapsed)
	}
}
