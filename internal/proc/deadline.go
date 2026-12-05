package proc

import (
	"context"
	"fmt"
	"time"
)

// DeadlineError reports an expired call deadline, wrapping context.DeadlineExceeded. parent is the
// caller's context before the adapter added its own timeout: when parent has already expired, the
// caller's deadline fired and the message says so rather than naming the adapter's timeout.
func DeadlineError(name string, parent context.Context, timeout time.Duration) error {
	if parent != nil && parent.Err() != nil {
		return fmt.Errorf("%s: caller's deadline exceeded: %w", name, context.DeadlineExceeded)
	}
	return fmt.Errorf("%s: timed out after %s: %w", name, timeout, context.DeadlineExceeded)
}
