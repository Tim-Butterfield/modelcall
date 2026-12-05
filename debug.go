package modelcall

import (
	"context"
	"io"
)

// debugCtxKey carries an optional per-invocation debug writer, shared by every adapter family.
type debugCtxKey struct{}

// WithDebug returns a context that makes the built-in adapters write a per-invocation diagnostic to w
// (the resolved binary and argv or the request, the exit status, the judged identity and the captured
// output). It is off by default; a nil writer is a no-op that returns ctx unchanged.
func WithDebug(ctx context.Context, w io.Writer) context.Context {
	if w == nil {
		return ctx
	}
	return context.WithValue(ctx, debugCtxKey{}, w)
}

// DebugWriter returns the writer set by WithDebug, or nil.
func DebugWriter(ctx context.Context) io.Writer {
	w, _ := ctx.Value(debugCtxKey{}).(io.Writer)
	return w
}
