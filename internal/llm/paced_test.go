package llm

import (
	"context"
	"errors"
	"log/slog"
	"sync/atomic"
	"testing"
	"time"

	"github.com/cloudwego/eino/components"
	"github.com/cloudwego/eino/components/model"
	"github.com/cloudwego/eino/schema"
)

// fakeModel is a minimal ToolCallingChatModel that records how often each
// method is called, so tests can assert delegation without a real API. When errs
// is set, its entries are returned in order on successive Generate calls; a nil
// entry (or a call past the end) yields the normal "ok" success.
type fakeModel struct {
	generates        int32
	streams          int32
	withTools        int32
	callbacksEnabled bool
	errs             []error // returned in order by Generate
	streamErrs       []error // returned in order by Stream
}

func (f *fakeModel) IsCallbacksEnabled() bool { return f.callbacksEnabled }

func (f *fakeModel) Generate(_ context.Context, _ []*schema.Message, _ ...model.Option) (*schema.Message, error) {
	n := atomic.AddInt32(&f.generates, 1)
	if i := int(n) - 1; i < len(f.errs) && f.errs[i] != nil {
		return nil, f.errs[i]
	}
	return schema.AssistantMessage("ok", nil), nil
}

func (f *fakeModel) Stream(_ context.Context, _ []*schema.Message, _ ...model.Option) (*schema.StreamReader[*schema.Message], error) {
	n := atomic.AddInt32(&f.streams, 1)
	if i := int(n) - 1; i < len(f.streamErrs) && f.streamErrs[i] != nil {
		return nil, f.streamErrs[i]
	}
	return nil, nil
}

func (f *fakeModel) WithTools(_ []*schema.ToolInfo) (model.ToolCallingChatModel, error) {
	atomic.AddInt32(&f.withTools, 1)
	return f, nil
}

func quietLogger() *slog.Logger { return slog.New(slog.DiscardHandler) }

func TestPacedModelIsCallbacksEnabledDelegates(t *testing.T) {
	// The wrapper must defer to the wrapped model so eino doesn't inject a
	// second callback layer (which would double-record the run's messages).
	on := NewPacedModel(&fakeModel{callbacksEnabled: true}, time.Millisecond, 0, nil)
	if c, ok := on.(components.Checker); !ok || !c.IsCallbacksEnabled() {
		t.Fatal("want callbacks enabled when the inner model enables them")
	}
	off := NewPacedModel(&fakeModel{callbacksEnabled: false}, time.Millisecond, 0, nil)
	if c, ok := off.(components.Checker); !ok || c.IsCallbacksEnabled() {
		t.Fatal("want callbacks disabled when the inner model disables them")
	}
}

func TestNewPacedModelDisabledReturnsOriginal(t *testing.T) {
	f := &fakeModel{}
	// Nothing to do (no pause, no retries) -> the original model, unwrapped.
	if got := NewPacedModel(f, 0, 0, nil); got != model.ToolCallingChatModel(f) {
		t.Fatal("no pause and no retries must return the original model unwrapped")
	}
	if got := NewPacedModel(f, -time.Second, 0, nil); got != model.ToolCallingChatModel(f) {
		t.Fatal("negative pause with no retries must return the original model unwrapped")
	}
	// Retries alone are enough to warrant wrapping, even with no pause.
	if got := NewPacedModel(f, 0, 2, nil); got == model.ToolCallingChatModel(f) {
		t.Fatal("a positive retry budget must wrap the model even with no pause")
	}
}

func TestPacedModelGenerateWaitsThenDelegates(t *testing.T) {
	f := &fakeModel{}
	paced := NewPacedModel(f, 40*time.Millisecond, 0, nil)

	start := time.Now()
	out, err := paced.Generate(context.Background(), nil)
	elapsed := time.Since(start)

	if err != nil {
		t.Fatal(err)
	}
	if out.Content != "ok" {
		t.Fatalf("delegated reply = %q, want the wrapped model's output", out.Content)
	}
	if elapsed < 40*time.Millisecond {
		t.Fatalf("Generate returned after %v, want it to wait at least the pause", elapsed)
	}
	if f.generates != 1 {
		t.Fatalf("underlying Generate called %d times, want 1", f.generates)
	}
}

func TestPacedModelWithToolsStaysPaced(t *testing.T) {
	f := &fakeModel{}
	paced := NewPacedModel(f, 30*time.Millisecond, 0, nil)

	bound, err := paced.WithTools(nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := bound.(*pacedModel); !ok {
		t.Fatalf("WithTools returned %T, want a *pacedModel so the tool-bound model keeps pacing", bound)
	}

	start := time.Now()
	if _, err := bound.Generate(context.Background(), nil); err != nil {
		t.Fatal(err)
	}
	if elapsed := time.Since(start); elapsed < 30*time.Millisecond {
		t.Fatalf("tool-bound Generate waited %v, want at least the pause", elapsed)
	}
}

func TestPacedModelWithToolsPreservesRetryBudget(t *testing.T) {
	// WithTools must carry the retry budget onto the tool-bound model the ReAct
	// agent derives; otherwise the executor's per-run model would stop absorbing
	// 429s / connection blips and a single one would abort the whole run.
	f := &fakeModel{errs: []error{errors.New("429 rate limit; please try again in 0.01s")}}
	bound, err := NewPacedModel(f, 0, 3, quietLogger()).WithTools(nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := bound.Generate(context.Background(), nil); err != nil {
		t.Fatal(err)
	}
	if f.generates != 2 {
		t.Fatalf("bound Generate called %d times, want 2 (retry budget preserved through WithTools)", f.generates)
	}
}

func TestPacedModelGenerateRespectsContextCancellation(t *testing.T) {
	f := &fakeModel{}
	paced := NewPacedModel(f, time.Hour, 0, nil) // long enough that only cancellation ends it

	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	_, err := paced.Generate(ctx, nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	if f.generates != 0 {
		t.Fatal("underlying model must not be called once the context is cancelled during pacing")
	}
}

func TestPacedModelRetriesRateLimitThenSucceeds(t *testing.T) {
	// First call is throttled; the wrapper waits out the hint and retries in
	// place, so the caller sees a single successful Generate.
	f := &fakeModel{errs: []error{errors.New("429 Too Many Requests, please try again in 0.01s")}}
	paced := NewPacedModel(f, 0, 3, quietLogger())

	start := time.Now()
	out, err := paced.Generate(context.Background(), nil)
	if err != nil {
		t.Fatal(err)
	}
	if out.Content != "ok" {
		t.Fatalf("reply = %q, want the retried success", out.Content)
	}
	if f.generates != 2 {
		t.Fatalf("Generate called %d times, want 2 (one throttled, one retry)", f.generates)
	}
	if elapsed := time.Since(start); elapsed < 10*time.Millisecond {
		t.Fatalf("retry returned after %v, want it to wait out the backoff", elapsed)
	}
}

func TestPacedModelRateLimitRetriesExhausted(t *testing.T) {
	// A permanently throttled model exhausts the retry budget and surfaces the
	// 429 rather than looping forever.
	rl := errors.New("429 rate limit; please try again in 0.01s")
	f := &fakeModel{errs: []error{rl, rl, rl, rl, rl}}
	paced := NewPacedModel(f, 0, 2, quietLogger())

	_, err := paced.Generate(context.Background(), nil)
	if err == nil || !errors.Is(err, rl) {
		t.Fatalf("err = %v, want the underlying 429 after exhausting retries", err)
	}
	if f.generates != 3 {
		t.Fatalf("Generate called %d times, want 3 (initial + 2 retries)", f.generates)
	}
}

func TestPacedModelStreamWaitsThenDelegates(t *testing.T) {
	f := &fakeModel{}
	paced := NewPacedModel(f, 30*time.Millisecond, 0, nil)

	start := time.Now()
	if _, err := paced.Stream(context.Background(), nil); err != nil {
		t.Fatal(err)
	}
	if elapsed := time.Since(start); elapsed < 30*time.Millisecond {
		t.Fatalf("Stream returned after %v, want it to wait at least the pause", elapsed)
	}
	if f.streams != 1 {
		t.Fatalf("underlying Stream called %d times, want 1", f.streams)
	}
}

func TestPacedModelStreamRetriesRateLimit(t *testing.T) {
	// Stream shares the same backoff path as Generate: a throttled first call
	// waits out the hint and retries in place.
	f := &fakeModel{streamErrs: []error{errors.New("429 rate limit; please try again in 0.01s")}}
	paced := NewPacedModel(f, 0, 3, quietLogger())

	if _, err := paced.Stream(context.Background(), nil); err != nil {
		t.Fatal(err)
	}
	if f.streams != 2 {
		t.Fatalf("Stream called %d times, want 2 (one throttled, one retry)", f.streams)
	}
}

func TestPacedModelRetriesConnErrorThenSucceeds(t *testing.T) {
	// A momentary connection blip to the model server (the failure that aborted a
	// real run) is retried in place, so the caller sees a single success.
	defer func(d time.Duration) { connRetryBackoff = d }(connRetryBackoff)
	connRetryBackoff = 10 * time.Millisecond

	timeout := errors.New(`Post "http://localhost:1234/v1/chat/completions": dial tcp 127.0.0.1:1234: i/o timeout`)
	f := &fakeModel{errs: []error{timeout}}
	paced := NewPacedModel(f, 0, 3, quietLogger())

	out, err := paced.Generate(context.Background(), nil)
	if err != nil {
		t.Fatal(err)
	}
	if out.Content != "ok" {
		t.Fatalf("reply = %q, want the retried success", out.Content)
	}
	if f.generates != 2 {
		t.Fatalf("Generate called %d times, want 2 (one blip, one retry)", f.generates)
	}
}

func TestPacedModelConnErrorRetriesExhausted(t *testing.T) {
	// A persistently unreachable server exhausts the budget and surfaces the
	// connection error rather than looping forever.
	defer func(d time.Duration) { connRetryBackoff = d }(connRetryBackoff)
	connRetryBackoff = time.Millisecond

	down := errors.New("dial tcp 127.0.0.1:1234: connect: connection refused")
	f := &fakeModel{errs: []error{down, down, down, down}}
	paced := NewPacedModel(f, 0, 2, quietLogger())

	_, err := paced.Generate(context.Background(), nil)
	if err == nil || !errors.Is(err, down) {
		t.Fatalf("err = %v, want the connection error after exhausting retries", err)
	}
	if f.generates != 3 {
		t.Fatalf("Generate called %d times, want 3 (initial + 2 retries)", f.generates)
	}
}

func TestPacedModelNonRateLimitErrorNotRetried(t *testing.T) {
	boom := errors.New("service unavailable")
	f := &fakeModel{errs: []error{boom}}
	paced := NewPacedModel(f, 0, 3, quietLogger())

	_, err := paced.Generate(context.Background(), nil)
	if !errors.Is(err, boom) {
		t.Fatalf("err = %v, want the non-rate-limit error returned as-is", err)
	}
	if f.generates != 1 {
		t.Fatalf("Generate called %d times, want 1 (no retry on a non-429 error)", f.generates)
	}
}
