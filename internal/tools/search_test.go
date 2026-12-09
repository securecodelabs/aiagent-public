package tools

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/cloudwego/eino/components/tool"
	"github.com/cloudwego/eino/schema"
)

// fakeInvokable is a tool.InvokableTool whose Nth InvokableRun returns errs[N]
// (or a success once errs is exhausted), so tests can script transient failures.
type fakeInvokable struct {
	info  *schema.ToolInfo
	errs  []error
	ok    string
	calls int
}

func (f *fakeInvokable) Info(context.Context) (*schema.ToolInfo, error) { return f.info, nil }

func (f *fakeInvokable) InvokableRun(_ context.Context, _ string, _ ...tool.Option) (string, error) {
	i := f.calls
	f.calls++
	if i < len(f.errs) && f.errs[i] != nil {
		return "", f.errs[i]
	}
	return f.ok, nil
}

func TestResilientToolRetriesThenSucceeds(t *testing.T) {
	fake := &fakeInvokable{errs: []error{errors.New("unexpected status code: 202")}, ok: "results"}
	rt := resilientTool{InvokableTool: fake, retries: 2, backoff: time.Millisecond}

	out, err := rt.InvokableRun(context.Background(), "{}")
	if err != nil {
		t.Fatalf("want nil error, got %v", err)
	}
	if out != "results" {
		t.Fatalf("want %q, got %q", "results", out)
	}
	if fake.calls != 2 {
		t.Fatalf("want 2 calls (1 fail + 1 success), got %d", fake.calls)
	}
}

func TestResilientToolExhaustsRetriesNonFatal(t *testing.T) {
	fake := &fakeInvokable{errs: []error{
		errors.New("unexpected status code: 202"),
		errors.New("unexpected status code: 202"),
	}, ok: "results"}
	rt := resilientTool{InvokableTool: fake, retries: 1, backoff: time.Millisecond}

	out, err := rt.InvokableRun(context.Background(), "{}")
	// The whole point: a persistent failure is returned as an observation, not
	// an error, so the ReAct run continues instead of aborting.
	if err != nil {
		t.Fatalf("want nil error (non-fatal), got %v", err)
	}
	if !strings.Contains(out, "web search unavailable") {
		t.Fatalf("want fallback message, got %q", out)
	}
	if fake.calls != 2 {
		t.Fatalf("want 2 calls (retries+1), got %d", fake.calls)
	}
}

func TestResilientToolContextCancelDuringBackoff(t *testing.T) {
	fake := &fakeInvokable{errs: []error{errors.New("boom")}, ok: "results"}
	rt := resilientTool{InvokableTool: fake, retries: 3, backoff: time.Hour}

	ctx, cancel := context.WithCancel(context.Background())
	cancel() // cancel before the first backoff so the wait returns immediately

	if _, err := rt.InvokableRun(ctx, "{}"); !errors.Is(err, context.Canceled) {
		t.Fatalf("want context.Canceled, got %v", err)
	}
}

func TestResilientToolInfoPassesThrough(t *testing.T) {
	info := &schema.ToolInfo{Name: "duckduckgo_text_search"}
	rt := resilientTool{InvokableTool: &fakeInvokable{info: info}}

	got, err := rt.Info(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if got != info {
		t.Fatalf("Info did not pass through: got %v", got)
	}
}
