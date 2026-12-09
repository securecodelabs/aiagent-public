package observability

import (
	"bytes"
	"context"
	"errors"
	"github.com/cloudwego/eino/callbacks"
	"github.com/cloudwego/eino/components"
	"github.com/cloudwego/eino/components/tool"
	"log/slog"
	"strings"
	"testing"
)

func TestToolLogsExcludeSensitiveContent(t *testing.T) {
	var output bytes.Buffer
	h := NewCallbackHandler(slog.New(slog.NewTextHandler(&output, nil)))
	info := &callbacks.RunInfo{Name: "bash", Component: components.ComponentOfTool}
	ctx := context.Background()
	h.OnStart(ctx, info, &tool.CallbackInput{ArgumentsInJSON: `{"command":"echo private-argument"}`})
	h.OnEnd(ctx, info, &tool.CallbackOutput{Response: "private-result"})
	h.OnError(ctx, info, errors.New("private-provider-error"))
	got := output.String()
	for _, secret := range []string{"private-argument", "private-result", "private-provider-error"} {
		if strings.Contains(got, secret) {
			t.Fatalf("sensitive content logged: %s", secret)
		}
	}
	for _, event := range []string{"tool call", "tool done", "tool error", "tool=bash"} {
		if !strings.Contains(got, event) {
			t.Fatalf("missing lifecycle event %s", event)
		}
	}
}
