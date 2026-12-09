// Package observability provides the application logger and an eino callbacks
// handler that surfaces tool calls and model steps on the console.
package observability

import (
	"context"
	"log/slog"
	"os"

	"github.com/cloudwego/eino/callbacks"
	"github.com/cloudwego/eino/components/model"
	"github.com/cloudwego/eino/components/tool"
	callbackshelper "github.com/cloudwego/eino/utils/callbacks"
)

// NewLogger returns the application logger: text output to stderr at info level.
func NewLogger() *slog.Logger {
	return slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: slog.LevelInfo}))
}

// NewCallbackHandler logs every tool invocation (with arguments truncated to
// maxArgLen bytes) and each chat-model step of the ReAct agent.
func NewCallbackHandler(log *slog.Logger, maxArgLen int) callbacks.Handler {
	return callbackshelper.NewHandlerHelper().
		Tool(&callbackshelper.ToolCallbackHandler{
			OnStart: func(ctx context.Context, info *callbacks.RunInfo, input *tool.CallbackInput) context.Context {
				log.Info("tool call", "tool", info.Name, "args", truncate(input.ArgumentsInJSON, maxArgLen))
				return ctx
			},
			OnEnd: func(ctx context.Context, info *callbacks.RunInfo, output *tool.CallbackOutput) context.Context {
				log.Info("tool done", "tool", info.Name)
				return ctx
			},
			OnError: func(ctx context.Context, info *callbacks.RunInfo, err error) context.Context {
				log.Warn("tool error", "tool", info.Name, "err", err)
				return ctx
			},
		}).
		ChatModel(&callbackshelper.ModelCallbackHandler{
			OnEnd: func(ctx context.Context, info *callbacks.RunInfo, output *model.CallbackOutput) context.Context {
				log.Info("model step", "name", info.Name)
				return ctx
			},
		}).
		Handler()
}

func truncate(s string, max int) string {
	if max <= 0 || len(s) <= max {
		return s
	}
	return s[:max] + "...(truncated)"
}
