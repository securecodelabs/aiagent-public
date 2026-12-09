package agent

import (
	"context"
	"errors"

	"github.com/cloudwego/eino/callbacks"
	"github.com/cloudwego/eino/components/model"
	"github.com/cloudwego/eino/components/tool"
	"github.com/cloudwego/eino/compose"
	flowagent "github.com/cloudwego/eino/flow/agent"
	"github.com/cloudwego/eino/flow/agent/react"
	"github.com/cloudwego/eino/schema"
)

type reactExecutor struct {
	agent *react.Agent
	opts  []flowagent.AgentOption
}

// NewExecutor wraps eino's prebuilt ReAct agent behind the Executor interface.
// Per-call request spacing is handled by the paced model wrapper (see
// llm.NewPacedModel), so every model call inside a run is spaced, not just the
// first.
func NewExecutor(ctx context.Context, m model.ToolCallingChatModel, ts []tool.BaseTool, maxSteps int, handler callbacks.Handler) (Executor, error) {
	ra, err := react.NewAgent(ctx, &react.AgentConfig{
		ToolCallingModel: m,
		// Run tool calls one at a time. Some models (notably local ones) emit
		// parallel tool calls even when asked not to (see WithoutParallelToolCalls);
		// executing them concurrently bursts external tools like DuckDuckGo into
		// anti-bot throttling (HTTP 202). Sequential execution avoids that.
		ToolsConfig: compose.ToolsNodeConfig{Tools: ts, ExecuteSequentially: true},
		MaxStep:     maxSteps,
	})
	if err != nil {
		return nil, err
	}
	var opts []flowagent.AgentOption
	if handler != nil {
		opts = append(opts, flowagent.WithComposeOptions(compose.WithCallbacks(handler)))
	}
	return &reactExecutor{agent: ra, opts: opts}, nil
}

func (e *reactExecutor) Execute(ctx context.Context, messages []*schema.Message) ([]*schema.Message, error) {
	// The message future records every message the run produces, in order:
	// assistant tool-call steps, tool results, and the final answer last.
	// Generate alone returns only that final answer, which would leave the
	// verifier nothing but the model's claims.
	futureOpt, future := react.WithMessageFuture()
	opts := append(append([]flowagent.AgentOption{}, e.opts...), futureOpt)

	answer, err := e.agent.Generate(ctx, messages, opts...)
	// Hitting the step limit isn't fatal: the run did real work (it may even have
	// written the deliverable) before running out. Recover that partial work from
	// the future and hand it back with the sentinel, so the runner can verify it
	// instead of discarding it. Any other error is fatal.
	if err != nil && !errors.Is(err, compose.ErrExceedMaxSteps) {
		return nil, describeModelErr(err)
	}

	var steps []*schema.Message
	for it := future.GetMessages(); ; {
		msg, ok, iterErr := it.Next()
		if !ok || iterErr != nil {
			break
		}
		if msg != nil {
			steps = append(steps, msg)
		}
	}
	if err != nil {
		return steps, err // step limit: partial steps + the sentinel
	}
	// The future already ends with the run's final answer, so steps[len-1] is
	// the answer the caller relies on. Fall back to Generate's answer only if the
	// future somehow yielded nothing.
	if len(steps) == 0 {
		return []*schema.Message{answer}, nil
	}
	return steps, nil
}
