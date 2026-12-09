package llm

import (
	"context"
	"log/slog"
	"time"

	"github.com/cloudwego/eino/components"
	"github.com/cloudwego/eino/components/model"
	"github.com/cloudwego/eino/schema"
)

// pacedModel wraps a chat model to manage its request rate two ways: a fixed
// delay before every call (to smooth bursts) and a bounded retry-with-backoff on
// HTTP 429 and on transient connection blips (to ride out rate limits and brief
// server hiccups). Both live here, at the single-call boundary, on purpose: the
// ReAct executor fires many model calls back-to-back inside one run, and such a
// failure must be absorbed for the one call that hit it — not by restarting the
// whole run, which would re-run every tool call already made and lose all in-run
// progress. The verifier's calls are managed the same way.
type pacedModel struct {
	model.ToolCallingChatModel
	pause      time.Duration
	maxRetries int // consecutive retry-waits (429 or transient connection error) allowed for a single call
	log        *slog.Logger
}

// NewPacedModel wraps m to pace calls and retry rate limits and transient
// connection errors. It returns m
// unchanged when there is nothing to do (pause <= 0 and maxRateLimitRetries <= 0),
// so both behaviors stay opt-in via agent config. The wrapper is stateless beyond
// its settings, so it is safe to reuse across every call.
func NewPacedModel(m model.ToolCallingChatModel, pause time.Duration, maxRateLimitRetries int, log *slog.Logger) model.ToolCallingChatModel {
	if pause <= 0 && maxRateLimitRetries <= 0 {
		return m
	}
	if log == nil {
		log = slog.Default()
	}
	return &pacedModel{ToolCallingChatModel: m, pause: pause, maxRetries: maxRateLimitRetries, log: log}
}

func (p *pacedModel) Generate(ctx context.Context, in []*schema.Message, opts ...model.Option) (*schema.Message, error) {
	for retry := 0; ; retry++ {
		if err := wait(ctx, p.pause); err != nil {
			return nil, err
		}
		msg, err := p.ToolCallingChatModel.Generate(ctx, in, opts...)
		if err == nil {
			return msg, nil
		}
		if berr := p.backoff(ctx, err, retry); berr != nil {
			return nil, berr
		}
	}
}

func (p *pacedModel) Stream(ctx context.Context, in []*schema.Message, opts ...model.Option) (*schema.StreamReader[*schema.Message], error) {
	for retry := 0; ; retry++ {
		if err := wait(ctx, p.pause); err != nil {
			return nil, err
		}
		s, err := p.ToolCallingChatModel.Stream(ctx, in, opts...)
		if err == nil {
			return s, nil
		}
		if s != nil {
			s.Close() // defensive: don't leak a reader if a failed Stream ever returns one
		}
		if berr := p.backoff(ctx, err, retry); berr != nil {
			return nil, berr
		}
	}
}

// backoff decides what to do with a failed call. It returns nil to signal the
// caller should retry (after waiting out the appropriate delay), or a non-nil
// error to stop: the original err when it is not retryable or the retry budget
// is spent, or a context error if the wait is interrupted. Two failures are
// retried in place — a rate limit (HTTP 429), waiting the provider's hint, and a
// transient connection blip (a refused or timed-out dial, a dropped
// connection), waiting a short fixed backoff — so one throttled or momentarily
// unreachable call doesn't abort the whole run.
func (p *pacedModel) backoff(ctx context.Context, err error, retry int) error {
	if retry >= p.maxRetries {
		return err
	}
	if d, ok := parseRateLimitBackoff(err); ok {
		p.log.Warn("model call rate limited, waiting before retry",
			"backoff", d, "retry", retry+1, "max", p.maxRetries)
		return wait(ctx, d)
	}
	if isTransientConnError(err) {
		p.log.Warn("model call connection error, waiting before retry",
			"err", err.Error(), "backoff", connRetryBackoff, "retry", retry+1, "max", p.maxRetries)
		return wait(ctx, connRetryBackoff)
	}
	return err
}

// IsCallbacksEnabled makes the wrapper transparent to eino's callback system by
// deferring to the wrapped model. Without it eino treats the paced wrapper as a
// component needing its own callback injection and fires every ChatModel
// callback twice — once for the wrapper, once for the inner model — which makes
// the react message future record each assistant message twice, inflating the
// min-steps count and corrupting the transcript replayed on the next attempt.
func (p *pacedModel) IsCallbacksEnabled() bool {
	return components.IsCallbacksEnabled(p.ToolCallingChatModel)
}

// WithTools re-wraps the tool-bound instance the ReAct agent derives, so its
// per-run model keeps the same pacing and retry behavior.
func (p *pacedModel) WithTools(tools []*schema.ToolInfo) (model.ToolCallingChatModel, error) {
	bound, err := p.ToolCallingChatModel.WithTools(tools)
	if err != nil {
		return nil, err
	}
	return &pacedModel{ToolCallingChatModel: bound, pause: p.pause, maxRetries: p.maxRetries, log: p.log}, nil
}
