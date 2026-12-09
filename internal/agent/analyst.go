package agent

import (
	"context"
	"strings"

	"github.com/cloudwego/eino/components/model"
	"github.com/cloudwego/eino/schema"

	"github.com/securecodelabs/aiagent-public/internal/config"
)

type llmAnalyst struct {
	model              model.BaseChatModel
	maxTranscriptBytes int // 0 = unbounded
}

// NewAnalyst returns the post-goal analyst: a tool-less generation that, once a
// goal is verified, synthesizes a cumulative analysis of the engagement (this
// goal read against all prior ones) with recommendations for the next goal.
// maxTranscriptBytes caps the transcript included in the prompt so a long goal
// can't overflow the model's context window (0 = unbounded). Request spacing and
// transient-failure retries (rate limits, connection blips) are handled by the
// paced model wrapper (see llm.NewPacedModel).
func NewAnalyst(m model.BaseChatModel, maxTranscriptBytes int) Analyst {
	return &llmAnalyst{model: m, maxTranscriptBytes: maxTranscriptBytes}
}

func (a *llmAnalyst) Analyze(ctx context.Context, goal config.Goal, transcript []*schema.Message, prior []Result, next *config.Goal) (string, error) {
	out, err := a.model.Generate(ctx, []*schema.Message{
		schema.SystemMessage(analystSystem),
		schema.UserMessage(renderAnalystPrompt(goal, transcript, prior, next, a.maxTranscriptBytes)),
	})
	if err != nil {
		return "", describeModelErr(err)
	}
	return strings.TrimSpace(out.Content), nil
}
