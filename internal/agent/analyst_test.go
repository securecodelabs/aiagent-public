package agent

import (
	"context"
	"errors"
	"testing"

	"github.com/securecodelabs/aiagent-public/internal/config"
)

func TestAnalystReturnsTrimmedAnalysis(t *testing.T) {
	// fakeChatModel is defined in verifier_test.go (same package).
	a := NewAnalyst(&fakeChatModel{reply: "  cumulative analysis  \n"}, 0)
	got, err := a.Analyze(context.Background(),
		config.Goal{ID: "g", Description: "find things"}, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got != "cumulative analysis" {
		t.Fatalf("analysis = %q, want the trimmed model output", got)
	}
}

func TestAnalystPropagatesModelError(t *testing.T) {
	boom := errors.New("model down")
	a := NewAnalyst(&fakeChatModel{err: boom}, 0)
	_, err := a.Analyze(context.Background(), config.Goal{ID: "g"}, nil, nil, nil)
	if !errors.Is(err, boom) {
		t.Fatalf("err = %v, want the model error propagated so the runner can fall back", err)
	}
}
