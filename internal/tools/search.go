package tools

import (
	"context"
	"fmt"
	"time"

	duckduckgo "github.com/cloudwego/eino-ext/components/tool/duckduckgo/v2"
	"github.com/cloudwego/eino/components/tool"

	"github.com/securecodelabs/aiagent-public/internal/config"
)

const (
	// searchRetries is the number of extra attempts after the first on a failed
	// search. DuckDuckGo's HTML endpoint intermittently returns 202 to throttle
	// bursts, and the prebuilt tool has no retry of its own.
	searchRetries = 2
	// searchRetryBackoff matches the prebuilt tool's own "request too fast may
	// cause 202" spacing between pages, giving the throttle time to clear.
	searchRetryBackoff = 3 * time.Second
)

// NewSearchTool returns the prebuilt DuckDuckGo text-search tool (no API key),
// wrapped so transient throttling never aborts an agent run (see resilientTool).
func NewSearchTool(ctx context.Context, cfg config.Search) (tool.BaseTool, error) {
	t, err := duckduckgo.NewTextSearchTool(ctx, &duckduckgo.Config{
		MaxResults: cfg.MaxResults,
		Timeout:    cfg.Timeout,
		Region:     duckduckgo.Region(cfg.Region),
	})
	if err != nil {
		return nil, err
	}
	// NewTextSearchTool returns a tool.InvokableTool, so wrap it directly.
	return resilientTool{InvokableTool: t, retries: searchRetries, backoff: searchRetryBackoff}, nil
}

// resilientTool retries a wrapped tool on error and, if it still fails, returns
// the failure as a plain observation with a nil error. Returning the message
// (instead of an error) keeps a flaky web search from propagating up as a fatal
// NodeRunError that aborts the whole goal — the model sees the note and adapts.
type resilientTool struct {
	tool.InvokableTool
	retries int
	backoff time.Duration
}

func (r resilientTool) InvokableRun(ctx context.Context, args string, opts ...tool.Option) (string, error) {
	var lastErr error
	for attempt := 0; attempt <= r.retries; attempt++ {
		if attempt > 0 {
			select {
			case <-time.After(r.backoff):
			case <-ctx.Done():
				return "", ctx.Err()
			}
		}
		out, err := r.InvokableTool.InvokableRun(ctx, args, opts...)
		if err == nil {
			return out, nil
		}
		lastErr = err
	}
	return fmt.Sprintf("web search unavailable after %d attempts: %v; "+
		"proceed without web results or try a different approach", r.retries+1, lastErr), nil
}
