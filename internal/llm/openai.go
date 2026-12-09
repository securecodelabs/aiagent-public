// Package llm builds the chat model behind eino's model interfaces.
package llm

import (
	"context"

	"github.com/cloudwego/eino-ext/components/model/openai"
	"github.com/cloudwego/eino/components/model"

	"github.com/securecodelabs/aiagent-public/internal/config"
)

// Option tweaks the OpenAI chat model config before construction.
type Option func(*openai.ChatModelConfig)

// WithoutParallelToolCalls tells the model to emit at most one tool call per
// assistant turn. Parallel tool calls periodically trip an eino/OpenAI pairing
// bug where a tool response goes missing and the next request is rejected with
// "tool_call_ids did not have response messages" (a 400). Serial tool calls
// avoid that at the cost of a little latency. Only valid on requests that carry
// tools — OpenAI rejects the field otherwise — so apply it to the executor's
// model, never the tool-less verifier's.
func WithoutParallelToolCalls() Option {
	return func(mc *openai.ChatModelConfig) {
		if mc.ExtraFields == nil {
			mc.ExtraFields = map[string]any{}
		}
		mc.ExtraFields["parallel_tool_calls"] = false
	}
}

// NewChatModel returns an OpenAI-backed model. The executor (tool calling) and
// the verifier (plain generation) build their own instances so executor-only
// options like WithoutParallelToolCalls don't leak onto the verifier's calls.
func NewChatModel(ctx context.Context, cfg config.OpenAI, opts ...Option) (model.ToolCallingChatModel, error) {
	return openai.NewChatModel(ctx, chatModelConfig(cfg, opts...))
}

// chatModelConfig translates our config into eino's, applying any options. Kept
// separate from NewChatModel so the field wiring is unit-testable without a
// live API client.
func chatModelConfig(cfg config.OpenAI, opts ...Option) *openai.ChatModelConfig {
	// o-series reasoning models fix temperature/top_p at 1 and reject the chat
	// models' max_tokens (they take max_completion_tokens instead), so setting
	// either 400s the request. Send sampling params only to the chat models.
	reasoning := isReasoningModel(cfg.Model)

	mc := &openai.ChatModelConfig{
		APIKey: cfg.APIKey,
		Model:  cfg.Model,
	}
	if !reasoning {
		temperature := cfg.Temperature
		mc.Temperature = &temperature
	}
	if cfg.BaseURL != "" {
		mc.BaseURL = cfg.BaseURL
	}
	if cfg.Timeout > 0 {
		mc.Timeout = cfg.Timeout
	}
	// A hard output cap the provider enforces: generation stops at the cap
	// (finish_reason "length"), bounding any runaway/repeating response at the
	// source. 0 leaves it unset (no cap). Reasoning models take the cap via
	// max_completion_tokens, which also counts their internal reasoning tokens.
	if cfg.MaxTokens > 0 {
		mt := cfg.MaxTokens
		if reasoning {
			mc.MaxCompletionTokens = &mt
		} else {
			mc.MaxTokens = &mt
		}
	}
	for _, o := range opts {
		o(mc)
	}
	return mc
}

// isReasoningModel reports whether name is an OpenAI o-series reasoning model
// (o1, o3, o3-mini, o3-pro, o4-mini, ...). These reject the chat models'
// sampling and max_tokens parameters, so callers omit temperature and route any
// output cap to max_completion_tokens. Matches an "o" followed by a digit.
func isReasoningModel(name string) bool {
	return len(name) >= 2 && name[0] == 'o' && name[1] >= '0' && name[1] <= '9'
}
