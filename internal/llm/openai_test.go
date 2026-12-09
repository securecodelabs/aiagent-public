package llm

import (
	"testing"

	"github.com/cloudwego/eino-ext/components/model/openai"

	"github.com/securecodelabs/aiagent-public/internal/config"
)

func TestChatModelConfigWiring(t *testing.T) {
	mc := chatModelConfig(config.OpenAI{
		Model:       "gpt-4o",
		Temperature: 0.4,
		MaxTokens:   2048,
		BaseURL:     "https://gw.example",
	})
	if mc.Model != "gpt-4o" || mc.Temperature == nil || *mc.Temperature != 0.4 {
		t.Fatalf("model/temperature not wired: %+v", mc)
	}
	if mc.MaxTokens == nil || *mc.MaxTokens != 2048 {
		t.Fatalf("MaxTokens = %v, want a 2048 cap", mc.MaxTokens)
	}
	if mc.BaseURL != "https://gw.example" {
		t.Fatalf("BaseURL = %q, want it passed through", mc.BaseURL)
	}
}

func TestChatModelConfigReasoningModelOmitsTemperatureAndUsesCompletionCap(t *testing.T) {
	// o-series models 400 on temperature and on max_tokens; temperature must be
	// omitted and the cap routed to max_completion_tokens.
	mc := chatModelConfig(config.OpenAI{
		Model:       "o4-mini",
		Temperature: 0.4,
		MaxTokens:   2048,
	})
	if mc.Temperature != nil {
		t.Fatalf("Temperature = %v, want nil for a reasoning model", *mc.Temperature)
	}
	if mc.MaxTokens != nil {
		t.Fatalf("MaxTokens = %v, want nil for a reasoning model (uses max_completion_tokens)", *mc.MaxTokens)
	}
	if mc.MaxCompletionTokens == nil || *mc.MaxCompletionTokens != 2048 {
		t.Fatalf("MaxCompletionTokens = %v, want a 2048 cap", mc.MaxCompletionTokens)
	}
}

func TestIsReasoningModel(t *testing.T) {
	for _, m := range []string{"o1", "o1-mini", "o3", "o3-mini", "o3-pro", "o4-mini"} {
		if !isReasoningModel(m) {
			t.Errorf("isReasoningModel(%q) = false, want true", m)
		}
	}
	for _, m := range []string{"gpt-4o", "gpt-4.1", "gpt-5.4", "openai", "", "o"} {
		if isReasoningModel(m) {
			t.Errorf("isReasoningModel(%q) = true, want false", m)
		}
	}
}

func TestChatModelConfigMaxTokensZeroLeavesUncapped(t *testing.T) {
	// 0 must stay nil so the provider imposes no cap, not a zero-token cap.
	mc := chatModelConfig(config.OpenAI{Model: "gpt-4o", MaxTokens: 0})
	if mc.MaxTokens != nil {
		t.Fatalf("MaxTokens = %v, want nil (no cap) when config is 0", *mc.MaxTokens)
	}
}

func TestWithoutParallelToolCallsSetsExtraField(t *testing.T) {
	mc := &openai.ChatModelConfig{}
	WithoutParallelToolCalls()(mc)

	v, ok := mc.ExtraFields["parallel_tool_calls"]
	if !ok {
		t.Fatal("parallel_tool_calls not set in ExtraFields")
	}
	if b, isBool := v.(bool); !isBool || b {
		t.Fatalf("parallel_tool_calls = %v, want false", v)
	}
}

func TestWithoutParallelToolCallsPreservesExistingExtraFields(t *testing.T) {
	mc := &openai.ChatModelConfig{ExtraFields: map[string]any{"keep": 1}}
	WithoutParallelToolCalls()(mc)

	if mc.ExtraFields["keep"] != 1 {
		t.Fatal("existing ExtraFields entry was dropped")
	}
	if mc.ExtraFields["parallel_tool_calls"] != false {
		t.Fatal("parallel_tool_calls not set to false")
	}
}
