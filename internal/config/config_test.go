package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

const validConfig = `
openai:
  api_key: "sk-test"
`

func load(t *testing.T, configYAML, goalsYAML string) (*Config, error) {
	t.Helper()
	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "config.yaml")
	goalsPath := filepath.Join(dir, "goals.yaml")
	if err := os.WriteFile(cfgPath, []byte(configYAML), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(goalsPath, []byte(goalsYAML), 0o644); err != nil {
		t.Fatal(err)
	}
	return Load(cfgPath, goalsPath)
}

func TestLoadDefaultsAndGoals(t *testing.T) {
	cfg, err := load(t, validConfig, `
goals:
  - id: "a"
    description: "do a"
    min_steps: 5
  - id: "b"
    description: "do b"
`)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.OpenAI.Model != "gpt-4o" || cfg.Agent.MaxAttemptsPerGoal != 3 || cfg.Tools.Shell.MaxOutputBytes != 20000 {
		t.Fatalf("defaults not applied: %+v", cfg)
	}
	if cfg.Agent.MinSteps != 0 {
		t.Fatalf("agent.min_steps default = %d, want 0", cfg.Agent.MinSteps)
	}
	if cfg.Agent.MaxRateLimitRetries != 10 {
		t.Fatalf("agent.max_rate_limit_retries default = %d, want 10", cfg.Agent.MaxRateLimitRetries)
	}
	if cfg.OpenAI.MaxTokens != 0 {
		t.Fatalf("openai.max_tokens default = %d, want 0 (no cap)", cfg.OpenAI.MaxTokens)
	}
	if cfg.Analysis.Enabled {
		t.Fatal("analysis.enabled default = true, want false (opt-in)")
	}
	if cfg.Analysis.Dir != "/tmp/aiagent/analysis" {
		t.Fatalf("analysis.dir default = %q, want /tmp/aiagent/analysis", cfg.Analysis.Dir)
	}
	if cfg.Agent.WorkspaceDir != "/tmp/aiagent" {
		t.Fatalf("agent.workspace_dir default = %q, want /tmp/aiagent", cfg.Agent.WorkspaceDir)
	}
	if cfg.Agent.LLMCallPause != time.Second {
		t.Fatalf("LLMCallPause = %v, want %v", cfg.Agent.LLMCallPause, time.Second)
	}
	if len(cfg.Goals) != 2 || cfg.Goals[0].ID != "a" || cfg.Goals[1].ID != "b" {
		t.Fatalf("goals not parsed in order: %+v", cfg.Goals)
	}
	// per-goal override parses; unset stays nil (falls back to the global).
	if cfg.Goals[0].MinSteps == nil || *cfg.Goals[0].MinSteps != 5 {
		t.Fatalf("goal a min_steps = %v, want 5", cfg.Goals[0].MinSteps)
	}
	if cfg.Goals[1].MinSteps != nil {
		t.Fatalf("goal b min_steps = %v, want nil (unset)", cfg.Goals[1].MinSteps)
	}
	// override wins over the global; unset falls back to it.
	if got := cfg.Goals[0].EffectiveMinSteps(3); got != 5 {
		t.Fatalf("goal a effective min_steps = %d, want 5 (per-goal override)", got)
	}
	if got := cfg.Goals[1].EffectiveMinSteps(cfg.Agent.MinSteps); got != 0 {
		t.Fatalf("goal b effective min_steps = %d, want 0 (global fallback)", got)
	}
}

func TestPerRoleModelOverride(t *testing.T) {
	cfg, err := load(t, `
openai:
  api_key: "sk-test"
  model: "gpt-4o"
  executor_model: "gpt-4o-mini"
`, `{goals: [{id: "a", description: "x"}]}`)
	if err != nil {
		t.Fatal(err)
	}
	// executor override wins; verifier is unset and falls back to the base model.
	if got := cfg.OpenAI.WithModel(cfg.OpenAI.ExecutorModel).Model; got != "gpt-4o-mini" {
		t.Fatalf("executor model = %q, want the override gpt-4o-mini", got)
	}
	if got := cfg.OpenAI.WithModel(cfg.OpenAI.VerifierModel).Model; got != "gpt-4o" {
		t.Fatalf("verifier model = %q, want the base gpt-4o (override unset)", got)
	}
	// WithModel must not mutate the receiver — the base config still reads gpt-4o.
	if cfg.OpenAI.Model != "gpt-4o" {
		t.Fatalf("base Model was mutated to %q", cfg.OpenAI.Model)
	}
}

func TestAnalysisConfigParses(t *testing.T) {
	cfg, err := load(t, `
openai:
  api_key: "sk-test"
  model: "gpt-4o"
analysis:
  enabled: true
  dir: "/tmp/an"
`, `{goals: [{id: "a", description: "x"}]}`)
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.Analysis.Enabled || cfg.Analysis.Dir != "/tmp/an" {
		t.Fatalf("analysis config = %+v, want enabled with dir /tmp/an", cfg.Analysis)
	}
	// model unset falls back to openai.model via WithModel.
	if got := cfg.OpenAI.WithModel(cfg.Analysis.Model).Model; got != "gpt-4o" {
		t.Fatalf("analyst model = %q, want the base gpt-4o when unset", got)
	}
}

func TestRAGDefaultsDisabled(t *testing.T) {
	cfg, err := load(t, validConfig, `{goals: [{id: "a", description: "x"}]}`)
	if err != nil {
		t.Fatal(err)
	}
	// Disabled by default so an untouched config is unaffected, but the scalar
	// defaults are still populated so `make ingest` works without extra config.
	if cfg.RAG.Enabled {
		t.Fatal("rag.enabled default = true, want false (opt-in)")
	}
	if cfg.RAG.QdrantURL != "localhost:6334" {
		t.Fatalf("rag.qdrant_url default = %q, want localhost:6334", cfg.RAG.QdrantURL)
	}
	if cfg.RAG.CollectionName != "reference_docs" {
		t.Fatalf("rag.collection_name default = %q, want reference_docs", cfg.RAG.CollectionName)
	}
	if cfg.RAG.EmbeddingDims != 768 || cfg.RAG.TopK != 5 || cfg.RAG.MaxCharsPerDoc != 1500 {
		t.Fatalf("rag numeric defaults not applied: %+v", cfg.RAG)
	}
	if cfg.RAG.ChunkSize != 1200 || cfg.RAG.ChunkOverlap != 150 {
		t.Fatalf("rag chunk defaults not applied: %+v", cfg.RAG)
	}
}

func TestRAGConfigParses(t *testing.T) {
	cfg, err := load(t, `
openai:
  api_key: "sk-test"
rag:
  enabled: true
  qdrant_api_key: "test-key"
  collection_name: "kb"
  embedding_dims: 384
  top_k: 8
  sources:
    - {kind: "git", url: "https://github.com/x/y", license: "MIT"}
    - {kind: "page", url: "https://owasp.org/z"}
`, `{goals: [{id: "a", description: "x"}]}`)
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.RAG.Enabled || cfg.RAG.CollectionName != "kb" || cfg.RAG.EmbeddingDims != 384 || cfg.RAG.TopK != 8 {
		t.Fatalf("rag config = %+v, want enabled kb/384/8", cfg.RAG)
	}
	if len(cfg.RAG.Sources) != 2 {
		t.Fatalf("rag sources = %+v, want 2", cfg.RAG.Sources)
	}
	if cfg.RAG.Sources[0].Kind != "git" || cfg.RAG.Sources[0].License != "MIT" {
		t.Fatalf("source 0 = %+v, want git/MIT", cfg.RAG.Sources[0])
	}
	if cfg.RAG.Sources[1].Kind != "page" || cfg.RAG.Sources[1].URL != "https://owasp.org/z" {
		t.Fatalf("source 1 = %+v, want page/owasp url", cfg.RAG.Sources[1])
	}
}

func TestQdrantKeyFromEnvironment(t *testing.T) {
	t.Setenv("QDRANT_API_KEY", "environment-test-key")
	cfg, err := load(t, validConfig+"\nrag:\n  qdrant_api_key: yaml-test-key\n", `{goals: [{id: "a", description: "x"}]}`)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.RAG.QdrantAPIKey != "environment-test-key" {
		t.Fatal("environment key did not take precedence")
	}
}

func TestRejectsUnboundedShellCapture(t *testing.T) {
	_, err := load(t, validConfig+"\ntools:\n  shell:\n    max_output_bytes: 0\n", `{goals: [{id: "a", description: "x"}]}`)
	if err == nil || !strings.Contains(err.Error(), "max_output_bytes") {
		t.Fatalf("unbounded shell capture accepted: %v", err)
	}
}

func TestPerRoleTemperatureOverride(t *testing.T) {
	cfg, err := load(t, `
openai:
  api_key: "sk-test"
  temperature: 0.1
  executor_temperature: 0.4
`, `{goals: [{id: "a", description: "x"}]}`)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.OpenAI.ExecutorTemperature == nil || *cfg.OpenAI.ExecutorTemperature != 0.4 {
		t.Fatalf("executor_temperature = %v, want 0.4", cfg.OpenAI.ExecutorTemperature)
	}
	// executor override applies; verifier is unset and falls back to the base.
	if got := cfg.OpenAI.WithTemperature(cfg.OpenAI.ExecutorTemperature).Temperature; got != 0.4 {
		t.Fatalf("executor temperature = %v, want the override 0.4", got)
	}
	if got := cfg.OpenAI.WithTemperature(cfg.OpenAI.VerifierTemperature).Temperature; got != 0.1 {
		t.Fatalf("verifier temperature = %v, want the base 0.1 (override unset)", got)
	}
	if cfg.OpenAI.Temperature != 0.1 {
		t.Fatalf("base Temperature was mutated to %v", cfg.OpenAI.Temperature)
	}
}

func TestLoadAgentLLMCallPauseOverride(t *testing.T) {
	cfg, err := load(t, `
openai:
  api_key: "sk-test"
agent:
  llm_call_pause: "250ms"
`, `{goals: [{id: "a", description: "x"}]}`)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Agent.LLMCallPause != 250*time.Millisecond {
		t.Fatalf("LLMCallPause = %v, want 250ms", cfg.Agent.LLMCallPause)
	}
}

func TestLoadLocalFileOverridesConfig(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "") // isolate from a real env key
	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "config.yaml")
	goalsPath := filepath.Join(dir, "goals.yaml")
	files := map[string]string{
		cfgPath:            `{openai: {api_key: "", model: "gpt-4o", temperature: 0.0}}`,
		cfgPath + ".local": `{openai: {api_key: "sk-local", temperature: 0.5}}`,
		goalsPath:          `{goals: [{id: "a", description: "x"}]}`,
	}
	for path, content := range files {
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	cfg, err := Load(cfgPath, goalsPath)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.OpenAI.APIKey != "sk-local" {
		t.Fatalf("APIKey = %q, want the config.yaml.local value", cfg.OpenAI.APIKey)
	}
	if cfg.OpenAI.Temperature != 0.5 {
		t.Fatalf("Temperature = %v, want the config.yaml.local value 0.5", cfg.OpenAI.Temperature)
	}
	if cfg.OpenAI.Model != "gpt-4o" {
		t.Fatalf("Model = %q, want the base config.yaml value", cfg.OpenAI.Model)
	}
}

func TestLoadEnvOverridesAPIKey(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "sk-from-env")
	cfg, err := load(t, `{openai: {api_key: "sk-file"}}`, `{goals: [{id: "a", description: "x"}]}`)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.OpenAI.APIKey != "sk-from-env" {
		t.Fatalf("APIKey = %q, want env value", cfg.OpenAI.APIKey)
	}
}

func TestLoadLocalServerNeedsNoKey(t *testing.T) {
	// A base_url (local/compatible server) makes the API key optional: no key in
	// the config and none in the environment still loads, with a harmless
	// placeholder filled so the client has something to send.
	t.Setenv("OPENAI_API_KEY", "")
	cfg, err := load(t,
		`{openai: {base_url: "http://localhost:1234/v1", model: "qwen/qwen3.5-9b"}}`,
		`{goals: [{id: "a", description: "x"}]}`)
	if err != nil {
		t.Fatalf("local server config should load without a key: %v", err)
	}
	if cfg.OpenAI.APIKey == "" {
		t.Fatal("APIKey should be a non-empty placeholder when base_url is set and no key is given")
	}
	if cfg.OpenAI.BaseURL != "http://localhost:1234/v1" {
		t.Fatalf("BaseURL = %q", cfg.OpenAI.BaseURL)
	}
}

func TestLoadValidationErrors(t *testing.T) {
	tests := []struct {
		name    string
		config  string
		goals   string
		wantErr string
	}{
		{"missing api key", `{}`, `{goals: [{id: "a", description: "x"}]}`, "api key"},
		{"no goals", validConfig, `{goals: []}`, "no goals"},
		{"negative llm pause", "openai:\n  api_key: \"sk-test\"\nagent:\n  llm_call_pause: \"-1s\"\n", `{goals: [{id: "a", description: "x"}]}`, "llm_call_pause"},
		{"zero attempts", "openai:\n  api_key: \"sk-test\"\nagent:\n  max_attempts_per_goal: 0\n", `{goals: [{id: "a", description: "x"}]}`, "max_attempts_per_goal"},
		{"negative max_steps", "openai:\n  api_key: \"sk-test\"\nagent:\n  max_steps: -1\n", `{goals: [{id: "a", description: "x"}]}`, "max_steps"},
		{"zero rate-limit retries", "openai:\n  api_key: \"sk-test\"\nagent:\n  max_rate_limit_retries: 0\n", `{goals: [{id: "a", description: "x"}]}`, "max_rate_limit_retries"},
		{"negative max_tokens", "openai:\n  api_key: \"sk-test\"\n  max_tokens: -1\n", `{goals: [{id: "a", description: "x"}]}`, "max_tokens"},
		{"analysis enabled without dir", "openai:\n  api_key: \"sk-test\"\nanalysis:\n  enabled: true\n  dir: \"\"\n", `{goals: [{id: "a", description: "x"}]}`, "analysis.dir"},
		{"negative global min_steps", "openai:\n  api_key: \"sk-test\"\nagent:\n  min_steps: -1\n", `{goals: [{id: "a", description: "x"}]}`, "min_steps"},
		{"negative max_transcript_bytes", "openai:\n  api_key: \"sk-test\"\nagent:\n  max_transcript_bytes: -1\n", `{goals: [{id: "a", description: "x"}]}`, "max_transcript_bytes"},
		{"negative max_tool_call_repeats", "openai:\n  api_key: \"sk-test\"\nagent:\n  max_tool_call_repeats: -1\n", `{goals: [{id: "a", description: "x"}]}`, "max_tool_call_repeats"},
		{"zero shell timeout", "openai:\n  api_key: \"sk-test\"\ntools:\n  shell:\n    timeout: \"0s\"\n", `{goals: [{id: "a", description: "x"}]}`, "shell.timeout"},
		{"zero search timeout", "openai:\n  api_key: \"sk-test\"\ntools:\n  search:\n    timeout: \"0s\"\n", `{goals: [{id: "a", description: "x"}]}`, "search.timeout"},
		{"goal id with slash", validConfig, `{goals: [{id: "a/b", description: "x"}]}`, "single path segment"},
		{"goal id dotdot", validConfig, `{goals: [{id: "..", description: "x"}]}`, "single path segment"},
		{"negative goal min_steps", validConfig, `{goals: [{id: "a", description: "x", min_steps: -2}]}`, "min_steps"},
		{"goal without id", validConfig, `{goals: [{description: "x"}]}`, "has no id"},
		{"duplicate id", validConfig, `{goals: [{id: "a", description: "x"}, {id: "a", description: "y"}]}`, "duplicate"},
		{"rag enabled without sources", "openai:\n  api_key: \"sk-test\"\nrag:\n  enabled: true\n", `{goals: [{id: "a", description: "x"}]}`, "rag.sources"},
		{"rag bad source kind", "openai:\n  api_key: \"sk-test\"\nrag:\n  enabled: true\n  sources: [{kind: \"ftp\", url: \"http://x\"}]\n", `{goals: [{id: "a", description: "x"}]}`, "kind must be"},
		{"rag source without url", "openai:\n  api_key: \"sk-test\"\nrag:\n  enabled: true\n  sources: [{kind: \"git\", url: \"\"}]\n", `{goals: [{id: "a", description: "x"}]}`, "url must be set"},
		{"rag zero embedding dims", "openai:\n  api_key: \"sk-test\"\nrag:\n  enabled: true\n  embedding_dims: 0\n  sources: [{kind: \"git\", url: \"http://x\"}]\n", `{goals: [{id: "a", description: "x"}]}`, "embedding_dims"},
		{"rag overlap not less than size", "openai:\n  api_key: \"sk-test\"\nrag:\n  enabled: true\n  chunk_size: 100\n  chunk_overlap: 100\n  sources: [{kind: \"git\", url: \"http://x\"}]\n", `{goals: [{id: "a", description: "x"}]}`, "chunk_overlap"},
		{"rag subdir on a page source", "openai:\n  api_key: \"sk-test\"\nrag:\n  enabled: true\n  sources: [{kind: \"page\", url: \"http://x\", subdir: \"foo\"}]\n", `{goals: [{id: "a", description: "x"}]}`, "subdir is only valid for a git source"},
		{"rag subdir escapes repo", "openai:\n  api_key: \"sk-test\"\nrag:\n  enabled: true\n  sources: [{kind: \"git\", url: \"http://x\", subdir: \"../etc\"}]\n", `{goals: [{id: "a", description: "x"}]}`, "relative path within the repo"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("OPENAI_API_KEY", "") // isolate from a real env key
			_, err := load(t, tt.config, tt.goals)
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("err = %v, want containing %q", err, tt.wantErr)
			}
		})
	}
}
