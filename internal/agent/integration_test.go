//go:build integration

// Integration tests that talk to the configured model backend — a local
// OpenAI-compatible server (LM Studio by default, per config.yaml) or a hosted
// provider. Excluded from `go test ./...`; run them with `make test-integration`
// (or `go test -tags=integration -run TestIntegration ./internal/agent/`). They
// skip gracefully when no backend is configured (no key and no base_url) or when
// the configured local server isn't reachable, so they never hard-fail just
// because nothing is running.
package agent_test

import (
	"context"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/cloudwego/eino/components/tool"
	"github.com/cloudwego/eino/schema"

	"github.com/securecodelabs/aiagent-public/internal/agent"
	"github.com/securecodelabs/aiagent-public/internal/config"
	"github.com/securecodelabs/aiagent-public/internal/llm"
	"github.com/securecodelabs/aiagent-public/internal/observability"
	"github.com/securecodelabs/aiagent-public/internal/tools"
	"github.com/securecodelabs/aiagent-public/internal/workspace"
)

func loadConfig(t *testing.T) *config.Config {
	t.Helper()
	cfg, err := config.Load("../../config.yaml", "../../goals.yaml")
	if err != nil {
		// No key and no base_url: nothing to talk to. Skip rather than fail.
		t.Skipf("integration tests need a model backend: set openai.base_url (a local server) or an API key (%v)", err)
	}
	// When pointed at a local/compatible server, skip gracefully if it isn't up
	// (e.g. LM Studio not running, or mid model-swap) instead of hard-failing every
	// test on a connection error. A hosted provider (no base_url) is assumed live.
	if cfg.OpenAI.BaseURL != "" {
		if err := backendReachable(cfg.OpenAI.BaseURL); err != nil {
			t.Skipf("model backend at %s is not reachable (%v); start it or point openai.base_url elsewhere", cfg.OpenAI.BaseURL, err)
		}
	}
	return cfg
}

// backendReachable reports whether an OpenAI-compatible server answers at baseURL.
// Any HTTP response to GET /models (even 401) means it's up; a transport error
// (connection refused, timeout) means it isn't. Used to skip, not to validate.
func backendReachable(baseURL string) error {
	req, err := http.NewRequest(http.MethodGet, strings.TrimRight(baseURL, "/")+"/models", nil)
	if err != nil {
		return err
	}
	resp, err := (&http.Client{Timeout: 3 * time.Second}).Do(req)
	if err != nil {
		return err
	}
	return resp.Body.Close()
}

// TestIntegrationChatModelGenerate is the connectivity smoke test: key, model
// name and timeout from the config produce a working chat completion.
func TestIntegrationChatModelGenerate(t *testing.T) {
	cfg := loadConfig(t)
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	m, err := llm.NewChatModel(ctx, cfg.OpenAI)
	if err != nil {
		t.Fatal(err)
	}
	out, err := m.Generate(ctx, []*schema.Message{
		schema.UserMessage("What is 2+2? Answer with just the number."),
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.Content, "4") {
		t.Fatalf("model reply = %q, want it to contain %q", out.Content, "4")
	}
}

// TestIntegrationRunnerAchievesGoal drives the full production stack — chat
// model, ReAct executor with the real bash tool, LLM verifier and workflow
// runner — through one file-creation goal, then checks the file on disk, so
// success cannot come from the model merely claiming completion.
func TestIntegrationRunnerAchievesGoal(t *testing.T) {
	cfg := loadConfig(t)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()

	target := filepath.Join(t.TempDir(), "proof.txt")
	goal := config.Goal{
		ID:              "proof-file",
		Description:     "Create the file " + target + " containing exactly the text 'integration ok'",
		SuccessCriteria: "Running `cat " + target + "` prints exactly: integration ok",
	}

	logger := observability.NewLogger()
	execModel, err := llm.NewChatModel(ctx, cfg.OpenAI.WithModel(cfg.OpenAI.ExecutorModel).WithTemperature(cfg.OpenAI.ExecutorTemperature), llm.WithoutParallelToolCalls())
	if err != nil {
		t.Fatal(err)
	}
	execModel = llm.NewPacedModel(execModel, cfg.Agent.LLMCallPause, cfg.Agent.MaxRateLimitRetries, logger)
	verifierModel, err := llm.NewChatModel(ctx, cfg.OpenAI.WithModel(cfg.OpenAI.VerifierModel).WithTemperature(cfg.OpenAI.VerifierTemperature))
	if err != nil {
		t.Fatal(err)
	}
	verifierModel = llm.NewPacedModel(verifierModel, cfg.Agent.LLMCallPause, cfg.Agent.MaxRateLimitRetries, logger)
	cfg.Agent.WorkspaceDir = t.TempDir() // isolate the goal's files under a temp dir
	workdir := &workspace.Dir{}
	shellTool, err := tools.NewShellTool(cfg.Tools.Shell, workdir)
	if err != nil {
		t.Fatal(err)
	}
	// The search tool is left out on purpose: the goal doesn't need the web,
	// and DuckDuckGo availability shouldn't fail an OpenAI integration test.
	executor, err := agent.NewExecutor(ctx, execModel, []tool.BaseTool{shellTool},
		cfg.Agent.MaxSteps, observability.NewCallbackHandler(logger, 300))
	if err != nil {
		t.Fatal(err)
	}
	runner := agent.NewRunner(executor, agent.NewVerifier(verifierModel, cfg.Agent.MaxTranscriptBytes), nil, cfg.Agent, false, workdir, cfg.Analysis.Dir, cfg.Report.Files, nil, logger)

	results, err := runner.Run(ctx, []config.Goal{goal})
	if err != nil {
		t.Fatalf("goal not achieved: %v", err)
	}
	if len(results) != 1 || results[0].Summary == "" {
		t.Fatalf("expected one result with a summary, got %+v", results)
	}

	data, err := os.ReadFile(target)
	if err != nil {
		t.Fatalf("agent reported success but the file is missing: %v", err)
	}
	if got := strings.TrimSpace(string(data)); got != "integration ok" {
		t.Fatalf("file content = %q, want %q", got, "integration ok")
	}
}
