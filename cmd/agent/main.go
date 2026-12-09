// Command agent runs an autonomous goal-driven AI agent: goals (goals.yaml) run
// in order, each worked on by a ReAct agent with bash + web-search tools and
// judged complete by an LLM verifier before the next one starts.
package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"syscall"

	"github.com/cloudwego/eino/components/tool"

	"github.com/securecodelabs/aiagent-public/internal/agent"
	"github.com/securecodelabs/aiagent-public/internal/config"
	"github.com/securecodelabs/aiagent-public/internal/llm"
	"github.com/securecodelabs/aiagent-public/internal/observability"
	"github.com/securecodelabs/aiagent-public/internal/rag"
	"github.com/securecodelabs/aiagent-public/internal/tools"
	"github.com/securecodelabs/aiagent-public/internal/workspace"
)

func main() {
	configPath := flag.String("config", "config.yaml", "path to the main config file")
	goalsPath := flag.String("goals", "goals.yaml", "path to the goals file")
	flag.Parse()

	if err := run(*configPath, *goalsPath); err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func run(configPath, goalsPath string) error {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	cfg, err := config.Load(configPath, goalsPath)
	if err != nil {
		return err
	}
	if cfg.RAG.Enabled {
		if err := rag.ValidateConnection(cfg.RAG); err != nil {
			return err
		}
	}

	logger := observability.NewLogger()
	handler := observability.NewCallbackHandler(logger)

	// Shared holder for the current goal's working directory: the runner sets it
	// per goal and the shell tool runs commands there by default. All goal
	// directories remain accessible within the shared sandbox workspace.
	workdir := &workspace.Dir{}

	shellTool, err := tools.NewShellTool(cfg.Tools.Shell, cfg.Agent.WorkspaceDir, workdir)
	if err != nil {
		return fmt.Errorf("init shell tool: %w", err)
	}

	// The executor and verifier may run on different models (see
	// openai.executor_model / verifier_model), so build each from its own
	// resolved OpenAI config.
	execCfg := cfg.OpenAI.WithModel(cfg.OpenAI.ExecutorModel).WithTemperature(cfg.OpenAI.ExecutorTemperature)
	verifierCfg := cfg.OpenAI.WithModel(cfg.OpenAI.VerifierModel).WithTemperature(cfg.OpenAI.VerifierTemperature)
	logger.Info("models",
		"executor", execCfg.Model, "executor_temp", execCfg.Temperature,
		"verifier", verifierCfg.Model, "verifier_temp", verifierCfg.Temperature)

	// The executor runs tools, so disable parallel tool calls to dodge the
	// OpenAI/eino pairing bug that 400s a run when a parallel tool response goes
	// missing. The verifier makes tool-less calls, where that field is invalid,
	// so it gets its own plain model. Both are paced to smooth request bursts.
	execModel, err := llm.NewChatModel(ctx, execCfg, llm.WithoutParallelToolCalls())
	if err != nil {
		return fmt.Errorf("executor model initialization failed; check model configuration")
	}
	execModel = llm.NewPacedModel(execModel, cfg.Agent.LLMCallPause, cfg.Agent.MaxRateLimitRetries, logger)

	verifierModel, err := llm.NewChatModel(ctx, verifierCfg)
	if err != nil {
		return fmt.Errorf("verifier model initialization failed; check model configuration")
	}
	verifierModel = llm.NewPacedModel(verifierModel, cfg.Agent.LLMCallPause, cfg.Agent.MaxRateLimitRetries, logger)

	searchTool, err := tools.NewSearchTool(ctx, cfg.Tools.Search)
	if err != nil {
		return fmt.Errorf("init search tool: %w", err)
	}
	// Guard each tool against identical-call loops (small models re-issue the same
	// command/search dozens of times, burning steps and bloating the transcript).
	shellTool = tools.GuardLoops(shellTool, cfg.Agent.MaxToolCallRepeats)
	searchTool = tools.GuardLoops(searchTool, cfg.Agent.MaxToolCallRepeats)
	toolset := []tool.BaseTool{shellTool, searchTool}

	// Optional RAG knowledge base: expose search_docs only when enabled
	// and the backend passes preflight. A missing/offline store or unloaded
	// embedding model is a warning, not a fatal error — the agent then runs
	// exactly as it does with rag disabled.
	ragActive := false
	if cfg.RAG.Enabled {
		if docsTool, err := buildDocsTool(ctx, cfg); err != nil {
			logger.Warn("rag knowledge base disabled for this run")
		} else {
			toolset = append(toolset, docsTool)
			ragActive = true
			logger.Info("rag knowledge base enabled",
				"collection", cfg.RAG.CollectionName, "top_k", cfg.RAG.TopK, "embedding_model", cfg.RAG.EmbeddingModel)
		}
	}

	executor, err := agent.NewExecutor(ctx, execModel, toolset, cfg.Agent.MaxSteps, handler)
	if err != nil {
		return fmt.Errorf("init executor: %w", err)
	}
	verifier := agent.NewVerifier(verifierModel, cfg.Agent.MaxTranscriptBytes)

	// Optional post-goal analyst: a tool-less model that replaces each goal's raw
	// answer with a cumulative analysis carried forward to later goals.
	var analyst agent.Analyst
	if cfg.Analysis.Enabled {
		analystCfg := cfg.OpenAI.WithModel(cfg.Analysis.Model)
		logger.Info("analysis enabled", "model", analystCfg.Model, "dir", cfg.Analysis.Dir)
		analystModel, err := llm.NewChatModel(ctx, analystCfg)
		if err != nil {
			return fmt.Errorf("analyst model initialization failed; check model configuration")
		}
		analystModel = llm.NewPacedModel(analystModel, cfg.Agent.LLMCallPause, cfg.Agent.MaxRateLimitRetries, logger)
		analyst = agent.NewAnalyst(analystModel, cfg.Agent.MaxTranscriptBytes)
	}

	// The runner prints each goal's recorded documents and results to stdout
	// as goals complete; the analyst's cumulative analysis is
	// carried forward to later goals' model context and written to files, but not
	// printed.
	runner := agent.NewRunner(executor, verifier, analyst, cfg.Agent, ragActive, workdir, cfg.Analysis.Dir, cfg.Report.Files, os.Stdout, logger)

	if _, err := runner.Run(ctx, cfg.Goals); err != nil {
		// Provider/tool errors may echo requests, credentials, or task content.
		return fmt.Errorf("agent run failed; check the last lifecycle event, model connectivity, and goal limits")
	}
	fmt.Println("\nAll goals achieved.")
	return nil
}

// buildDocsTool constructs the RAG search_docs tool: an embedder against
// the local endpoint, a preflight that the backend is usable, a qdrant retriever,
// and the loop-guarded tool. Any failure is returned so the caller can skip
// retrieval for the run instead of aborting.
func buildDocsTool(ctx context.Context, cfg *config.Config) (tool.BaseTool, error) {
	emb, err := rag.NewEmbedder(cfg.OpenAI, cfg.RAG)
	if err != nil {
		return nil, err
	}
	if err := rag.Preflight(ctx, cfg.RAG, emb); err != nil {
		return nil, err
	}
	ret, err := rag.NewRetriever(ctx, cfg.RAG, emb)
	if err != nil {
		return nil, err
	}
	docsTool, err := tools.NewDocsSearchTool(ret, cfg.RAG.TopK, cfg.RAG.MaxCharsPerDoc)
	if err != nil {
		return nil, err
	}
	return tools.GuardLoops(docsTool, cfg.Agent.MaxToolCallRepeats), nil
}
