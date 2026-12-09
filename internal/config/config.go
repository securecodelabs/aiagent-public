// Package config loads and validates the agent configuration from external
// YAML files (config.yaml + goals.yaml) via viper. A gitignored
// config.yaml.local next to config.yaml, when present, overrides its values,
// so secrets like the API key stay out of version control.
package config

import (
	"errors"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/spf13/viper"
)

type Config struct {
	OpenAI   OpenAI   `mapstructure:"openai"`
	Agent    Agent    `mapstructure:"agent"`
	Tools    Tools    `mapstructure:"tools"`
	Analysis Analysis `mapstructure:"analysis"`
	Report   Report   `mapstructure:"report"`
	RAG      RAG      `mapstructure:"rag"`
	Goals    []Goal   `mapstructure:"goals"`
}

type OpenAI struct {
	APIKey string `mapstructure:"api_key"`
	Model  string `mapstructure:"model"`
	// ExecutorModel and VerifierModel optionally override Model for each role, so
	// the token-heavy executor and the one-shot verifier can run on different
	// models (e.g. a high-TPM model for the executor, a stronger one for the
	// judge). Empty falls back to Model.
	ExecutorModel string  `mapstructure:"executor_model"`
	VerifierModel string  `mapstructure:"verifier_model"`
	BaseURL       string  `mapstructure:"base_url"`
	Temperature   float32 `mapstructure:"temperature"`
	// ExecutorTemperature and VerifierTemperature optionally override Temperature
	// per role. A pointer so "unset" (nil) falls back to Temperature rather than
	// forcing 0.0. The executor benefits from a little warmth to avoid greedy
	// repetition loops; the verifier is usually kept cold for deterministic
	// judging.
	ExecutorTemperature *float32 `mapstructure:"executor_temperature"`
	VerifierTemperature *float32 `mapstructure:"verifier_temperature"`
	// MaxTokens is a hard, provider-enforced cap on tokens generated per response
	// (0 = no cap). It bounds any runaway or repeating output at the source —
	// something a prompt alone can't guarantee — and also limits per-call output
	// tokens, which eases rate limits.
	MaxTokens int           `mapstructure:"max_tokens"`
	Timeout   time.Duration `mapstructure:"timeout"`
}

// WithModel returns a copy of the config using name as the model, or the base
// Model when name is empty. It lets the executor and verifier share every
// OpenAI setting except which model they call.
func (o OpenAI) WithModel(name string) OpenAI {
	if name != "" {
		o.Model = name
	}
	return o
}

// WithTemperature returns a copy of the config using t as the temperature, or
// the base Temperature when t is nil. Composes with WithModel so each role can
// override model and temperature independently.
func (o OpenAI) WithTemperature(t *float32) OpenAI {
	if t != nil {
		o.Temperature = *t
	}
	return o
}

type Agent struct {
	MaxAttemptsPerGoal  int           `mapstructure:"max_attempts_per_goal"`
	MaxSteps            int           `mapstructure:"max_steps"`
	MinSteps            int           `mapstructure:"min_steps"`
	MaxRateLimitRetries int           `mapstructure:"max_rate_limit_retries"`
	LLMCallPause        time.Duration `mapstructure:"llm_call_pause"`
	// MaxTranscriptBytes caps the transcript embedded in the verifier and analyst
	// prompts. A long goal accumulates dozens of tool calls; sending the whole
	// transcript overflows a small model's context window (the call fails and the
	// goal can never be verified). Only the most recent bytes are kept. 0 = no cap.
	MaxTranscriptBytes int `mapstructure:"max_transcript_bytes"`
	// MaxToolCallRepeats bounds how many times a tool may be called with the exact
	// same arguments in a row before the runtime short-circuits with a nudge instead
	// of executing. Stops the identical-call loops small models fall into (which burn
	// steps and bloat the transcript). 0 = disabled.
	MaxToolCallRepeats int `mapstructure:"max_tool_call_repeats"`
	// WorkspaceDir is the base directory under which each goal gets its own
	// subdirectory (<workspace_dir>/<goal-id>). The runner creates it and points
	// the shell tool's default working directory there, so a goal's files stay
	// contained instead of scattering across the host.
	WorkspaceDir string `mapstructure:"workspace_dir"`
}

type Tools struct {
	Shell  Shell  `mapstructure:"shell"`
	Search Search `mapstructure:"search"`
}

type Shell struct {
	Timeout        time.Duration `mapstructure:"timeout"`
	MaxOutputBytes int           `mapstructure:"max_output_bytes"`
}

type Search struct {
	MaxResults int           `mapstructure:"max_results"`
	Timeout    time.Duration `mapstructure:"timeout"`
	Region     string        `mapstructure:"region"`
}

// Analysis configures the post-goal analyst: after a goal is verified, an LLM
// synthesizes a cumulative analysis (the goal in the context of all prior ones)
// with recommendations for the next goal. Its output replaces the raw final
// answer as the summary carried forward, and is written to Dir/<goal-id>.md.
type Analysis struct {
	Enabled bool   `mapstructure:"enabled"`
	Model   string `mapstructure:"model"` // empty falls back to openai.model
	Dir     string `mapstructure:"dir"`   // where per-goal analysis files are written
}

// ReportFile is one findings source printed to the operator after each goal: a
// human label and the file or directory the goals save it to (e.g. Assets ->
// /tmp/aiagent/collect-assets/output.md). When the path is a directory, every
// file under it is shown.
type ReportFile struct {
	Label string `mapstructure:"label"`
	Path  string `mapstructure:"path"`
}

// Report configures the per-goal findings printed to stdout: the concrete
// documents and results the goals record, shown verbatim after
// each goal so the operator sees the raw evidence. This is deliberately separate
// from the analyst's prose, which feeds later goals' model context but is not
// printed.
type Report struct {
	Files []ReportFile `mapstructure:"files"`
}

// RAG configures the optional retrieval-augmented knowledge base: a persistent
// Qdrant vector store of user-selected reference documents that the agent can query at runtime through the
// search_docs tool. It is disabled by default; when disabled the agent
// behaves exactly as before and no vector store or embedder is contacted.
//
// Ingest (offline, `make ingest`) and query (runtime) must agree on the
// embedding model and its dimension: the Qdrant collection is created with a
// fixed vector size, so changing EmbeddingModel/EmbeddingDims means recreating
// the collection and re-ingesting.
type RAG struct {
	Enabled bool `mapstructure:"enabled"`
	// QdrantURL is the Qdrant gRPC endpoint (host:port, e.g. localhost:6334).
	// Remote endpoints require https://; plaintext is limited to loopback.
	QdrantURL string `mapstructure:"qdrant_url"`
	// Prefer QDRANT_API_KEY over storing credentials in YAML.
	QdrantAPIKey string `mapstructure:"qdrant_api_key"`
	// CollectionName is the Qdrant collection holding the corpus chunks.
	CollectionName string `mapstructure:"collection_name"`
	// EmbeddingModel is the embedding model served by the OpenAI-compatible
	// endpoint (openai.base_url, e.g. LM Studio) used for both ingest and query.
	EmbeddingModel string `mapstructure:"embedding_model"`
	// EmbeddingDims is the vector dimension the collection is created with; it
	// must equal what EmbeddingModel actually returns (verified at ingest time).
	EmbeddingDims int `mapstructure:"embedding_dims"`
	// TopK is how many chunks a retrieval returns; keep small to bound how much
	// retrieved text enters the already-large transcript.
	TopK int `mapstructure:"top_k"`
	// MaxCharsPerDoc clips each returned chunk in the tool output, a second bound
	// on context growth.
	MaxCharsPerDoc int `mapstructure:"max_chars_per_doc"`
	// CorpusDir is where the collector clones repos / writes fetched pages, and
	// where the ingester reads the corpus from.
	CorpusDir string `mapstructure:"corpus_dir"`
	// ChunkSize and ChunkOverlap control the markdown-aware splitter (in runes).
	// Overlap must be smaller than size.
	ChunkSize    int `mapstructure:"chunk_size"`
	ChunkOverlap int `mapstructure:"chunk_overlap"`
	// Sources are the web materials the collector ingests.
	Sources []RAGSource `mapstructure:"sources"`
}

// RAGSource is one web material to collect into the corpus: either a git repo
// (cloned/pulled) or a single page (fetched and reduced to markdown). License is
// recorded for provenance and attached to every chunk's metadata.
type RAGSource struct {
	Kind    string `mapstructure:"kind"` // "git" or "page"
	URL     string `mapstructure:"url"`
	License string `mapstructure:"license"`
	// Subdir, for a git source, restricts ingestion to a subdirectory of the cloned
	// repo (e.g. "docs") so a large multi-topic repo contributes only
	// its relevant part instead of bloating the store. Empty ingests the whole repo;
	// it has no effect on a page source.
	Subdir string `mapstructure:"subdir"`
}

// Goal is one unit of work. Goals run in the order they appear; each receives
// the verified summaries of the goals before it.
type Goal struct {
	ID              string `mapstructure:"id"`
	Description     string `mapstructure:"description"`
	SuccessCriteria string `mapstructure:"success_criteria"`
	// MinSteps, when set, overrides agent.min_steps for this goal: the minimum
	// number of tool commands the agent must run before the goal can be
	// accepted as complete. A pointer so an unset field falls back to the
	// global default instead of forcing 0. Use it to demand thoroughness on
	// discovery goals while leaving short goals ungated.
	MinSteps *int `mapstructure:"min_steps"`
	// ReuseOutput, when set, names the file or directory this goal produces. If
	// that path already exists and is non-empty when the runner reaches the goal,
	// the goal's execution is skipped and its preserved contents are reused
	// (analyzed to build the carried-forward summary) instead of re-running the
	// work. Use it for expensive, idempotent knowledge goals whose notes are
	// worth keeping across runs.
	ReuseOutput string `mapstructure:"reuse_output"`
}

// EffectiveMinSteps resolves this goal's minimum tool-command floor, preferring
// the per-goal override and falling back to the global agent default.
func (g Goal) EffectiveMinSteps(global int) int {
	if g.MinSteps != nil {
		return *g.MinSteps
	}
	return global
}

// Load reads configPath (plus an optional gitignored configPath+".local" override)
// and goalsPath, applies defaults and the OPENAI_API_KEY env binding, then validates.
func Load(configPath, goalsPath string) (*Config, error) {
	v := viper.New()

	v.SetDefault("openai.model", "gpt-4o")
	v.SetDefault("openai.max_tokens", 0)
	v.SetDefault("openai.timeout", "120s")
	v.SetDefault("agent.max_attempts_per_goal", 3)
	v.SetDefault("agent.max_steps", 24)
	v.SetDefault("agent.min_steps", 0)
	v.SetDefault("agent.max_rate_limit_retries", 10)
	v.SetDefault("agent.llm_call_pause", "1s")
	v.SetDefault("agent.max_transcript_bytes", 48000)
	v.SetDefault("agent.max_tool_call_repeats", 3)
	v.SetDefault("agent.workspace_dir", "/tmp/aiagent")
	v.SetDefault("tools.shell.timeout", "60s")
	v.SetDefault("tools.shell.max_output_bytes", 20000)
	v.SetDefault("tools.search.max_results", 5)
	v.SetDefault("tools.search.timeout", "30s")
	v.SetDefault("tools.search.region", "wt-wt")
	v.SetDefault("analysis.enabled", false)
	v.SetDefault("analysis.dir", "/tmp/aiagent/analysis")
	v.SetDefault("rag.enabled", false)
	v.SetDefault("rag.qdrant_url", "localhost:6334")
	v.SetDefault("rag.collection_name", "reference_docs")
	v.SetDefault("rag.embedding_model", "text-embedding-nomic-embed-text-v1.5")
	v.SetDefault("rag.embedding_dims", 768)
	v.SetDefault("rag.top_k", 5)
	v.SetDefault("rag.max_chars_per_doc", 1500)
	v.SetDefault("rag.corpus_dir", "./corpus")
	v.SetDefault("rag.chunk_size", 1200)
	v.SetDefault("rag.chunk_overlap", 150)
	v.SetDefault("report.files", []map[string]string{
		{"label": "Summary", "path": "/tmp/aiagent/write-summary/output.md"},
	})

	// all config files are YAML; without this viper would refuse the ".local"
	// extension it cannot map to a format
	v.SetConfigType("yaml")

	v.SetConfigFile(configPath)
	if err := v.ReadInConfig(); err != nil {
		return nil, fmt.Errorf("read %s: %w", configPath, err)
	}
	// merged after the base config so its values win
	if localPath := configPath + ".local"; fileExists(localPath) {
		v.SetConfigFile(localPath)
		if err := v.MergeInConfig(); err != nil {
			return nil, fmt.Errorf("read %s: %w", localPath, err)
		}
	}
	v.SetConfigFile(goalsPath)
	if err := v.MergeInConfig(); err != nil {
		return nil, fmt.Errorf("read %s: %w", goalsPath, err)
	}

	if err := v.BindEnv("openai.api_key", "OPENAI_API_KEY"); err != nil {
		return nil, err
	}

	if err := v.BindEnv("rag.qdrant_api_key", "QDRANT_API_KEY"); err != nil {
		return nil, err
	}
	var cfg Config
	if err := v.Unmarshal(&cfg); err != nil {
		return nil, fmt.Errorf("unmarshal config: %w", err)
	}
	// A local or OpenAI-compatible server (base_url set) ignores the API key, so
	// none is required to run against one — e.g. LM Studio. Fill a harmless
	// placeholder the client can send when the config leaves the key empty.
	if cfg.OpenAI.APIKey == "" && cfg.OpenAI.BaseURL != "" {
		cfg.OpenAI.APIKey = "not-needed"
	}
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	return &cfg, nil
}

func fileExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && !info.IsDir()
}

func (c *Config) validate() error {
	if c.OpenAI.APIKey == "" {
		return errors.New("openai api key missing: set openai.api_key or the OPENAI_API_KEY environment variable, or set openai.base_url to a local/compatible server (e.g. LM Studio) that needs no key")
	}
	if len(c.Goals) == 0 {
		return errors.New("no goals configured")
	}
	if c.OpenAI.MaxTokens < 0 {
		return errors.New("openai.max_tokens must be >= 0 (0 = no cap)")
	}
	if c.Agent.MaxAttemptsPerGoal < 1 {
		return errors.New("agent.max_attempts_per_goal must be >= 1")
	}
	if c.Agent.MaxSteps < 1 {
		return errors.New("agent.max_steps must be >= 1")
	}
	if c.Agent.MaxRateLimitRetries < 1 {
		return errors.New("agent.max_rate_limit_retries must be >= 1")
	}
	if c.Agent.LLMCallPause < 0 {
		return errors.New("agent.llm_call_pause must be >= 0")
	}
	if c.Agent.MinSteps < 0 {
		return errors.New("agent.min_steps must be >= 0")
	}
	if c.Agent.MaxTranscriptBytes < 0 {
		return errors.New("agent.max_transcript_bytes must be >= 0 (0 = no cap)")
	}
	if c.Agent.MaxToolCallRepeats < 0 {
		return errors.New("agent.max_tool_call_repeats must be >= 0 (0 = disabled)")
	}
	if c.Analysis.Enabled && c.Analysis.Dir == "" {
		return errors.New("analysis.dir must be set when analysis.enabled is true")
	}
	if c.Tools.Shell.Timeout <= 0 {
		return errors.New("tools.shell.timeout must be > 0 (a non-positive timeout makes every command time out instantly)")
	}
	if c.Tools.Shell.MaxOutputBytes <= 0 {
		return errors.New("tools.shell.max_output_bytes must be > 0")
	}
	if c.Tools.Search.Timeout <= 0 {
		return errors.New("tools.search.timeout must be > 0")
	}
	if err := c.RAG.validate(); err != nil {
		return err
	}
	ids := make(map[string]struct{}, len(c.Goals))
	for _, g := range c.Goals {
		if g.ID == "" {
			return fmt.Errorf("goal %q has no id", g.Description)
		}
		// The id becomes a directory under workspace_dir and is passed to
		// os.RemoveAll, so it must be a single, contained path segment.
		if strings.ContainsAny(g.ID, `/\`) || g.ID == "." || g.ID == ".." {
			return fmt.Errorf("goal %q: id must be a single path segment with no slashes or \"..\" (it names a directory under workspace_dir)", g.ID)
		}
		if g.Description == "" {
			return fmt.Errorf("goal %q has no description", g.ID)
		}
		if g.MinSteps != nil && *g.MinSteps < 0 {
			return fmt.Errorf("goal %q: min_steps must be >= 0", g.ID)
		}
		if _, dup := ids[g.ID]; dup {
			return fmt.Errorf("duplicate goal id %q", g.ID)
		}
		ids[g.ID] = struct{}{}
	}
	return nil
}

// validate checks the RAG settings only when the feature is enabled, so a
// disabled (default) config never fails on unset RAG fields.
func (r RAG) validate() error {
	if !r.Enabled {
		return nil
	}
	if r.QdrantURL == "" {
		return errors.New("rag.qdrant_url must be set when rag.enabled is true")
	}
	if r.CollectionName == "" {
		return errors.New("rag.collection_name must be set when rag.enabled is true")
	}
	if r.EmbeddingModel == "" {
		return errors.New("rag.embedding_model must be set when rag.enabled is true")
	}
	if r.EmbeddingDims < 1 {
		return errors.New("rag.embedding_dims must be >= 1 when rag.enabled is true")
	}
	if r.TopK < 1 {
		return errors.New("rag.top_k must be >= 1 when rag.enabled is true")
	}
	if r.MaxCharsPerDoc < 1 {
		return errors.New("rag.max_chars_per_doc must be >= 1 when rag.enabled is true")
	}
	if r.CorpusDir == "" {
		return errors.New("rag.corpus_dir must be set when rag.enabled is true")
	}
	if r.ChunkSize < 1 {
		return errors.New("rag.chunk_size must be >= 1 when rag.enabled is true")
	}
	if r.ChunkOverlap < 0 || r.ChunkOverlap >= r.ChunkSize {
		return errors.New("rag.chunk_overlap must be >= 0 and < rag.chunk_size")
	}
	if len(r.Sources) == 0 {
		return errors.New("rag.sources must be non-empty when rag.enabled is true")
	}
	for i, s := range r.Sources {
		if s.Kind != "git" && s.Kind != "page" {
			return fmt.Errorf("rag.sources[%d]: kind must be \"git\" or \"page\", got %q", i, s.Kind)
		}
		if s.URL == "" {
			return fmt.Errorf("rag.sources[%d]: url must be set", i)
		}
		if s.Subdir != "" {
			if s.Kind != "git" {
				return fmt.Errorf("rag.sources[%d]: subdir is only valid for a git source", i)
			}
			// It is joined onto the clone dir and walked, so keep it inside the repo.
			if strings.HasPrefix(s.Subdir, "/") || strings.Contains(s.Subdir, "..") {
				return fmt.Errorf("rag.sources[%d]: subdir must be a relative path within the repo (no leading %q or %q)", i, "/", "..")
			}
		}
	}
	if strings.TrimSpace(r.QdrantAPIKey) == "" {
		return errors.New("set QDRANT_API_KEY when rag.enabled is true")
	}
	return nil
}
