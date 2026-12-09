// Package agent runs goals to completion: a ReAct executor works one goal at a
// time and an LLM verifier judges completion. Goals run sequentially in the
// order given; each goal receives the verified summaries of the goals before it.
package agent

import (
	"context"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/cloudwego/eino/compose"
	"github.com/cloudwego/eino/schema"

	"github.com/securecodelabs/aiagent-public/internal/config"
	"github.com/securecodelabs/aiagent-public/internal/workspace"
)

// Executor runs one ReAct pass over a conversation and returns the messages the
// run produced: intermediate tool-call steps and tool results in order, with the
// final assistant answer last. Tool results are what let the verifier judge on
// real command output instead of the model's own claims.
type Executor interface {
	Execute(ctx context.Context, messages []*schema.Message) ([]*schema.Message, error)
}

// Verifier judges whether a goal is verifiably complete given the transcript.
type Verifier interface {
	Verify(ctx context.Context, goal config.Goal, transcript []*schema.Message) (Verdict, error)
}

// Analyst synthesizes a cumulative analysis of a verified goal — its work read
// against the analyses of all prior goals — with recommendations for the next
// goal. Its output replaces the raw final answer as the summary carried forward.
type Analyst interface {
	Analyze(ctx context.Context, goal config.Goal, transcript []*schema.Message, prior []Result, next *config.Goal) (string, error)
}

// Verdict is the judge's decision on a goal, parsed from its JSON reply.
type Verdict struct {
	Done   bool   `json:"done"`
	Reason string `json:"reason"` // what's missing, or how the evidence proves completion
}

// Result is a completed goal's evidence summary, fed forward into later goals.
type Result struct {
	GoalID  string
	Summary string
}

// goalFailedError marks a goal that exhausted its attempts, so callers can tell
// "goal not achieved" from an infrastructure failure.
type goalFailedError struct {
	GoalID   string
	Attempts int
}

func (e *goalFailedError) Error() string {
	return fmt.Sprintf("goal %q not achieved after %d attempts", e.GoalID, e.Attempts)
}

// Runner works a list of goals to completion, one at a time. Rate limits are
// absorbed below it, at the model-call boundary (see llm.NewPacedModel), so the
// runner deals only in "ran / didn't run" and "verified / not verified".
type Runner struct {
	exec         Executor
	ver          Verifier
	analyst      Analyst // optional; when nil, the raw final answer is carried forward
	maxAttempts  int
	minSteps     int                 // global floor on tool commands before a goal may complete
	workspaceDir string              // base dir; each goal gets workspaceDir/<goal-id> (empty = off)
	workdir      *workspace.Dir      // shared with the shell tool: the current goal's dir
	analysisDir  string              // where per-goal analysis files are written
	reportFiles  []config.ReportFile // findings sources printed to out after each goal
	ragActive    bool                // the search_docs tool is bound; mention it in the prompt
	out          io.Writer           // operator-facing findings sink (stdout); never nil
	log          *slog.Logger

	// The per-goal attempt loop (execute → gate → verify → feedback), compiled
	// once as an Eino Pregel graph on first use. See graph.go.
	graphOnce     sync.Once
	graphRunnable compose.Runnable[*goalState, *goalState]
	graphErr      error
}

// NewRunner builds a Runner from the executor, verifier, optional analyst, and
// agent settings. A nil analyst disables post-goal analysis (the raw answer is
// carried forward unchanged). reportFiles are the findings sources printed to
// out after each goal (see renderReport); a nil out discards that output.
func NewRunner(exec Executor, ver Verifier, analyst Analyst, cfg config.Agent, ragActive bool, workdir *workspace.Dir, analysisDir string, reportFiles []config.ReportFile, out io.Writer, log *slog.Logger) *Runner {
	if out == nil {
		out = io.Discard
	}
	return &Runner{
		exec:         exec,
		ver:          ver,
		analyst:      analyst,
		maxAttempts:  cfg.MaxAttemptsPerGoal,
		minSteps:     cfg.MinSteps,
		workspaceDir: cfg.WorkspaceDir,
		workdir:      workdir,
		analysisDir:  analysisDir,
		reportFiles:  reportFiles,
		ragActive:    ragActive,
		out:          out,
		log:          log,
	}
}

// Run works the goals in order, feeding each one the verified summaries of the
// goals before it. It stops at the first goal it cannot achieve, returning the
// results gathered so far and an error naming that goal.
func (r *Runner) Run(ctx context.Context, goals []config.Goal) ([]Result, error) {
	results := make([]Result, 0, len(goals))
	for i := range goals {
		var next *config.Goal
		if i+1 < len(goals) {
			next = &goals[i+1]
		}
		summary, err := r.achieveGoal(ctx, goals[i], results, next)
		if err != nil {
			return results, err
		}
		results = append(results, Result{GoalID: goals[i].ID, Summary: summary})
		r.reportFindings(goals[i].ID)
	}
	return results, nil
}

// reportFindings prints the current contents of the configured findings sources
// (documents and checked results) to the operator after a goal completes.
// This is the operator-facing output: the raw evidence the goals recorded, shown
// verbatim and kept separate from the analyst's cumulative analysis, which feeds
// later goals' model context but is not printed. Sources with nothing recorded
// yet are skipped, so nothing prints until findings exist.
func (r *Runner) reportFindings(goalID string) {
	report := renderReport(r.reportFiles)
	if report == "" {
		return
	}
	fmt.Fprintf(r.out, "\n########## findings after %s ##########\n%s\n", goalID, report)
}

// achieveGoal loops ReAct run -> verify -> feedback until the goal is verified
// complete or attempts run out. prior holds the summaries of already-completed
// goals. Returns the final assistant answer (with evidence).
func (r *Runner) achieveGoal(ctx context.Context, goal config.Goal, prior []Result, next *config.Goal) (string, error) {
	// Give the goal its own directory and point the shell tool's default working
	// directory at it, so every file the goal creates stays contained there (the
	// system prompt tells the model to keep all files in its working directory).
	goalDir := r.goalDir(goal.ID)
	if goalDir != "" {
		// A goal with no reuse_output must regenerate fresh each run: clear any
		// deliverable a previous run left behind, so it can't be re-verified as this
		// run's work and the output.md deliverable gate starts from a clean slate.
		// (reuse_output goals keep their dir on purpose — that's the whole point.)
		if goal.ReuseOutput == "" {
			if err := os.RemoveAll(goalDir); err != nil {
				return "", fmt.Errorf("goal %q: clear workspace dir: %w", goal.ID, err)
			}
		}
		if err := os.MkdirAll(goalDir, 0o750); err != nil {
			return "", fmt.Errorf("goal %q: create workspace dir: %w", goal.ID, err)
		}
		if r.workdir != nil {
			r.workdir.Set(goalDir)
		}
	}

	// Preserve & reuse: if this goal declares an output path that already holds
	// content, we may skip the (expensive) execution and reuse the preserved
	// notes. But don't trust the file blindly — a prior run may have left junk or
	// a partial write — so run the verifier over the contents (framed as a real
	// tool result, the trustworthy kind of evidence) and only skip if it actually
	// meets the goal's success criteria. If it fails, fall through and regenerate.
	// On a skip the analyst still runs first so the carried-forward summary is
	// built before the later goals start.
	if goal.ReuseOutput != "" {
		if preserved := readFindings(goal.ReuseOutput); preserved != "" {
			transcript := []*schema.Message{
				schema.ToolMessage(fmt.Sprintf("contents of %s:\n%s", goal.ReuseOutput, preserved),
					"preserved-output", schema.WithToolName("cat")),
			}
			verdict, err := r.verify(ctx, goal, transcript)
			if err != nil {
				return "", err
			}
			if verdict.Done {
				r.log.Info("goal output preserved and verified; skipping execution and reusing",
					"goal", goal.ID, "path", goal.ReuseOutput)
				return r.summarize(ctx, goal, preserved, transcript, prior, next)
			}
			r.log.Info("preserved output failed verification; regenerating",
				"goal", goal.ID, "path", goal.ReuseOutput, "reason", verdict.Reason)
		} else {
			r.log.Info("goal output not present; running normally", "goal", goal.ID, "path", goal.ReuseOutput)
		}
		// A reuse_output goal reaching here is regenerating (its preserved output was
		// absent or failed verification). Its dir was deliberately NOT cleared at the
		// top, so a stale deliverable may linger and fool the output.md gate into
		// thinking this run produced one — clear it so the regeneration starts clean.
		if goalDir != "" {
			if err := os.RemoveAll(goalDir); err != nil {
				return "", fmt.Errorf("goal %q: clear stale workspace: %w", goal.ID, err)
			}
			if err := os.MkdirAll(goalDir, 0o750); err != nil {
				return "", fmt.Errorf("goal %q: recreate workspace dir: %w", goal.ID, err)
			}
		}
	}

	// The attempt loop — run → min-steps gate → verify → feedback, retried until
	// verified or the attempt budget runs out — is an Eino Pregel graph (see
	// graph.go). It threads one goalState through its nodes and gate branches; the
	// runner reads back whether the goal was accepted (with the answer and carried
	// progress folded into the summary) or exhausted its attempts.
	g, err := r.attemptGraph()
	if err != nil {
		return "", fmt.Errorf("goal %q: compile attempt graph: %w", goal.ID, err)
	}
	final, err := g.Invoke(ctx, &goalState{
		goal:          goal,
		prior:         prior,
		next:          next,
		goalDir:       goalDir,
		minSteps:      goal.EffectiveMinSteps(r.minSteps),
		expectsOutput: strings.Contains(strings.ToLower(goal.Description+" "+goal.SuccessCriteria), "output.md"),
		attempt:       1,
	})
	if err != nil {
		return "", err
	}
	if final.succeeded {
		// Fold the carried progress into the final summary so it reflects the whole
		// goal, not just the last (possibly short) consolidation attempt.
		return r.summarize(ctx, goal, final.doneAnswer, final.steps, withProgress(prior, goal.ID, final.carried), next)
	}
	return "", &goalFailedError{GoalID: goal.ID, Attempts: r.maxAttempts}
}

// summarizeProgress compacts an attempt's work — cumulatively over the prior
// carried summary — into the context carried into the next attempt, reusing the
// analyst. note is what is still missing (the verifier's reason, or the min-steps
// prompt). With no analyst it falls back to the prior summary plus that note.
//
// Unlike summarize, this runs INSIDE the attempt graph (from a feedback node), so a
// cancelled context needs no explicit guard: eino aborts the graph run at the next
// super-step boundary and surfaces context.Canceled from Invoke. A best-effort
// analyst failure is therefore always safe to swallow (keep the prior summary).
func (r *Runner) summarizeProgress(ctx context.Context, goal config.Goal, steps []*schema.Message, carried, note string, prior []Result) string {
	if r.analyst != nil {
		// Pass the goal itself as "next" so the analyst frames its output as what
		// remains to finish THIS goal, and inject the prior carried summary so the
		// new one is cumulative.
		if summary, err := r.analyst.Analyze(ctx, goal, steps, withProgress(prior, goal.ID, carried), &goal); err == nil {
			return joinNote(strings.TrimSpace(summary), note)
		} else {
			r.log.Warn("progress summary failed; keeping the prior summary", "goal", goal.ID, "err", err)
		}
	}
	return joinNote(strings.TrimSpace(carried), note)
}

// withProgress appends the carried progress as an extra prior Result, so the
// analyst builds on it cumulatively. Returns prior unchanged when carried is empty.
func withProgress(prior []Result, goalID, carried string) []Result {
	if carried == "" {
		return prior
	}
	return append(append([]Result{}, prior...), Result{GoalID: goalID + " — progress so far", Summary: carried})
}

func joinNote(summary, note string) string {
	note = strings.TrimSpace(note)
	switch {
	case note == "":
		return summary
	case summary == "":
		return note
	default:
		return summary + "\n\n" + note
	}
}

// goalDir returns this goal's dedicated working directory (workspaceDir/<goal-id>),
// or "" when no workspace base is configured (which disables the per-goal dir).
func (r *Runner) goalDir(goalID string) string {
	if r.workspaceDir == "" {
		return ""
	}
	return filepath.Join(r.workspaceDir, goalID)
}

// verify runs the judge. Any verifier error other than a cancelled context is
// treated as "not done" rather than aborting the run, so a transient judge
// failure costs the goal a retry instead of the whole run. Rate limits are
// waited out below, at the model-call boundary, before they reach here.
func (r *Runner) verify(ctx context.Context, goal config.Goal, msgs []*schema.Message) (Verdict, error) {
	verdict, err := r.ver.Verify(ctx, goal, msgs)
	if err == nil {
		return verdict, nil
	}
	if ctx.Err() != nil {
		return Verdict{}, ctx.Err()
	}
	r.log.Warn("verifier failed, treating goal as not done", "goal", goal.ID, "err", err)
	return Verdict{Reason: "verification could not be performed"}, nil
}

// summarize turns a verified goal's result into the summary carried forward. With
// an analyst configured, it replaces the raw answer with a cumulative analysis of
// the engagement so far (this goal read against all prior ones, with
// recommendations for the next goal) and writes that analysis to a file. A failed
// analysis is best-effort — it falls back to the raw answer, so a goal is never
// lost to an analysis error — EXCEPT a cancelled context, which is returned as an
// error so a Ctrl-C is never reported as a completed goal/engagement.
func (r *Runner) summarize(ctx context.Context, goal config.Goal, answer string, transcript []*schema.Message, prior []Result, next *config.Goal) (string, error) {
	if r.analyst == nil {
		return answer, nil
	}
	analysis, err := r.analyst.Analyze(ctx, goal, transcript, prior, next)
	if err != nil {
		if ctx.Err() != nil {
			return "", ctx.Err() // a real abort, not a best-effort analyst failure
		}
		r.log.Warn("analysis failed, carrying the raw answer forward", "goal", goal.ID, "err", err)
		return answer, nil
	}
	if strings.TrimSpace(analysis) == "" {
		// An empty analysis carries no context forward and would write a useless
		// 0-byte file; fall back to the raw answer instead.
		r.log.Warn("analysis was empty, carrying the raw answer forward", "goal", goal.ID)
		return answer, nil
	}
	if err := r.writeAnalysis(goal.ID, analysis); err != nil {
		r.log.Warn("could not write analysis file", "goal", goal.ID, "err", err)
	}
	r.log.Info("goal analyzed", "goal", goal.ID)
	return analysis, nil
}

// writeAnalysis persists a goal's analysis to analysisDir/<goal-id>.md.
func (r *Runner) writeAnalysis(goalID, analysis string) error {
	if r.analysisDir == "" {
		return nil
	}
	if err := os.MkdirAll(r.analysisDir, 0o750); err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(r.analysisDir, goalID+".md"), []byte(analysis), 0o600)
}

// lastAssistantMessage returns the last assistant message in steps — the run's
// final answer. On natural ReAct termination that is the last message, but a run
// cut off at the step limit ends with trailing tool results, so scan back past
// them. Returns nil if steps holds no assistant message.
func lastAssistantMessage(steps []*schema.Message) *schema.Message {
	for i := len(steps) - 1; i >= 0; i-- {
		if steps[i] != nil && steps[i].Role == schema.Assistant {
			return steps[i]
		}
	}
	return nil
}

// countToolCalls totals the tool invocations across a run's messages, measuring
// how much real work (commands, searches) the agent actually did.
func countToolCalls(steps []*schema.Message) int {
	n := 0
	for _, m := range steps {
		if m != nil {
			n += len(m.ToolCalls)
		}
	}
	return n
}
