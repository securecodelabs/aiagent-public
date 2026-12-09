package agent

// The per-goal attempt loop, assembled as an Eino Pregel graph. The imperative
// "run → gate → verify → feedback, retry" loop is expressed as nodes connected by
// branches, with a single mutable state pointer threaded through them:
//
//	START ─▶ execute ──[min_steps?]──▶ verify ──[done?]──▶ done ─▶ END
//	                     │ below                 │ not done
//	                     ▼                        ▼
//	                gate_feedback           verify_feedback
//	                     └────────▶ advance ◀────────┘
//	                                  │
//	                        [attempts left?] ──yes──▶ execute   (cycle)
//	                                  └───────no─────▶ END       (failed)
//
// The gates the design cares about — the min-steps floor and the verifier verdict
// — are the two branches. Pregel (AnyPredecessor) mode is what lets `advance` loop
// back to `execute`; WithMaxRunSteps bounds the cycle.

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/cloudwego/eino/compose"
	"github.com/cloudwego/eino/schema"

	"github.com/securecodelabs/aiagent-public/internal/config"
	"github.com/securecodelabs/aiagent-public/internal/tools"
)

// goalState is threaded through the attempt graph. One is created per goal and
// mutated in place as it flows around the loop; nodes read the inputs, evolve the
// per-attempt fields, and set the terminal flags the runner reads back.
type goalState struct {
	// Inputs, fixed for the goal.
	goal          config.Goal
	prior         []Result
	next          *config.Goal
	goalDir       string
	minSteps      int
	expectsOutput bool // the goal's text names output.md as its deliverable (so gate on it)

	// Evolving across attempts.
	attempt   int             // 1-based count of executions performed so far
	toolCalls int             // cumulative raw tool invocations (for logging)
	seen      map[string]bool // canonicalized commands seen, so the floor counts DISTINCT work
	distinct  int             // number of distinct canonicalized commands (the min-steps counter)
	carried   string          // compact progress summary carried into the next attempt

	// This attempt's work.
	steps              []*schema.Message // the run's messages (tool steps + final answer last); the evidence the verifier judges
	answer             *schema.Message   // the run's final answer
	verdict            Verdict
	deliverableMissing bool // goalDir is set but no non-empty output.md exists after the run

	// Terminal, read back by achieveGoal.
	succeeded  bool   // the verifier accepted the goal
	doneAnswer string // the accepted answer's content, folded into the summary
	failed     bool   // attempts exhausted without a pass
}

// Attempt-graph node keys.
const (
	nodeExecute             = "execute"
	nodeVerify              = "verify"
	nodeDone                = "done"
	nodeGateFeedback        = "gate_feedback"
	nodeDeliverableFeedback = "deliverable_feedback"
	nodeVerifyFeedback      = "verify_feedback"
	nodeAdvance             = "advance"
)

// attemptGraph lazily compiles the attempt graph once per Runner and returns the
// runnable. Compiling is cheap and side-effect free, so it is safe to do on first
// use — which also keeps Runners built by struct literal (the tests) working
// without a constructor.
func (r *Runner) attemptGraph() (compose.Runnable[*goalState, *goalState], error) {
	r.graphOnce.Do(func() {
		r.graphRunnable, r.graphErr = r.buildAttemptGraph()
	})
	return r.graphRunnable, r.graphErr
}

// buildAttemptGraph wires the nodes and branches shown in the file header and
// compiles the graph in its default Pregel mode (cycles allowed), bounding the
// loop with a run-step budget derived from maxAttempts.
func (r *Runner) buildAttemptGraph() (compose.Runnable[*goalState, *goalState], error) {
	g := compose.NewGraph[*goalState, *goalState]()

	var buildErr error
	add := func(err error) {
		if buildErr == nil && err != nil {
			buildErr = err
		}
	}

	add(g.AddLambdaNode(nodeExecute, compose.InvokableLambda(r.execNode)))
	add(g.AddLambdaNode(nodeVerify, compose.InvokableLambda(r.verifyNode)))
	add(g.AddLambdaNode(nodeDone, compose.InvokableLambda(r.doneNode)))
	add(g.AddLambdaNode(nodeGateFeedback, compose.InvokableLambda(r.gateFeedbackNode)))
	add(g.AddLambdaNode(nodeDeliverableFeedback, compose.InvokableLambda(r.deliverableFeedbackNode)))
	add(g.AddLambdaNode(nodeVerifyFeedback, compose.InvokableLambda(r.verifyFeedbackNode)))
	add(g.AddLambdaNode(nodeAdvance, compose.InvokableLambda(r.advanceNode)))

	add(g.AddEdge(compose.START, nodeExecute))
	// After a run, the gate routes: too little distinct work -> push for more; enough
	// work but no output.md deliverable -> push to write it (cheaper than a doomed
	// verify); otherwise judge it.
	add(g.AddBranch(nodeExecute, compose.NewGraphBranch(gateCond,
		map[string]bool{nodeGateFeedback: true, nodeDeliverableFeedback: true, nodeVerify: true})))
	// The verdict gate: accepted goes to done; otherwise feed back and retry.
	add(g.AddBranch(nodeVerify, compose.NewGraphBranch(verdictCond,
		map[string]bool{nodeDone: true, nodeVerifyFeedback: true})))
	// All feedback paths rejoin at advance, which owns the attempt budget.
	add(g.AddEdge(nodeGateFeedback, nodeAdvance))
	add(g.AddEdge(nodeDeliverableFeedback, nodeAdvance))
	add(g.AddEdge(nodeVerifyFeedback, nodeAdvance))
	add(g.AddBranch(nodeAdvance, compose.NewGraphBranch(advanceCond,
		map[string]bool{nodeExecute: true, compose.END: true})))
	add(g.AddEdge(nodeDone, compose.END))

	if buildErr != nil {
		return nil, buildErr
	}

	// One cycle touches ~5 nodes and repeats at most maxAttempts times; the budget
	// is generous headroom so a real run never trips the guard.
	return g.Compile(context.Background(), compose.WithMaxRunSteps(r.maxAttempts*12+20))
}

// execNode runs one ReAct pass, then records the transcript and the running
// tool-call count for the gate. A fatal executor error aborts the graph; the
// step-limit sentinel is treated as partial work (it may already be complete),
// not a failure — mirroring the original loop.
func (r *Runner) execNode(ctx context.Context, s *goalState) (*goalState, error) {
	r.log.Info("goal attempt", "goal", s.goal.ID, "attempt", s.attempt, "max", r.maxAttempts)

	msgs := []*schema.Message{
		schema.SystemMessage(systemPromptFor(r.ragActive)),
		schema.UserMessage(renderGoalPrompt(s.goal, s.prior, s.goalDir)),
	}
	if s.carried != "" {
		msgs = append(msgs, schema.UserMessage(progressPreamble+s.carried))
	}

	steps, err := r.exec.Execute(ctx, msgs)
	switch {
	case err == nil:
		if len(steps) == 0 {
			return s, fmt.Errorf("goal %q: executor returned no messages", s.goal.ID)
		}
	case errors.Is(err, compose.ErrExceedMaxSteps):
		r.log.Warn("goal hit the step limit", "goal", s.goal.ID)
	default:
		return s, fmt.Errorf("goal %q: %w", s.goal.ID, err)
	}

	s.steps = steps
	if len(steps) > 0 {
		// The run's final answer is the last ASSISTANT message. On natural
		// termination that's steps[len-1], but a run cut off at the step limit ends
		// with the trailing tool results eino flushed before the step counter tripped
		// (its super-steps alternate chat/tools, and the limit trips on a tools step
		// for the even max_steps used here), so scan back to the last assistant turn
		// rather than mistaking raw tool-result stdout for the answer.
		s.answer = lastAssistantMessage(steps)
		s.toolCalls += countToolCalls(steps)
	}

	// Count DISTINCT canonicalized bash commands toward the min-steps floor. Only
	// the bash tool counts: the floor exists to force local task actions, so
	// reference lookups (search_docs, web search) must not satisfy it — else
	// a goal can clear the floor by querying the RAG store instead of doing real
	// work. Near-duplicate padding (same command, a new output filename each time)
	// is also collapsed by the canonical key.
	if s.seen == nil {
		s.seen = make(map[string]bool)
	}
	for _, m := range steps {
		if m == nil {
			continue
		}
		for _, tc := range m.ToolCalls {
			if tc.Function.Name != "bash" {
				continue
			}
			if key := tools.CanonicalizeCommand(tc.Function.Arguments); !s.seen[key] {
				s.seen[key] = true
				s.distinct++
			}
		}
	}

	// Deterministic deliverable check: a goal that declares output.md as its
	// deliverable must leave a non-empty one. When it hasn't, the gate nudges for it
	// before spending a verify call (the model often probes without ever writing the
	// deliverable). Goals that don't use output.md are never gated on it.
	s.deliverableMissing = s.expectsOutput && s.goalDir != "" && !hasDeliverable(s.goalDir)
	return s, nil
}

// hasDeliverable reports whether the goal's working dir holds a non-empty
// output.md — the deliverable every goal is told to write.
func hasDeliverable(goalDir string) bool {
	return deliverableContents(goalDir) != ""
}

// deliverableContents returns the trimmed contents of the goal's output.md, or
// "" when it is missing or empty.
func deliverableContents(goalDir string) string {
	// #nosec G304 -- goalDir is the agent's own per-goal working directory under
	// the configured workspace, not untrusted input.
	b, err := os.ReadFile(filepath.Join(goalDir, "output.md"))
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

// verifyNode judges the attempt. r.verify already treats a (non-cancellation)
// verifier error as "not done", so the only error it returns is a cancelled
// context, which is fatal and aborts the graph.
func (r *Runner) verifyNode(ctx context.Context, s *goalState) (*goalState, error) {
	// Judge the run's own evidence (tool results + final answer), not the executor's
	// system prompt or the goal description — the verifier's contract is to judge
	// against the success criteria alone.
	transcript := s.steps
	// When the goal declares an output.md deliverable, also hand the verifier that
	// file's actual on-disk contents as a tool result. The gate only routes here once
	// the file exists (see gateCond), but the last (consolidation) attempt's
	// transcript may not re-surface it — the model writes output.md then answers
	// "done" without re-cat-ing it. Feeding the file directly (mirroring the
	// reuse-output path) keeps a complete deliverable from being failed just because
	// it wasn't echoed, which — since Run stops at the first unachieved goal — would
	// otherwise halt the whole engagement. It is still this run's own evidence: a
	// non-reuse goal's dir is wiped at the start of the run, so output.md here can
	// only be this run's work. Appended last so the transcript byte-budget keeps it.
	if s.expectsOutput && s.goalDir != "" {
		if body := deliverableContents(s.goalDir); body != "" {
			transcript = append(append([]*schema.Message{}, s.steps...),
				schema.ToolMessage("contents of output.md (this goal's deliverable):\n"+body,
					"deliverable", schema.WithToolName("cat")))
		}
	}
	verdict, err := r.verify(ctx, s.goal, transcript)
	if err != nil {
		return s, err
	}
	s.verdict = verdict
	return s, nil
}

// doneNode marks the goal accepted and captures the answer the summary folds in.
func (r *Runner) doneNode(_ context.Context, s *goalState) (*goalState, error) {
	r.log.Info("goal verified complete", "goal", s.goal.ID, "verdict", s.verdict.Reason)
	s.succeeded = true
	if s.answer != nil {
		s.doneAnswer = s.answer.Content
	}
	return s, nil
}

// gateFeedbackNode handles a below-floor attempt: it compacts progress with the
// "go deeper" note so the next attempt builds on it instead of restarting.
func (r *Runner) gateFeedbackNode(ctx context.Context, s *goalState) (*goalState, error) {
	r.log.Info("goal below min steps, pushing for deeper work",
		"goal", s.goal.ID, "distinct", s.distinct, "min", s.minSteps)
	note := fmt.Sprintf(shallowFeedback, s.distinct, s.minSteps)
	s.carried = r.summarizeProgress(ctx, s.goal, s.steps, s.carried, note, s.prior)
	return s, nil
}

// deliverableFeedbackNode handles a run that did enough distinct work but never
// wrote its output.md — the common weak-model failure of probing without
// consolidating. It nudges the agent to write output.md, spending an attempt but
// skipping a verify call that would certainly reject a missing deliverable.
func (r *Runner) deliverableFeedbackNode(ctx context.Context, s *goalState) (*goalState, error) {
	r.log.Info("goal produced no output.md deliverable, pushing to write it", "goal", s.goal.ID)
	note := fmt.Sprintf("You have NOT written your deliverable yet: there is no non-empty output.md in your working directory (%s). "+
		"Consolidate what you found and write it to output.md there now — that file is the deliverable the verifier checks — then finish.", s.goalDir)
	s.carried = r.summarizeProgress(ctx, s.goal, s.steps, s.carried, note, s.prior)
	return s, nil
}

// verifyFeedbackNode handles a rejected attempt: it compacts progress with what
// the verifier said is still missing.
func (r *Runner) verifyFeedbackNode(ctx context.Context, s *goalState) (*goalState, error) {
	r.log.Info("goal not done yet", "goal", s.goal.ID, "reason", s.verdict.Reason)
	note := "A verifier judged this goal NOT complete yet — still missing: " + s.verdict.Reason
	s.carried = r.summarizeProgress(ctx, s.goal, s.steps, s.carried, note, s.prior)
	return s, nil
}

// advanceNode spends one attempt: it fails the goal once the budget is used up,
// otherwise increments the counter so the branch loops back to execute.
func (r *Runner) advanceNode(_ context.Context, s *goalState) (*goalState, error) {
	if s.attempt >= r.maxAttempts {
		s.failed = true
		return s, nil
	}
	s.attempt++
	return s, nil
}

// gateCond routes a finished run: below the distinct-command floor -> push for
// more; enough work but no output.md deliverable -> push to write it; otherwise
// hand it to the verifier. The min-steps boundary keeps the original `<` semantics.
func gateCond(_ context.Context, s *goalState) (string, error) {
	if s.distinct < s.minSteps {
		return nodeGateFeedback, nil
	}
	if s.deliverableMissing {
		return nodeDeliverableFeedback, nil
	}
	return nodeVerify, nil
}

// verdictCond routes a verified goal to done and a rejected one to feedback.
func verdictCond(_ context.Context, s *goalState) (string, error) {
	if s.verdict.Done {
		return nodeDone, nil
	}
	return nodeVerifyFeedback, nil
}

// advanceCond ends the run when attempts are exhausted, else cycles to execute.
func advanceCond(_ context.Context, s *goalState) (string, error) {
	if s.failed {
		return compose.END, nil
	}
	return nodeExecute, nil
}
