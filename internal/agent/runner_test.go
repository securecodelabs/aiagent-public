package agent

import (
	"context"
	"errors"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/cloudwego/eino/compose"
	"github.com/cloudwego/eino/schema"

	"github.com/securecodelabs/aiagent-public/internal/config"
)

// fakeAnalyst records what it was asked to analyze and returns a scripted result.
type fakeAnalyst struct {
	mu             sync.Mutex
	calls          int
	lastNext       *config.Goal
	lastTranscript []*schema.Message
	lastPrior      []Result
	fn             func(goal config.Goal, next *config.Goal) (string, error)
}

func (f *fakeAnalyst) Analyze(_ context.Context, goal config.Goal, transcript []*schema.Message, prior []Result, next *config.Goal) (string, error) {
	f.mu.Lock()
	f.calls++
	f.lastNext = next
	f.lastTranscript = transcript
	f.lastPrior = prior
	f.mu.Unlock()
	return f.fn(goal, next)
}

// fakeExecutor drives each Execute call through fn and records the last user
// message it saw, so tests can inspect the prompt.
type fakeExecutor struct {
	mu      sync.Mutex
	prompts []string
	fn      func(call int, msgs []*schema.Message) (*schema.Message, error)
}

func (f *fakeExecutor) Execute(_ context.Context, msgs []*schema.Message) ([]*schema.Message, error) {
	f.mu.Lock()
	call := len(f.prompts)
	f.prompts = append(f.prompts, msgs[len(msgs)-1].Content)
	f.mu.Unlock()
	answer, err := f.fn(call, msgs)
	if err != nil {
		return nil, err
	}
	return []*schema.Message{answer}, nil
}

// scriptedExecutor returns a predefined list of run messages per call, letting
// tests simulate runs that made a specific number of tool calls.
type scriptedExecutor struct {
	mu      sync.Mutex
	prompts []string
	runs    [][]*schema.Message
}

func (e *scriptedExecutor) Execute(_ context.Context, msgs []*schema.Message) ([]*schema.Message, error) {
	e.mu.Lock()
	call := len(e.prompts)
	e.prompts = append(e.prompts, msgs[len(msgs)-1].Content)
	e.mu.Unlock()
	return e.runs[call], nil
}

// stepExecutor returns a scripted (steps, err) per call, so tests can simulate a
// step-limited attempt that still produced partial work (steps + ErrExceedMaxSteps).
type stepExecutor struct {
	mu      sync.Mutex
	prompts []string
	fn      func(call int) ([]*schema.Message, error)
}

func (e *stepExecutor) Execute(_ context.Context, msgs []*schema.Message) ([]*schema.Message, error) {
	e.mu.Lock()
	call := len(e.prompts)
	e.prompts = append(e.prompts, msgs[len(msgs)-1].Content)
	e.mu.Unlock()
	return e.fn(call)
}

type fakeVerifier struct {
	mu       sync.Mutex
	calls    int
	verdicts func(call int, goal config.Goal) (Verdict, error)
	onVerify func(transcript []*schema.Message) // optional: inspect what was judged
}

func (f *fakeVerifier) Verify(_ context.Context, goal config.Goal, transcript []*schema.Message) (Verdict, error) {
	f.mu.Lock()
	call := f.calls
	f.calls++
	if f.onVerify != nil {
		f.onVerify(transcript)
	}
	f.mu.Unlock()
	return f.verdicts(call, goal)
}

func testLogger() *slog.Logger { return slog.New(slog.DiscardHandler) }

func answer(content string) *schema.Message { return schema.AssistantMessage(content, nil) }

// toolStep is an assistant message that requested n tool calls, giving a run a
// measurable amount of "work" for the tool-call counter.
func toolStep(n int) *schema.Message {
	return &schema.Message{Role: schema.Assistant, ToolCalls: make([]schema.ToolCall, n)}
}

// cmdStep is an assistant message that issued the given bash commands as tool
// calls. Distinct command strings count as distinct work for the min-steps floor
// (which now counts distinct canonicalized commands, not raw tool calls); repeated
// commands do not.
func cmdStep(cmds ...string) *schema.Message {
	tcs := make([]schema.ToolCall, len(cmds))
	for i, c := range cmds {
		tcs[i].Function.Name = "bash"
		tcs[i].Function.Arguments = `{"command":"` + c + `"}`
	}
	return &schema.Message{Role: schema.Assistant, ToolCalls: tcs}
}

// docsStep is an assistant message that issued the given search_docs
// (RAG) queries as tool calls — knowledge lookups, which must NOT count toward the
// min-steps floor (only hands-on bash commands do).
func docsStep(queries ...string) *schema.Message {
	tcs := make([]schema.ToolCall, len(queries))
	for i, q := range queries {
		tcs[i].Function.Name = "search_docs"
		tcs[i].Function.Arguments = `{"query":"` + q + `"}`
	}
	return &schema.Message{Role: schema.Assistant, ToolCalls: tcs}
}

func toolResult(id, content string) *schema.Message { return schema.ToolMessage(content, id) }

func TestRunSequentialFeedsPriorResults(t *testing.T) {
	exec := &fakeExecutor{fn: func(_ int, msgs []*schema.Message) (*schema.Message, error) {
		last := msgs[len(msgs)-1].Content
		for _, id := range []string{"alpha", "beta", "gamma"} {
			if strings.Contains(last, "goal-"+id) {
				return answer("result-of-" + id), nil
			}
		}
		return nil, errors.New("unknown goal prompt")
	}}
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		return Verdict{Done: true}, nil
	}}
	goals := []config.Goal{
		{ID: "alpha", Description: "goal-alpha"},
		{ID: "beta", Description: "goal-beta"},
		{ID: "gamma", Description: "goal-gamma"},
	}
	r := &Runner{exec: exec, ver: ver, maxAttempts: 1, log: testLogger()}

	results, err := r.Run(context.Background(), goals)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"result-of-alpha", "result-of-beta", "result-of-gamma"}
	if len(results) != len(want) {
		t.Fatalf("results = %+v, want %d", results, len(want))
	}
	for i, w := range want {
		if results[i].GoalID != goals[i].ID || results[i].Summary != w {
			t.Fatalf("results[%d] = %+v, want %s/%s", i, results[i], goals[i].ID, w)
		}
	}
	// the last goal ran with both earlier summaries in its prompt
	last := exec.prompts[len(exec.prompts)-1]
	if !strings.Contains(last, "goal-gamma") {
		t.Fatalf("gamma did not run last: %q", last)
	}
	if !strings.Contains(last, "result-of-alpha") || !strings.Contains(last, "result-of-beta") {
		t.Fatalf("gamma prompt missing prior results: %q", last)
	}
}

// The verifier must judge only the run's own evidence (tool/assistant messages),
// never the executor system prompt or the goal description — otherwise it could
// hold the deliverable to the (more demanding) description instead of the success
// criteria it is contracted to judge against.
func TestVerifierJudgesEvidenceNotFraming(t *testing.T) {
	// The run produces a real tool result (evidence) and a final answer.
	exec := &scriptedExecutor{runs: [][]*schema.Message{
		{cmdStep("cat output.md"), toolResult("t1", "EVIDENCE-FROM-TOOL"), answer("did the work")},
	}}
	var judged []*schema.Message
	ver := &fakeVerifier{
		verdicts: func(int, config.Goal) (Verdict, error) { return Verdict{Done: true}, nil },
		onVerify: func(transcript []*schema.Message) { judged = transcript },
	}
	r := &Runner{exec: exec, ver: ver, maxAttempts: 1, log: testLogger()}
	goal := config.Goal{ID: "g", Description: "SECRET-DESCRIPTION do many things", SuccessCriteria: "crit"}

	if _, err := r.Run(context.Background(), []config.Goal{goal}); err != nil {
		t.Fatal(err)
	}
	if len(judged) == 0 {
		t.Fatal("verifier received an empty transcript")
	}
	rendered := renderTranscript(judged)
	// The run's real tool-result evidence MUST reach the verifier...
	if !strings.Contains(rendered, "EVIDENCE-FROM-TOOL") {
		t.Errorf("verifier did not receive the run's tool-result evidence:\n%s", rendered)
	}
	// ...while the executor system prompt and the goal description must NOT.
	for _, m := range judged {
		if m.Role == schema.System {
			t.Errorf("verifier was given the executor system prompt: %q", m.Content)
		}
	}
	if strings.Contains(rendered, "SECRET-DESCRIPTION") {
		t.Errorf("verifier was given the goal description:\n%s", rendered)
	}
}

func TestRunStopsAtFirstFailedGoal(t *testing.T) {
	exec := &fakeExecutor{fn: func(int, []*schema.Message) (*schema.Message, error) {
		return answer("tried"), nil
	}}
	ver := &fakeVerifier{verdicts: func(_ int, goal config.Goal) (Verdict, error) {
		return Verdict{Done: goal.ID != "stuck", Reason: "impossible"}, nil
	}}
	goals := []config.Goal{
		{ID: "ok", Description: "goal-ok"},
		{ID: "stuck", Description: "goal-stuck"},
		{ID: "after", Description: "goal-after"},
	}
	r := &Runner{exec: exec, ver: ver, maxAttempts: 2, log: testLogger()}

	results, err := r.Run(context.Background(), goals)
	var failed *goalFailedError
	if !errors.As(err, &failed) || failed.GoalID != "stuck" {
		t.Fatalf("err = %v, want goalFailedError for stuck", err)
	}
	if len(results) != 1 || results[0].GoalID != "ok" {
		t.Fatalf("results = %+v, want only ok completed", results)
	}
	for _, p := range exec.prompts {
		if strings.Contains(p, "goal-after") {
			t.Fatal("a goal after the failed one must never run")
		}
	}
}

func TestRunEmptyGoals(t *testing.T) {
	r := &Runner{exec: &fakeExecutor{}, ver: &fakeVerifier{}, maxAttempts: 1, log: testLogger()}
	results, err := r.Run(context.Background(), nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(results) != 0 {
		t.Fatalf("results = %+v, want empty", results)
	}
}

func TestAchieveGoalVerifierErrorTreatedAsNotDone(t *testing.T) {
	exec := &fakeExecutor{fn: func(int, []*schema.Message) (*schema.Message, error) {
		return answer("tried"), nil
	}}
	// A non-rate-limit verifier error is treated as "not done", so the goal
	// retries and eventually exhausts its attempts rather than aborting the run.
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		return Verdict{}, errors.New("judge exploded")
	}}
	r := &Runner{exec: exec, ver: ver, maxAttempts: 2, log: testLogger()}

	_, err := r.achieveGoal(context.Background(), config.Goal{ID: "g"}, nil, nil)
	var failed *goalFailedError
	if !errors.As(err, &failed) || failed.Attempts != 2 {
		t.Fatalf("err = %v, want goalFailedError after 2 attempts", err)
	}
	if len(exec.prompts) != 2 {
		t.Fatalf("executor calls = %d, want 2 (retried after verifier error)", len(exec.prompts))
	}
}

func TestAchieveGoalVerifiedFirstTry(t *testing.T) {
	exec := &fakeExecutor{fn: func(int, []*schema.Message) (*schema.Message, error) {
		return answer("evidence: it worked"), nil
	}}
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		return Verdict{Done: true, Reason: "proven"}, nil
	}}
	r := &Runner{exec: exec, ver: ver, maxAttempts: 3, log: testLogger()}

	got, err := r.achieveGoal(context.Background(), config.Goal{ID: "g"}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got != "evidence: it worked" {
		t.Fatalf("summary = %q", got)
	}
	if len(exec.prompts) != 1 {
		t.Fatalf("executor calls = %d, want 1", len(exec.prompts))
	}
}

func TestAchieveGoalRetriesWithFeedback(t *testing.T) {
	exec := &fakeExecutor{fn: func(int, []*schema.Message) (*schema.Message, error) {
		return answer("attempt output"), nil
	}}
	ver := &fakeVerifier{verdicts: func(call int, _ config.Goal) (Verdict, error) {
		if call == 0 {
			return Verdict{Done: false, Reason: "file is missing"}, nil
		}
		return Verdict{Done: true}, nil
	}}
	r := &Runner{exec: exec, ver: ver, maxAttempts: 3, log: testLogger()}

	if _, err := r.achieveGoal(context.Background(), config.Goal{ID: "g"}, nil, nil); err != nil {
		t.Fatal(err)
	}
	if len(exec.prompts) != 2 {
		t.Fatalf("executor calls = %d, want 2", len(exec.prompts))
	}
	if !strings.Contains(exec.prompts[1], "file is missing") {
		t.Fatalf("second attempt did not receive verifier feedback: %q", exec.prompts[1])
	}
}

func TestAchieveGoalAttemptsExhausted(t *testing.T) {
	exec := &fakeExecutor{fn: func(int, []*schema.Message) (*schema.Message, error) {
		return answer("nope"), nil
	}}
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		return Verdict{Done: false, Reason: "still missing"}, nil
	}}
	r := &Runner{exec: exec, ver: ver, maxAttempts: 2, log: testLogger()}

	_, err := r.achieveGoal(context.Background(), config.Goal{ID: "g"}, nil, nil)
	var failed *goalFailedError
	if !errors.As(err, &failed) || failed.GoalID != "g" || failed.Attempts != 2 {
		t.Fatalf("err = %v, want goalFailedError for g after 2 attempts", err)
	}
}

// A step-limited attempt is now verified: if its work isn't done yet, the goal
// resumes (with the step-limit feedback), then the next attempt finishes.
func TestAchieveGoalResumesAfterMaxSteps(t *testing.T) {
	exec := &stepExecutor{fn: func(call int) ([]*schema.Message, error) {
		if call == 0 {
			return []*schema.Message{toolStep(1), toolResult("a", "partial work")}, compose.ErrExceedMaxSteps
		}
		return []*schema.Message{answer("finished")}, nil
	}}
	ver := &fakeVerifier{verdicts: func(call int, _ config.Goal) (Verdict, error) {
		if call == 0 {
			return Verdict{Done: false, Reason: "output.md not created"}, nil
		}
		return Verdict{Done: true}, nil
	}}
	r := &Runner{exec: exec, ver: ver, maxAttempts: 2, log: testLogger()}

	got, err := r.achieveGoal(context.Background(), config.Goal{ID: "g"}, nil, nil)
	if err != nil || got != "finished" {
		t.Fatalf("got %q, %v", got, err)
	}
	if len(exec.prompts) != 2 {
		t.Fatalf("want 2 attempts, got %d", len(exec.prompts))
	}
	// The second attempt starts from the carried progress summary (not the raw
	// history), which includes what the verifier said was still missing.
	if !strings.Contains(exec.prompts[1], "Progress so far") || !strings.Contains(exec.prompts[1], "output.md not created") {
		t.Fatalf("second attempt should carry the progress summary + what's missing: %q", exec.prompts[1])
	}
}

// With an analyst, an unsuccessful attempt's work is compacted into a summary and
// THAT (not the raw attempt-1 output) is what the next attempt starts from.
func TestAchieveGoalCarriesAnalystProgressBetweenAttempts(t *testing.T) {
	exec := &fakeExecutor{fn: func(int, []*schema.Message) (*schema.Message, error) {
		return answer("raw attempt output"), nil
	}}
	ver := &fakeVerifier{verdicts: func(call int, _ config.Goal) (Verdict, error) {
		return Verdict{Done: call == 1, Reason: "more needed"}, nil
	}}
	an := &fakeAnalyst{fn: func(config.Goal, *config.Goal) (string, error) {
		return "COMPACT PROGRESS SUMMARY", nil
	}}
	r := &Runner{exec: exec, ver: ver, analyst: an, maxAttempts: 2, log: testLogger()}

	if _, err := r.achieveGoal(context.Background(), config.Goal{ID: "g"}, nil, nil); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(exec.prompts[1], "COMPACT PROGRESS SUMMARY") {
		t.Fatalf("second attempt should carry the analyst's progress summary: %q", exec.prompts[1])
	}
	if strings.Contains(exec.prompts[1], "raw attempt output") {
		t.Fatalf("second attempt should NOT carry the raw attempt-1 history: %q", exec.prompts[1])
	}
	// The FINAL summary must fold the goal's own carried progress into the analyst's
	// prior, so it reflects the whole goal, not just the last (short) attempt. Without
	// the withProgress fold at the final summarize, this prior would be empty.
	if n := len(an.lastPrior); n == 0 || !strings.Contains(an.lastPrior[n-1].GoalID, "progress so far") {
		t.Fatalf("final analyst call should carry the goal's own progress as a prior entry, got %+v", an.lastPrior)
	}
}

// A step-limited attempt whose partial work already satisfies the verifier
// completes on that attempt — the deliverable isn't discarded just because the
// model ran out of steps (the collect-assets regression).
func TestAchieveGoalStepLimitButDoneCompletes(t *testing.T) {
	exec := &stepExecutor{fn: func(int) ([]*schema.Message, error) {
		return []*schema.Message{toolStep(1), toolResult("a", "wrote output.md")}, compose.ErrExceedMaxSteps
	}}
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		return Verdict{Done: true, Reason: "deliverable present"}, nil
	}}
	an := &fakeAnalyst{fn: func(config.Goal, *config.Goal) (string, error) { return "ANALYSIS", nil }}
	r := &Runner{exec: exec, ver: ver, analyst: an, maxAttempts: 3, log: testLogger()}

	got, err := r.achieveGoal(context.Background(), config.Goal{ID: "g"}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got != "ANALYSIS" {
		t.Fatalf("summary = %q, want the analysis (goal completed on the step-limit attempt)", got)
	}
	if len(exec.prompts) != 1 {
		t.Fatalf("goal should complete on the first (step-limit) attempt, ran %d", len(exec.prompts))
	}
}

func TestAchieveGoalExecutorFailureBubblesUp(t *testing.T) {
	boom := errors.New("api down")
	exec := &fakeExecutor{fn: func(int, []*schema.Message) (*schema.Message, error) {
		return nil, boom
	}}
	r := &Runner{exec: exec, ver: &fakeVerifier{}, maxAttempts: 3, log: testLogger()}

	_, err := r.achieveGoal(context.Background(), config.Goal{ID: "g"}, nil, nil)
	if !errors.Is(err, boom) {
		t.Fatalf("err = %v, want wrapped api error", err)
	}
}

// Only bash commands count toward the min-steps floor: a run that queries the RAG
// store many times but runs just one bash command must NOT clear a floor of 3.
// (With the old count-every-tool behavior the lookups satisfied it and the goal
// reached the verifier without doing real work.)
func TestAchieveGoalMinStepsCountsBashOnly(t *testing.T) {
	run := []*schema.Message{docsStep("notes", "headings", "summaries"), cmdStep("wc -l notes.txt"), answer("looked it up")}
	exec := &scriptedExecutor{runs: [][]*schema.Message{run}}
	verCalls := 0
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		verCalls++
		return Verdict{Done: true}, nil
	}}
	r := &Runner{exec: exec, ver: ver, maxAttempts: 1, minSteps: 3, log: testLogger()}

	_, err := r.achieveGoal(context.Background(), config.Goal{ID: "g"}, nil, nil)
	var failed *goalFailedError
	if !errors.As(err, &failed) {
		t.Fatalf("want goalFailedError (1 distinct bash < floor of 3; RAG queries must not count), got %v", err)
	}
	if verCalls != 0 {
		t.Errorf("verifier called %d times, want 0 (below the bash-only min-steps floor)", verCalls)
	}
}

func TestAchieveGoalEnforcesMinSteps(t *testing.T) {
	shallow := []*schema.Message{cmdStep("a"), answer("done, i think")}   // 1 distinct command
	deep := []*schema.Message{cmdStep("b", "c"), answer("done for real")} // +2 distinct -> 3 total
	exec := &scriptedExecutor{runs: [][]*schema.Message{shallow, deep}}
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		return Verdict{Done: true, Reason: "looks complete"}, nil
	}}
	r := &Runner{exec: exec, ver: ver, maxAttempts: 3, minSteps: 3, log: testLogger()}

	got, err := r.achieveGoal(context.Background(), config.Goal{ID: "g"}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got != "done for real" {
		t.Fatalf("summary = %q, want the deeper run's answer", got)
	}
	if len(exec.prompts) != 2 {
		t.Fatalf("executor calls = %d, want 2 (shallow run pushed for more)", len(exec.prompts))
	}
	if ver.calls != 1 {
		t.Fatalf("verifier calls = %d, want 1 (shallow run never verified)", ver.calls)
	}
	if !strings.Contains(exec.prompts[1], "only 1 distinct tool commands") || !strings.Contains(exec.prompts[1], "configured minimum is 3") {
		t.Fatalf("second attempt missing shallow feedback: %q", exec.prompts[1])
	}
}

func TestAchieveGoalMinStepsMetOnFirstTry(t *testing.T) {
	// Boundary: distinct commands exactly equal to the floor satisfy it (the gate is
	// `<`, not `<=`), so the goal is verified on the first run.
	run := []*schema.Message{cmdStep("a", "b"), answer("evidence")}
	exec := &scriptedExecutor{runs: [][]*schema.Message{run}}
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		return Verdict{Done: true}, nil
	}}
	r := &Runner{exec: exec, ver: ver, maxAttempts: 3, minSteps: 2, log: testLogger()}

	got, err := r.achieveGoal(context.Background(), config.Goal{ID: "g"}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got != "evidence" {
		t.Fatalf("summary = %q", got)
	}
	if len(exec.prompts) != 1 || ver.calls != 1 {
		t.Fatalf("executor calls = %d, verifier calls = %d, want 1 and 1", len(exec.prompts), ver.calls)
	}
}

func TestAchieveGoalMinStepsExhaustsAttempts(t *testing.T) {
	// Both attempts run the SAME command, so the distinct-command count never grows
	// past 1 — repeating work can't reach the floor, so the goal exhausts attempts.
	shallow := []*schema.Message{cmdStep("a"), answer("shallow")}
	exec := &scriptedExecutor{runs: [][]*schema.Message{shallow, shallow}}
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		return Verdict{Done: true}, nil // would pass, but the gate blocks it
	}}
	r := &Runner{exec: exec, ver: ver, maxAttempts: 2, minSteps: 5, log: testLogger()}

	_, err := r.achieveGoal(context.Background(), config.Goal{ID: "g"}, nil, nil)
	var failed *goalFailedError
	if !errors.As(err, &failed) || failed.Attempts != 2 {
		t.Fatalf("err = %v, want goalFailedError after 2 attempts", err)
	}
	if ver.calls != 0 {
		t.Fatalf("verifier calls = %d, want 0 (floor never met)", ver.calls)
	}
}

func TestAchieveGoalPerGoalMinStepsOverridesGlobal(t *testing.T) {
	shallow := []*schema.Message{cmdStep("a"), answer("quick")}
	deep := []*schema.Message{cmdStep("b", "c"), answer("thorough")}
	exec := &scriptedExecutor{runs: [][]*schema.Message{shallow, deep}}
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		return Verdict{Done: true}, nil
	}}
	r := &Runner{exec: exec, ver: ver, maxAttempts: 3, minSteps: 0, log: testLogger()}

	two := 2
	got, err := r.achieveGoal(context.Background(), config.Goal{ID: "g", MinSteps: &two}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got != "thorough" {
		t.Fatalf("summary = %q, want the deeper run's answer", got)
	}
	if len(exec.prompts) != 2 {
		t.Fatalf("executor calls = %d, want 2 (per-goal floor overrode global 0)", len(exec.prompts))
	}
}

// fileWritingExecutor simulates a run that actually writes output.md into the goal
// dir (what the real shell tool does when the model runs `... > output.md`).
type fileWritingExecutor struct {
	outputPath string
	content    string
	calls      int
}

func (e *fileWritingExecutor) Execute(_ context.Context, _ []*schema.Message) ([]*schema.Message, error) {
	e.calls++
	if err := os.WriteFile(e.outputPath, []byte(e.content), 0o600); err != nil {
		return nil, err
	}
	return []*schema.Message{cmdStep("write-output"), answer("wrote output.md")}, nil
}

// A non-reuse goal's dir is wiped at the start of the run, so a prior run's files
// (including a stale output.md) can't be re-verified as this run's work.
func TestAchieveGoalWipesStaleNonReuseDir(t *testing.T) {
	ws := t.TempDir()
	goalDir := filepath.Join(ws, "g")
	if err := os.MkdirAll(goalDir, 0o750); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(goalDir, "stale.txt"), []byte("junk from a prior run"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(goalDir, "output.md"), []byte("STALE OUTPUT"), 0o600); err != nil {
		t.Fatal(err)
	}

	exec := &fileWritingExecutor{outputPath: filepath.Join(goalDir, "output.md"), content: "FRESH OUTPUT"}
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) { return Verdict{Done: true}, nil }}
	r := &Runner{exec: exec, ver: ver, workspaceDir: ws, maxAttempts: 2, log: testLogger()}

	if _, err := r.achieveGoal(context.Background(), config.Goal{ID: "g"}, nil, nil); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(goalDir, "stale.txt")); !os.IsNotExist(err) {
		t.Error("stale prior-run file should have been wiped at goal start")
	}
	if b, _ := os.ReadFile(filepath.Join(goalDir, "output.md")); string(b) != "FRESH OUTPUT" {
		t.Errorf("output.md = %q, want the freshly written content", b)
	}
}

// The recovery path of the deliverable gate: a goal that declares output.md and
// actually writes it clears the gate on the first attempt, reaches the verifier,
// and is accepted — no wasted retries. (The negative path is the test below.)
func TestAchieveGoalDeliverableGateClearsAfterWrite(t *testing.T) {
	ws := t.TempDir()
	exec := &fileWritingExecutor{outputPath: filepath.Join(ws, "g", "output.md"), content: "FRESH OUTPUT"}
	verCalls := 0
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		verCalls++
		return Verdict{Done: true}, nil
	}}
	r := &Runner{exec: exec, ver: ver, workspaceDir: ws, maxAttempts: 3, log: testLogger()}
	goal := config.Goal{ID: "g", Description: "write your deliverable as output.md", SuccessCriteria: "output.md is present"}

	summary, err := r.achieveGoal(context.Background(), goal, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if exec.calls != 1 {
		t.Fatalf("executor calls = %d, want 1 (deliverable written → gate cleared, no retries)", exec.calls)
	}
	if verCalls != 1 {
		t.Fatalf("verifier calls = %d, want 1 (gate cleared → verify runs once)", verCalls)
	}
	if summary != "wrote output.md" {
		t.Fatalf("summary = %q, want the run's answer", summary)
	}
}

// A run can write a complete output.md but return a final transcript that never
// re-surfaces it (the weak-model "write the file, answer 'done'" pattern). The
// verifier must still judge against the on-disk deliverable — otherwise a finished
// goal is failed and, since Run stops at the first unachieved goal, the whole
// engagement halts.
func TestVerifierReceivesOnDiskDeliverable(t *testing.T) {
	ws := t.TempDir()
	// Writes output.md, but its transcript (cmdStep + answer) holds none of the body.
	exec := &fileWritingExecutor{outputPath: filepath.Join(ws, "g", "output.md"), content: "THE-COMPLETE-REPORT-BODY"}
	var lastTranscript []*schema.Message
	ver := &fakeVerifier{
		onVerify: func(tr []*schema.Message) { lastTranscript = tr },
		// Accept ONLY when the deliverable's content actually reached the verifier,
		// so this passes solely because verifyNode fed the on-disk file.
		verdicts: func(int, config.Goal) (Verdict, error) {
			done := strings.Contains(renderTranscript(lastTranscript), "THE-COMPLETE-REPORT-BODY")
			return Verdict{Done: done, Reason: "deliverable content not seen"}, nil
		},
	}
	r := &Runner{exec: exec, ver: ver, workspaceDir: ws, maxAttempts: 2, log: testLogger()}
	goal := config.Goal{ID: "g", Description: "write your deliverable as output.md", SuccessCriteria: "output.md holds the report"}

	if _, err := r.achieveGoal(context.Background(), goal, nil, nil); err != nil {
		t.Fatalf("goal failed despite a complete on-disk output.md: %v", err)
	}
	if !strings.Contains(renderTranscript(lastTranscript), "THE-COMPLETE-REPORT-BODY") {
		t.Fatalf("verifier never received the on-disk output.md contents:\n%s", renderTranscript(lastTranscript))
	}
}

// A goal that declares output.md but never writes it is gated on the deliverable:
// the gate nudges every attempt and never spends a verify call (it can't be
// complete without the deliverable), so it exhausts attempts.
func TestAchieveGoalGatesOnMissingDeliverable(t *testing.T) {
	ws := t.TempDir()
	exec := &fakeExecutor{fn: func(int, []*schema.Message) (*schema.Message, error) {
		return answer("did work but wrote no output.md"), nil
	}}
	verCalls := 0
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		verCalls++
		return Verdict{Done: true}, nil
	}}
	r := &Runner{exec: exec, ver: ver, workspaceDir: ws, maxAttempts: 2, log: testLogger()}

	// SuccessCriteria names output.md, so the deliverable gate applies to this goal.
	goal := config.Goal{ID: "g", SuccessCriteria: "output.md contains the result"}
	_, err := r.achieveGoal(context.Background(), goal, nil, nil)
	var failed *goalFailedError
	if !errors.As(err, &failed) {
		t.Fatalf("want goalFailedError (no deliverable written), got %v", err)
	}
	if verCalls != 0 {
		t.Errorf("verifier called %d times, want 0 (deliverable gate short-circuits before verify)", verCalls)
	}
}

// A goal that declares output.md but writes only WHITESPACE into it is still gated
// on the deliverable: deliverableContents trims to "", so a blank file counts as
// missing (the weak-model "touched the file but wrote nothing" case). The gate
// short-circuits before verify, exactly as for a wholly-absent file.
func TestAchieveGoalGatesOnBlankDeliverable(t *testing.T) {
	ws := t.TempDir()
	exec := &fileWritingExecutor{outputPath: filepath.Join(ws, "g", "output.md"), content: "   \n\t\n  "}
	verCalls := 0
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		verCalls++
		return Verdict{Done: true}, nil
	}}
	r := &Runner{exec: exec, ver: ver, workspaceDir: ws, maxAttempts: 2, log: testLogger()}

	goal := config.Goal{ID: "g", SuccessCriteria: "output.md contains the result"}
	_, err := r.achieveGoal(context.Background(), goal, nil, nil)
	var failed *goalFailedError
	if !errors.As(err, &failed) {
		t.Fatalf("want goalFailedError (a blank output.md must count as missing), got %v", err)
	}
	if verCalls != 0 {
		t.Errorf("verifier called %d times, want 0 (blank deliverable gated before verify)", verCalls)
	}
}

// A reuse_output goal whose preserved file is REJECTED must regenerate from a
// cleared working dir: the reuse path deliberately keeps the dir intact, so a stale
// output.md from a prior run would otherwise survive, be fed to the verifier, and
// wrongly pass the regenerated run against old content. The wipe before regeneration
// (runner.go) prevents that.
func TestAchieveGoalReuseRegenerationWipesStaleDeliverable(t *testing.T) {
	ws := t.TempDir()
	goalDir := filepath.Join(ws, "owasp-top-10")
	if err := os.MkdirAll(goalDir, 0o750); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(goalDir, "output.md")
	if err := os.WriteFile(out, []byte("STALE JUNK from a prior run"), 0o600); err != nil {
		t.Fatal(err)
	}
	// The regeneration writes NO output.md this run.
	exec := &fakeExecutor{fn: func(int, []*schema.Message) (*schema.Message, error) {
		return answer("regenerated, but wrote no output.md"), nil
	}}
	// call 0 = reuse-verify of the stale preserved file → reject (force regeneration);
	// any later verify → accept, so a surviving stale output.md would wrongly pass.
	ver := &fakeVerifier{verdicts: func(call int, _ config.Goal) (Verdict, error) {
		return Verdict{Done: call > 0, Reason: "stale preserved output"}, nil
	}}
	r := &Runner{exec: exec, ver: ver, workspaceDir: ws, maxAttempts: 2, log: testLogger()}

	goal := config.Goal{ID: "owasp-top-10", ReuseOutput: out, SuccessCriteria: "output.md holds the notes"}
	_, err := r.achieveGoal(context.Background(), goal, nil, nil)

	// With the wipe, the run that wrote nothing is gated on the now-absent deliverable
	// and exhausts attempts. Without it, the stale output.md survives → fed to verify
	// → wrongly accepted.
	var failed *goalFailedError
	if !errors.As(err, &failed) {
		t.Fatalf("want goalFailedError (stale deliverable wiped, regen wrote none), got %v", err)
	}
	if b, _ := os.ReadFile(out); strings.Contains(string(b), "STALE JUNK") {
		t.Errorf("stale output.md survived regeneration: %q", b)
	}
}

// A goal that does NOT declare output.md is not gated on it: it is verified
// normally even though no output.md exists (the integration "create proof.txt"
// case, which would otherwise loop forever).
func TestAchieveGoalWithoutOutputMdIsNotGated(t *testing.T) {
	ws := t.TempDir()
	exec := &fakeExecutor{fn: func(int, []*schema.Message) (*schema.Message, error) {
		return answer("created the requested file"), nil
	}}
	verCalls := 0
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		verCalls++
		return Verdict{Done: true}, nil
	}}
	r := &Runner{exec: exec, ver: ver, workspaceDir: ws, maxAttempts: 2, log: testLogger()}

	goal := config.Goal{ID: "g", Description: "create proof.txt", SuccessCriteria: "cat proof.txt prints ok"}
	if _, err := r.achieveGoal(context.Background(), goal, nil, nil); err != nil {
		t.Fatal(err)
	}
	if verCalls != 1 {
		t.Errorf("verifier calls = %d, want 1 (no output.md gate for a goal that doesn't use it)", verCalls)
	}
}

func TestAchieveGoalContextCancellationDuringVerifyIsFatal(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	exec := &fakeExecutor{fn: func(int, []*schema.Message) (*schema.Message, error) {
		return answer("evidence"), nil
	}}
	// The verifier fails, but with the context cancelled the runner must treat
	// it as fatal and propagate cancellation — not swallow it as "not done",
	// which would keep retrying against a dead context.
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		cancel()
		return Verdict{}, errors.New("aborted mid-flight")
	}}
	r := &Runner{exec: exec, ver: ver, maxAttempts: 3, log: testLogger()}

	_, err := r.achieveGoal(ctx, config.Goal{ID: "g"}, nil, nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled propagated", err)
	}
}

// A Ctrl-C during the post-goal analyst (which runs AFTER the goal is verified)
// must abort the run, not be swallowed as a best-effort analyst failure — otherwise
// the goal, and if it's the last goal the whole engagement, is reported complete
// despite the abort.
func TestAchieveGoalContextCancellationDuringAnalystIsFatal(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	exec := &fakeExecutor{fn: func(int, []*schema.Message) (*schema.Message, error) {
		return answer("evidence"), nil
	}}
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		return Verdict{Done: true}, nil // goal passes, THEN the analyst is interrupted
	}}
	an := &fakeAnalyst{fn: func(config.Goal, *config.Goal) (string, error) {
		cancel()
		return "", errors.New("aborted mid-analysis")
	}}
	r := &Runner{exec: exec, ver: ver, analyst: an, maxAttempts: 1, log: testLogger()}

	_, err := r.achieveGoal(ctx, config.Goal{ID: "g"}, nil, nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled propagated from the analyst (not a reported success)", err)
	}
}

// When a step-limited run is still accepted, the carried summary must be the run's
// last ASSISTANT message, not the raw tool stdout that ends the transcript (eino
// flushes the tools super-step before the step counter trips, so steps[len-1] is a
// tool result on exhaustion).
func TestAchieveGoalStepLimitAnswerIsLastAssistantNotToolResult(t *testing.T) {
	asst := cmdStep("probe") // an assistant turn that issued a tool call...
	asst.Content = "MY ASSISTANT ANSWER"
	exec := &stepExecutor{fn: func(int) ([]*schema.Message, error) {
		// ...whose tool RESULT is the last message when the step limit trips.
		return []*schema.Message{asst, toolResult("t", "RAW STDOUT BLOB")}, compose.ErrExceedMaxSteps
	}}
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		return Verdict{Done: true}, nil
	}}
	r := &Runner{exec: exec, ver: ver, maxAttempts: 1, log: testLogger()} // no analyst → summary is the raw answer

	got, err := r.achieveGoal(context.Background(), config.Goal{ID: "g"}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got != "MY ASSISTANT ANSWER" {
		t.Fatalf("summary = %q, want the last assistant answer, not raw tool stdout", got)
	}
}

func TestAchieveGoalAnalysisReplacesSummaryAndWritesFile(t *testing.T) {
	dir := t.TempDir()
	exec := &fakeExecutor{fn: func(int, []*schema.Message) (*schema.Message, error) {
		return answer("raw evidence"), nil
	}}
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		return Verdict{Done: true}, nil
	}}
	an := &fakeAnalyst{fn: func(config.Goal, *config.Goal) (string, error) {
		return "CUMULATIVE ANALYSIS", nil
	}}
	r := &Runner{exec: exec, ver: ver, analyst: an, analysisDir: dir, maxAttempts: 1, log: testLogger()}

	next := config.Goal{ID: "next-goal", Description: "do next"}
	got, err := r.achieveGoal(context.Background(), config.Goal{ID: "g"}, nil, &next)
	if err != nil {
		t.Fatal(err)
	}
	if got != "CUMULATIVE ANALYSIS" {
		t.Fatalf("summary = %q, want the analysis, not the raw answer", got)
	}
	if an.calls != 1 || an.lastNext == nil || an.lastNext.ID != "next-goal" {
		t.Fatalf("analyst not called once with the next goal: calls=%d next=%v", an.calls, an.lastNext)
	}
	b, err := os.ReadFile(filepath.Join(dir, "g.md"))
	if err != nil || string(b) != "CUMULATIVE ANALYSIS" {
		t.Fatalf("analysis file = %q, err = %v", b, err)
	}
}

func TestAchieveGoalAnalysisFailureFallsBackToRawAnswer(t *testing.T) {
	exec := &fakeExecutor{fn: func(int, []*schema.Message) (*schema.Message, error) {
		return answer("raw evidence"), nil
	}}
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		return Verdict{Done: true}, nil
	}}
	an := &fakeAnalyst{fn: func(config.Goal, *config.Goal) (string, error) {
		return "", errors.New("analyst down")
	}}
	// No analysisDir: a failed analysis must not fail the goal — it falls back
	// to the raw answer.
	r := &Runner{exec: exec, ver: ver, analyst: an, maxAttempts: 1, log: testLogger()}

	got, err := r.achieveGoal(context.Background(), config.Goal{ID: "g"}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got != "raw evidence" {
		t.Fatalf("summary = %q, want the raw answer after analysis failed", got)
	}
}

func TestRunAnalysisFlowsToNextGoal(t *testing.T) {
	exec := &fakeExecutor{fn: func(int, []*schema.Message) (*schema.Message, error) {
		return answer("raw answer"), nil
	}}
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		return Verdict{Done: true}, nil
	}}
	an := &fakeAnalyst{fn: func(goal config.Goal, _ *config.Goal) (string, error) {
		return "ANALYSIS-OF-" + goal.ID, nil
	}}
	r := &Runner{exec: exec, ver: ver, analyst: an, maxAttempts: 1, log: testLogger()}

	goals := []config.Goal{
		{ID: "first", Description: "goal-first"},
		{ID: "second", Description: "goal-second"},
	}
	results, err := r.Run(context.Background(), goals)
	if err != nil {
		t.Fatal(err)
	}
	// The analysis, not the raw answer, is the summary carried forward...
	if results[0].Summary != "ANALYSIS-OF-first" {
		t.Fatalf("goal 1 summary = %q, want the analysis", results[0].Summary)
	}
	// ...and it lands in the second goal's prompt as prior context.
	last := exec.prompts[len(exec.prompts)-1]
	if !strings.Contains(last, "ANALYSIS-OF-first") {
		t.Fatalf("second goal's prompt missing goal 1's analysis: %q", last)
	}
	if an.calls != 2 {
		t.Fatalf("analyst calls = %d, want 2 (one per goal)", an.calls)
	}
}

func TestCountToolCalls(t *testing.T) {
	if got := countToolCalls(nil); got != 0 {
		t.Fatalf("countToolCalls(nil) = %d, want 0", got)
	}
	msgs := []*schema.Message{
		toolStep(2),
		toolResult("a", "x"),
		nil,
		answer("final"),
		toolStep(1),
	}
	if got := countToolCalls(msgs); got != 3 {
		t.Fatalf("countToolCalls = %d, want 3", got)
	}
}

// transcriptHas reports whether any message's content contains sub.
func transcriptHas(msgs []*schema.Message, sub string) bool {
	for _, m := range msgs {
		if m != nil && strings.Contains(m.Content, sub) {
			return true
		}
	}
	return false
}

// A preserved output file that the verifier accepts: execution is skipped, but
// the verifier still runs (over the preserved contents) and the analyst builds
// the carried-forward summary.
func TestAchieveGoalReusePreservedOutputSkipsAndAnalyzes(t *testing.T) {
	out := filepath.Join(t.TempDir(), "owasp.txt")
	if err := os.WriteFile(out, []byte("PRESERVED NOTES"), 0o600); err != nil {
		t.Fatal(err)
	}
	analysisDir := t.TempDir()

	exec := &fakeExecutor{fn: func(int, []*schema.Message) (*schema.Message, error) {
		t.Fatal("executor must not run when the preserved output passes verification")
		return nil, nil
	}}
	var verTranscript []*schema.Message
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		return Verdict{Done: true, Reason: "notes are complete"}, nil
	}}
	// capture the transcript the verifier judged, to prove it saw the file contents
	ver.onVerify = func(msgs []*schema.Message) { verTranscript = msgs }
	an := &fakeAnalyst{fn: func(config.Goal, *config.Goal) (string, error) {
		return "CUMULATIVE ANALYSIS", nil
	}}
	r := &Runner{exec: exec, ver: ver, analyst: an, analysisDir: analysisDir, maxAttempts: 3, log: testLogger()}

	goal := config.Goal{ID: "owasp-top-10", ReuseOutput: out}
	got, err := r.achieveGoal(context.Background(), goal, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got != "CUMULATIVE ANALYSIS" {
		t.Fatalf("summary = %q, want the analysis of the preserved notes", got)
	}
	if len(exec.prompts) != 0 {
		t.Fatalf("executor calls = %d, want 0 (skipped)", len(exec.prompts))
	}
	if ver.calls != 1 {
		t.Fatalf("verifier calls = %d, want 1 (validates before skipping)", ver.calls)
	}
	if !transcriptHas(verTranscript, "PRESERVED NOTES") {
		t.Fatalf("verifier did not judge the preserved contents: %v", verTranscript)
	}
	if an.calls != 1 {
		t.Fatalf("analyst calls = %d, want 1", an.calls)
	}
	if !transcriptHas(an.lastTranscript, "PRESERVED NOTES") {
		t.Fatalf("analyst transcript did not carry the preserved notes: %v", an.lastTranscript)
	}
	b, err := os.ReadFile(filepath.Join(analysisDir, "owasp-top-10.md"))
	if err != nil || string(b) != "CUMULATIVE ANALYSIS" {
		t.Fatalf("analysis file = %q, err = %v", b, err)
	}
}

// A preserved output the verifier rejects (junk / partial write) must NOT be
// reused: the goal runs normally and regenerates.
func TestAchieveGoalReusePreservedJunkRegenerates(t *testing.T) {
	out := filepath.Join(t.TempDir(), "owasp.txt")
	if err := os.WriteFile(out, []byte("JUNK / incomplete"), 0o600); err != nil {
		t.Fatal(err)
	}
	exec := &fakeExecutor{fn: func(int, []*schema.Message) (*schema.Message, error) {
		return answer("freshly regenerated notes"), nil
	}}
	// reject the preserved contents (1st verify), accept the regenerated run (2nd)
	ver := &fakeVerifier{verdicts: func(call int, _ config.Goal) (Verdict, error) {
		if call == 0 {
			return Verdict{Done: false, Reason: "preserved file is junk"}, nil
		}
		return Verdict{Done: true}, nil
	}}
	r := &Runner{exec: exec, ver: ver, maxAttempts: 3, log: testLogger()}

	goal := config.Goal{ID: "owasp-top-10", ReuseOutput: out}
	got, err := r.achieveGoal(context.Background(), goal, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(exec.prompts) != 1 {
		t.Fatalf("executor calls = %d, want 1 (regenerated after junk was rejected)", len(exec.prompts))
	}
	if got != "freshly regenerated notes" {
		t.Fatalf("summary = %q, want the regenerated result", got)
	}
}

// With no analyst, a verified preserved goal still skips execution and carries
// the raw preserved contents forward as its summary. A directory output is also
// honored (readFindings concatenates the tree).
func TestAchieveGoalReusePreservedDirectoryNoAnalyst(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "a.md"), []byte("dir notes"), 0o600); err != nil {
		t.Fatal(err)
	}
	exec := &fakeExecutor{fn: func(int, []*schema.Message) (*schema.Message, error) {
		t.Fatal("executor must not run for a verified preserved directory output")
		return nil, nil
	}}
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		return Verdict{Done: true}, nil // preserved contents pass verification
	}}
	r := &Runner{exec: exec, ver: ver, maxAttempts: 1, log: testLogger()}

	goal := config.Goal{ID: "research-topic", ReuseOutput: dir}
	got, err := r.achieveGoal(context.Background(), goal, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(got, "dir notes") {
		t.Fatalf("summary = %q, want the preserved directory contents", got)
	}
}

// A ReuseOutput that is missing (or empty) must not short-circuit: the goal runs
// normally and regenerates its notes.
func TestAchieveGoalReuseOutputAbsentRunsNormally(t *testing.T) {
	empty := filepath.Join(t.TempDir(), "empty")
	if err := os.WriteFile(empty, []byte("   \n"), 0o600); err != nil { // whitespace-only == empty after trim
		t.Fatal(err)
	}
	cases := map[string]string{
		"missing": filepath.Join(t.TempDir(), "does-not-exist"),
		"empty":   empty,
	}
	for name, path := range cases {
		t.Run(name, func(t *testing.T) {
			exec := &fakeExecutor{fn: func(int, []*schema.Message) (*schema.Message, error) {
				return answer("fresh evidence"), nil
			}}
			ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
				return Verdict{Done: true}, nil
			}}
			r := &Runner{exec: exec, ver: ver, maxAttempts: 1, log: testLogger()}

			goal := config.Goal{ID: "g", ReuseOutput: path}
			got, err := r.achieveGoal(context.Background(), goal, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			if got != "fresh evidence" || len(exec.prompts) != 1 {
				t.Fatalf("want normal execution: got=%q calls=%d", got, len(exec.prompts))
			}
		})
	}
}
