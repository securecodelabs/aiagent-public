package agent

import (
	"context"
	"testing"

	"github.com/cloudwego/eino/schema"

	"github.com/securecodelabs/aiagent-public/internal/config"
)

// The attempt graph compiles cleanly (a misconfigured node/branch/edge would fail
// here) and is built once, then reused across goals.
func TestAttemptGraphCompilesAndCaches(t *testing.T) {
	r := &Runner{exec: &fakeExecutor{}, ver: &fakeVerifier{}, maxAttempts: 3, log: testLogger()}

	g1, err := r.attemptGraph()
	if err != nil || g1 == nil {
		t.Fatalf("attemptGraph() = %v, %v; want a compiled runnable", g1, err)
	}
	g2, err := r.attemptGraph()
	if err != nil {
		t.Fatalf("second attemptGraph() err = %v", err)
	}
	if g1 != g2 {
		t.Fatal("attemptGraph() recompiled; want the cached runnable reused")
	}
}

// Driving a goal through the graph exercises the full Pregel cycle: a below-floor
// run loops (execute → gate → feedback → advance → execute) before a deeper run is
// judged and accepted (→ verify → done → END). This asserts the graph, not just
// the surrounding runner, produces the run→gate→verify→feedback behavior.
func TestAttemptGraphCyclesThroughMinStepsGate(t *testing.T) {
	shallow := []*schema.Message{cmdStep("a"), answer("too little")}             // 1 distinct
	deep := []*schema.Message{cmdStep("b", "c", "d"), answer("enough evidence")} // +3 distinct
	exec := &scriptedExecutor{runs: [][]*schema.Message{shallow, deep}}
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		return Verdict{Done: true, Reason: "ok"}, nil
	}}
	r := &Runner{exec: exec, ver: ver, maxAttempts: 3, minSteps: 3, log: testLogger()}

	got, err := r.achieveGoal(context.Background(), config.Goal{ID: "g"}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got != "enough evidence" {
		t.Fatalf("summary = %q, want the deeper run's answer", got)
	}
	// One cycle back to execute (2 runs); the verifier only judged once the floor
	// was met (the shallow run never reached it).
	if len(exec.prompts) != 2 {
		t.Fatalf("executor runs = %d, want 2 (looped once through the gate)", len(exec.prompts))
	}
	if ver.calls != 1 {
		t.Fatalf("verifier calls = %d, want 1 (shallow run gated before verify)", ver.calls)
	}
}
