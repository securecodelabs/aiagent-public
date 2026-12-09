package tools

import (
	"context"
	"strings"
	"testing"

	"github.com/cloudwego/eino/components/tool"
	"github.com/cloudwego/eino/schema"
)

// fakeInvokable is defined in search_test.go (same package).

func TestGuardLoopsShortCircuitsIdenticalCalls(t *testing.T) {
	fake := &fakeInvokable{ok: "RESULT"}
	g := GuardLoops(fake, 2).(tool.InvokableTool) // allow 2 identical, nudge on 3rd+
	ctx := context.Background()

	for i := 0; i < 2; i++ {
		out, err := g.InvokableRun(ctx, `{"q":"x"}`)
		if err != nil || out != "RESULT" {
			t.Fatalf("call %d executed wrong: out=%q err=%v", i, out, err)
		}
	}
	out, err := g.InvokableRun(ctx, `{"q":"x"}`) // 3rd identical
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, "Loop detected") {
		t.Fatalf("want loop nudge on the 3rd identical call, got %q", out)
	}
	if fake.calls != 2 {
		t.Fatalf("inner tool executed %d times, want 2 (3rd short-circuited)", fake.calls)
	}
}

// If the model ignores the first nudge and keeps repeating, the message escalates
// to a firm stop-and-finish (past 2x the threshold), still without executing.
func TestGuardLoopsEscalatesOnPersistentRepeat(t *testing.T) {
	fake := &fakeInvokable{ok: "RESULT"}
	g := GuardLoops(fake, 2).(tool.InvokableTool) // nudge past 2, escalate past 4
	ctx := context.Background()

	var out string
	for i := 0; i < 6; i++ {
		out, _ = g.InvokableRun(ctx, `{"q":"x"}`)
	}
	if !strings.Contains(out, "STOP") || !strings.Contains(out, "output.md") {
		t.Fatalf("want escalated stop-and-finish message on persistent repeat, got %q", out)
	}
	if fake.calls != 2 {
		t.Fatalf("inner tool executed %d times, want 2 (all repeats short-circuited)", fake.calls)
	}
}

func TestGuardLoopsResetsOnDifferentArgs(t *testing.T) {
	fake := &fakeInvokable{ok: "RESULT"}
	g := GuardLoops(fake, 1).(tool.InvokableTool) // allow 1, nudge on 2nd identical
	ctx := context.Background()

	if _, err := g.InvokableRun(ctx, "a"); err != nil { // a #1 executes
		t.Fatal(err)
	}
	out, _ := g.InvokableRun(ctx, "a") // a #2 -> nudged
	if !strings.Contains(out, "Loop detected") {
		t.Fatalf("want nudge on repeated args, got %q", out)
	}
	out, err := g.InvokableRun(ctx, "b") // different args -> counter resets, executes
	if err != nil || out != "RESULT" {
		t.Fatalf("different args should execute: out=%q err=%v", out, err)
	}
	if fake.calls != 2 { // "a" once + "b" once; the repeated "a" was short-circuited
		t.Fatalf("inner executed %d times, want 2", fake.calls)
	}
}

// A near-duplicate call — the same command differing only in its output-redirection
// target (the padding/loop trick) — must be treated as a repeat, not a fresh call.
func TestGuardLoopsCatchesNearDuplicateCommands(t *testing.T) {
	fake := &fakeInvokable{ok: "RESULT"}
	g := GuardLoops(fake, 1).(tool.InvokableTool) // allow 1, nudge on the 2nd near-identical
	ctx := context.Background()

	if _, err := g.InvokableRun(ctx, `{"command":"curl -s http://t/api/stock > a1.txt"}`); err != nil {
		t.Fatal(err)
	}
	out, _ := g.InvokableRun(ctx, `{"command":"curl -s http://t/api/stock > a2.txt"}`) // only the file differs
	if !strings.Contains(out, "Loop detected") {
		t.Fatalf("near-duplicate (only the > target differs) should trip the guard, got %q", out)
	}
	if fake.calls != 1 {
		t.Fatalf("inner executed %d times, want 1 (the near-duplicate was short-circuited)", fake.calls)
	}
}

func TestCanonicalizeCommand(t *testing.T) {
	cases := []struct{ a, b string }{
		{`{"command":"curl x > a.txt"}`, `{"command":"curl x > b.txt"}`}, // differ only by > target
		{`{"command":"curl  x   > a"}`, `{"command":"curl x > b"}`},      // whitespace + target
	}
	for _, c := range cases {
		if got1, got2 := CanonicalizeCommand(c.a), CanonicalizeCommand(c.b); got1 != got2 {
			t.Errorf("CanonicalizeCommand(%q)=%q != CanonicalizeCommand(%q)=%q", c.a, got1, c.b, got2)
		}
	}
	// genuinely different commands must NOT collapse together
	if CanonicalizeCommand(`{"command":"curl a"}`) == CanonicalizeCommand(`{"command":"curl b"}`) {
		t.Error("different commands should not canonicalize equal")
	}
	// `grep -o`/`grep -oE` take a PATTERN, not an output file — different patterns
	// must stay distinct (the -o redirect canonicalization must not eat them).
	if CanonicalizeCommand(`{"command":"grep -o foo data"}`) == CanonicalizeCommand(`{"command":"grep -o bar data"}`) {
		t.Error("grep -o with different patterns must not canonicalize equal")
	}
	if CanonicalizeCommand(`{"command":"grep -oE foo data"}`) == CanonicalizeCommand(`{"command":"grep -oE bar data"}`) {
		t.Error("grep -oE with different patterns must not canonicalize equal")
	}
}

func TestGuardLoopsDisabledReturnsSameTool(t *testing.T) {
	fake := &fakeInvokable{ok: "RESULT"}
	if got := GuardLoops(fake, 0); got != tool.BaseTool(fake) {
		t.Fatal("maxRepeats <= 0 should return the tool unchanged")
	}
}

func TestGuardLoopsInfoPassesThrough(t *testing.T) {
	info := &schema.ToolInfo{Name: "bash"}
	g := GuardLoops(&fakeInvokable{info: info}, 3).(tool.InvokableTool)
	got, err := g.Info(context.Background())
	if err != nil || got != info {
		t.Fatalf("Info did not pass through: got=%v err=%v", got, err)
	}
}
