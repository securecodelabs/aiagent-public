package agent

import (
	"strings"
	"testing"

	"github.com/cloudwego/eino/schema"

	"github.com/securecodelabs/aiagent-public/internal/config"
)

func TestRenderGoalPromptIncludesGoalAndCriteria(t *testing.T) {
	got := renderGoalPrompt(config.Goal{ID: "g", Description: "do the thing", SuccessCriteria: "thing exists"}, nil, "")
	for _, want := range []string{"do the thing", "Success criteria: thing exists", "Achieve the goal now"} {
		if !strings.Contains(got, want) {
			t.Fatalf("prompt missing %q:\n%s", want, got)
		}
	}
	if strings.Contains(got, "earlier goals") {
		t.Fatalf("no prior results given, but prompt mentions them:\n%s", got)
	}
	if strings.Contains(got, "working directory") {
		t.Fatalf("no workdir given, but prompt mentions one:\n%s", got)
	}
}

func TestRenderGoalPromptIncludesWorkdir(t *testing.T) {
	got := renderGoalPrompt(config.Goal{ID: "g", Description: "x"}, nil, "/tmp/aiagent/g")
	for _, want := range []string{"working directory", "/tmp/aiagent/g", "output.md"} {
		if !strings.Contains(got, want) {
			t.Fatalf("prompt missing %q:\n%s", want, got)
		}
	}
}

func TestRenderGoalPromptOmitsCriteriaWhenEmpty(t *testing.T) {
	got := renderGoalPrompt(config.Goal{ID: "g", Description: "x"}, nil, "")
	if strings.Contains(got, "Success criteria") {
		t.Fatalf("empty criteria should be omitted:\n%s", got)
	}
}

func TestRenderGoalPromptListsPriorResultsInOrder(t *testing.T) {
	prior := []Result{
		{GoalID: "first", Summary: "found twelve notes"},
		{GoalID: "second", Summary: "collected notes"},
	}
	got := renderGoalPrompt(config.Goal{ID: "third", Description: "final step"}, prior, "")
	for _, want := range []string{"earlier goals", "first", "found twelve notes", "second", "collected notes"} {
		if !strings.Contains(got, want) {
			t.Fatalf("prompt missing prior %q:\n%s", want, got)
		}
	}
	if strings.Index(got, "first") > strings.Index(got, "second") {
		t.Fatalf("prior results out of order:\n%s", got)
	}
}

func TestRenderTranscriptPairsToolCallsWithResults(t *testing.T) {
	msgs := []*schema.Message{
		{Role: schema.Assistant, ToolCalls: []schema.ToolCall{
			{Function: schema.FunctionCall{Name: "bash", Arguments: `{"command":"ls"}`}},
		}},
		schema.ToolMessage("file1\nfile2", "call_1", schema.WithToolName("bash")),
		schema.AssistantMessage("done", nil),
	}
	got := renderTranscript(msgs)
	for _, want := range []string{`tool call: bash({"command":"ls"})`, "[tool bash result] file1", "[assistant] done"} {
		if !strings.Contains(got, want) {
			t.Fatalf("transcript missing %q:\n%s", want, got)
		}
	}
}

func TestRenderTranscriptSkipsNilMessages(t *testing.T) {
	got := renderTranscript([]*schema.Message{nil, schema.AssistantMessage("hi", nil), nil})
	if !strings.Contains(got, "[assistant] hi") {
		t.Fatalf("transcript dropped a real message: %q", got)
	}
}

// Over the byte budget, only the most recent messages that fit are kept and a
// marker notes the drop — so a long goal can't overflow the model context.
func TestRenderTranscriptBoundedKeepsRecentTail(t *testing.T) {
	msgs := []*schema.Message{
		schema.AssistantMessage("OLDEST-"+strings.Repeat("x", 100), nil),
		schema.AssistantMessage("MIDDLE-"+strings.Repeat("y", 100), nil),
		schema.AssistantMessage("NEWEST-zzz", nil),
	}
	got := renderTranscriptBounded(msgs, 40) // fits only the small last message
	if !strings.Contains(got, "NEWEST-zzz") {
		t.Fatalf("dropped the most recent message:\n%s", got)
	}
	if strings.Contains(got, "OLDEST") || strings.Contains(got, "MIDDLE") {
		t.Fatalf("kept a message beyond the byte budget:\n%s", got)
	}
	if !strings.Contains(got, "earlier step(s) omitted") {
		t.Fatalf("missing truncation marker:\n%s", got)
	}
}

// The most recent message is never dropped entirely, even if it alone exceeds
// the budget — the final answer/evidence must survive.
func TestRenderTranscriptBoundedKeepsLastEvenIfOversized(t *testing.T) {
	big := strings.Repeat("Z", 500)
	msgs := []*schema.Message{
		schema.AssistantMessage("old", nil),
		schema.AssistantMessage(big, nil),
	}
	got := renderTranscriptBounded(msgs, 10)
	if !strings.Contains(got, big) {
		t.Fatalf("the most recent message must never be dropped entirely")
	}
	if strings.Contains(got, "[assistant] old") {
		t.Fatalf("older message should be dropped:\n%s", got)
	}
}

// maxBytes <= 0 renders everything with no marker.
func TestRenderTranscriptBoundedUnbounded(t *testing.T) {
	msgs := []*schema.Message{
		schema.AssistantMessage("first", nil),
		schema.AssistantMessage("second", nil),
	}
	got := renderTranscriptBounded(msgs, 0)
	if !strings.Contains(got, "first") || !strings.Contains(got, "second") {
		t.Fatalf("unbounded render dropped messages:\n%s", got)
	}
	if strings.Contains(got, "omitted") {
		t.Fatalf("unbounded render should not mark omissions:\n%s", got)
	}
}

func TestRenderAnalystPromptIncludesContextAndNextGoal(t *testing.T) {
	transcript := []*schema.Message{
		{Role: schema.Assistant, ToolCalls: []schema.ToolCall{
			{Function: schema.FunctionCall{Name: "bash", Arguments: `{"command":"wc -l notes.txt"}`}},
		}},
		schema.ToolMessage("12 notes", "call_1", schema.WithToolName("bash")),
	}
	prior := []Result{{GoalID: "collect-notes", Summary: "found a notes file"}}
	next := &config.Goal{ID: "format", Description: "format the summary"}

	got := renderAnalystPrompt(config.Goal{ID: "summarize-notes", Description: "summarize notes"}, transcript, prior, next, 0)
	for _, want := range []string{
		"summarize notes", "12 notes", // this goal's transcript
		"collect-notes", "found a notes file", // prior analyses
		"format", "recommendations for the next goal", // next-goal targeting
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("analyst prompt missing %q:\n%s", want, got)
		}
	}
}

func TestRenderAnalystPromptNoNextGivesConclusions(t *testing.T) {
	got := renderAnalystPrompt(config.Goal{ID: "list", Description: "list results"}, nil, nil, nil, 0)
	if !strings.Contains(got, "Overall conclusions") {
		t.Fatalf("want overall conclusions when there is no next goal:\n%s", got)
	}
	if strings.Contains(got, "recommendations for the next goal") {
		t.Fatalf("should not ask for next-goal recommendations when there is no next goal:\n%s", got)
	}
}

// The verifier judges against the success criteria only: the prompt includes the
// criteria and the transcript, but NOT the goal description (so its method/process
// wording can't leak in as a requirement).
func TestRenderVerifierPromptIsCriteriaOnly(t *testing.T) {
	goal := config.Goal{ID: "g", Description: "use the search tool to make a file", SuccessCriteria: "file exists and is non-empty"}
	msgs := []*schema.Message{schema.AssistantMessage("i made the file", nil)}
	got := renderVerifierPrompt(goal, msgs, 0)
	for _, want := range []string{"file exists and is non-empty", "i made the file", `{"done":`} {
		if !strings.Contains(got, want) {
			t.Fatalf("verifier prompt missing %q:\n%s", want, got)
		}
	}
	if strings.Contains(got, "use the search tool") {
		t.Fatalf("verifier prompt must NOT include the goal description:\n%s", got)
	}
}
