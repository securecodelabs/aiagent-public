package agent

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/cloudwego/eino/components/model"
	"github.com/cloudwego/eino/schema"

	"github.com/securecodelabs/aiagent-public/internal/config"
)

// fakeChatModel is a minimal BaseChatModel: it returns a canned reply (or a
// canned error) so the verifier can be tested without a real API.
type fakeChatModel struct {
	reply string
	err   error
}

func (f *fakeChatModel) Generate(_ context.Context, _ []*schema.Message, _ ...model.Option) (*schema.Message, error) {
	if f.err != nil {
		return nil, f.err
	}
	return schema.AssistantMessage(f.reply, nil), nil
}

func (f *fakeChatModel) Stream(_ context.Context, _ []*schema.Message, _ ...model.Option) (*schema.StreamReader[*schema.Message], error) {
	return nil, nil
}

func TestVerifierReturnsParsedVerdict(t *testing.T) {
	v := NewVerifier(&fakeChatModel{reply: `{"done": true, "reason": "file exists"}`}, 0)
	verdict, err := v.Verify(context.Background(),
		config.Goal{ID: "g", Description: "make a file"},
		[]*schema.Message{schema.AssistantMessage("i made it", nil)})
	if err != nil {
		t.Fatal(err)
	}
	if !verdict.Done || verdict.Reason != "file exists" {
		t.Fatalf("verdict = %+v, want done with the parsed reason", verdict)
	}
}

func TestVerifierPropagatesModelError(t *testing.T) {
	boom := errors.New("api down")
	v := NewVerifier(&fakeChatModel{err: boom}, 0)
	_, err := v.Verify(context.Background(), config.Goal{ID: "g", Description: "x"}, nil)
	if !errors.Is(err, boom) {
		t.Fatalf("err = %v, want the model error propagated so the runner can retry it", err)
	}
}

// An empty-message model error (as a local server can produce on a context
// overflow) must surface with a diagnostic message, never as `err=""`.
func TestVerifierSurfacesEmptyModelError(t *testing.T) {
	v := NewVerifier(&fakeChatModel{err: errors.New("")}, 0)
	_, err := v.Verify(context.Background(), config.Goal{ID: "g", Description: "x"}, nil)
	if err == nil || strings.TrimSpace(err.Error()) == "" {
		t.Fatalf("empty model error should surface with a message, got %v", err)
	}
}

func TestDescribeModelErr(t *testing.T) {
	if describeModelErr(nil) != nil {
		t.Fatal("nil stays nil")
	}
	withMsg := errors.New("boom")
	if describeModelErr(withMsg) != withMsg {
		t.Fatal("a non-empty error must pass through unchanged")
	}
	got := describeModelErr(errors.New("   "))
	if got == nil || strings.TrimSpace(got.Error()) == "" {
		t.Fatalf("blank error should become descriptive, got %v", got)
	}
	if !strings.Contains(got.Error(), "context-length") {
		t.Fatalf("descriptive error missing the overflow hint: %q", got.Error())
	}
}

func TestParseVerdict(t *testing.T) {
	tests := []struct {
		name    string
		content string
		done    bool
	}{
		{"plain json", `{"done": true, "reason": "file exists"}`, true},
		{"fenced json", "```json\n{\"done\": true, \"reason\": \"ok\"}\n```", true},
		{"prose around json", `Here is my verdict: {"done": false, "reason": "no evidence"} — thanks!`, false},
		{"not done", `{"done": false, "reason": "missing"}`, false},
		{"malformed json", `{done: yes}`, false},
		{"no json at all", `all done!`, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			v := parseVerdict(tt.content)
			if v.Done != tt.done {
				t.Fatalf("parseVerdict(%q).Done = %v, want %v (reason: %s)", tt.content, v.Done, tt.done, v.Reason)
			}
		})
	}
}

// TestParseVerdictEdgeCases locks in the behavior on tricky replies: braces
// inside a string value parse fine, and every ambiguous/garbled case fails
// SAFE (Done=false), so a sloppy judge reply can never falsely pass a goal.
func TestParseVerdictEdgeCases(t *testing.T) {
	tests := []struct {
		name    string
		content string
		done    bool
		reason  string // checked only when non-empty
	}{
		{"brace inside reason value", `{"done": true, "reason": "found } here"}`, true, "found } here"},
		{"trailing prose with a brace", `{"done": true, "reason": "ok"}. footnote {1}`, true, "ok"},
		{"missing reason field", `{"done": true}`, true, ""},
		{"empty object", `{}`, false, ""},
		{"leading prose with brace", `maybe { ok } {"done": true, "reason": "x"}`, false, ""},
		{"two objects", `{"done": false}{"done": true}`, false, ""},
		{"two objects true first", `{"done": true}{"done": false}`, false, ""}, // multi-object is ambiguous → fail safe, not "first wins"
		{"inverted braces", `}{`, false, ""},
		{"whitespace only", "   ", false, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			v := parseVerdict(tt.content)
			if v.Done != tt.done {
				t.Fatalf("Done = %v, want %v (reason %q)", v.Done, tt.done, v.Reason)
			}
			if tt.reason != "" && v.Reason != tt.reason {
				t.Fatalf("Reason = %q, want %q", v.Reason, tt.reason)
			}
		})
	}
}
