package agent

import (
	"context"
	"encoding/json"
	"errors"
	"strings"

	"github.com/cloudwego/eino/components/model"
	"github.com/cloudwego/eino/schema"

	"github.com/securecodelabs/aiagent-public/internal/config"
)

type llmVerifier struct {
	model              model.BaseChatModel
	maxTranscriptBytes int // 0 = unbounded
}

// NewVerifier returns the LLM judge: a tool-less generation that decides, per
// goal, whether the transcript contains concrete evidence of completion.
// maxTranscriptBytes caps the transcript included in the prompt so a long goal
// can't overflow the model's context window (0 = unbounded). Request spacing is
// handled by the paced model wrapper (see llm.NewPacedModel).
func NewVerifier(m model.BaseChatModel, maxTranscriptBytes int) Verifier {
	return &llmVerifier{model: m, maxTranscriptBytes: maxTranscriptBytes}
}

func (v *llmVerifier) Verify(ctx context.Context, goal config.Goal, transcript []*schema.Message) (Verdict, error) {
	out, err := v.model.Generate(ctx, []*schema.Message{
		schema.SystemMessage(verifierSystem),
		schema.UserMessage(renderVerifierPrompt(goal, transcript, v.maxTranscriptBytes)),
	})
	if err != nil {
		return Verdict{}, describeModelErr(err)
	}
	return parseVerdict(out.Content), nil
}

// describeModelErr replaces a model-call error that carries no message with a
// diagnostic one. A local OpenAI-compatible server (e.g. LM Studio) can return an
// error body the SDK cannot parse — notably a context-length overflow — leaving
// an *openai.APIError whose fields are all empty, so it would otherwise log as
// `err=""`. Errors that already have a message pass through unchanged.
func describeModelErr(err error) error {
	if err == nil || strings.TrimSpace(err.Error()) != "" {
		return err
	}
	return errors.New("model endpoint returned an error with no message — " +
		"often a context-length overflow, or a non-OpenAI error body from a local server; " +
		"check the model server (e.g. LM Studio) logs")
}

// parseVerdict tolerates fences or prose around the JSON object. It decodes the
// first JSON object starting at the first '{', so trailing prose (even prose
// containing more braces) doesn't break parsing. Any parse failure yields "not
// done", so a sloppy judge reply can never falsely declare success.
func parseVerdict(content string) Verdict {
	start := strings.Index(content, "{")
	if start < 0 {
		return Verdict{Reason: "verifier returned no JSON verdict"}
	}
	var verdict Verdict
	// Decode a single value from the first '{'; the decoder stops at the end of
	// that object and ignores trailing prose after it.
	dec := json.NewDecoder(strings.NewReader(content[start:]))
	if err := dec.Decode(&verdict); err != nil {
		return Verdict{Reason: "verifier returned a malformed JSON verdict"}
	}
	// Fail safe on an ambiguous reply: if a second JSON value follows the first
	// object, we can't tell which verdict the judge meant. (Trailing prose that
	// isn't valid JSON — even with stray braces — fails this decode, so it's fine.)
	if err := dec.Decode(new(json.RawMessage)); err == nil {
		return Verdict{Reason: "verifier returned multiple JSON objects"}
	}
	return verdict
}
