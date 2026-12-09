package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
	"sync"

	"github.com/cloudwego/eino/components/tool"
)

// canonRedir matches an output redirection and its target (`> f`, `>> f`, the
// flags `--output f`, `tee f`); canonWS
// collapses runs of whitespace. Together they let two commands that differ only
// in where they write — the classic padding/loop trick a small model uses, e.g.
// `curl ... > a1.txt` then `curl ... > a2.txt` — reduce to the same comparison
// key. Short options are retained because their meaning depends on the program;
// for example, `grep -o` must not consume the search pattern here.
var (
	canonRedir = regexp.MustCompile(`(?:>>?|\B--output\b|\btee\b)\s*\S+`)
	canonWS    = regexp.MustCompile(`\s+`)
)

// CanonicalizeCommand reduces a tool-call arguments string to a comparison key
// that ignores cosmetic differences — output-redirection targets and whitespace.
// For the bash tool it keys on the command (with redirections stripped); for the
// search tool, on the query; otherwise on the whitespace-normalized raw args. It
// is what makes "same work, different output filename" repeats compare equal.
func CanonicalizeCommand(args string) string {
	key := args
	var parsed map[string]any
	if json.Unmarshal([]byte(args), &parsed) == nil {
		if c, ok := parsed["command"].(string); ok {
			key = c
		} else if q, ok := parsed["query"].(string); ok {
			key = "search:" + q
		}
	}
	key = canonRedir.ReplaceAllString(key, ">REDIR")
	key = canonWS.ReplaceAllString(key, " ")
	return strings.TrimSpace(key)
}

// GuardLoops wraps an invokable tool so it can't be called with the exact same
// arguments many times in a row — a degenerate loop small models fall into
// (e.g. re-issuing an identical search dozens of times), which burns the step
// budget and bloats the transcript toward the context limit. maxRepeats is how
// many identical consecutive calls are allowed before the guard intervenes;
// maxRepeats <= 0 disables the guard and returns the tool unchanged. A tool that
// isn't invokable is returned as-is.
func GuardLoops(t tool.BaseTool, maxRepeats int) tool.BaseTool {
	if maxRepeats <= 0 {
		return t
	}
	inv, ok := t.(tool.InvokableTool)
	if !ok {
		return t
	}
	return &loopGuard{InvokableTool: inv, max: maxRepeats}
}

// loopGuard short-circuits a run of identical calls: past the threshold it
// returns a nudge (as the tool result, with a nil error, so the run continues)
// instead of executing, telling the model to stop repeating and try something
// different. If the model keeps repeating anyway, the nudge escalates to a firm
// stop-and-finish instruction. The counter resets whenever the arguments change.
type loopGuard struct {
	tool.InvokableTool
	max int

	mu    sync.Mutex
	last  string
	count int
}

func (g *loopGuard) InvokableRun(ctx context.Context, args string, opts ...tool.Option) (string, error) {
	// Compare on the canonical key, not the raw args, so trivially-varied repeats
	// (e.g. the same command redirected to a new filename each time) still count.
	key := CanonicalizeCommand(args)
	g.mu.Lock()
	if key == g.last {
		g.count++
	} else {
		g.last = key
		g.count = 1
	}
	n := g.count
	g.mu.Unlock()

	switch {
	case n > 2*g.max:
		// It ignored the first nudge and kept repeating — escalate to a firm,
		// directive stop-and-finish so it stops burning steps on this call.
		return fmt.Sprintf("STOP: you have called this tool with identical arguments %d times and it is not working. "+
			"Do NOT call it again. Change approach now: use a different source or tool, or write your deliverable "+
			"output.md from what you already have and finish the goal.", n), nil
	case n > g.max:
		return fmt.Sprintf("Loop detected: this tool has been called with identical arguments %d times in a row. "+
			"The result will not change. Stop repeating this exact call — use the results you already have, "+
			"or try a materially different command, query, or approach.", n), nil
	}
	return g.InvokableTool.InvokableRun(ctx, args, opts...)
}
