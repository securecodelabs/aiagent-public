package tools

import (
	"context"
	"encoding/json"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/cloudwego/eino/components/tool"

	"github.com/securecodelabs/aiagent-public/internal/config"
)

func TestClipTrimsPartialRune(t *testing.T) {
	var note string
	// "aé" is 3 bytes (a=1, é=2); a 2-byte cut lands mid-é. clip must trim the
	// dangling byte back to a valid boundary rather than emit a mangled rune.
	got := clip("aé", 2, &note)
	if got != "a" {
		t.Fatalf("clip = %q (% x), want \"a\"", got, got)
	}
	if !utf8.ValidString(got) {
		t.Fatalf("clip produced invalid UTF-8: % x", got)
	}
	if note == "" {
		t.Fatal("clip should set the truncation note")
	}
	// Unicode content that fits is returned unchanged with no note.
	note = ""
	if got := clip("héllo", 100, &note); got != "héllo" || note != "" {
		t.Fatalf("clip(fits) = %q note=%q, want unchanged and empty note", got, note)
	}
}

func runShell(t *testing.T, cfg config.Shell, args string) shellResponse {
	t.Helper()
	bt, err := NewShellTool(cfg, nil)
	if err != nil {
		t.Fatal(err)
	}
	out, err := bt.(tool.InvokableTool).InvokableRun(context.Background(), args)
	if err != nil {
		t.Fatal(err)
	}
	var resp shellResponse
	if err := json.Unmarshal([]byte(out), &resp); err != nil {
		t.Fatalf("tool output is not JSON: %v\n%s", err, out)
	}
	return resp
}

func TestShellToolCapturesOutputAndExitCode(t *testing.T) {
	cfg := config.Shell{Timeout: 10 * time.Second, MaxOutputBytes: 1000}
	resp := runShell(t, cfg, `{"command": "echo out; echo err >&2; exit 3"}`)

	if resp.Stdout != "out\n" || resp.Stderr != "err\n" || resp.ExitCode != 3 {
		t.Fatalf("resp = %+v", resp)
	}
}

func TestShellToolTimesOut(t *testing.T) {
	cfg := config.Shell{Timeout: 200 * time.Millisecond, MaxOutputBytes: 1000}
	start := time.Now()
	resp := runShell(t, cfg, `{"command": "sleep 5"}`)

	if !resp.TimedOut {
		t.Fatalf("expected timeout, got %+v", resp)
	}
	if time.Since(start) > 3*time.Second {
		t.Fatal("timeout did not kill the command promptly")
	}
}

// Regression: a pipeline keeps a child (and the stdout pipe) alive past bash.
// exec.CommandContext's default cancel kills only bash, orphaning `cat`, whose
// held-open pipe made cmd.Run() block until the child exited on its own (the
// real "producer | tee did not terminate" bug). The process-group kill must reap the
// whole pipeline so the tool returns at the timeout.
func TestShellToolTimeoutKillsPipelineChildren(t *testing.T) {
	cfg := config.Shell{Timeout: 300 * time.Millisecond, MaxOutputBytes: 1000}
	start := time.Now()
	resp := runShell(t, cfg, `{"command": "sleep 10 | cat"}`)

	if !resp.TimedOut {
		t.Fatalf("expected timeout, got %+v", resp)
	}
	if elapsed := time.Since(start); elapsed > 5*time.Second {
		t.Fatalf("shell hung on a pipeline past the timeout: returned after %v", elapsed)
	}
}

func TestShellToolTruncatesOutput(t *testing.T) {
	cfg := config.Shell{Timeout: 10 * time.Second, MaxOutputBytes: 10}
	resp := runShell(t, cfg, `{"command": "printf 'aaaaaaaaaaaaaaaaaaaaaaaaa'"}`)

	if len(resp.Stdout) != 10 || resp.Note == "" {
		t.Fatalf("resp = %+v, want 10-byte stdout and a truncation note", resp)
	}
}

func TestShellToolWorkdir(t *testing.T) {
	dir := t.TempDir()
	cfg := config.Shell{Timeout: 10 * time.Second, MaxOutputBytes: 1000}
	resp := runShell(t, cfg, `{"command": "pwd", "workdir": "`+dir+`"}`)

	if resp.Stdout != dir+"\n" {
		t.Fatalf("stdout = %q, want %q", resp.Stdout, dir+"\n")
	}
}
