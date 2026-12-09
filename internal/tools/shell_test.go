package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/cloudwego/eino/components/tool"

	"github.com/securecodelabs/aiagent-public/internal/config"
)

func TestBoundedOutput(t *testing.T) {
	b := &boundedOutput{limit: 2}
	for i := 0; i < 10000; i++ {
		if n, err := b.Write([]byte("a\u00e9")); n != 3 || err != nil {
			t.Fatal(n, err)
		}
	}
	if len(b.data) != 2 || b.text() != "a" || !b.truncated || !utf8.ValidString(b.text()) {
		t.Fatalf("unexpected bounded output: %+v", b)
	}
}

func runShell(t *testing.T, cfg config.Shell, args string) shellResponse {
	t.Helper()
	return runShellAt(t, cfg, t.TempDir(), args)
}

func runShellAt(t *testing.T, cfg config.Shell, root, args string) shellResponse {
	t.Helper()
	bt, err := NewShellTool(cfg, root, nil)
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
	resp := runShellAt(t, cfg, dir, `{"command": "pwd", "workdir": "`+dir+`"}`)

	if resp.Stdout != dir+"\n" {
		t.Fatalf("stdout = %q, want %q", resp.Stdout, dir+"\n")
	}
}

func TestShellIsolation(t *testing.T) {
	root, outside := t.TempDir(), t.TempDir()
	secret := filepath.Join(outside, "private.txt")
	if err := os.WriteFile(secret, []byte("host-secret"), 0o600); err != nil {
		t.Fatal(err)
	}
	startup := filepath.Join(root, "startup.sh")
	if err := os.WriteFile(startup, []byte("echo inherited-startup"), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("OPENAI_API_KEY", "host-credential")
	t.Setenv("BASH_ENV", startup)
	cfg := config.Shell{Timeout: 3 * time.Second, MaxOutputBytes: 1000}
	args, _ := json.Marshal(shellRequest{Command: fmt.Sprintf("test ! -e %q && test -z \"$OPENAI_API_KEY\" && test -z \"$BASH_ENV\" && test ! -e /etc/passwd && test ! -e /run/docker.sock && printf isolated > result.txt && cat result.txt", secret)})
	resp := runShellAt(t, cfg, root, string(args))
	if resp.ExitCode != 0 || resp.Stdout != "isolated" {
		t.Fatalf("isolation failed: %+v", resp)
	}
	if data, err := os.ReadFile(filepath.Join(root, "result.txt")); err != nil || string(data) != "isolated" {
		t.Fatal("workspace write failed", err)
	}
	args, _ = json.Marshal(shellRequest{Command: fmt.Sprintf("printf changed > %q", secret)})
	if got := runShellAt(t, cfg, root, string(args)); got.ExitCode == 0 {
		t.Fatal("host write succeeded")
	}
	if data, _ := os.ReadFile(secret); string(data) != "host-secret" {
		t.Fatal("host file changed")
	}
}

func TestShellRejectsOutsideWorkdir(t *testing.T) {
	root, outside := t.TempDir(), t.TempDir()
	link := filepath.Join(root, "link")
	if err := os.Symlink(outside, link); err != nil {
		t.Fatal(err)
	}
	for _, dir := range []string{outside, link, ".."} {
		args, _ := json.Marshal(shellRequest{Command: "pwd", Workdir: dir})
		resp := runShellAt(t, config.Shell{Timeout: time.Second, MaxOutputBytes: 100}, root, string(args))
		if resp.ExitCode != -1 || resp.Stdout != "" {
			t.Fatalf("accepted outside directory: %+v", resp)
		}
	}
}

func TestShellCannotReachHostNetwork(t *testing.T) {
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = listener.Close() }()
	port := listener.Addr().(*net.TCPAddr).Port
	args, _ := json.Marshal(shellRequest{Command: fmt.Sprintf("echo hello >/dev/tcp/127.0.0.1/%d", port)})
	resp := runShell(t, config.Shell{Timeout: 2 * time.Second, MaxOutputBytes: 1000}, string(args))
	if resp.ExitCode == 0 {
		t.Fatal("sandbox reached host listener")
	}
}

func TestShellFailsClosedWithoutSandbox(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	if _, err := NewShellTool(config.Shell{Timeout: time.Second, MaxOutputBytes: 100}, t.TempDir(), nil); err == nil {
		t.Fatal("missing sandbox accepted")
	}
}

func TestShellFailsClosedWhenSandboxCannotStart(t *testing.T) {
	bin := t.TempDir()
	if err := os.WriteFile(filepath.Join(bin, "bwrap"), []byte("#!/bin/sh\nexit 1\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", bin)
	if _, err := NewShellTool(config.Shell{Timeout: time.Second, MaxOutputBytes: 100}, t.TempDir(), nil); err == nil {
		t.Fatal("unusable sandbox accepted")
	}
}

func TestWorkspaceRejectsBroadAndSymlinkPaths(t *testing.T) {
	root := t.TempDir()
	link := filepath.Join(root, "link")
	if err := os.Symlink(t.TempDir(), link); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{"", "/", "/tmp", "/usr/workspace", link} {
		if _, err := workspaceRoot(path); err == nil {
			t.Fatalf("accepted unsafe root %q", path)
		}
	}
}

func TestShellRejectsWorkspaceSandboxExecutable(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "bwrap"), []byte("#!/bin/sh\nexit 0\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", root)
	if _, err := NewShellTool(config.Shell{Timeout: time.Second, MaxOutputBytes: 100}, root, nil); err == nil {
		t.Fatal("accepted sandbox executable inside writable workspace")
	}
}
