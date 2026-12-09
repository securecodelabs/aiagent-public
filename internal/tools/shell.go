// Package tools assembles the agent's sandboxed bash, web search, and RAG tools.
package tools

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"time"
	"unicode/utf8"

	"github.com/cloudwego/eino/components/tool"
	"github.com/cloudwego/eino/components/tool/utils"
	"github.com/securecodelabs/aiagent-public/internal/config"
	"github.com/securecodelabs/aiagent-public/internal/safefile"
	"github.com/securecodelabs/aiagent-public/internal/workspace"
)

type shellRequest struct {
	Command string `json:"command" jsonschema:"description=The bash command to execute in the isolated workspace,required"`
	Workdir string `json:"workdir,omitempty" jsonschema:"description=Optional working directory inside the configured workspace"`
}
type shellResponse struct {
	Stdout   string `json:"stdout"`
	Stderr   string `json:"stderr"`
	ExitCode int    `json:"exit_code"`
	TimedOut bool   `json:"timed_out"`
	Note     string `json:"note,omitempty"`
}

// NewShellTool requires Linux user namespaces and Bubblewrap. Only the dedicated
// workspace is writable on the host. No host environment or network is shared.
// Startup fails if isolation cannot be established; there is no host fallback.
func NewShellTool(cfg config.Shell, root string, workdir *workspace.Dir) (tool.BaseTool, error) {
	if cfg.Timeout <= 0 || cfg.MaxOutputBytes <= 0 {
		return nil, errors.New("shell timeout and max_output_bytes must be positive")
	}
	root, err := workspaceRoot(root)
	if err != nil {
		return nil, err
	}
	bwrap, err := exec.LookPath("bwrap")
	if err != nil {
		return nil, errors.New("install Bubblewrap (bwrap) to use the shell tool")
	}
	bwrap, err = filepath.EvalSymlinks(bwrap)
	if err != nil || within(root, bwrap) {
		return nil, errors.New("bubblewrap must be installed outside the writable workspace")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := sandboxCommand(ctx, bwrap, root, root, "true").Run(); err != nil {
		return nil, errors.New("bubblewrap sandbox unavailable: a supported Linux host with unprivileged user namespaces and --disable-userns support is required")
	}
	run := func(ctx context.Context, req shellRequest) (shellResponse, error) {
		dir := root
		if workdir != nil && workdir.Get() != "" {
			dir = workdir.Get()
		}
		if req.Workdir != "" {
			if filepath.IsAbs(req.Workdir) {
				dir = req.Workdir
			} else {
				dir = filepath.Join(dir, req.Workdir)
			}
		}
		dir, err := filepath.Abs(dir)
		if err != nil {
			return shellResponse{ExitCode: -1, Note: "invalid working directory"}, nil
		}
		dir, err = filepath.EvalSymlinks(dir)
		if err != nil || !within(root, dir) {
			return shellResponse{ExitCode: -1, Note: "working directory must exist inside the workspace"}, nil
		}
		cctx, cancel := context.WithTimeout(ctx, cfg.Timeout)
		defer cancel()
		cmd := sandboxCommand(cctx, bwrap, root, dir, req.Command)
		stdout, stderr := &boundedOutput{limit: cfg.MaxOutputBytes}, &boundedOutput{limit: cfg.MaxOutputBytes}
		cmd.Stdout, cmd.Stderr = stdout, stderr
		runErr := cmd.Run()
		resp := shellResponse{ExitCode: -1, TimedOut: errors.Is(cctx.Err(), context.DeadlineExceeded)}
		if cmd.ProcessState != nil {
			resp.ExitCode = cmd.ProcessState.ExitCode()
		}
		if runErr != nil && resp.ExitCode == -1 && !resp.TimedOut {
			resp.Note = "sandbox command failed to start"
		}
		resp.Stdout, resp.Stderr = stdout.text(), stderr.text()
		if stdout.truncated || stderr.truncated {
			resp.Note = fmt.Sprintf("output truncated to %d bytes per stream", cfg.MaxOutputBytes)
		}
		return resp, nil
	}
	return utils.InferTool("bash", "Execute bash in an isolated Linux workspace with no network. Only workspace files persist; system tools are read-only. Returns stdout, stderr and exit_code.", run)
}

func workspaceRoot(root string) (string, error) {
	if strings.TrimSpace(root) == "" {
		return "", errors.New("agent.workspace_dir must name a dedicated directory")
	}
	root, err := filepath.Abs(root)
	if err != nil {
		return "", err
	}
	// Do not overlay runtime directories or an entire host tree.
	for _, reserved := range []string{"/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/proc", "/dev", "/sys", "/run"} {
		if within(reserved, root) {
			return "", errors.New("workspace must be outside system directories")
		}
	}
	if filepath.Dir(root) == "/" {
		return "", errors.New("workspace must be a dedicated subdirectory")
	}
	if err := safefile.MkdirAll(root); err != nil {
		return "", fmt.Errorf("create workspace without symlinks: %w", err)
	}
	return root, nil
}

func within(root, path string) bool {
	rel, err := filepath.Rel(root, path)
	return err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(os.PathSeparator))
}

func sandboxCommand(ctx context.Context, bwrap, root, dir, command string) *exec.Cmd {
	args := []string{"--unshare-all", "--unshare-user", "--disable-userns", "--assert-userns-disabled",
		"--die-with-parent", "--new-session", "--cap-drop", "ALL",
		"--ro-bind", "/usr/bin", "/usr/bin", "--ro-bind", "/usr/lib", "/usr/lib",
		"--ro-bind-try", "/usr/lib64", "/usr/lib64", "--ro-bind", "/bin", "/bin",
		"--ro-bind", "/lib", "/lib", "--ro-bind-try", "/lib64", "/lib64",
		"--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--dir", "/etc", "--dir", "/run",
		"--bind", root, root, "--chdir", dir,
		"--clearenv", "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "LANG", "C.UTF-8",
		"--setenv", "HOME", root, "--setenv", "TMPDIR", "/tmp",
		"--", "/bin/bash", "--noprofile", "--norc", "-c", command}
	// #nosec G204 -- model input is an argument to the mandatory sandbox, never a host shell.
	cmd := exec.CommandContext(ctx, bwrap, args...)
	cmd.Env = []string{"PATH=/usr/bin:/bin", "LANG=C.UTF-8"}
	cmd.Dir = "/"
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error {
		if cmd.Process == nil {
			return nil
		}
		return syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
	}
	cmd.WaitDelay = time.Second
	return cmd
}

// boundedOutput drains pipes without retaining data beyond the configured cap.
type boundedOutput struct {
	data      []byte
	limit     int
	truncated bool
}

func (b *boundedOutput) Write(p []byte) (int, error) {
	n := len(p)
	remaining := b.limit - len(b.data)
	if len(p) > remaining {
		p = p[:remaining]
		b.truncated = true
	}
	b.data = append(b.data, p...)
	return n, nil
}
func (b *boundedOutput) text() string {
	s := string(b.data)
	if b.truncated {
		for len(s) > 0 {
			r, n := utf8.DecodeLastRuneInString(s)
			if r != utf8.RuneError || n > 1 {
				break
			}
			s = s[:len(s)-1]
		}
	}
	return s
}
