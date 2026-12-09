// Package tools assembles the agent's tools: a custom bash tool, the prebuilt
// DuckDuckGo search tool, and the optional RAG search_docs tool.
package tools

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os/exec"
	"syscall"
	"time"
	"unicode/utf8"

	"github.com/cloudwego/eino/components/tool"
	"github.com/cloudwego/eino/components/tool/utils"

	"github.com/securecodelabs/aiagent-public/internal/config"
	"github.com/securecodelabs/aiagent-public/internal/workspace"
)

type shellRequest struct {
	Command string `json:"command" jsonschema:"description=The bash command to execute on the host,required"`
	Workdir string `json:"workdir,omitempty" jsonschema:"description=Optional working directory for the command"`
}

type shellResponse struct {
	Stdout   string `json:"stdout"`
	Stderr   string `json:"stderr"`
	ExitCode int    `json:"exit_code"`
	TimedOut bool   `json:"timed_out"`
	Note     string `json:"note,omitempty"`
}

// NewShellTool executes bash commands directly on the host, bounded only by
// cfg.Timeout. Output is truncated to cfg.MaxOutputBytes per stream so a noisy
// command cannot blow up the model context. When workdir is non-nil, commands
// run in the current goal's directory by default (unless the call overrides it),
// so each goal's files stay contained there.
func NewShellTool(cfg config.Shell, workdir *workspace.Dir) (tool.BaseTool, error) {
	run := func(ctx context.Context, req shellRequest) (shellResponse, error) {
		cctx, cancel := context.WithTimeout(ctx, cfg.Timeout)
		defer cancel()

		// #nosec G204 -- running model-chosen commands on the host is this tool's documented purpose (see README warning)
		cmd := exec.CommandContext(cctx, "bash", "-c", req.Command)
		switch {
		case req.Workdir != "":
			cmd.Dir = req.Workdir
		case workdir != nil && workdir.Get() != "":
			cmd.Dir = workdir.Get() // default to the current goal's directory
		}
		var stdout, stderr bytes.Buffer
		cmd.Stdout, cmd.Stderr = &stdout, &stderr

		// Run bash in its own process group so a timeout can kill the whole tree.
		// A pipeline like `producer | tee file` spawns children; CommandContext's
		// default cancel kills only bash, orphaning them — and a surviving child
		// keeps the stdout pipe open, so the goroutine copying it into the buffer
		// never sees EOF and cmd.Run() blocks forever (the timeout "fires" but the
		// call never returns). Kill the negative PID (the group) to reap them all.
		cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
		cmd.Cancel = func() error {
			if cmd.Process == nil {
				return nil
			}
			return syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
		}
		// Backstop: if anything still holds a pipe open after the kill, close the
		// pipes and return rather than blocking Wait indefinitely.
		cmd.WaitDelay = 5 * time.Second

		// A failing command is normal tool output for the model to react to,
		// not a Go error: returning an error would abort the whole agent run.
		runErr := cmd.Run()

		resp := shellResponse{
			ExitCode: -1,
			TimedOut: errors.Is(cctx.Err(), context.DeadlineExceeded),
		}
		if cmd.ProcessState != nil {
			resp.ExitCode = cmd.ProcessState.ExitCode()
		}
		if runErr != nil && resp.ExitCode == -1 && !resp.TimedOut {
			resp.Note = runErr.Error() // e.g. bash missing, workdir not found
		}
		resp.Stdout = clip(stdout.String(), cfg.MaxOutputBytes, &resp.Note)
		resp.Stderr = clip(stderr.String(), cfg.MaxOutputBytes, &resp.Note)
		return resp, nil
	}

	return utils.InferTool("bash",
		"Execute a bash command directly on the Linux host. Returns stdout, stderr and exit_code. "+
			"Use it to inspect the system, create files, and prove goal completion (e.g. cat a file you created).",
		run)
}

func clip(s string, maxBytes int, note *string) string {
	if maxBytes <= 0 || len(s) <= maxBytes {
		return s
	}
	*note = fmt.Sprintf("output truncated to %d bytes", maxBytes)
	t := s[:maxBytes]
	// The byte-boundary cut can split a multi-byte rune; trim any trailing bytes
	// that no longer form a valid rune so the model never sees a mangled tail
	// character (stays within the maxBytes cap).
	for len(t) > 0 {
		if r, size := utf8.DecodeLastRuneInString(t); r == utf8.RuneError && size <= 1 {
			t = t[:len(t)-1]
			continue
		}
		break
	}
	return t
}
