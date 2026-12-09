package agent

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/cloudwego/eino/schema"

	"github.com/securecodelabs/aiagent-public/internal/config"
)

func TestReadFindingsFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "assets")
	if err := os.WriteFile(path, []byte("  host: 10.0.0.1\n\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if got := readFindings(path); got != "host: 10.0.0.1" {
		t.Fatalf("readFindings = %q, want trimmed file contents", got)
	}
}

func TestReadFindingsMissingOrEmpty(t *testing.T) {
	dir := t.TempDir()
	if got := readFindings(filepath.Join(dir, "nope")); got != "" {
		t.Fatalf("missing path = %q, want empty", got)
	}
	empty := filepath.Join(dir, "empty")
	if err := os.WriteFile(empty, []byte("   \n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if got := readFindings(empty); got != "" {
		t.Fatalf("empty file = %q, want empty", got)
	}
}

func TestReadFindingsDirectory(t *testing.T) {
	dir := t.TempDir()
	// Written out of order and with a nested file to check sorting + recursion.
	if err := os.WriteFile(filepath.Join(dir, "b.txt"), []byte("beta"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "a.txt"), []byte("alpha"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(dir, "sub"), 0o750); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "sub", "c.txt"), []byte("gamma"), 0o600); err != nil {
		t.Fatal(err)
	}

	got := readFindings(dir)
	want := "--- a.txt ---\nalpha\n--- b.txt ---\nbeta\n--- sub/c.txt ---\ngamma"
	if got != want {
		t.Fatalf("readFindings(dir) =\n%q\nwant\n%q", got, want)
	}
}

func TestRenderReportSkipsEmptySources(t *testing.T) {
	dir := t.TempDir()
	assets := filepath.Join(dir, "assets")
	if err := os.WriteFile(assets, []byte("10.0.0.1:3000"), 0o600); err != nil {
		t.Fatal(err)
	}
	files := []config.ReportFile{
		{Label: "Assets", Path: assets},
		{Label: "Vulnerabilities", Path: filepath.Join(dir, "vulns")}, // missing -> skipped
	}
	got := renderReport(files)
	if !strings.Contains(got, "=== Assets") || !strings.Contains(got, "10.0.0.1:3000") {
		t.Fatalf("report missing populated Assets section: %q", got)
	}
	if strings.Contains(got, "Vulnerabilities") {
		t.Fatalf("report should skip the missing Vulnerabilities source: %q", got)
	}
}

// The operator sees the recorded findings after each goal; the analyst's
// cumulative analysis is carried forward as the summary but never printed.
func TestRunPrintsFindingsNotAnalysis(t *testing.T) {
	dir := t.TempDir()
	assets := filepath.Join(dir, "assets")
	if err := os.WriteFile(assets, []byte("PORT 3000 open"), 0o600); err != nil {
		t.Fatal(err)
	}

	exec := &fakeExecutor{fn: func(int, []*schema.Message) (*schema.Message, error) {
		return answer("raw evidence"), nil
	}}
	ver := &fakeVerifier{verdicts: func(int, config.Goal) (Verdict, error) {
		return Verdict{Done: true}, nil
	}}
	an := &fakeAnalyst{fn: func(config.Goal, *config.Goal) (string, error) {
		return "SECRET-ANALYSIS-PROSE", nil
	}}
	var out bytes.Buffer
	r := &Runner{
		exec:        exec,
		ver:         ver,
		analyst:     an,
		maxAttempts: 1,
		reportFiles: []config.ReportFile{{Label: "Assets", Path: assets}},
		out:         &out,
		log:         testLogger(),
	}

	results, err := r.Run(context.Background(), []config.Goal{{ID: "collect", Description: "d"}})
	if err != nil {
		t.Fatal(err)
	}
	// Analysis is still carried forward as the summary...
	if results[0].Summary != "SECRET-ANALYSIS-PROSE" {
		t.Fatalf("summary = %q, want the analysis carried forward", results[0].Summary)
	}
	printed := out.String()
	// ...but only the findings are printed to the operator, not the analysis.
	if !strings.Contains(printed, "PORT 3000 open") || !strings.Contains(printed, "collect") {
		t.Fatalf("findings not printed after goal: %q", printed)
	}
	if strings.Contains(printed, "SECRET-ANALYSIS-PROSE") {
		t.Fatalf("analysis must not be printed to the operator: %q", printed)
	}
}
