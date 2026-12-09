package agent

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/securecodelabs/aiagent-public/internal/config"
)

// renderReport builds the operator-facing findings block: each configured source
// printed verbatim under its label, skipping any that is missing or empty. It
// shows the raw documents and results the goals recorded — kept
// separate from the analyst's cumulative analysis, which feeds the next goal's
// model context but is not printed. Returns "" when nothing has been recorded
// yet, so early goals print no empty sections.
func renderReport(files []config.ReportFile) string {
	var b strings.Builder
	for _, f := range files {
		body := readFindings(f.Path)
		if body == "" {
			continue
		}
		fmt.Fprintf(&b, "\n=== %s (%s) ===\n%s\n", f.Label, f.Path, body)
	}
	return b.String()
}

// readFindings returns the trimmed contents at path, or "" if it is missing or
// empty. A regular file is read directly; a directory has every file under it
// (recursively, sorted, each preceded by its relative name) concatenated —
// matching how goals may save findings as either a single file or a tree.
func readFindings(path string) string {
	info, err := os.Stat(path)
	if err != nil {
		return "" // missing path: nothing recorded there yet
	}
	if !info.IsDir() {
		// #nosec G304 -- path is an operator-configured findings source
		// (report.files in config.yaml), not untrusted input.
		data, err := os.ReadFile(path)
		if err != nil {
			return ""
		}
		return strings.TrimSpace(string(data))
	}

	var paths []string
	_ = filepath.WalkDir(path, func(p string, d os.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			paths = append(paths, p)
		}
		return nil
	})
	sort.Strings(paths)

	var b strings.Builder
	for _, p := range paths {
		// #nosec G304 -- p is a file under the operator-configured findings
		// directory walked just above, not untrusted input.
		data, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		content := strings.TrimSpace(string(data))
		if content == "" {
			continue
		}
		rel, err := filepath.Rel(path, p)
		if err != nil {
			rel = p
		}
		fmt.Fprintf(&b, "--- %s ---\n%s\n", rel, content)
	}
	return strings.TrimSpace(b.String())
}
