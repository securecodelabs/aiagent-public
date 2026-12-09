package agent

import (
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/securecodelabs/aiagent-public/internal/config"
	"github.com/securecodelabs/aiagent-public/internal/safefile"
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
	info, err := os.Lstat(path)
	if err != nil {
		return "" // missing path: nothing recorded there yet
	}
	if !info.IsDir() {
		data, err := safefile.ReadFile(path)
		if err != nil {
			return ""
		}
		return strings.TrimSpace(string(data))
	}

	var paths []string
	_ = filepath.WalkDir(path, func(p string, d os.DirEntry, err error) error {
		if len(paths) >= 1024 {
			return fs.SkipAll
		}
		if err == nil && d.Type().IsRegular() {
			paths = append(paths, p)
		}
		return nil
	})
	sort.Strings(paths)

	var b strings.Builder
	for _, p := range paths {
		if b.Len() >= safefile.MaxBytes {
			break
		}
		data, err := safefile.ReadFile(p)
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
		entry := fmt.Sprintf("--- %s ---\n%s\n", rel, content)
		remaining := safefile.MaxBytes - b.Len()
		if len(entry) > remaining {
			entry = entry[:remaining]
		}
		b.WriteString(entry)
	}
	return strings.TrimSpace(b.String())
}
