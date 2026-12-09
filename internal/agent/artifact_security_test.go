package agent

import (
	"os"
	"path/filepath"
	"testing"
)

func TestArtifactConsumersRejectSymlinks(t *testing.T) {
	root, outside := t.TempDir(), t.TempDir()
	private := filepath.Join(outside, "private.txt")
	if err := os.WriteFile(private, []byte("outside-content"), 0o600); err != nil {
		t.Fatal(err)
	}
	output := filepath.Join(root, "output.md")
	if err := os.Symlink(private, output); err != nil {
		t.Fatal(err)
	}
	if got := deliverableContents(root); got != "" {
		t.Fatal("symlink accepted as deliverable")
	}
	if got := readFindings(output); got != "" {
		t.Fatal("symlink contents entered report")
	}
	if got := readFindings(root); got != "" {
		t.Fatal("directory report followed a link")
	}
	parent := filepath.Join(root, "linked-directory")
	if err := os.Symlink(outside, parent); err != nil {
		t.Fatal(err)
	}
	if got := readFindings(filepath.Join(parent, "private.txt")); got != "" {
		t.Fatal("report followed linked parent")
	}
	runner := &Runner{analysisDir: root}
	if err := runner.writeAnalysis("output", "replacement"); err == nil {
		t.Fatal("analysis followed output symlink")
	}
	runner.analysisDir = parent
	if err := runner.writeAnalysis("new", "replacement"); err == nil {
		t.Fatal("analysis followed parent symlink")
	}
	if data, _ := os.ReadFile(private); string(data) != "outside-content" {
		t.Fatal("outside content changed")
	}
}
