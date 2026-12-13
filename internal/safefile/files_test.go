package safefile

import (
	"os"
	"path/filepath"
	"syscall"
	"testing"
)

func TestRejectsLinksAndSpecialFiles(t *testing.T) {
	root, outside := t.TempDir(), t.TempDir()
	target := filepath.Join(outside, "private")
	if err := os.WriteFile(target, []byte("unchanged"), 0o600); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(root, "link")
	hardlink := filepath.Join(root, "hardlink")
	parent := filepath.Join(root, "parent")
	fifo := filepath.Join(root, "pipe")
	if err := os.Symlink(target, link); err != nil {
		t.Fatal(err)
	}
	if err := os.Link(target, hardlink); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, parent); err != nil {
		t.Fatal(err)
	}
	if err := syscall.Mkfifo(fifo, 0o600); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{link, hardlink, filepath.Join(parent, "private"), fifo} {
		if _, err := ReadFile(path); err == nil {
			t.Fatalf("read unsafe path %s", path)
		}
		if err := WriteFile(path, []byte("changed")); err == nil {
			t.Fatalf("wrote unsafe path %s", path)
		}
	}
	if err := MkdirAll(filepath.Join(parent, "new")); err == nil {
		t.Fatal("created directory through symlink")
	}
	if data, _ := os.ReadFile(target); string(data) != "unchanged" {
		t.Fatal("outside file was changed")
	}
}

func TestRegularFileAndReadLimit(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sub", "file")
	if err := MkdirAll(filepath.Dir(path)); err != nil {
		t.Fatal(err)
	}
	if err := WriteFile(path, make([]byte, MaxBytes+100)); err != nil {
		t.Fatal(err)
	}
	if data, err := ReadFile(path); err != nil || len(data) != MaxBytes {
		t.Fatal("read limit failed", err)
	}
	if err := WriteFile(path, []byte("short")); err != nil {
		t.Fatal(err)
	}
	if data, err := ReadFile(path); err != nil || string(data) != "short" {
		t.Fatal("rewrite failed", err)
	}
}
