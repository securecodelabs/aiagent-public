package main

import (
	"fmt"
	"testing"
)

func TestChunkIDStableAndUnique(t *testing.T) {
	// Same tuple → same id, so a re-ingest updates the same Qdrant point instead
	// of duplicating it (the file header promises this).
	a := chunkID("https://ex/repo", "SQLi/README.md", 3)
	if a != chunkID("https://ex/repo", "SQLi/README.md", 3) {
		t.Fatal("chunkID is not deterministic for the same (source, path, idx)")
	}
	// Qdrant requires UUID point ids: 36 chars, dash-separated.
	if len(a) != 36 {
		t.Fatalf("chunkID = %q, want a 36-char UUID", a)
	}

	// Distinct tuples → distinct ids, including the boundary case that a printable
	// "|" separator would have aliased (a trailing "|" in the URL vs a leading "|"
	// in the path).
	seen := map[string]string{}
	tuples := []struct {
		url, path string
		idx       int
	}{
		{"https://ex/repo", "a", 0},
		{"https://ex/repo", "a", 1},
		{"https://ex/repo", "b", 0},
		{"https://ex/repo2", "a", 0},
		{"https://ex/repo|", "a", 0},
		{"https://ex/repo", "|a", 0},
	}
	for _, tp := range tuples {
		key := fmt.Sprintf("%s|%s|%d", tp.url, tp.path, tp.idx)
		id := chunkID(tp.url, tp.path, tp.idx)
		if prev, dup := seen[id]; dup {
			t.Fatalf("chunkID collision: %q and %q both → %s", prev, key, id)
		}
		seen[id] = key
	}
}
