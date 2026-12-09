package tools

import (
	"context"
	"encoding/json"
	"errors"
	"strconv"
	"strings"
	"testing"

	"github.com/cloudwego/eino/components/retriever"
	"github.com/cloudwego/eino/components/tool"
	"github.com/cloudwego/eino/schema"
)

// fakeRetriever is a retriever.Retriever stub that records the query it received
// and returns canned documents (or an error).
type fakeRetriever struct {
	docs     []*schema.Document
	err      error
	gotQuery string
}

func (f *fakeRetriever) Retrieve(_ context.Context, query string, _ ...retriever.Option) ([]*schema.Document, error) {
	f.gotQuery = query
	return f.docs, f.err
}

func doc(content, url, path string) *schema.Document {
	return &schema.Document{Content: content, MetaData: map[string]any{"source_url": url, "path": path}}
}

// invokeDocs runs the tool and returns its decoded string result.
func invokeDocs(t *testing.T, tl tool.BaseTool, query string) string {
	t.Helper()
	inv, ok := tl.(tool.InvokableTool)
	if !ok {
		t.Fatal("docs tool is not invokable")
	}
	out, err := inv.InvokableRun(context.Background(), `{"query":`+strconv.Quote(query)+`}`)
	if err != nil {
		t.Fatalf("InvokableRun: %v", err)
	}
	var s string
	if err := json.Unmarshal([]byte(out), &s); err != nil {
		return out // not JSON-wrapped; use raw
	}
	return s
}

func TestDocsSearchHappyPath(t *testing.T) {
	fr := &fakeRetriever{docs: []*schema.Document{
		doc("Use headings to organize notes.", "https://example.com/notes", "docs/README.md"),
		doc("Use a short summary for each section.", "https://example.com/notes", "docs/tools.md"),
	}}
	tl, err := NewDocsSearchTool(fr, 5, 1000)
	if err != nil {
		t.Fatal(err)
	}
	got := invokeDocs(t, tl, "organizing notes")

	if fr.gotQuery != "organizing notes" {
		t.Fatalf("query not passed through: %q", fr.gotQuery)
	}
	if !strings.Contains(got, "headings") || !strings.Contains(got, "short summary") {
		t.Fatalf("both docs should appear:\n%s", got)
	}
	if !strings.Contains(got, "https://example.com/notes :: docs/README.md") {
		t.Fatalf("provenance label missing:\n%s", got)
	}
}

func TestDocsSearchClipsAndLimits(t *testing.T) {
	long := strings.Repeat("A", 500)
	fr := &fakeRetriever{docs: []*schema.Document{
		doc(long, "u", "a"), doc(long, "u", "b"), doc(long, "u", "c"),
	}}
	tl, err := NewDocsSearchTool(fr, 2, 50) // topK=2, clip to 50 runes
	if err != nil {
		t.Fatal(err)
	}
	got := invokeDocs(t, tl, "q")

	if !strings.Contains(got, "…") {
		t.Fatalf("expected clipped content with ellipsis:\n%s", got)
	}
	if strings.Contains(got, long) {
		t.Fatal("full un-clipped content leaked into output")
	}
	// topK=2 means the third doc's source ("c") must not appear.
	if strings.Contains(got, "u :: c") {
		t.Fatalf("topK not enforced, third doc present:\n%s", got)
	}
}

func TestDocsSearchEmptyAndErrorPaths(t *testing.T) {
	empty, _ := NewDocsSearchTool(&fakeRetriever{docs: nil}, 5, 1000)
	if got := invokeDocs(t, empty, "nothing here"); !strings.Contains(got, "no relevant docs") {
		t.Fatalf("empty result path = %q", got)
	}

	failing, _ := NewDocsSearchTool(&fakeRetriever{err: errors.New("connection refused")}, 5, 1000)
	if got := invokeDocs(t, failing, "q"); !strings.Contains(got, "unavailable") {
		t.Fatalf("error path should degrade gracefully, got %q", got)
	}

	blank, _ := NewDocsSearchTool(&fakeRetriever{}, 5, 1000)
	if got := invokeDocs(t, blank, "   "); !strings.Contains(got, "no query provided") {
		t.Fatalf("blank query path = %q", got)
	}
}
