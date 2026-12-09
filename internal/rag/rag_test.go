package rag

import (
	"testing"

	"github.com/cloudwego/eino/schema"
	"github.com/qdrant/go-client/qdrant"
)

func TestFlattenDocMeta(t *testing.T) {
	// Mirror the qdrant retriever's shape: metadata nested under "metadata" as a
	// map[string]*qdrant.Value, plus a top-level "_score".
	d := &schema.Document{
		Content: "chunk text",
		MetaData: map[string]any{
			"_score": 0.87,
			metadataKey: map[string]*qdrant.Value{
				"source_url": qdrant.NewValueString("https://ex/repo"),
				"path":       qdrant.NewValueString("SQLi/README.md"),
				"chunk":      qdrant.NewValueInt(3),
			},
		},
	}
	flattenDocMeta(d)

	if got, _ := d.MetaData["source_url"].(string); got != "https://ex/repo" {
		t.Fatalf("source_url = %v, want flattened string", d.MetaData["source_url"])
	}
	if got, _ := d.MetaData["path"].(string); got != "SQLi/README.md" {
		t.Fatalf("path = %v, want flattened string", d.MetaData["path"])
	}
	if got, _ := d.MetaData["chunk"].(int64); got != 3 {
		t.Fatalf("chunk = %v (%T), want int64 3", d.MetaData["chunk"], d.MetaData["chunk"])
	}
	if got, _ := d.MetaData["_score"].(float64); got != 0.87 {
		t.Fatalf("_score = %v, want preserved 0.87", d.MetaData["_score"])
	}
	if _, still := d.MetaData[metadataKey]; still {
		t.Fatal("nested metadata key should be gone after flattening")
	}
}

func TestFlattenDocMetaLeavesFlatDocs(t *testing.T) {
	// A doc without the nested key (e.g. from a fake retriever) is left untouched.
	d := &schema.Document{MetaData: map[string]any{"source_url": "u", "path": "p"}}
	flattenDocMeta(d)
	if d.MetaData["source_url"] != "u" || d.MetaData["path"] != "p" {
		t.Fatalf("already-flat metadata was altered: %+v", d.MetaData)
	}
}

func TestParseHostPort(t *testing.T) {
	tests := []struct {
		in       string
		wantHost string
		wantPort int
		wantErr  bool
	}{
		{"localhost:6334", "localhost", 6334, false},
		{"localhost", "localhost", defaultGRPCPort, false},
		{"http://localhost:6334", "localhost", 6334, false},
		{"https://qdrant.internal:6334", "qdrant.internal", 6334, false},
		{"127.0.0.1:7000", "127.0.0.1", 7000, false},
		{"  localhost:6334  ", "localhost", 6334, false},
		{"", "", 0, true},
		{"localhost:notaport", "", 0, true},
	}
	for _, tt := range tests {
		t.Run(tt.in, func(t *testing.T) {
			host, port, err := parseHostPort(tt.in)
			if tt.wantErr {
				if err == nil {
					t.Fatalf("parseHostPort(%q) = %s:%d, want error", tt.in, host, port)
				}
				return
			}
			if err != nil {
				t.Fatalf("parseHostPort(%q) error: %v", tt.in, err)
			}
			if host != tt.wantHost || port != tt.wantPort {
				t.Fatalf("parseHostPort(%q) = %s:%d, want %s:%d", tt.in, host, port, tt.wantHost, tt.wantPort)
			}
		})
	}
}
