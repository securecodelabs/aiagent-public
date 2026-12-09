package observability

import (
	"strings"
	"testing"
)

func TestTruncate(t *testing.T) {
	tests := []struct {
		name   string
		in     string
		max    int
		want   string
		suffix bool // whether the truncation marker is expected
	}{
		{"under limit", "short", 10, "short", false},
		{"at limit", "exactly", 7, "exactly", false},
		{"over limit", "abcdefgh", 3, "abc", true},
		{"disabled", "anything", 0, "anything", false},
		{"negative max", "anything", -5, "anything", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := truncate(tt.in, tt.max)
			if tt.suffix {
				if !strings.HasPrefix(got, tt.want) || !strings.HasSuffix(got, "...(truncated)") {
					t.Fatalf("truncate(%q,%d) = %q, want prefix %q + marker", tt.in, tt.max, got, tt.want)
				}
				return
			}
			if got != tt.want {
				t.Fatalf("truncate(%q,%d) = %q, want %q", tt.in, tt.max, got, tt.want)
			}
		})
	}
}
