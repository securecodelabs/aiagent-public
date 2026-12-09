package workspace

import (
	"fmt"
	"sync"
	"testing"
)

func TestDirSetGet(t *testing.T) {
	var d Dir
	if got := d.Get(); got != "" {
		t.Fatalf("zero-value Get = %q, want empty", got)
	}
	d.Set("/tmp/a")
	if got := d.Get(); got != "/tmp/a" {
		t.Fatalf("Get after Set = %q, want /tmp/a", got)
	}
	d.Set("/tmp/b")
	if got := d.Get(); got != "/tmp/b" {
		t.Fatalf("Get after second Set = %q, want /tmp/b", got)
	}
}

// TestDirConcurrentSetGet drives concurrent Set/Get so `go test -race` actually
// guards the mutex on the one piece of state shared across goroutines: the runner
// sets the current goal directory while the ReAct shell tool concurrently reads
// it for its default working directory.
func TestDirConcurrentSetGet(t *testing.T) {
	var d Dir
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(2)
		go func(n int) { defer wg.Done(); d.Set(fmt.Sprintf("/tmp/%d", n)) }(i)
		go func() { defer wg.Done(); _ = d.Get() }()
	}
	wg.Wait()
}
