// Package workspace shares the current goal's working directory between the
// runner (which sets it per goal) and the shell tool (which runs commands there
// by default), so each goal's files stay contained in its own directory.
package workspace

import "sync"

// Dir is a concurrency-safe holder for the current goal's working directory.
// A nil *Dir is not usable; construct with new(Dir) or &Dir{}.
type Dir struct {
	mu  sync.RWMutex
	cur string
}

// Set records path as the current goal's working directory.
func (d *Dir) Set(path string) {
	d.mu.Lock()
	d.cur = path
	d.mu.Unlock()
}

// Get returns the current working directory, or "" if none is set.
func (d *Dir) Get() string {
	d.mu.RLock()
	defer d.mu.RUnlock()
	return d.cur
}
