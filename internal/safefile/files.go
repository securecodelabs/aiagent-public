// Package safefile accesses agent artifacts without following symlinks, including
// in parent directories. Model-created links must never redirect host reads or writes.
package safefile

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"syscall"
)

// MaxBytes bounds each artifact read and each findings source in a report.
const MaxBytes = 1 << 20

// directory opens each component relative to a pinned directory descriptor.
func directory(path string, create bool) (*os.File, error) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return nil, err
	}
	f, err := os.Open("/")
	if err != nil {
		return nil, err
	}
	for _, part := range strings.Split(strings.TrimPrefix(abs, "/"), "/") {
		if part == "" {
			continue
		}
		fd, openErr := syscall.Openat(int(f.Fd()), part, syscall.O_RDONLY|syscall.O_DIRECTORY|syscall.O_NOFOLLOW|syscall.O_CLOEXEC, 0)
		if errors.Is(openErr, syscall.ENOENT) && create {
			if err := syscall.Mkdirat(int(f.Fd()), part, 0o750); err != nil && !errors.Is(err, syscall.EEXIST) {
				_ = f.Close()
				return nil, err
			}
			fd, openErr = syscall.Openat(int(f.Fd()), part, syscall.O_RDONLY|syscall.O_DIRECTORY|syscall.O_NOFOLLOW|syscall.O_CLOEXEC, 0)
		}
		_ = f.Close()
		if openErr != nil {
			return nil, openErr
		}
		f = os.NewFile(uintptr(fd), part)
	}
	return f, nil
}
func MkdirAll(path string) error {
	f, err := directory(path, true)
	if err != nil {
		return err
	}
	return f.Close()
}
func open(path string, flags int) (*os.File, error) {
	dir, err := directory(filepath.Dir(path), false)
	if err != nil {
		return nil, err
	}
	defer func() { _ = dir.Close() }()
	fd, err := syscall.Openat(int(dir.Fd()), filepath.Base(path), flags|syscall.O_NOFOLLOW|syscall.O_NONBLOCK|syscall.O_CLOEXEC, 0o600)
	if err != nil {
		return nil, err
	}
	f := os.NewFile(uintptr(fd), path)
	var stat syscall.Stat_t
	if err := syscall.Fstat(fd, &stat); err != nil {
		_ = f.Close()
		return nil, err
	}
	if stat.Mode&syscall.S_IFMT != syscall.S_IFREG || stat.Nlink != 1 {
		_ = f.Close()
		return nil, errors.New("artifact must be a regular file with a single link")
	}
	return f, nil
}
func ReadFile(path string) ([]byte, error) {
	f, err := open(path, syscall.O_RDONLY)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()
	return io.ReadAll(io.LimitReader(f, MaxBytes))
}
func WriteFile(path string, data []byte) error {
	f, err := open(path, syscall.O_WRONLY|syscall.O_CREAT)
	if err != nil {
		return err
	}
	defer func() { _ = f.Close() }()
	// Check the opened inode before truncation, so links and special files fail closed.
	if err := f.Truncate(0); err != nil {
		return err
	}
	_, err = f.Write(data)
	return err
}
