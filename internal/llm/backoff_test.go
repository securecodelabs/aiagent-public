package llm

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"
)

func TestParseRateLimitBackoffFromMessage(t *testing.T) {
	err := fmt.Errorf("status 429 Too Many Requests. Please try again in 7.556s")
	backoff, ok := parseRateLimitBackoff(err)
	if !ok {
		t.Fatal("expected rate-limit message to be detected")
	}
	if backoff < 7*time.Second+700*time.Millisecond || backoff > 8*time.Second {
		t.Fatalf("backoff = %v, want around 7.8s", backoff)
	}
}

func TestParseRateLimitBackoffFallback(t *testing.T) {
	err := fmt.Errorf("429 Too Many Requests: Rate limit reached")
	backoff, ok := parseRateLimitBackoff(err)
	if !ok {
		t.Fatal("expected rate-limit fallback to trigger")
	}
	if backoff != 2*time.Second {
		t.Fatalf("backoff = %v, want %v", backoff, 2*time.Second)
	}
}

func TestParseRateLimitBackoffNoMatch(t *testing.T) {
	if _, ok := parseRateLimitBackoff(errors.New("network unreachable")); ok {
		t.Fatal("non-rate-limit error should not trigger backoff")
	}
	if _, ok := parseRateLimitBackoff(nil); ok {
		t.Fatal("nil error should not trigger backoff")
	}
}

func TestParseRateLimitBackoff429IsToken(t *testing.T) {
	// "429" embedded in a token count, port, or id must NOT be read as a rate limit
	// (which would pointlessly retry a permanent error).
	for _, msg := range []string{
		"you requested 129429 tokens, max is 8192",
		"dial tcp 127.0.0.1:4291: connect: connection refused",
		"request 8f4290ac failed",
	} {
		if _, ok := parseRateLimitBackoff(errors.New(msg)); ok {
			t.Errorf("parseRateLimitBackoff(%q) = true, want false (429 is only a substring)", msg)
		}
	}
	// A standalone 429 status is still detected.
	if _, ok := parseRateLimitBackoff(errors.New("status 429 Too Many Requests")); !ok {
		t.Error("standalone 429 status should be detected as a rate limit")
	}
}

func TestRateLimitDelayHints(t *testing.T) {
	for hint, want := range map[string]time.Duration{
		"500ms":                 750 * time.Millisecond,
		"3500MS":                3750 * time.Millisecond,
		"0s":                    2 * time.Second,
		"10seconds":             2 * time.Second,
		"9223372036.854775807s": 2 * time.Second,
		"99999999999999999s":    2 * time.Second,
	} {
		got, ok := parseRateLimitBackoff(fmt.Errorf("429 rate limit. Please try again in %s.", hint))
		if !ok || got != want {
			t.Errorf("hint %q gave %v, %v, want %v, true", hint, got, ok, want)
		}
	}
}

func TestIsTransientConnError(t *testing.T) {
	transient := []string{
		`Post "http://localhost:1234/v1/chat/completions": dial tcp 127.0.0.1:1234: i/o timeout`,
		"dial tcp 127.0.0.1:1234: connect: connection refused",
		"read tcp: connection reset by peer",
		"write: broken pipe",
		"unexpected EOF",
		"net/http: TLS handshake timeout",
		"http: server closed idle connection",
		"http2: server sent GOAWAY",
		"dial tcp: lookup api.example.com: no such host",
	}
	for _, m := range transient {
		if !isTransientConnError(errors.New(m)) {
			t.Errorf("isTransientConnError(%q) = false, want true", m)
		}
	}

	nonTransient := []error{
		nil,
		errors.New("service unavailable"),
		errors.New("429 Too Many Requests"),
		errors.New("invalid request: unknown model"),
		context.Canceled,
		fmt.Errorf("chat failed: %w", context.Canceled),
	}
	for _, e := range nonTransient {
		if isTransientConnError(e) {
			t.Errorf("isTransientConnError(%v) = true, want false", e)
		}
	}
}

func TestWaitZeroReturnsImmediately(t *testing.T) {
	start := time.Now()
	if err := wait(context.Background(), 0); err != nil {
		t.Fatal(err)
	}
	if elapsed := time.Since(start); elapsed > 20*time.Millisecond {
		t.Fatalf("zero wait took too long: %v", elapsed)
	}
}

func TestWaitPositive(t *testing.T) {
	start := time.Now()
	if err := wait(context.Background(), 50*time.Millisecond); err != nil {
		t.Fatal(err)
	}
	if elapsed := time.Since(start); elapsed < 40*time.Millisecond {
		t.Fatalf("wait returned too soon: %v", elapsed)
	}
}

func TestWaitCanceledContext(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(10 * time.Millisecond)
		cancel()
	}()
	if err := wait(ctx, 200*time.Millisecond); !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context canceled", err)
	}
}
