package llm

import (
	"context"
	"errors"
	"regexp"
	"strconv"
	"strings"
	"time"
)

var retryAfterSecondsRE = regexp.MustCompile(`(?i)please try again in\s+([0-9]+(?:\.[0-9]+)?)s`)

// status429RE matches 429 only as a standalone token, so a token count, port, or
// request id that merely contains "429" (e.g. "requested 129429 tokens", ":4291",
// "8f4290ac") isn't misread as a rate limit and retried pointlessly.
var status429RE = regexp.MustCompile(`\b429\b`)

// parseRateLimitBackoff reports whether err is a rate-limit (HTTP 429) error and,
// if so, how long to wait before retrying. It honors the provider's
// "please try again in Xs" hint plus a small buffer, and falls back to 2s when
// no explicit hint is present.
func parseRateLimitBackoff(err error) (time.Duration, bool) {
	if err == nil {
		return 0, false
	}
	msg := err.Error()
	lower := strings.ToLower(msg)
	if !status429RE.MatchString(lower) && !strings.Contains(lower, "rate limit") {
		return 0, false
	}

	if m := retryAfterSecondsRE.FindStringSubmatch(msg); len(m) == 2 {
		if seconds, perr := strconv.ParseFloat(m[1], 64); perr == nil && seconds > 0 {
			return time.Duration(seconds*float64(time.Second)) + 250*time.Millisecond, true
		}
	}

	// Fallback when the provider omits an explicit retry-after detail.
	return 2 * time.Second, true
}

// connRetryBackoff is the fixed wait before retrying a transient connection
// failure, giving a briefly stalled or reloading model server a moment to
// recover. A var (not const) only so tests can shrink it.
var connRetryBackoff = 3 * time.Second

// transientConnErrorMarkers identify a transient network/connection failure
// talking to the model server — a brief blip (the server reloading a model, a
// refused or timed-out dial, a dropped connection) worth retrying rather than
// aborting the whole run over. Matched case-insensitively against the error
// text, mirroring parseRateLimitBackoff: the error arrives stringified through
// the eino/OpenAI layers, so typed (net.Error) matching is unreliable.
var transientConnErrorMarkers = []string{
	"i/o timeout",
	"connection refused",
	"connection reset",
	"broken pipe",
	"dial tcp",
	"eof",
	"tls handshake timeout",
	"server closed",
	"goaway",
	"no such host",
}

// isTransientConnError reports whether err looks like a transient connection
// failure worth retrying. Context cancellation (e.g. Ctrl-C) is never treated as
// transient, so a deliberate abort still stops immediately.
func isTransientConnError(err error) bool {
	if err == nil || errors.Is(err, context.Canceled) {
		return false
	}
	lower := strings.ToLower(err.Error())
	for _, m := range transientConnErrorMarkers {
		if strings.Contains(lower, m) {
			return true
		}
	}
	return false
}

// wait sleeps for d, returning early if the context is cancelled so a Ctrl-C
// during the delay aborts cleanly. A non-positive d returns immediately.
func wait(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return nil
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}
