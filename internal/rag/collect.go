package rag

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"golang.org/x/net/html"

	"github.com/securecodelabs/aiagent-public/internal/config"
)

// Collected is one collected source root: a directory the ingester walks for
// text/markdown files, plus the provenance stamped onto every chunk drawn from
// it (so retrieved passages can be cited and licensing is traceable).
type Collected struct {
	URL     string
	License string
	Kind    string // "git" or "page"
	Commit  string // git HEAD SHA, empty for pages
	Root    string // directory to walk for corpus files
}

// pageFetchTimeout bounds a single page GET.
const pageFetchTimeout = 30 * time.Second

// Collect materializes every configured source under corpus_dir and returns the
// roots to ingest with their provenance. It needs network and git the first time
// (git sources are shallow-cloned, then pulled on refresh; page sources are
// fetched and reduced to text). A source that fails is logged and skipped rather
// than aborting the whole batch; Collect only errors if nothing was collected.
func Collect(ctx context.Context, r config.RAG, logf func(format string, args ...any)) ([]Collected, error) {
	if err := os.MkdirAll(r.CorpusDir, 0o750); err != nil {
		return nil, fmt.Errorf("create corpus dir %q: %w", r.CorpusDir, err)
	}
	var out []Collected
	used := make(map[string]bool) // corpus subdir names already taken, to disambiguate collisions
	for _, s := range r.Sources {
		var (
			c   Collected
			err error
		)
		switch s.Kind {
		case "git":
			c, err = collectGit(ctx, r.CorpusDir, uniqueName(repoName(s.URL), s.URL, used), s, logf)
		case "page":
			c, err = collectPage(ctx, r.CorpusDir, uniqueName(slugify(s.URL), s.URL, used), s, logf)
		default:
			logf("skip source %s: unknown kind %q", s.URL, s.Kind)
			continue
		}
		if err != nil {
			logf("skip %s source %s: %v", s.Kind, s.URL, err)
			continue
		}
		out = append(out, c)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no sources collected (all %d failed)", len(r.Sources))
	}
	return out, nil
}

// collectGit clones (shallow) or pulls a repo into corpus_dir/<name> and records
// its HEAD commit for provenance. name is resolved by the caller to be unique
// across sources. A failed pull is non-fatal: the existing checkout is reused.
func collectGit(ctx context.Context, corpusDir, name string, s config.RAGSource, logf func(string, ...any)) (Collected, error) {
	dest := filepath.Join(corpusDir, name)
	if _, err := os.Stat(filepath.Join(dest, ".git")); err == nil {
		logf("updating %s (git pull)", name)
		if out, err := runGit(ctx, dest, "pull", "--ff-only"); err != nil {
			logf("git pull %s failed, using existing checkout: %v: %s", name, err, strings.TrimSpace(out))
		}
	} else {
		logf("cloning %s", s.URL)
		if out, err := runGit(ctx, "", "clone", "--depth", "1", s.URL, dest); err != nil {
			return Collected{}, fmt.Errorf("git clone: %v: %s", err, strings.TrimSpace(out))
		}
	}
	// rev-parse returns stderr on CombinedOutput failure; don't stamp that as the
	// provenance commit — blank it and log instead.
	commit, err := runGit(ctx, dest, "rev-parse", "HEAD")
	if err != nil {
		logf("could not resolve commit for %s: %v", name, strings.TrimSpace(commit))
		commit = ""
	}
	// The whole repo is cloned, but only s.Subdir is ingested when set, so a large
	// multi-topic repo contributes only its relevant part. Subdir is validated (config)
	// to be a repo-relative path, and a missing one surfaces as a clear error rather
	// than silently ingesting nothing.
	root := dest
	if s.Subdir != "" {
		root = filepath.Join(dest, s.Subdir)
		if _, err := os.Stat(root); err != nil {
			return Collected{}, fmt.Errorf("subdir %q not found in %s: %w", s.Subdir, s.URL, err)
		}
	}
	return Collected{
		URL:     s.URL,
		License: s.License,
		Kind:    "git",
		Commit:  strings.TrimSpace(commit),
		Root:    root,
	}, nil
}

// collectPage fetches a single page, reduces it to text, and writes it under
// corpus_dir/pages/<name>/page.md with a provenance header so it ingests like
// any other corpus file. name is resolved by the caller to be unique across
// sources.
func collectPage(ctx context.Context, corpusDir, name string, s config.RAGSource, logf func(string, ...any)) (Collected, error) {
	dir := filepath.Join(corpusDir, "pages", name)
	if err := os.MkdirAll(dir, 0o750); err != nil {
		return Collected{}, err
	}
	logf("fetching %s", s.URL)
	text, err := fetchPageText(ctx, s.URL)
	if err != nil {
		return Collected{}, err
	}
	header := fmt.Sprintf("<!-- source: %s license: %s -->\n\n", s.URL, s.License)
	if err := os.WriteFile(filepath.Join(dir, "page.md"), []byte(header+text), 0o600); err != nil {
		return Collected{}, err
	}
	return Collected{URL: s.URL, License: s.License, Kind: "page", Root: dir}, nil
}

func runGit(ctx context.Context, dir string, args ...string) (string, error) {
	// #nosec G204 -- the program is the constant "git"; only its arguments vary,
	// and the sole external input is the operator-configured source URL from
	// config (rag.sources). This tool already runs an unsandboxed host shell.
	cmd := exec.CommandContext(ctx, "git", args...)
	if dir != "" {
		cmd.Dir = dir
	}
	out, err := cmd.CombinedOutput()
	return string(out), err
}

// uniqueName returns base, or base disambiguated with a short hash of url when
// base is already taken, so two sources that would otherwise map to the same
// corpus directory (e.g. github.com/a/docs and github.com/b/docs, or two page
// URLs that slugify equal) get distinct directories instead of one silently
// overwriting or shadowing the other. The chosen name is recorded in used.
func uniqueName(base, url string, used map[string]bool) string {
	name := base
	if used[name] {
		name = base + "-" + shortHash(url)
	}
	used[name] = true
	return name
}

// shortHash returns a short, stable hex digest of s, for disambiguating names.
func shortHash(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])[:10]
}

// repoName derives a corpus subdirectory name from a git URL (its last path
// segment, minus a trailing .git).
func repoName(u string) string {
	u = strings.TrimSuffix(strings.TrimSpace(u), "/")
	u = strings.TrimSuffix(u, ".git")
	if i := strings.LastIndex(u, "/"); i >= 0 {
		u = u[i+1:]
	}
	if u == "" {
		return "repo"
	}
	return u
}

var nonSlug = regexp.MustCompile(`[^a-zA-Z0-9]+`)

// slugify turns a page URL into a filesystem-safe directory name.
func slugify(u string) string {
	s := strings.Trim(nonSlug.ReplaceAllString(u, "-"), "-")
	if len(s) > 80 {
		s = s[:80]
	}
	if s == "" {
		return "page"
	}
	return s
}

// fetchPageText GETs a URL and reduces the HTML to readable text.
func fetchPageText(ctx context.Context, u string) (string, error) {
	cctx, cancel := context.WithTimeout(ctx, pageFetchTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(cctx, http.MethodGet, u, nil)
	if err != nil {
		return "", err
	}
	req.Header.Set("User-Agent", "aiagent-rag-collector")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("http %d", resp.StatusCode)
	}
	return htmlToText(resp.Body)
}

// skipTags are elements whose text is boilerplate/non-content and is dropped.
var skipTags = map[string]bool{
	"script": true, "style": true, "noscript": true,
	"nav": true, "footer": true, "header": true,
}

// breakTags are block-level elements that force a line break in the extracted
// text so structure (paragraphs, list items, headings) is roughly preserved.
var breakTags = map[string]bool{
	"p": true, "div": true, "br": true, "li": true, "tr": true,
	"h1": true, "h2": true, "h3": true, "h4": true, "h5": true, "h6": true,
	"section": true, "article": true, "pre": true,
}

// htmlToText extracts readable text from an HTML stream, dropping script/style/
// nav/footer/header content and inserting line breaks at block boundaries. It is
// a best-effort reduction (good enough for embedding), not a faithful renderer.
func htmlToText(r io.Reader) (string, error) {
	z := html.NewTokenizer(r)
	var b strings.Builder
	skip := 0
	for {
		switch z.Next() {
		case html.ErrorToken:
			if z.Err() == io.EOF {
				return collapseBlankLines(b.String()), nil
			}
			return "", z.Err()
		case html.StartTagToken:
			name, _ := z.TagName()
			if skipTags[string(name)] {
				skip++
			}
			if breakTags[string(name)] {
				b.WriteString("\n")
			}
		case html.SelfClosingTagToken:
			// A self-closed block element (e.g. <br/>) still marks a boundary; a
			// self-closed skip element has no text so the skip counter is untouched.
			name, _ := z.TagName()
			if breakTags[string(name)] {
				b.WriteString("\n")
			}
		case html.EndTagToken:
			name, _ := z.TagName()
			if skipTags[string(name)] && skip > 0 {
				skip--
			}
		case html.TextToken:
			if skip == 0 {
				b.Write(z.Text())
			}
		}
	}
}

// collapseBlankLines trims each line and collapses runs of blank lines to one,
// yielding compact text with paragraph boundaries preserved.
func collapseBlankLines(s string) string {
	lines := strings.Split(s, "\n")
	out := make([]string, 0, len(lines))
	blank := false
	for _, ln := range lines {
		t := strings.TrimSpace(ln)
		if t == "" {
			if !blank && len(out) > 0 {
				out = append(out, "")
			}
			blank = true
			continue
		}
		out = append(out, t)
		blank = false
	}
	return strings.TrimSpace(strings.Join(out, "\n"))
}
