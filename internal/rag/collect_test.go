package rag

import (
	"strings"
	"testing"
)

func TestRepoName(t *testing.T) {
	cases := map[string]string{
		"https://github.com/golang/website":          "website",
		"https://github.com/OWASP/wstg.git":          "wstg",
		"https://github.com/OWASP/CheatSheetSeries/": "CheatSheetSeries",
		"git@github.com:example/reference.git":       "reference",
	}
	for in, want := range cases {
		if got := repoName(in); got != want {
			t.Errorf("repoName(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestSlugify(t *testing.T) {
	if got := slugify("https://owasp.org/www-project-top-ten/"); got != "https-owasp-org-www-project-top-ten" {
		t.Errorf("slugify = %q", got)
	}
	if got := slugify("///"); got != "page" {
		t.Errorf("slugify(///) = %q, want page", got)
	}
	if got := slugify(strings.Repeat("a", 200)); len(got) != 80 {
		t.Errorf("slugify long url len = %d, want 80", len(got))
	}
}

func TestHTMLToText(t *testing.T) {
	in := `<html><head><style>.x{color:red}</style><title>T</title></head>
<body><nav>Home About</nav>
<h1>SQL Injection</h1>
<p>Use <code>' OR 1=1--</code> to bypass login.</p>
<script>track()</script>
<footer>copyright</footer></body></html>`
	got, err := htmlToText(strings.NewReader(in))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(got, "SQL Injection") || !strings.Contains(got, "OR 1=1--") {
		t.Fatalf("content missing from extracted text:\n%s", got)
	}
	for _, boiler := range []string{"color:red", "track()", "Home About", "copyright"} {
		if strings.Contains(got, boiler) {
			t.Fatalf("boilerplate %q leaked into text:\n%s", boiler, got)
		}
	}
}

func TestUniqueName(t *testing.T) {
	used := map[string]bool{}
	a := uniqueName("docs", "https://github.com/a/docs", used)
	b := uniqueName("docs", "https://github.com/b/docs", used)
	if a != "docs" {
		t.Fatalf("first name = %q, want the plain base %q", a, "docs")
	}
	if b == a || b == "docs" {
		t.Fatalf("second name = %q, want a disambiguated name distinct from %q", b, a)
	}
	// Disambiguation is a stable function of the URL, so a re-run picks the same name.
	seeded := map[string]bool{"docs": true}
	if got := uniqueName("docs", "https://github.com/b/docs", seeded); got != b {
		t.Fatalf("uniqueName not deterministic: %q vs %q", got, b)
	}
}

func TestHTMLToTextSelfClosingBreak(t *testing.T) {
	got, err := htmlToText(strings.NewReader(`<p>line one<br/>line two</p>`))
	if err != nil {
		t.Fatal(err)
	}
	// The self-closing <br/> must insert a break, so the two lines don't run together.
	if !strings.Contains(got, "line one\nline two") {
		t.Fatalf("self-closing <br/> did not break lines: %q", got)
	}
}

func TestCollapseBlankLines(t *testing.T) {
	got := collapseBlankLines("  \n\nfoo\n\n\n  bar  \n\n")
	if got != "foo\n\nbar" {
		t.Fatalf("collapseBlankLines = %q, want %q", got, "foo\n\nbar")
	}
}
