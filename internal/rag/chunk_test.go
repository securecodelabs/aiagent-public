package rag

import (
	"fmt"
	"strings"
	"testing"
)

func TestChunkEmptyAndSmall(t *testing.T) {
	if got := Chunk("   \n  ", 100, 10); got != nil {
		t.Fatalf("blank input -> %v, want nil", got)
	}
	small := "# Title\n\nA short paragraph."
	got := Chunk(small, 1000, 100)
	if len(got) != 1 || !strings.Contains(got[0], "short paragraph") {
		t.Fatalf("small doc -> %d chunks (%v), want 1", len(got), got)
	}
}

func TestChunkSplitsAtHeadings(t *testing.T) {
	// Two small sections whose COMBINED size is under the cap, so only the
	// heading-split branch — not the size cap — can separate them. Alpha's body is
	// >= size/2 so the branch fires when "# Bravo" arrives. (The old version used
	// 8 body lines per section at size 80, where the size cap alone did the split,
	// so deleting the heading-emit branch left the test green.)
	doc := "# Alpha\n" + strings.Repeat("alpha ", 22) + "\n# Bravo\nshort bravo body\n"
	chunks := Chunk(doc, 200, 0)
	if len(chunks) < 2 {
		t.Fatalf("expected the heading to start a new chunk, got %d: %v", len(chunks), chunks)
	}
	// The doc fits under 200 runes, so the size cap never fires: the ONLY thing that
	// can put the two headings in different chunks is heading-splitting.
	for i, c := range chunks {
		if strings.Contains(c, "# Alpha") && strings.Contains(c, "# Bravo") {
			t.Fatalf("both headings landed in chunk %d (heading-split did not fire): %q", i, c)
		}
	}
}

func TestChunkNeverCutsCodeBlock(t *testing.T) {
	// A code block whose content alone exceeds the size cap and contains lines
	// that look like headings — the splitter must keep it whole.
	code := "```bash\n" + strings.Repeat("curl 'http://t/#x?q=1' # a long payload line\n", 12) + "```"
	doc := "# Payloads\n\nIntro paragraph before the block.\n\n" + code + "\n\nTrailing text after."
	chunks := Chunk(doc, 120, 20)
	if len(chunks) < 2 {
		t.Fatalf("expected the doc to split, got %d chunks", len(chunks))
	}
	// Every chunk must contain a balanced number of ``` fences: an odd count
	// means a code block was cut across a boundary.
	for i, c := range chunks {
		if n := strings.Count(c, "```"); n%2 != 0 {
			t.Fatalf("chunk %d has unbalanced code fences (%d):\n%s", i, n, c)
		}
	}
	// The whole code block must appear intact in exactly one chunk.
	whole := 0
	for _, c := range chunks {
		if strings.Contains(c, "```bash") && strings.Count(c, "```") == 2 {
			whole++
		}
	}
	if whole != 1 {
		t.Fatalf("code block not kept intact in a single chunk (found in %d)", whole)
	}
}

func TestChunkNeverCutsMixedFenceBlock(t *testing.T) {
	// A ~~~ block that DISPLAYS a ```bash code fence — the common shape in
	// cheat-sheet/markdown docs. The inner ``` must NOT be treated as the closing
	// fence: doing so tears the block apart and spills the payload command out as
	// splittable prose (regression guard for the same-marker close fix).
	segs := splitSegments("~~~\nshow this command:\n```bash\ncurl http://target/payload\n```\ndone.\n~~~\n")
	for i, s := range segs {
		if strings.Contains(s.text, "curl http://target/payload") && !s.isCode {
			t.Fatalf("payload landed in a NON-code segment %d (code block was cut): %q", i, s.text)
		}
	}

	// End to end: force a split. The whole mixed-fence block must stay intact in one
	// chunk, so EVERY chunk keeps balanced ``` and ~~~ counts — a torn block leaves
	// an odd count in the chunk that got the fragment. (Merely asserting the payload
	// survives in some chunk doesn't discriminate: the short payload line stays whole
	// regardless of the bug, just orphaned as loose prose in a different chunk.)
	body := strings.Repeat("context filler line for the surrounding section. ", 20)
	doc := "~~~\n" + body + "\n```bash\ncurl http://target/secret-payload\n```\n" + body + "\n~~~\n"
	chunks := Chunk(doc, 120, 20)
	payloadSeen := false
	for i, c := range chunks {
		if strings.Count(c, "```")%2 != 0 {
			t.Fatalf("chunk %d has an odd ``` count (torn code block): %q", i, c)
		}
		if strings.Count(c, "~~~")%2 != 0 {
			t.Fatalf("chunk %d has an odd ~~~ count (torn code block): %q", i, c)
		}
		if strings.Contains(c, "curl http://target/secret-payload") {
			payloadSeen = true
		}
	}
	if !payloadSeen {
		t.Fatalf("payload command was split across chunk boundaries; chunks=%v", chunks)
	}
}

func TestChunkNeverCutsNestedLengthFence(t *testing.T) {
	// A 4-backtick fence that DISPLAYS a 3-backtick code fence (meta-markdown, and
	// cheat sheets showing how to write a fence). Per CommonMark a ```` block is
	// closed only by >=4 backticks, so the inner ``` must NOT close it — the whole
	// thing stays one code segment rather than spilling print('payload') as prose.
	segs := splitSegments("````\n```python\nprint('payload')\n```\n````\n")
	codeSegs := 0
	for i, s := range segs {
		if strings.Contains(s.text, "print('payload')") && !s.isCode {
			t.Fatalf("inner code line landed in a NON-code segment %d (block was cut): %q", i, s.text)
		}
		if s.isCode {
			codeSegs++
		}
	}
	if codeSegs != 1 {
		t.Fatalf("expected exactly one code segment (nested-length block kept whole), got %d", codeSegs)
	}
}

func TestChunkOverlapCarry(t *testing.T) {
	// Position-unique tokens (w000, w001, …), each appearing exactly once, so a
	// token from the end of chunk i can only reappear at the head of chunk i+1 if
	// overlap actually carried it. (A repeated phrase would reappear regardless,
	// which is why this test is stronger than one over uniform text.)
	var b strings.Builder
	for i := 0; i < 80; i++ {
		fmt.Fprintf(&b, "w%03d ", i)
	}
	doc := strings.TrimSpace(b.String())

	const size, overlap = 100, 40
	chunks := Chunk(doc, size, overlap)
	if len(chunks) < 2 {
		t.Fatalf("expected multiple chunks, got %d", len(chunks))
	}
	for i := 0; i+1 < len(chunks); i++ {
		if strings.TrimSpace(chunks[i]) == "" {
			t.Fatalf("chunk %d is empty", i)
		}
		fields := strings.Fields(chunks[i])
		lastWord := fields[len(fields)-1]
		if !strings.Contains(chunks[i+1], lastWord) {
			t.Fatalf("chunk %d's last token %q was not carried into chunk %d:\n%q", i, lastWord, i+1, chunks[i+1])
		}
	}

	// Control: with overlap 0 those unique tail tokens must NOT reappear — this is
	// what proves the assertion above actually exercises the overlap mechanism
	// rather than passing on incidental repetition.
	none := Chunk(doc, size, 0)
	for i := 0; i+1 < len(none); i++ {
		fields := strings.Fields(none[i])
		if last := fields[len(fields)-1]; strings.Contains(none[i+1], last) {
			t.Fatalf("overlap=0 carried token %q into the next chunk (tokens should be unique without overlap)", last)
		}
	}
}
