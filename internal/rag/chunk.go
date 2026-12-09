package rag

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

// segment is one atomic unit of a markdown document: either a fenced code block
// (kept whole, never split) or a single non-code line.
type segment struct {
	text      string
	isCode    bool
	isHeading bool
}

// Chunk splits markdown into overlapping chunks, biased to break at headings and
// never cutting a fenced code block (so payloads and commands survive intact).
// Each chunk holds up to size runes of new content plus up to overlap runes
// carried from the tail of the previous chunk to preserve context across the
// boundary — so a chunk is at most size+overlap runes; overlap must be < size. A
// code block larger than size becomes its own oversized chunk rather than being cut.
func Chunk(text string, size, overlap int) []string {
	if strings.TrimSpace(text) == "" {
		return nil
	}
	if size <= 0 {
		return []string{strings.TrimSpace(text)}
	}
	if overlap < 0 || overlap >= size {
		overlap = 0
	}
	return packSegments(explodeLongSegments(splitSegments(text), size), size, overlap)
}

// explodeLongSegments breaks any non-code segment longer than size into
// size-bounded pieces (preferring whitespace boundaries), so a single very long
// line — e.g. a minified paragraph — is still split. Code segments are left
// whole, preserving the never-cut-a-code-block guarantee.
func explodeLongSegments(segs []segment, size int) []segment {
	var out []segment
	for _, seg := range segs {
		if seg.isCode || utf8.RuneCountInString(seg.text) <= size {
			out = append(out, seg)
			continue
		}
		for _, piece := range splitLongText(seg.text, size) {
			out = append(out, segment{text: piece})
		}
	}
	return out
}

// splitLongText cuts s into pieces of at most size runes, backing up to the last
// whitespace within the window so words are not split when avoidable.
func splitLongText(s string, size int) []string {
	r := []rune(s)
	var pieces []string
	for len(r) > size {
		cut := size
		for j := size; j > size/2; j-- {
			if unicode.IsSpace(r[j]) {
				cut = j
				break
			}
		}
		if p := strings.TrimSpace(string(r[:cut])); p != "" {
			pieces = append(pieces, p)
		}
		r = r[cut:]
	}
	if p := strings.TrimSpace(string(r)); p != "" {
		pieces = append(pieces, p)
	}
	return pieces
}

// splitSegments tokenizes markdown into segments, coalescing each fenced code
// block (``` or ~~~) and everything between its fences into a single code
// segment so later packing can treat it as indivisible.
func splitSegments(text string) []segment {
	lines := strings.Split(text, "\n")
	var segs []segment
	for i := 0; i < len(lines); {
		line := lines[i]
		if openChar, openLen, _ := fenceInfo(line); openLen > 0 {
			block := []string{line}
			i++
			for i < len(lines) {
				block = append(block, lines[i])
				// A code fence is closed only by a BARE line of the SAME fence
				// character, at least as long as the opener (CommonMark). Matching any
				// fence would let an inner fence close it early and tear the block
				// apart — a ~~~ inside a ``` block (or vice versa), a shorter ``` inside
				// a ```` block, or an info-string line like ```lang — spilling the
				// payload out as loose prose.
				cc, cl, bare := fenceInfo(lines[i])
				closed := bare && cc == openChar && cl >= openLen
				i++
				if closed {
					break
				}
			}
			segs = append(segs, segment{text: strings.Join(block, "\n"), isCode: true})
			continue
		}
		segs = append(segs, segment{text: line, isHeading: strings.HasPrefix(strings.TrimSpace(line), "#")})
		i++
	}
	return segs
}

// fenceInfo inspects a line for a markdown code fence. It returns the fence
// character ('`' or '~'), the length of the leading fence run (0 if the line is not
// a fence), and whether the line is "bare" — only the fence run plus optional
// trailing whitespace, the shape a closing fence must have (an info string like
// ```lang makes it non-bare, so it can open but never close a block).
func fenceInfo(line string) (char byte, runLen int, bare bool) {
	t := strings.TrimSpace(line)
	if len(t) < 3 || (t[0] != '`' && t[0] != '~') {
		return 0, 0, false
	}
	c := t[0]
	n := 0
	for n < len(t) && t[n] == c {
		n++
	}
	if n < 3 {
		return 0, 0, false
	}
	return c, n, n == len(t)
}

// packSegments greedily accumulates segments into chunks, flushing at headings
// (once a chunk has real substance) and when the size cap would be exceeded.
func packSegments(segs []segment, size, overlap int) []string {
	var (
		chunks     []string
		cur        strings.Builder
		curRunes   int
		hasContent bool // real (non-overlap-seed) content is present
	)

	seed := func(s string) { // carry overlap without counting as content
		cur.WriteString(s)
		curRunes += utf8.RuneCountInString(s)
	}
	emit := func() {
		s := strings.TrimSpace(cur.String())
		cur.Reset()
		curRunes = 0
		wasContent := hasContent
		hasContent = false
		if !wasContent || s == "" {
			return // drop a chunk that is only leftover overlap
		}
		chunks = append(chunks, s)
		// Carry overlap into the next chunk, but not when the tail straddles a
		// code fence: seeding a lone closing ``` would leave an unbalanced fence.
		if overlap > 0 {
			if tail := lastRunes(s, overlap); !strings.Contains(tail, "```") && !strings.Contains(tail, "~~~") {
				seed(tail)
			}
		}
	}
	add := func(text string) {
		if curRunes > 0 {
			cur.WriteString("\n")
			curRunes++
		}
		cur.WriteString(text)
		curRunes += utf8.RuneCountInString(text)
		hasContent = true
	}

	for _, seg := range segs {
		if !seg.isCode && strings.TrimSpace(seg.text) == "" {
			continue // blank lines only pad the size budget
		}
		segRunes := utf8.RuneCountInString(seg.text)
		if seg.isHeading && hasContent && curRunes >= size/2 {
			emit() // start the section on a fresh chunk
		}
		if hasContent && curRunes+segRunes+1 > size {
			emit()
		}
		add(seg.text)
		if seg.isCode && curRunes >= size {
			emit() // an oversized code block stands alone rather than being cut
		}
	}
	emit()
	return chunks
}

// lastRunes returns the final n runes of s (all of s if it is shorter).
func lastRunes(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[len(r)-n:])
}
