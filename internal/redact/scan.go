package redact

import (
	"strings"
	"unicode/utf8"
)

// Each scanner emits complete candidate ranges, in byte order. The original
// regexp chooses the captures and takes checks them against the full text.
// No window size limits the length of a value.
type candidates func(s string, visit func(start, end int))

func (r rule) candidateMatches(s string) [][]int {
	var out [][]int
	r.near(s, func(a, b int) {
		for _, m := range r.findAll(s[a:b]) {
			for i := range m {
				if m[i] >= 0 {
					m[i] += a
				}
			}
			out = append(out, m)
		}
	})
	return out
}

// A line-anchored rule cannot match in the middle of a log message, even
// when every line mentions a user or an authorization error.
func leadingFields(prefixes ...string) candidates {
	return func(s string, visit func(int, int)) {
		offset := 0
		for line := range strings.SplitSeq(s, "\n") {
			field := strings.TrimLeft(line, " \t\"'")
			for _, prefix := range prefixes {
				if len(field) >= len(prefix) && strings.EqualFold(field[:len(prefix)], prefix) {
					visit(offset, offset+len(line))
					break
				}
			}
			offset += len(line) + 1
		}
	}
}

// Only run the field regexp around a name followed by an assignment.
// Include the delimiter before the name for rules that check the boundary.
func assignments(s string, visit func(int, int)) {
	// Skip unrelated fields before scanning their values. Equals signs
	// inside a long token can also look like assignment operators.
	var first, lastEnd int
	for pos := 0; pos < len(s); {
		sep := strings.IndexAny(s[pos:], ":=")
		if sep < 0 {
			break
		}
		sep += pos
		pos = sep + 1
		end := sep
		for end > 0 && (s[end-1] == ' ' || s[end-1] == '\t') {
			end--
		}
		if end > 0 && (s[end-1] == '"' || s[end-1] == '\'') {
			end--
			if end > 0 && s[end-1] == '\\' {
				end--
			}
		}
		start := end
		for start > 0 && (s[start-1] >= utf8.RuneSelf || strings.IndexByte(alnum+"_.-", s[start-1]) >= 0) {
			start--
		}
		if end-start < 3 {
			continue
		}
		name := s[start:end]
		if !strings.HasSuffix(name, "_KEY") && !strings.HasSuffix(name, "_PASS") && !hasAssignmentMarker(name) {
			continue
		}
		v := pos
		for v < len(s) && (s[v] == ' ' || s[v] == '\t') {
			v++
		}
		if v+1 < len(s) && s[v] == '\\' && (s[v+1] == '"' || s[v+1] == '\'') {
			v++
		}
		if v < len(s) && (s[v] == '"' || s[v] == '\'') {
			v++
		}
		stop := max(v, lastEnd)
		for stop < len(s) && (s[stop] >= utf8.RuneSelf || strings.IndexByte(secretBytes, s[stop]) >= 0) {
			stop++
		}
		if stop-v < 8 || stop == lastEnd {
			continue
		}
		if start > 0 {
			_, n := utf8.DecodeLastRuneInString(s[:start])
			start -= n
		}
		// The second name can be part of the previous value. Let the
		// regexp decide which assignment consumes it, just as on a full scan.
		if lastEnd == 0 || start >= lastEnd {
			if lastEnd != 0 {
				visit(first, lastEnd)
			}
			first = start
		}
		lastEnd = stop
	}
	if lastEnd != 0 {
		visit(first, lastEnd)
	}
}

var assignmentMarkers = func() [][]byte {
	var out [][]byte
	seen := make(map[string]bool)
	for _, name := range secretNames {
		if !seen[name.marker] {
			seen[name.marker] = true
			out = append(out, []byte(name.marker))
		}
	}
	return out
}()

func hasAssignmentMarker(name string) bool {
	for _, marker := range assignmentMarkers {
		if indexFoldASCII(name, marker) >= 0 {
			return true
		}
	}
	return false
}

const secretBytes = alnum + "_-./+=~!@#%^&*"

// URLs and email addresses have no whitespace in their matched parts.
// Each token containing marker is visited once, even with many @ signs.
func markedTokens(marker string) candidates {
	return func(s string, visit func(int, int)) {
		for pos := 0; pos < len(s); {
			i := strings.Index(s[pos:], marker)
			if i < 0 {
				return
			}
			i += pos
			a, b := i, i+len(marker)
			for a > pos && !scanSpace(s[a-1]) {
				a--
			}
			for b < len(s) && !scanSpace(s[b]) {
				b++
			}
			visit(a, b)
			pos = b
		}
	}
}

func scanSpace(c byte) bool {
	return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f'
}

// The shell prompt pattern needs both sides of @ and its trailing prompt.
// SSH's option list can contain spaces. Keep the entire line for both.
func loginLines(s string, visit func(int, int)) {
	for pos := 0; pos < len(s); {
		at := strings.IndexByte(s[pos:], '@')
		if at < 0 {
			return
		}
		at += pos
		a := pos + strings.LastIndexByte(s[pos:at], '\n') + 1
		b := strings.IndexByte(s[at:], '\n')
		if b < 0 {
			b = len(s)
		} else {
			b += at
		}
		visit(a, b)
		pos = b + 1
	}
}

// Reject obvious non-addresses before netip and the context checks. The
// same scan covers private addresses, which are rejected by publicIP.
func ipv4Candidates(s string, visit func(int, int)) {
	for pos := 0; pos < len(s); {
		dot := strings.IndexByte(s[pos:], '.')
		if dot < 0 {
			return
		}
		dot += pos
		pos = dot + 1
		if dot == 0 || dot+1 >= len(s) || !decimalByte(s[dot-1]) || !decimalByte(s[dot+1]) {
			continue
		}
		a := dot - 1
		for a > 0 && decimalByte(s[a-1]) {
			a--
		}
		dots := 1
		for pos < len(s) {
			if s[pos] == '.' && pos+1 < len(s) && decimalByte(s[pos+1]) {
				dots++
			} else if !decimalByte(s[pos]) {
				break
			}
			pos++
		}
		if dots == 3 && pos-a <= 15 && !strings.HasPrefix(s[a:pos], "10.") {
			visit(a, pos)
		}
	}
}

func decimalByte(c byte) bool { return c >= '0' && c <= '9' }

func ipv6Candidates(s string, visit func(int, int)) {
	for pos := 0; pos < len(s); {
		colon := strings.IndexByte(s[pos:], ':')
		if colon < 0 {
			return
		}
		colon += pos
		a := colon
		for a > pos && hexByte(s[a-1]) {
			a--
		}
		pos = colon + 1
		colons := 1
		for pos < len(s) {
			if s[pos] == ':' {
				colons++
			} else if !hexByte(s[pos]) {
				break
			}
			pos++
		}
		// A public IPv6 address needs compression or all eight groups.
		if a < colon && pos-a <= 39 && (colons == 7 || colons >= 2 && strings.Contains(s[a:pos], "::")) {
			visit(a, pos)
		}
	}
}

func hexByte(c byte) bool { return decimalByte(c) || c >= 'A' && c <= 'F' || c >= 'a' && c <= 'f' }

func macCandidates(s string, visit func(int, int)) {
	for i := 2; i+14 < len(s); i++ {
		c := s[i]
		if (c == ':' || c == '-') && s[i+3] == c && s[i+6] == c && s[i+9] == c && s[i+12] == c &&
			(i == 2 || strings.IndexByte(alnum+":-", s[i-3]) < 0) {
			visit(i-2, i+15)
		}
	}
}

func ssnCandidates(s string, visit func(int, int)) {
	for i := 3; i+7 < len(s); i++ {
		if s[i] == '-' && s[i+3] == '-' && decimalByte(s[i-1]) && decimalByte(s[i+1]) && decimalByte(s[i+2]) && decimalByte(s[i+4]) && decimalByte(s[i+7]) {
			visit(i-3, i+8)
		}
	}
}

// Collect runs of digits and separators. The patterns decide how many
// digits go in each group and where separators are allowed.
func numberCandidates(minDigits int) candidates {
	return func(s string, visit func(int, int)) {
		for i := 0; i < len(s); {
			if !decimalByte(s[i]) && s[i] != '(' {
				i++
				continue
			}
			start := i
			digits := 0
			for i < len(s) {
				if decimalByte(s[i]) {
					digits++
				} else if s[i] != ' ' && s[i] != '-' && s[i] != '(' && s[i] != ')' {
					break
				}
				i++
			}
			if digits >= minDigits {
				if start > 0 && s[start-1] == '+' {
					start--
				}
				end := i
				if end < len(s) && (s[end] == 'X' || s[end] == 'x') {
					end++
				}
				visit(start, end)
			}
		}
	}
}
