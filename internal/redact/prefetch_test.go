package redact

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"
)

func TestRulePrefetchMasking(t *testing.T) {
	var texts []string
	for i := 0; i < 32; i++ {
		texts = append(texts, fmt.Sprintf("row %d email tester-%d@offline-8927381.org ", i, i)+strings.Repeat("abc def 987 ", 210))
	}
	body, _ := json.Marshal(map[string]any{"input": texts})
	opts := Options{Personal: true, Secrets: true, Model: func(in []string) [][]Found {
		time.Sleep(15 * time.Millisecond)
		return make([][]Found, len(in))
	}}
	// Force a conventional sequential read after the speculative pass.
	got, n := MaskJSON(body, opts)
	opts.Model = nil
	want, m := MaskJSON(body, opts)
	if n != m || n < 32 || !bytes.Equal(got, want) || bytes.Contains(got, []byte("@offline-8927381.org")) {
		t.Fatalf("rule mismatch %d %d", n, m)
	}
	opts.Model = func([]string) [][]Found { panic("test model") }
	defer func() {
		if recover() != "test model" || len(rulePrefetch) != 0 {
			t.Fatal("panic or slot lost")
		}
	}()
	MaskJSON(body, opts)
}
