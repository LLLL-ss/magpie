package pii

import (
	"context"
	"reflect"
	"strings"
	"testing"
)

func TestLongMemoShapes(t *testing.T) {
	m := &readMemo{make(map[textView][32]byte), make(map[textView][]span)}
	s := strings.Repeat("Alice from the research team answered the question. ", 360)
	texts := []string{s, s[:len(s)-1], strings.Clone(s), s[1:], "", "one", s[:1]}
	for _, v := range texts {
		for range 2 {
			if m.sum(v) != textSum(v) || !reflect.DeepEqual(m.pieces(v, guardChunk), cut(v, guardChunk)) {
				t.Fatal("different key or boundaries")
			}
		}
	}
	r := newReader(t, guardChunk)
	got, err := r.find(context.Background(), texts)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range texts {
		if n := strings.Count(v, "Alice"); len(got[i]) != n {
			t.Fatalf("text %d, got %d spans, want %d", i, len(got[i]), n)
		}
		for _, f := range got[i] {
			if v[f.Start:f.End] != "Alice" {
				t.Fatal("offset changed")
			}
		}
	}
	_, n := r.bytes()
	again, err := r.find(context.Background(), texts)
	if err != nil || !reflect.DeepEqual(again, got) {
		t.Fatal("cached spans changed")
	}
	if _, m := r.bytes(); n != m {
		t.Fatal("history inferred twice")
	}
}

func TestLongMemoCanceledThenResumed(t *testing.T) {
	r := newReader(t, guardChunk)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	r.during = func(n int) {
		if n == 2 {
			cancel()
		}
	}
	texts := history(30, 11000)
	if _, err := r.find(ctx, texts); err == nil {
		t.Fatal("ignored canceled request")
	}
	got, err := r.find(context.Background(), texts)
	if err != nil {
		t.Fatal(err)
	}
	want, err := newReader(t, guardChunk).find(context.Background(), texts)
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Fatal("different results after resume")
	}
}
