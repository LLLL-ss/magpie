package guard

import (
	"fmt"
	"math/rand/v2"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestLongTokenizationAgainstFullSearch(t *testing.T) {
	tkn, e := loadTokenizer(filepath.Join(dir(t), "tokenizer.json"), vocabSize)
	if e != nil {
		t.Fatal(e)
	}
	ref := *tkn
	ref.ascii = [128]uint8{}
	ref.prefixLen = nil
	memo := make(map[string][]token)
	rng := rand.New(rand.NewPCG(557, 329))
	words := []string{"hello", "输入示例", "𝕏", "\xff", "\xf0\x9f", "ABC", "ＡＢＣ", "\r\n", "\t", "<mask>", "。", "12\n", "foo@example.org", "Ａ，Ｂ", "e\u0301", "é", "🤖", "👩🏽‍💻"}
	for i := range 95 {
		var s strings.Builder
		for range 125 {
			if i%2 == 1 {
				s.WriteString(words[rng.IntN(len(words))])
			} else {
				for range 7 {
					s.WriteByte(byte(rng.IntN(96) + 32))
				}
			}
			s.WriteByte(' ')
		}
		text := s.String()
		if i%3 == 0 {
			text = strings.Repeat("abc ", 160) + text
		}
		if i%7 == 0 {
			text += strings.Repeat("www.abc123", 111)
		}
		a, b := ref.encode(text), tkn.encodeWith(text, memo)
		if !reflect.DeepEqual(a, b) {
			t.Fatalf("token ID or byte offset mismatch case %d", i)
		}
	}
}

type countingEngine struct {
	cudaEngine
	calls, windows int
}

func (e *countingEngine) readBatch(batch [][]int) [][]float32 {
	e.calls++
	e.windows += len(batch)
	return e.cudaEngine.readBatch(batch)
}
func TestReadEquivalentWindows(t *testing.T) {
	m, e := Load(dir(t))
	if e != nil {
		t.Fatal(e)
	}
	defer m.Close()
	if m.BatchSize() == 1 {
		t.Skip("no CUDA device")
	}
	counter := &countingEngine{cudaEngine: m.gpu}
	m.gpu = counter
	cpu := &Model{net: m.net, tok: m.tok}
	var r BatchReader
	for i := range 2 {
		texts := []string{strings.Repeat(" ", 1+i) + "alice@example.org", "    alice@example.org"}
		got := r.Find(m, texts)
		want := cpu.FindBatch(texts)
		if len(want[0]) == 0 || !reflect.DeepEqual(got, want) {
			t.Fatal("wrong offsets or scores")
		}
	}
	if counter.windows != 1 {
		t.Fatalf("want one unique window, got %d", counter.windows)
	}
	m2 := &Model{net: m.net, tok: m.tok, gpu: counter}
	r.Find(m2, []string{" alice@example.org", "    alice@example.org"})
	if counter.windows != 2 {
		t.Fatal("reused after model reload")
	}
	for i := range windowHistory/8 + 1 {
		texts := make([]string, 8)
		for j := range texts {
			texts[j] = fmt.Sprintf("message number %d", i*8+j)
		}
		if !reflect.DeepEqual(r.Find(m2, texts), m2.FindBatch(texts)) {
			t.Fatal("changed results on eviction")
		}
	}
	if len(r.scores) != windowHistory || len(r.keys) != windowHistory {
		t.Fatal("unbounded window retention")
	}
}

func TestLongRangeIdenticalTokens(t *testing.T) {
	m, e := Load(dir(t))
	if e != nil {
		t.Fatal(e)
	}
	defer m.Close()
	if m.BatchSize() == 1 {
		t.Skip("no CUDA device")
	}
	counter := &countingEngine{cudaEngine: m.gpu}
	m.gpu = counter
	var r BatchReader
	r.Find(m, []string{"alice@example.org"})
	for i := range 12 {
		batch := make([]string, 8)
		for j := range batch {
			batch[j] = fmt.Sprintf("line %d", i*8+j)
		}
		r.Find(m, batch)
	}
	before := counter.windows
	text := "     alice@example.org"
	got := r.Find(m, []string{text})[0]
	if counter.windows != before || len(got) == 0 || !reflect.DeepEqual(got, m.Find(text)) {
		t.Fatal("failed to reuse a distant window or changed offsets")
	}
}

func TestCompressedOverlappingWindows(t *testing.T) {
	rng := rand.New(rand.NewPCG(131, 510))
	for _, n := range []int{1, 510, 511, 892, 893, 2011} {
		toks := make([]token, n)
		for i := range toks {
			toks[i].start = i
			toks[i].end = i + 1
		}
		starts := windowStarts(n)
		var logits [][]float32
		var summary []*prediction
		for w, start := range starts {
			lg := make([]float32, (min(n-start, window)+2)*len(labels))
			if w%2 == 0 {
				for i := range lg {
					lg[i] = rng.Float32() * 20
				}
			}
			p := summarize(lg)
			logits = append(logits, lg)
			summary = append(summary, &p)
		}
		if !reflect.DeepEqual(labelWindows(toks, starts, logits), labelPredictions(toks, starts, summary)) {
			t.Fatalf("changed labels for %d tokens", n)
		}
	}
}
