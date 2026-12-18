package pii

import (
	"context"
	"fmt"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestFitReadBatch(t *testing.T) {
	for _, v := range [][4]int{{32, 40, 660, 16}, {32, 40, 1290, 32}, {32, 40, 20, 8}, {32, 40, -1, 8}, {32, 0, 20, 32}, {1, 25, 100, 1}, {8, 25, 20, 8}, {32, 10, 243, 24}} {
		if got := fitReadBatch(v[0], time.Duration(v[1])*time.Millisecond, time.Duration(v[2])*time.Millisecond); got != v[3] {
			t.Errorf("%v got %d", v, got)
		}
	}
}

// Offer a very small scheduling budget without racing a wall-clock timer.
// The test can inspect every completed batch and compare the final spans.
type shortBudget struct{ context.Context }

func (shortBudget) Deadline() (time.Time, bool) { return time.Now().Add(time.Nanosecond), true }

func TestDeadlineBatchOrder(t *testing.T) {
	var texts []string
	for i := 0; i < 86; i++ {
		texts = append(texts, fmt.Sprintf("Alice %d %s", i, strings.Repeat("中", 900)))
	}
	texts = append(texts, texts[0], "Alice", "", strings.Repeat("Alice hello 你好! ", 648))
	ref := newReader(t, guardChunk)
	want, e := ref.find(context.Background(), texts)
	if e != nil {
		t.Fatal(e)
	}
	r := newReader(t, guardChunk)
	r.batchSize = func() int { return 32 }
	var batches []int
	r.during = func(n int) { time.Sleep(3 * time.Millisecond); batches = append(batches, n) }
	got, e := r.find(Bounded(shortBudget{context.Background()}), texts)
	if e != nil || !reflect.DeepEqual(want, got) || !reflect.DeepEqual(ref.asked, r.asked) {
		t.Fatalf("changed chunks or spans %v", e)
	}
	if len(batches) < 2 || batches[0] != 32 || batches[1] != 40 {
		t.Fatal(batches)
	}
}
