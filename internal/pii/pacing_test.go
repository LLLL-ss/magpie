package pii

import (
	"context"
	"fmt"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestCappedBatchSameOrder(t *testing.T) {
	for _, width := range []int{15, 887, 1880, guardChunk - 40, guardChunk + 25} {
		for _, stride := range []int{1, 2, 5} {
			t.Run(fmt.Sprintf("%d_%d", width, stride), func(t *testing.T) {
				var texts []string
				for j := range 43 {
					texts = append(texts, fmt.Sprintf("Alice %d %s", j, strings.Repeat("x", width)))
				}
				texts = append(texts, "", texts[2], "Alice added")
				a, b := newReader(t, guardChunk), newReader(t, guardChunk)
				b.batchSize = func() int { return 32 }
				for _, r := range []*fakeReader{a, b} {
					var keys [][32]byte
					for j, s := range texts {
						if j%stride == 0 && j < 43 {
							for _, p := range cut(s, guardChunk) {
								keys = append(keys, textSum(s[p.at:p.end]))
							}
						}
					}
					r.sent.mark(keys)
				}
				ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
				defer cancel()
				want, e1 := a.find(Bounded(ctx), texts)
				got, e2 := b.find(Bounded(ctx), texts)
				if !reflect.DeepEqual(a.asked, b.asked) || !reflect.DeepEqual(want, got) || fmt.Sprint(e1) != fmt.Sprint(e2) {
					t.Fatalf("different reads %d vs %d: %v %v", len(a.asked), len(b.asked), e1, e2)
				}
			})
		}
	}
}
func TestTinyBatchTail(t *testing.T) {
	for n := 31; n <= 38; n++ {
		var texts []string
		for i := range n {
			texts = append(texts, fmt.Sprintf("Alice %d %s", i, strings.Repeat("A", guardChunk-30)))
		}
		a, b := newReader(t, guardChunk), newReader(t, guardChunk)
		b.batchSize = func() int { return 32 }
		calls := 0
		b.during = func(n int) { calls++ }
		want, e := a.find(context.Background(), texts)
		got, e2 := b.find(context.Background(), texts)
		if e != nil || e2 != nil || !reflect.DeepEqual(a.asked, b.asked) || !reflect.DeepEqual(want, got) || (calls == 1) != (n <= 36) {
			t.Fatalf("n %d, %d calls: %v %v", n, calls, e, e2)
		}
	}
}
