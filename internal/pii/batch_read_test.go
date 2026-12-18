package pii

import (
	"context"
	"fmt"
	"reflect"
	"strings"
	"sync"
	"testing"
)

func TestBatchReadOrder(t *testing.T) {
	var texts []string
	for i := range 30 {
		texts = append(texts, fmt.Sprintf("turn %d Alice %s %d Alice", i, strings.Repeat(fmt.Sprintf("第%d行，Alice helped. ", i), i*21), i))
	}
	texts = append(texts, "", texts[1], strings.Clone(texts[5]), "Alice")
	single := newReader(t, guardChunk)
	want, e := single.find(context.Background(), texts)
	if e != nil {
		t.Fatal(e)
	}
	for _, stop := range []bool{false, true} {
		r := newReader(t, guardChunk)
		r.batchSize = func() int { return 8 }
		ctx, cancel := context.WithCancel(context.Background())
		if stop {
			r.during = func(n int) {
				if n == 8 {
					cancel()
				}
			}
			if _, e := r.find(ctx, texts); e == nil {
				t.Fatal("cancel ignored")
			}
		}
		cancel()
		var wg sync.WaitGroup
		for range 2 {
			wg.Go(func() {
				got, e := r.find(context.Background(), texts)
				if e != nil || !reflect.DeepEqual(got, want) {
					t.Error("changed result", e)
				}
			})
		}
		wg.Wait()
		if !reflect.DeepEqual(single.asked, r.asked) {
			t.Error("different chunk packing or repeated inference", stop)
		}
	}
}
