package guard

import (
	"os"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestBatchCUDA(t *testing.T) {
	m, e := Load(dir(t))
	if e != nil {
		t.Fatal(e)
	}
	defer m.Close()
	g, ok := m.gpu.(*cudaGuard)
	if !ok {
		if os.Getenv("MAGPIE_VERIFY_CUDA") != "" {
			t.Fatalf("gpu %v", m.gpuErr)
		}
		t.Skip()
	}
	inputs := [][]int{}
	for i, n := range []int{319, 223, 382, 112, 512, 151, 3, 299} {
		k := make([]int, n)
		for j := range k {
			k[j] = (i + 1) * (j + 1) % vocabSize
		}
		inputs = append(inputs, k)
	}
	got := g.readBatch(inputs)
	if len(got) != len(inputs) {
		t.Fatal("invalid output")
	}
	for j, ids := range inputs {
		if !sameScores(m.net.logits(ids, Cores()), got[j]) {
			t.Fatalf("mismatch %d", j)
		}
	}
	if os.Getenv("BENCH_CUDA") == "" {
		return
	}
	for _, n := range []int{160, 256, 320, 410, 512} {
		for _, b := range []int{1, 4, 8} {
			batch := make([][]int, b)
			for i := range batch {
				batch[i] = inputs[4][:n]
			}
			start := time.Now()
			for range 32 / b {
				if len(g.readBatch(batch)) != b {
					t.Fatal()
				}
			}
			t.Log(n, b, time.Since(start)/32)
		}
	}
}

func TestCUDAFindBatchSpans(t *testing.T) {
	m, e := Load(dir(t))
	if e != nil {
		t.Fatal(e)
	}
	defer m.Close()
	if m.BatchSize() == 1 {
		if os.Getenv("MAGPIE_VERIFY_CUDA") != "" {
			t.Fatalf("no GPU %v", m.gpuErr)
		}
		t.Skip("no GPU")
	}
	cpu := &Model{tok: m.tok, net: m.net}
	texts := []string{"", "a", "test@example.org", "联系人张三，邮箱 user@example.org", strings.Repeat("Alice Smith replied to the message. ", 122), "\xff\x00 <mask> 🔥", "test@example.org", " ＡＢＣ <s> 1234  ", "hello", "上海市，王先生", ""}
	want := cpu.FindBatch(texts)
	if len(want[2]) == 0 {
		t.Fatal("no positive control")
	}
	var wg sync.WaitGroup
	for range 3 {
		wg.Go(func() {
			if got := m.FindBatch(texts); !reflect.DeepEqual(got, want) {
				t.Error("batch changed a span or score")
			}
		})
	}
	wg.Wait()
	m.Close()
	if m.BatchSize() != 1 || !reflect.DeepEqual(m.FindBatch(texts[:4]), want[:4]) {
		t.Fatal("CPU fallback after close")
	}
}

// A model update may include a nonzero weight zero point in a single
// column. Check both input widths, the tail of each row tile, mixed
// lengths, and fresh activation ranges after reusing the device buffers.
func TestCUDAProjectionRanges(t *testing.T) {
	m, err := Load(dir(t))
	if err != nil {
		t.Fatal(err)
	}
	if m.BatchSize() == 1 {
		m.Close()
		if os.Getenv("MAGPIE_VERIFY_CUDA") != "" {
			t.Fatalf("no CUDA: %v", m.gpuErr)
		}
		t.Skip("no CUDA")
	}
	m.Close()
	nt := m.net
	nt.layers[0].qkv.zp[7] = 1
	nt.layers[2].up.zp[31] = -2
	nt.layers[4].down.zp[11] = 3
	nt.cls.zp[3] = 1
	gpu, err := startCUDA(nt)
	if err != nil || gpu == nil {
		t.Fatalf("mixed weights: %v", err)
	}
	defer gpu.close()
	for round, lengths := range [][]int{{512, 65, 31, 33, 3, 63, 64, 129}, {1, 2, 7}, {257, 32, 127, 319}} {
		ids := make([][]int, len(lengths))
		for j, n := range lengths {
			ids[j] = make([]int, n)
			for i := range ids[j] {
				ids[j][i] = ((i + 31) * (j + 127) * (round + 37)) % vocabSize
			}
		}
		got := gpu.readBatch(ids)
		if len(got) != len(ids) {
			t.Fatal("batch read failed")
		}
		for j, input := range ids {
			if !sameScores(got[j], nt.logits(input, Cores())) {
				t.Fatalf("scores changed at batch %d length %d", round, len(input))
			}
		}
	}
}
