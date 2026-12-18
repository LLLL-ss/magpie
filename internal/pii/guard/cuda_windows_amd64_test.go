package guard

import (
	"os"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestCUDAAgrees(t *testing.T) {
	m, err := Load(dir(t))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if m.gpu == nil {
		if os.Getenv("MAGPIE_VERIFY_CUDA") != "" {
			t.Fatalf("CUDA unavailable %v", m.gpuErr)
		}
		t.Skip("no matching CUDA device")
	}
	for _, n := range []int{3, 16, 37, 117, 255, 256, 257, 399, 510, 511, 512} {
		ids := make([]int, n)
		for i := range ids {
			ids[i] = (i*i + 67*i + n) % vocabSize
		}
		start := time.Now()
		want := m.net.logits(ids, Cores())
		cpu := time.Since(start)
		start = time.Now()
		a := m.gpu.read(ids)
		elapsed := time.Since(start)
		if !sameScores(a, want) {
			t.Fatalf("different scores for %d tokens, %d returned", n, len(a))
		}
		t.Logf("tokens %d CPU %v GPU %v gain %.2f", n, cpu, elapsed, float64(cpu)/float64(elapsed))
	}
	var wg sync.WaitGroup
	for i := 0; i < 5; i++ {
		wg.Go(func() {
			if len(m.gpu.read([]int{0, i + 1, 2})) == 0 {
				t.Errorf("read failed %d", i)
			}
		})
	}
	wg.Wait()
	for _, text := range []string{"Retain this ordinary line.", strings.Repeat("联系人小明，电话 138 1234 5678。Review the code. ", 52), "a" + string([]byte{255, 0}) + strings.Repeat(" 联系人张三 ", 76)} {
		cpu := &Model{tok: m.tok, net: m.net}
		if !reflect.DeepEqual(cpu.Find(text), m.Find(text)) {
			t.Fatal("GPU span or confidence changed")
		}
	}
	m.Close()
	if m.gpu.read([]int{1, 2}) != nil {
		t.Fatal("read after close")
	}
}

func TestCUDAOffKeepsCPU(t *testing.T) {
	t.Setenv("MAGPIE_GUARD_CUDA", "off")
	if g, err := startCUDA(nil); g != nil || err != nil {
		t.Fatal("CUDA started while disabled")
	}
}
