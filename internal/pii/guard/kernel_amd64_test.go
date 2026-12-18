package guard

import (
	"fmt"
	"golang.org/x/sys/cpu"
	"reflect"
	"strings"
	"testing"
	"time"
)

// The model finds the same spans with the same scores, to the bit, with
// the AVX2 kernels and with SSE2 alone: a CPU with AVX2 masks a request
// as one without it does.
func TestModelSameWithoutAVX2(t *testing.T) {
	if !useAVX2 {
		t.Skip("no AVX2 on this CPU")
	}
	m, err := Load(dir(t))
	if err != nil {
		t.Fatal(err)
	}
	m.ml, m.npu = nil, nil
	var b strings.Builder
	for i := 0; b.Len() < 6<<10; i++ {
		fmt.Fprintf(&b, "/home/mrwl/projects/api/store_%d.go:%d: db.QueryRow(\"SELECT email FROM users WHERE id = $1\")\n", i, 40+i)
		fmt.Fprintf(&b, "Author: Wei Zhang <wei.zhang@example.com> postgres://app:S3cr3tPassw0rd%d@db.internal:5432/orders\n", i)
		fmt.Fprintf(&b, "联系人：张三，电话 138%08d，住在北京市海淀区中关村大街%d号。\n", i*7919, i)
	}
	text := b.String()
	with := m.Find(text)
	useAVX2 = false
	pickKernels()
	without := m.Find(text)
	useAVX2 = true
	pickKernels()
	if len(with) == 0 {
		t.Fatal("found nothing")
	}
	if !reflect.DeepEqual(with, without) {
		t.Fatalf("AVX2 found %d spans, SSE2 %d:\n%v\n%v", len(with), len(without), with, without)
	}
}

func TestPackedProjection(t *testing.T) {
	if tiles == nil {
		t.Skip("no AVX VNNI")
	}
	for _, k := range []int{32, 384, 1536} {
		m := qmat{k: k, n: 64, w: make([]int8, k*64), sum: make([]int32, 64), zp: make([]int32, 64), scale: make([]float32, 64)}
		for i := range m.w {
			m.w[i] = int8(i*73 + i/3)
			m.sum[i/k] += int32(m.w[i])
			m.scale[i/k] = float32(i/k+1) / 37
		}
		orig := m
		m.prepareTiles()
		for _, n := range []int{1, 5, 6, 7, 11, 12, 31, 512} {
			x := make([]float32, n*k)
			for i := range x {
				x[i] = float32(i*17%619-344) / 55
			}
			a := time.Now()
			want := orig.matmul(x, n, 4)
			b := time.Now()
			got := m.matmul(x, n, 4)
			dt := time.Since(b)
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("k=%d n=%d %v vs %v", k, n, got[:6], want[:6])
			}
			if n == 512 {
				t.Log(k, b.Sub(a), dt)
			}
		}
	}
}

func TestCPUOnlyScores(t *testing.T) {
	t.Setenv("MAGPIE_GUARD_CUDA", "off")
	m, e := Load(dir(t))
	if e != nil {
		t.Fatal(e)
	}
	defer m.Close()
	if m.gpu != nil {
		t.Fatal("unexpected CUDA")
	}
	ref := *m.net
	for _, mat := range ref.mats() {
		mat.packed = nil
	}
	for _, n := range []int{6, 37, 255, 512} {
		ids := make([]int, n)
		for i := range ids {
			ids[i] = (i*i + 81*i + 121) % vocabSize
		}
		a := time.Now()
		useAVX2 = false
		pickKernels()
		want := ref.logits(ids, 4)
		useAVX2 = cpu.X86.HasAVX2
		pickKernels()
		b := time.Now()
		got := m.net.logits(ids, 4)
		dt := time.Since(b)
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("n=%d", n)
		}
		t.Log(n, b.Sub(a), dt, len(m.net.layers[0].qkv.packed))
	}
}

func TestQuantAVXBoundaries(t *testing.T) {
	if packedQuant == nil {
		t.Skip("no AVX-VNNI")
	}
	for _, n := range []int{32, 384, 1536, 512 * 384} {
		for _, factor := range []float32{0, 1, 0.5, 1.3, 0.0001} {
			x := make([]float32, n)
			for i := range x {
				x[i] = (float32((i*997)%509) - 253) * factor
			}
			x[0], x[1] = -128, 127
			a, b := make([]byte, n), make([]byte, n)
			scale, z := quant(x, a)
			oldQuant, oldRange := packedQuant, packedRange
			packedQuant, packedRange = nil, nil
			ref, zero := quant(x, b)
			packedQuant, packedRange = oldQuant, oldRange
			if ref != scale || z != zero || !reflect.DeepEqual(a, b) {
				t.Fatalf("quant mismatch for length %d, factor %g", n, factor)
			}
		}
	}
}

func TestCPUBatchedOffsets(t *testing.T) {
	t.Setenv("MAGPIE_GUARD_CUDA", "off")
	m, e := Load(dir(t))
	if e != nil {
		t.Fatal(e)
	}
	defer m.Close()
	if m.ReadSize() == 1 {
		t.Skip("no packed CPU path")
	}
	var reader BatchReader
	batch := []string{"hello", "alice@example.org", "  alice@example.org", "联系人李明", strings.Repeat("address 123. ", 180), "", "a\xffb"}
	for range 2 {
		got := reader.Find(m, batch)
		for i, s := range batch {
			if !reflect.DeepEqual(got[i], m.Find(s)) {
				t.Fatalf("changed offsets or scores on %d", i)
			}
		}
	}
}
