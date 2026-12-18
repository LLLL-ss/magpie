package guard

import (
	"math"
	"os"
	"strings"
	"testing"

	"golang.org/x/sys/cpu"
)

func BenchmarkFindLocal(b *testing.B) {
	dir := os.Getenv("MAGPIE_GUARD_DIR")
	if dir == "" {
		b.Skip("MAGPIE_GUARD_DIR is not set")
	}
	model, err := Load(dir)
	if err != nil {
		b.Fatal(err)
	}
	defer model.Close()
	_, device, _ := model.Backend()
	b.Logf("backend=%s, AVX2=%t, AVX-VNNI=%t", device, cpu.X86.HasAVX2, cpu.X86.HasAVXVNNI)
	for _, n := range []int{1, 32} {
		name := "short"
		if n > 1 {
			name = "tool"
		}
		b.Run(name, func(b *testing.B) {
			text := strings.Repeat("联系人：张三，电话 "+"138 1234 5678。Review the changes in src/main.go before merging the pull request.\n", n)
			b.SetBytes(int64(len(text)))
			b.ReportAllocs()
			for b.Loop() {
				if len(model.Find(text)) == 0 {
					b.Fatal("no spans")
				}
			}
		})
	}
}

// Compare with MatMulInteger's definition, including a partial column
// group, odd dimensions, signed extremes and non-zero weight zero points.
func TestQuantizedMatrix(t *testing.T) {
	if useAVX2 && cpu.X86.HasAVXVNNI && dot4unsigned == nil {
		t.Fatal("AVX-VNNI available but unsigned kernel was not selected")
	}
	for _, size := range [][2]int{{31, 3}, {32, 4}, {64, 7}, {384, 12}, {1536, 8}} {
		const rows = 7
		k, n := size[0], size[1]
		m := qmat{k: k, n: n, w: make([]int8, k*n), scale: make([]float32, n), zp: make([]int32, n), sum: make([]int32, n)}
		for c := range n {
			m.scale[c] = float32(c+1) / 257
			m.zp[c] = int32(c - 5)
			for j := range k {
				w := int8(j*157 + c*197)
				if c == 0 {
					w = -128
				}
				if c == 1 {
					w = 127
				}
				m.w[c*k+j] = w
				m.sum[c] += int32(w)
			}
		}
		x := make([]float32, rows*k)
		for i := range x {
			x[i] = float32((i*83)%259-101) / 11
		}
		q := make([]uint8, len(x))
		scale, zp := quant(x, q)
		got := m.matmul(x, rows, 3)
		for r := range rows {
			for c := range n {
				var v int32
				for j := range k {
					v += (int32(q[r*k+j]) - zp) * (int32(m.w[c*k+j]) - m.zp[c])
				}
				want := float32(v) * (scale * m.scale[c])
				if math.Float32bits(got[r*n+c]) != math.Float32bits(want) {
					t.Fatalf("%dx%d at %d,%d: got %v want %v", k, n, r, c, got[r*n+c], want)
				}
			}
		}
	}
}
