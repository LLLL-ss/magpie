package guard

import (
	"embed"
	"fmt"
	"math"
	"os"
	"runtime"
	"sync"
	"time"
	"unsafe"

	"golang.org/x/sys/windows"
)

// Only the local sm_120 build is embedded. The system driver runs it without
// a toolkit, a Python process or a network service.
//
//go:embed cuda/guard.*
var cudaFiles embed.FS

type gpuMatrix struct {
	k, n                            int
	w, zp, scale, sum, bias, smooth uintptr
}
type gpuLayer struct {
	q, a, u, d     gpuMatrix
	w1, b1, w2, b2 uintptr
}

// A private context owns every allocation. Only the caller holding mu may
// push it and launch work. All copies to and from Go memory are synchronous.
const cudaBatch = batchLimit

type cudaGuard struct {
	ready                                                       time.Time
	batch                                                       int
	ids, word, wordZ, wordScale, types, pos, posIDs, embW, embB uintptr
	cls                                                         gpuMatrix
	mu                                                          sync.Mutex
	ctx                                                         uintptr
	driver                                                      map[string]*windows.LazyProc
	kernels                                                     map[string]uintptr
	net                                                         *net
	layer                                                       [layers]gpuLayer
	x, h, a, o, c, kt, v, q, sums, limits, scale, zp            uintptr
}

var cudaDriver = windows.NewLazySystemDLL("nvcuda.dll")

func init() { openCUDA = startCUDA }

//go:uintptrescapes
func (g *cudaGuard) call(name string, args ...uintptr) {
	code, _, _ := g.driver[name].Call(args...)
	if uint32(code) != 0 {
		panic(fmt.Sprintf("%s returned %d", name, uint32(code)))
	}
}
func (g *cudaGuard) alloc(bytes int) uintptr {
	var ptr uintptr
	g.call("cuMemAlloc_v2", uintptr(unsafe.Pointer(&ptr)), uintptr(bytes))
	return ptr
}
func gpuCopy[T uint8 | int64 | int8 | int32 | float32](g *cudaGuard, v []T) uintptr {
	if len(v) == 0 {
		return 0
	}
	n := len(v) * int(unsafe.Sizeof(v[0]))
	addr := g.alloc(n)
	g.call("cuMemcpyHtoD_v2", addr, uintptr(unsafe.Pointer(&v[0])), uintptr(n))
	runtime.KeepAlive(v)
	return addr
}

func (g *cudaGuard) matrix(m qmat, bias, smooth []float32) gpuMatrix {
	if m.k%32 != 0 || m.n%32 != 0 || len(m.w) != m.n*m.k || len(m.zp) != m.n || len(m.sum) != m.n || len(m.scale) != m.n || len(bias) != m.n || (smooth != nil && len(smooth) != m.n) {
		panic("unexpected GPU matrix shape")
	}
	// One int2 per lane. The two groups of four bytes are the
	// weight registers for this lane of the tensor core operation.
	packed := make([]int8, len(m.w))
	for col := 0; col < m.n; col++ {
		for i := 0; i < m.k; i += 32 {
			for u := 0; u < 4; u++ {
				dst := (col/8)*8*m.k + i*8 + (col%8)*32 + u*8
				a := col*m.k + i + 4*u
				copy(packed[dst:dst+4], m.w[a:a+4])
				copy(packed[dst+4:dst+8], m.w[a+16:a+20])
			}
		}
	}
	// An all-zero weight zero point removes the input sum correction.
	// A nonzero column keeps the original formula for the entire matrix.
	var zp uintptr
	for _, z := range m.zp {
		if z != 0 {
			zp = gpuCopy(g, m.zp)
			break
		}
	}
	return gpuMatrix{m.k, m.n, gpuCopy(g, packed), zp, gpuCopy(g, m.scale), gpuCopy(g, m.sum), gpuCopy(g, bias), gpuCopy(g, smooth)}
}
func startCUDA(nt *net) (result cudaEngine, err error) {
	if os.Getenv("MAGPIE_GUARD_CUDA") == "off" {
		return nil, nil
	}
	cudaImage, err := cudaFiles.ReadFile("cuda/guard.sm120")
	if err != nil || len(cudaImage) == 0 {
		return nil, nil
	}
	lib := cudaDriver
	if lib.Load() != nil {
		return nil, nil
	}
	g := &cudaGuard{driver: make(map[string]*windows.LazyProc), kernels: make(map[string]uintptr), net: nt}
	for _, name := range []string{"cuInit", "cuDeviceGet", "cuDeviceGetAttribute", "cuCtxCreate_v2", "cuCtxDestroy_v2", "cuCtxPushCurrent_v2", "cuCtxPopCurrent_v2", "cuModuleLoadData", "cuModuleGetFunction", "cuMemAlloc_v2", "cuMemcpyHtoD_v2", "cuMemcpyDtoH_v2", "cuMemsetD8_v2", "cuLaunchKernel", "cuCtxSynchronize"} {
		proc := lib.NewProc(name)
		if e := proc.Find(); e != nil {
			return nil, e
		}
		g.driver[name] = proc
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	defer func() {
		if x := recover(); x != nil {
			g.destroy()
			result = nil
			err = fmt.Errorf("CUDA initialization: %v", x)
		}
	}()
	g.call("cuInit", 0)
	var dev, major, minor int32
	g.call("cuDeviceGet", uintptr(unsafe.Pointer(&dev)), 0)
	g.call("cuDeviceGetAttribute", uintptr(unsafe.Pointer(&major)), 75, uintptr(dev))
	g.call("cuDeviceGetAttribute", uintptr(unsafe.Pointer(&minor)), 76, uintptr(dev))
	if major != 12 || minor != 0 {
		return nil, nil
	}
	g.call("cuCtxCreate_v2", uintptr(unsafe.Pointer(&g.ctx)), 4, uintptr(dev))
	var mod uintptr
	g.call("cuModuleLoadData", uintptr(unsafe.Pointer(&mod)), uintptr(unsafe.Pointer(&cudaImage[0])))
	for _, s := range []string{"embed", "quantize", "linear", "pack", "symmetric", "normalize", "layout", "attention"} {
		var f uintptr
		name, _ := windows.BytePtrFromString(s)
		g.call("cuModuleGetFunction", uintptr(unsafe.Pointer(&f)), mod, uintptr(unsafe.Pointer(name)))
		runtime.KeepAlive(name)
		g.kernels[s] = f
	}
	for i, l := range nt.layers {
		g.layer[i] = gpuLayer{
			q:  g.matrix(l.qkv, l.qkvBias, nil),
			a:  g.matrix(l.attnOut, l.attnBias, nil),
			u:  g.matrix(l.up, l.upBias, l.smooth),
			d:  g.matrix(l.down, l.downBias, nil),
			w1: gpuCopy(g, l.ln1w), b1: gpuCopy(g, l.ln1b),
			w2: gpuCopy(g, l.ln2w), b2: gpuCopy(g, l.ln2b),
		}
	}
	for _, a := range []*uintptr{&g.x, &g.a, &g.o, &g.c, &g.kt, &g.v} {
		*a = g.alloc(cudaBatch * maxPos * hidden * 4)
	}
	g.h = g.alloc(cudaBatch * maxPos * inter * 4)
	g.q = g.alloc(cudaBatch * maxPos * inter)
	// A full 64-row tile can include inactive rows at its tail. MMA
	// rows are independent. Only rows below COUNT are ever stored.
	g.call("cuMemsetD8_v2", g.q, 0, cudaBatch*maxPos*inter)
	g.sums = g.alloc(cudaBatch * maxPos * 4)
	g.limits = g.alloc(rangeBytes)
	g.scale = g.alloc(cudaBatch * 4)
	g.zp = g.alloc(cudaBatch * 4)
	g.ids = g.alloc(cudaBatch * 8 * (maxPos + 1))
	if len(nt.posIDs) < maxPos || len(nt.word) < vocabSize*hidden {
		panic("embedding shape")
	}
	for _, id := range nt.posIDs[:maxPos] {
		if id < 0 || id >= int64(len(nt.pos)/hidden) {
			panic("position index")
		}
	}
	g.word, g.wordZ, g.wordScale = gpuCopy(g, nt.word), gpuCopy(g, nt.wordZP), gpuCopy(g, nt.wordScale)
	g.types, g.pos, g.posIDs = gpuCopy(g, nt.typ), gpuCopy(g, nt.pos), gpuCopy(g, nt.posIDs)
	g.embW, g.embB = gpuCopy(g, nt.embLNw), gpuCopy(g, nt.embLNb)
	// Pad only the classifier's output axis, never the tokens or range.
	cls := nt.cls
	pad := 32 - cls.n
	cls.n = 32
	cls.w = append(cls.w[:len(cls.w):len(cls.w)], make([]int8, pad*cls.k)...)
	cls.zp = append(cls.zp[:len(cls.zp):len(cls.zp)], make([]int32, pad)...)
	cls.sum = append(cls.sum[:len(cls.sum):len(cls.sum)], make([]int32, pad)...)
	cls.scale = append(cls.scale[:len(cls.scale):len(cls.scale)], make([]float32, pad)...)
	bias := append(nt.clsBias[:len(nt.clsBias):len(nt.clsBias)], make([]float32, pad)...)
	g.cls = g.matrix(cls, bias, nil)
	g.pop()
	// A driver or kernel difference must not silently change a privacy decision.
	ids := make([]int, 37)
	for i := range ids {
		ids[i] = (127*i + 3) % vocabSize
	}
	// Exercise two different lengths and batch slots at startup.
	got := g.readBatch([][]int{ids, ids[21:]})
	if len(got) != 2 || !sameScores(got[0], nt.logits(ids, 1)) || !sameScores(got[1], nt.logits(ids[21:], 1)) {
		g.destroy()
		return nil, fmt.Errorf("CUDA self-test disagreed with the CPU")
	}
	return g, nil
}
func sameScores(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i, v := range a {
		if math.Float32bits(v) != math.Float32bits(b[i]) || math.IsNaN(float64(v)) {
			return false
		}
	}
	return true
}
func (g *cudaGuard) pop() {
	var prev uintptr
	g.call("cuCtxPopCurrent_v2", uintptr(unsafe.Pointer(&prev)))
}
func (g *cudaGuard) destroy() {
	if g.ctx != 0 {
		g.driver["cuCtxDestroy_v2"].Call(g.ctx)
		g.ctx = 0
	}
}
func (g *cudaGuard) close()       { g.mu.Lock(); defer g.mu.Unlock(); g.destroy() }
func (g *cudaGuard) active() bool { g.mu.Lock(); defer g.mu.Unlock(); return g.ctx != 0 }

func (g *cudaGuard) launch(name string, blocks, threads int, args ...uintptr) {
	if len(args) >= 16 {
		panic("too many CUDA arguments")
	}
	args = append(args, g.ids)
	var ptrs [16]unsafe.Pointer
	for i := range args {
		ptrs[i] = unsafe.Pointer(&args[i])
	}
	g.call("cuLaunchKernel", g.kernels[name], uintptr(blocks), uintptr(g.batch), 1, uintptr(threads), 1, 1, 0, 0, uintptr(unsafe.Pointer(&ptrs[0])), 0)
	runtime.KeepAlive(ptrs)
}

// One range for the embeddings and four per transformer layer.
const rangeStride = cudaBatch * 8
const rangeBytes = (1 + 4*layers) * rangeStride

func (g *cudaGuard) project(m gpuMatrix, n int, x, out uintptr, residual, w, b, limits uintptr) {
	quant, linear, threads, rows := "quantize", "linear", 128, 32
	// The symmetric kernel takes eight values per thread and never
	// uses the four-warp reduction required for asymmetric weights.
	if m.zp == 0 {
		quant, linear = "pack", "symmetric"
		threads = ((m.k/8 + 31) / 32) * 32
		rows = 64
	}
	g.launch(quant, n, threads, x, uintptr(m.k), limits, g.q, g.sums, g.scale, g.zp)
	bias := m.bias
	if residual != 0 {
		bias = 0
	}
	g.launch(linear, ((n+rows-1)/rows)*(m.n/32), 32, g.q, m.w, uintptr(m.k), uintptr(m.n), g.sums, g.scale, g.zp, m.scale, m.zp, m.sum, bias, m.smooth, out, limits+rangeStride)
	if residual != 0 {
		g.launch("normalize", (n+3)/4, 128, out, residual, m.bias, w, b, limits+rangeStride)
	}
}

func (g *cudaGuard) read(ids []int) []float32 {
	a := g.readBatch([][]int{ids})
	if len(a) == 0 {
		return nil
	}
	return a[0]
}

// Include submission and synchronization overhead in the active interval.
// Keep some margin for a slice crossing the sampling boundary.
func cudaRest(active time.Duration) time.Duration { return active * 85 / 10 }

func (g *cudaGuard) readBatch(batch [][]int) (out [][]float32) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.ctx == 0 || len(batch) < 1 || len(batch) > cudaBatch {
		return nil
	}
	// Pace the next launch from the last synchronous copy, across
	// requests. Driver and host overhead are included in the measured
	// interval. This is a duty-cycle target, not a hardware limit.
	time.Sleep(time.Until(g.ready))
	started := time.Now()
	defer func() { g.ready = time.Now().Add(cudaRest(time.Since(started))) }()
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	defer func() {
		if recover() != nil {
			g.destroy()
			out = nil
		}
	}()
	g.call("cuCtxPushCurrent_v2", g.ctx)
	defer g.pop()
	n := 0
	g.batch = len(batch)
	inputs := make([]int, len(batch)*(maxPos+1))
	for i, ids := range batch {
		if len(ids) < 1 || len(ids) > maxPos {
			return nil
		}
		for _, id := range ids {
			if id < 0 || id >= vocabSize {
				return nil
			}
		}
		n = max(n, len(ids))
		at := i * (maxPos + 1)
		inputs[at] = len(ids)
		copy(inputs[at+1:], ids)
	}
	g.call("cuMemcpyHtoD_v2", g.ids, uintptr(unsafe.Pointer(&inputs[0])), uintptr(len(inputs)*8))
	runtime.KeepAlive(inputs)
	g.call("cuMemsetD8_v2", g.limits, 0, rangeBytes)
	g.launch("embed", n, 128, g.ids, g.word, g.wordZ, g.wordScale, g.types, g.pos, g.posIDs, g.x)
	g.launch("normalize", (n+3)/4, 128, g.x, 0, 0, g.embW, g.embB, g.limits)
	x := g.x
	limits := g.limits
	// Short inputs need fewer fences. Every window still runs all layers.
	step := 2
	if n*len(batch) <= 2048 {
		step = 3
	}
	if n*len(batch) <= 1024 {
		step = 6
	}
	if n*len(batch) <= 512 {
		step = layers
	}
	for index, l := range g.layer {
		g.project(l.q, n, x, g.h, 0, 0, 0, limits)
		g.launch("layout", ((n+31)/32)*heads, 128, g.h, g.kt, g.v)
		g.launch("attention", ((n+7)/8)*heads, 32, g.h, g.kt, g.v, g.c, limits+rangeStride)
		g.project(l.a, n, g.c, g.a, x, l.w1, l.b1, limits+rangeStride)
		g.project(l.u, n, g.a, g.h, 0, 0, 0, limits+2*rangeStride)
		g.project(l.d, n, g.h, g.o, g.a, l.w2, l.b2, limits+3*rangeStride)
		limits += 4 * rangeStride
		x = g.o
		if (index+1)%step == 0 && index+1 < len(g.layer) {
			g.call("cuCtxSynchronize")
			time.Sleep(cudaRest(time.Since(started)))
			started = time.Now()
		}
	}
	g.project(g.cls, n, x, g.h, 0, 0, 0, limits)
	host := make([]float32, ((len(batch)-1)*maxPos+len(batch[len(batch)-1]))*32)
	g.call("cuMemcpyDtoH_v2", uintptr(unsafe.Pointer(&host[0])), g.h, uintptr(len(host)*4))
	out = make([][]float32, len(batch))
	for j, ids := range batch {
		data := host[j*maxPos*32:]
		scores := data[:0]
		for i := range ids {
			scores = append(scores, data[i*32:i*32+g.net.labels]...)
		}
		for _, v := range scores {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				panic("non-finite CUDA classifier output")
			}
		}
		out[j] = scores[:len(scores):len(scores)]
	}
	return out
}
