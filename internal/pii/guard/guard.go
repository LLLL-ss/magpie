// Package guard runs AstrLink Guard (QuantumNous/astrlink-guard,
// Apache-2.0), a token classifier for secrets and personal data in Chinese
// and English text: its int8 ONNX model (37 MB) read by onnx.go and run
// by bert.go on the CPU in Go, on an Apple silicon Mac by CoreML
// (coreml.go), or on Windows or Linux with an Intel NPU by Level Zero
// (npu.go), or on Windows sm_120 via the CUDA driver. Its tokenizer
// is in tokenizer.go. Nothing is started.
package guard

import (
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"runtime"
	"sort"
	"sync"
	"sync/atomic"

	"github.com/yetone/magpie/internal/pii/guard/coreml"
	"github.com/yetone/magpie/internal/pii/guard/levelzero"
)

// labels are the model's BIO tags, by output index (its labels.json).
var labels = []string{"O",
	"B-email", "I-email", "B-phone", "I-phone", "B-account", "I-account",
	"B-payment_card", "I-payment_card", "B-ip_address", "I-ip_address",
	"B-url", "I-url", "B-common_secret", "I-common_secret",
	"B-private_address", "I-private_address", "B-private_date", "I-private_date",
	"B-private_person", "I-private_person"}

// Files are the model's files Load reads, in its folder.
var Files = []string{"model_int8.onnx", "model_int8.onnx_data", "tokenizer.json"}

// The optional Windows accelerator returns nil on driver failure. The same
// model, threshold and tokenizer are used when falling back to the CPU.
type cudaEngine interface {
	read([]int) []float32
	readBatch([][]int) [][]float32
	active() bool
	close()
}

var openCUDA func(*net) (cudaEngine, error)

// Model is the model, loaded.
type Model struct {
	gpu    cudaEngine
	gpuErr error
	tok    *tokenizer
	net    *net
	ml     *coreml.Model // nil where CoreML isn't, or couldn't be made
	// MLErr is why CoreML isn't used, on a Mac.
	MLErr error
	// mlFail is why CoreML's last read failed and bert.go read the window
	// instead; nil once one doesn't.
	mlFail atomic.Pointer[string]
	npu    *levelzero.Model // nil where no Intel NPU is, or it couldn't be opened
	hasNPU bool
	// NPUErr is why the Intel NPU isn't used, where one is present.
	NPUErr  error
	npuFail atomic.Pointer[string]
}

// HasNPU reports whether this computer has an Intel NPU the model tried to use.
func (m *Model) HasNPU() bool { return m.hasNPU }

// Backend is what reads the model now, as Settings › Privacy names it:
// via "CoreML" on the device its compute plan puts most of the program
// on ("Neural Engine", "GPU" or "CPU"; "" where the plan can't be read),
// via "Level Zero" on an Intel NPU, or bert.go on the CPU (via ""), and
// then why not CoreML or the NPU where one is present: it
// couldn't be made, or its last read failed. Settings said "on the CPU"
// while CoreML read every window (yyhhyyyyyy on Discord, 10-27).
func (m *Model) Backend() (via, device string, err error) {
	if m.ml != nil {
		if e := m.mlFail.Load(); e != nil {
			return "", "CPU", errors.New(*e)
		}
		return "CoreML", m.ml.Device, nil
	}
	if m.npu != nil {
		if e := m.npuFail.Load(); e != nil {
			return "", "CPU", errors.New(*e)
		}
		return "Level Zero", m.npu.Device, nil
	}
	if m.gpu != nil && m.gpu.active() {
		return "CUDA", "GPU", nil
	}
	if m.gpuErr != nil {
		return "", "CPU", m.gpuErr
	}
	if coreml.Available {
		return "", "CPU", m.MLErr
	}
	if m.hasNPU {
		return "", "CPU", m.NPUErr
	}
	return "", "CPU", nil
}

// Span is what the model found: text[Start:End], a Label of its (email,
// phone, account, payment_card, ip_address, url, common_secret,
// private_address, private_date, private_person), and the least of its
// tokens' probabilities.
type Span struct {
	Start, End int
	Label      string
	Score      float64
}

// MinScore is the publisher's default threshold, under which masking
// drops a span unless the user set another (internal/masking).
const MinScore = 0.8

// Floor is the probability under which Find drops a span: the lowest
// threshold a user can set.
const Floor = 0.5

// window is how many tokens the model reads at once, besides <s> and
// </s>; a longer text is read in windows overlapping by overlap, each
// token labelled by the window it is furthest inside.
const (
	window  = maxPos - 2
	overlap = 128
)

// Load reads the model in dir.
func Load(dir string) (*Model, error) {
	tok, err := loadTokenizer(filepath.Join(dir, "tokenizer.json"), vocabSize)
	if err != nil {
		return nil, fmt.Errorf("tokenizer: %w", err)
	}
	nt, err := loadNet(filepath.Join(dir, "model_int8.onnx"))
	if err != nil {
		return nil, fmt.Errorf("model: %w", err)
	}
	if nt.labels != len(labels) {
		return nil, fmt.Errorf("model: %d labels, not %d", nt.labels, len(labels))
	}
	m := &Model{tok: tok, net: nt}
	m.ml, m.MLErr = openCoreML(dir, nt)
	if m.ml == nil {
		m.npu, m.hasNPU, m.NPUErr = openNPU(dir, nt)
		if m.npu != nil {
			if err := m.npuAgrees(); err != nil {
				m.npu.Close()
				m.npu, m.NPUErr = nil, err
			}
		}
	}
	if m.ml == nil && m.npu == nil && openCUDA != nil {
		m.gpu, m.gpuErr = openCUDA(nt)
	}
	return m, nil
}

// Close lets go of the CoreML program or the NPU graph the model reads
// on, at once and once, after a window being read on it: one read after
// is read on the CPU. Whoever loaded the model closes it when it lets the
// model go; nothing closes it on the garbage collector's say (#9335).
func (m *Model) Close() {
	if m.gpu != nil {
		m.gpu.close()
	}
	if m.ml != nil {
		m.ml.Close()
	}
	if m.npu != nil {
		m.npu.Close()
	}
}

// logits are the network's scores for ids, from CoreML when it is there
// and the window is long enough to gain by it, else over procs goroutines
// (0: as many of cores as are free, holding them while it reads).
func (m *Model) logits(ids []int, procs int) []float32 {
	if m.ml != nil && len(ids) >= coremlMin {
		lg, err := coremlRead(m.ml, m.net, ids)
		switch {
		case err == nil:
			m.mlFail.Store(nil)
			return lg
		case !errors.Is(err, coreml.ErrClosed): // closed is let go, not failed
			e := err.Error()
			m.mlFail.Store(&e)
		}
	}
	if m.npu != nil && len(ids) >= npuMin {
		lg, err := npuRead(m.npu, m.net, ids)
		switch {
		case err == nil:
			m.npuFail.Store(nil)
			return lg
		case !errors.Is(err, levelzero.ErrClosed):
			e := err.Error()
			m.npuFail.Store(&e)
		}
	}
	if m.gpu != nil && len(ids) >= 16 {
		if lg := m.gpu.read(ids); lg != nil {
			return lg
		}
	}
	if procs == 0 { // CoreML's reader: a core of cores, and all that are free
		procs = take(Cores())
		defer give(procs)
	}
	return m.net.logits(ids, procs)
}

// Cores is how many cores the model reads on at most: half of them, and
// never more than 4. It reads beside the agents and everything else on
// the computer, and on all of them a long history unread kept every core
// busy for as long as requests came (xinvxueyuan and shensmart on Discord,
// 10-28: a 32-core Linux box spent 45 CPU seconds on each request).
func Cores() int { return max(1, min(4, runtime.GOMAXPROCS(0)/2)) }

// cores are the Cores() the model reads on, shared by every Find at once:
// a window read on the CPU holds one or more, so requests read side by
// side never take more than Cores() between them.
var cores = make(chan struct{}, Cores())

// take holds a core of cores, waiting for one, and up to want-1 more of
// those free now: how many it holds, to give back.
func take(want int) int {
	cores <- struct{}{}
	n := 1
	for n < want {
		select {
		case cores <- struct{}{}:
			n++
		default:
			return n
		}
	}
	return n
}

func give(n int) {
	for range n {
		<-cores
	}
}

const batchLimit = 8

// BatchSize returns a bounded number of independent texts the model
// can process in one pass. CPU scheduling stays one chunk at a time.
func (m *Model) BatchSize() int {
	if m.gpu != nil && m.gpu.active() {
		return batchLimit
	}
	return 1
}

// ReadSize also batches independent CPU windows on AVX-VNNI machines.
// Single-window reads retain the original core limit.
func (m *Model) ReadSize() int {
	if m.gpu != nil && m.gpu.active() {
		return 32
	}
	if m.gpu == nil && m.ml == nil && m.npu == nil && tiles != nil && len(m.net.layers[0].qkv.packed) != 0 {
		return min(32, 2*cap(batchSlots))
	}
	return m.BatchSize()
}

// Limit the independent CPU workers across concurrent batches. Never
// hold these slots while acquiring the single-read worker pool.
// A pair of extra slots on 32-thread hosts avoids a third wave for
// 33-36 window tails. Retain the CPU-only worker ceiling.
var batchSlots = make(chan struct{}, min(18, max(1, runtime.GOMAXPROCS(0)*9/16)))

func (m *Model) cpuWindows(batch [][]int) [][]float32 {
	out := make([][]float32, len(batch))
	var wg sync.WaitGroup
	var c carried
	// Start expensive windows first to avoid ending a batch on one long tail.
	order := make([]int, len(batch))
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool { return len(batch[order[i]]) > len(batch[order[j]]) })
	var next atomic.Int32
	workers := cap(batchSlots)
	if m.gpu == nil || len(batch) <= 32 {
		workers = min(workers, 16)
	}
	for range min(len(batch), workers) {
		batchSlots <- struct{}{}
		wg.Go(func() {
			defer c.catch()
			defer func() { <-batchSlots }()
			for index := int(next.Add(1)) - 1; index < len(order); index = int(next.Add(1)) - 1 {
				i := order[index]
				out[i] = m.net.logits(batch[i], 1)
			}
		})
	}
	wg.Wait()
	c.rethrow()
	return out
}

// FindBatch keeps window and text boundaries unchanged.
func (m *Model) FindBatch(texts []string) [][]Span {
	var read BatchReader
	return read.Find(m, texts)
}

// BatchReader belongs to the single worker reading one request. Exact
// token windows can recur after normalization even in distinct chunks.
// Reuse only their model outputs. Each text owns its byte offsets, overlap
// decisions and decoded spans. Nothing is saved after the request.
type BatchReader struct {
	model  *Model
	scores map[string]*prediction
	keys   []string
	next   int
}

// windowKey includes both boundary tokens. Every id is below vocabSize.
func windowKey(ids []int) string {
	var buf [2 * maxPos]byte
	for i, id := range ids {
		if uint(id) >= vocabSize {
			panic("invalid token id")
		}
		buf[2*i], buf[2*i+1] = byte(id), byte(id>>8)
	}
	return string(buf[:2*len(ids)])
}

// Find reads successive batches on the same goroutine. Clear any old
// window outputs on a model reload, including after a stop.
func (r *BatchReader) Find(m *Model, texts []string) [][]Span {
	out := make([][]Span, len(texts))
	limit := m.ReadSize()
	if m.gpu != nil && limit > 1 {
		limit = 128
	}
	if len(texts) == 0 || limit == 1 {
		for i, s := range texts {
			out[i] = m.Find(s)
		}
		return out
	}
	if r.model != m {
		*r = BatchReader{model: m, scores: make(map[string]*prediction), keys: make([]string, windowHistory)}
	}
	type plan struct {
		tokens []token
		starts []int
		scores []*prediction
	}
	plans := make([]plan, len(texts))
	var batch [][]int
	var dest []*prediction
	flush := func() {
		if len(batch) == 0 {
			return
		}
		var found [][]float32
		if m.gpu != nil {
			found = m.hybridWindows(batch)
		} else {
			found = m.cpuWindows(batch)
		}
		for i, ids := range batch {
			var lg []float32
			if len(found) == len(batch) {
				lg = found[i]
			} else {
				lg = m.logits(ids, 0)
			}
			*dest[i] = summarize(lg)
		}
		batch = batch[:0]
		dest = dest[:0]
	}
	// Only this call owns the token slices. Limit parallelism across
	// concurrent requests with the same budget as CPU inference.
	var next atomic.Int32
	var wg sync.WaitGroup
	var c carried
	workers := take(min(Cores(), len(texts)))
	for range workers {
		wg.Go(func() {
			defer c.catch()
			defer give(1)
			memo := make(map[string][]token, 128)
			for i := int(next.Add(1)) - 1; i < len(texts); i = int(next.Add(1)) - 1 {
				plans[i].tokens = m.tok.encodeWith(texts[i], memo)
			}
		})
	}
	wg.Wait()
	c.rethrow()
	for i := range texts {
		p := &plans[i]
		p.starts = windowStarts(len(p.tokens))
		p.scores = make([]*prediction, len(p.starts))
		for j, start := range p.starts {
			ids := windowIDs(p.tokens, start)
			key := windowKey(ids)
			if prior := r.scores[key]; prior != nil {
				p.scores[j] = prior
				continue
			}
			delete(r.scores, r.keys[r.next])
			r.keys[r.next] = key
			r.next = (r.next + 1) % len(r.keys)
			slot := new(prediction)
			r.scores[key] = slot
			p.scores[j] = slot
			batch = append(batch, ids)
			dest = append(dest, slot)
			if len(batch) == limit {
				flush()
			}
		}
	}
	flush()
	for i, p := range plans {
		if len(p.tokens) > 0 {
			out[i] = labelPredictions(p.tokens, p.starts, p.scores)
		}
	}
	return out
}

// Find is what the model finds in text, at Floor, each span with its score.
// A text longer than a window is read a window at a time, overlapping.
// On the CPU those windows are read at once, one a core (of Cores()): a
// window's own matmuls split over the cores leave most of each idle in
// the steps between them (a 4-core server read a long prompt for minutes).
// Finds called at once share those cores (cores): a window takes one,
// waiting while others have them all, and splits its matmuls over as many
// more as are free, up to its share of them, so a lone short text is read
// on every core and several texts at once a core each.
func (m *Model) Find(text string) []Span {
	toks := m.tok.encode(text)
	n := len(toks)
	if n == 0 {
		return nil
	}
	starts := windowStarts(n)
	lgs := make([][]float32, len(starts))
	ids := func(w int) []int { return windowIDs(toks, starts[w]) }
	if m.ml != nil || m.npu != nil || m.gpu != nil && m.gpu.active() {
		for w := range starts {
			lgs[w] = m.logits(ids(w), 0)
		}
	} else {
		at := min(Cores(), len(starts))
		var next atomic.Int32
		var wg sync.WaitGroup
		var c carried
		for range at {
			wg.Go(func() {
				defer c.catch()
				for w := int(next.Add(1)) - 1; w < len(starts); w = int(next.Add(1)) - 1 {
					func() {
						procs := take(max(1, Cores()/at))
						defer give(procs)
						lgs[w] = m.net.logits(ids(w), procs)
					}()
				}
			})
		}
		wg.Wait()
		c.rethrow()
	}
	return labelWindows(toks, starts, lgs)
}

func windowStarts(n int) []int {
	var starts []int
	for start := 0; start < n; start += window - overlap {
		starts = append(starts, start)
		if start+window >= n {
			break
		}
	}
	return starts
}
func windowIDs(toks []token, start int) []int {
	end := min(start+window, len(toks))
	ids := make([]int, 1, end-start+2)
	for _, t := range toks[start:end] {
		ids = append(ids, t.id)
	}
	return append(ids, 2)
}

// A request can revisit a token window hundreds of chunks later. Keep
// the winning tags and exact float64 probabilities, never the padded
// classifier transfer or the original text. The overwhelmingly common
// all-O window needs no probability storage.
const windowHistory = 512

type prediction struct {
	tag  []byte
	prob []float64
}

func winner(row []float32) (byte, float64) {
	best, mx := 0, row[0]
	for c, v := range row {
		if v > mx {
			best, mx = c, v
		}
	}
	if best == 0 {
		return 0, 0
	}
	var sum float64
	for _, v := range row {
		sum += math.Exp(float64(v - mx))
	}
	return byte(best), 1 / sum
}

func summarize(lg []float32) prediction {
	k := len(labels)
	n := len(lg)/k - 2
	var p prediction
	for i := range n {
		row := lg[(i+1)*k : (i+2)*k]
		tag, prob := winner(row)
		if tag == 0 {
			continue
		}
		if p.tag == nil {
			p.tag = make([]byte, n)
			p.prob = make([]float64, n)
		}
		p.tag[i], p.prob[i] = tag, prob
	}
	return p
}

func labelPredictions(toks []token, starts []int, windows []*prediction) []Span {
	return mergeWindows(toks, starts, func(w, i int) (byte, float64) {
		p := windows[w]
		if p.tag == nil {
			return 0, 0
		}
		return p.tag[i], p.prob[i]
	})
}
func labelWindows(toks []token, starts []int, lgs [][]float32) []Span {
	k := len(labels)
	return mergeWindows(toks, starts, func(w, i int) (byte, float64) {
		return winner(lgs[w][(i+1)*k : (i+2)*k])
	})
}

func mergeWindows(toks []token, starts []int, at func(int, int) (byte, float64)) []Span {
	n := len(toks)
	lab := make([]int, n)
	prob := make([]float64, n)
	margin := make([]int, n)
	for i := range margin {
		margin[i] = -1
	}

	for w, start := range starts {
		end := min(start+window, n)

		for i := 0; i < end-start; i++ {
			j := start + i
			mg := min(i, end-start-1-i)
			if mg <= margin[j] {
				continue
			}
			tag, p := at(w, i)
			margin[j], lab[j], prob[j] = mg, int(tag), p
		}
	}
	return decode(toks, lab, prob)
}

// carried is the first panic in the goroutines a read starts, panicked
// again by rethrow on the goroutine that waited for them, where Find's
// caller can recover it: a panic left on a goroutine of its own ends the
// whole process (#4553 ended magpie on Windows).
type carried struct{ p atomic.Pointer[any] }

// catch is deferred by each goroutine.
func (c *carried) catch() {
	if r := recover(); r != nil {
		c.p.CompareAndSwap(nil, &r)
	}
}

// rethrow is called once they have all ended.
func (c *carried) rethrow() {
	if p := c.p.Load(); p != nil {
		panic(*p)
	}
}

// decode reads the tokens' BIO tags (lab, by index into labels) into
// spans: a B tag, or an I tag of another kind than the span before it,
// starts one; an I tag of the same kind extends it; O ends it. A span's
// score is its least token's, and those under Floor are dropped.
// Tokens of no text (a lone "▁") neither start nor end a span.
func decode(toks []token, lab []int, prob []float64) []Span {
	var spans []Span
	cur := -1
	for j, t := range toks {
		if t.start == t.end {
			continue
		}
		tag := labels[lab[j]]
		if tag == "O" {
			cur = -1
			continue
		}
		kind := tag[2:]
		if tag[0] == 'B' || cur < 0 || spans[cur].Label != kind {
			spans = append(spans, Span{t.start, t.end, kind, prob[j]})
			cur = len(spans) - 1
			continue
		}
		spans[cur].End = t.end
		spans[cur].Score = min(spans[cur].Score, prob[j])
	}
	out := spans[:0]
	for _, s := range spans {
		if s.Score >= Floor {
			out = append(out, s)
		}
	}
	return out
}

// Sort only the inference jobs. Long windows share the same CUDA launch,
// while CPU workers can finish short tails during device cooldown.
func (m *Model) hybridWindows(batch [][]int) [][]float32 {
	if !m.gpu.active() {
		return m.cpuWindows(batch)
	}
	order := make([]int, len(batch))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(i, j int) bool { return len(batch[order[i]]) > len(batch[order[j]]) })
	jobs := make([][]int, len(order))
	for i, j := range order {
		jobs[i] = batch[j]
	}
	cut := len(jobs)
	if cut >= 2*batchLimit && tiles != nil {
		// Long tails cost more CPU time. Keep GPU launches full for
		// short tails and allow a partial final tile for dense batches.
		share := 56
		if len(jobs[len(jobs)/2]) <= 320 && len(jobs[0]) >= 480 {
			share = 50
		}
		if len(jobs) >= 64 && len(jobs[len(jobs)*3/4]) < 320 {
			share = 50
		}
		if len(jobs) < 48 && len(jobs[0]) < 500 {
			share = 59
		}
		cut = max(batchLimit, (len(jobs)*share+50)/100)
		if cut%batchLimit <= 2 {
			cut -= cut % batchLimit
		}
		cut = min(len(jobs), max(cut, len(jobs)-3*cap(batchSlots)))
	}
	out := make([][]float32, len(batch))
	var wg sync.WaitGroup
	var c carried
	if cut < len(jobs) {
		wg.Go(func() {
			defer c.catch()
			for i, lg := range m.cpuWindows(jobs[cut:]) {
				out[order[cut+i]] = lg
			}
		})
	}
	func() {
		defer wg.Wait()
		for i := 0; i < cut; i += batchLimit {
			end := min(i+batchLimit, cut)
			scores := m.gpu.readBatch(jobs[i:end])
			if len(scores) != end-i {
				scores = m.cpuWindows(jobs[i:end])
			}
			for j, lg := range scores {
				out[order[i+j]] = lg
			}
		}
	}()
	c.rethrow()
	return out
}
