package guard

import (
	"os"
	"testing"
)

// Simulate losing the device after a successful batch. Already assigned
// CPU jobs and the replay must still land at the original indexes.
type lostDevice struct {
	cudaEngine
	calls int
}

func (f *lostDevice) readBatch(batch [][]int) [][]float32 {
	f.calls++
	if f.calls > 1 {
		return nil
	}
	return f.cudaEngine.readBatch(batch)
}
func TestHybridOrderAndReplay(t *testing.T) {
	m, e := Load(dir(t))
	if e != nil {
		t.Fatal(e)
	}
	defer m.Close()
	if m.gpu == nil {
		if os.Getenv("MAGPIE_VERIFY_CUDA") != "" {
			t.Fatal(m.gpuErr)
		}
		t.Skip("no GPU")
	}
	batch := make([][]int, 35)
	for i := range batch {
		batch[i] = make([]int, 3+(i*23)%121)
		for j := range batch[i] {
			batch[i][j] = (i + 81) * (j + 13) % vocabSize
		}
	}
	expected := m.cpuWindows(batch)
	for attempt := 0; attempt < 2; attempt++ {
		if attempt == 1 {
			m.gpu = &lostDevice{m.gpu, 0}
		}
		actual := m.hybridWindows(batch)
		for i := range batch {
			if !sameScores(expected[i], actual[i]) {
				t.Fatalf("attempt %d index %d", attempt, i)
			}
		}
	}
}
