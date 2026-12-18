package gateway

import (
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"
)

func TestOmniBackgroundWorker(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		l := new(codexLeads)
		request := func(id string) *http.Request {
			r := httptest.NewRequest("POST", "/v1/responses", nil)
			r.Header.Set("session_id", id)
			return r
		}
		const model = "omniai-2/gpt-6.1-sol"
		lead, worker := request("lead"), request("worker")
		l.saw(lead, "", model)
		time.Sleep(4 * time.Second)
		check := func(r *http.Request, beside bool, want time.Duration) {
			t.Helper()
			at := time.Now()
			got := l.sideOf(r, nil, beside)
			if got != model || time.Since(at) != want {
				t.Fatalf("model=%q waited %v, want %v", got, time.Since(at), want)
			}
		}
		check(worker, true, 5*time.Second)
		check(worker, true, 150*time.Millisecond)
		check(worker, false, 5*time.Second)
		check(request("other"), true, 5*time.Second)
		check(request(""), true, 5*time.Second)
		check(lead, true, 5*time.Second)
		check(lead, true, 5*time.Second)
		parent := request("worker")
		parent.Header.Set("x-codex-parent-thread-id", "lead")
		check(parent, true, 5*time.Second)
		go func() { time.Sleep(30 * time.Millisecond); l.saw(lead, "", model) }()
		check(worker, true, 30*time.Millisecond)
		time.Sleep(4 * time.Second)
		check(worker, true, 5*time.Second)
		time.Sleep(6 * time.Minute)
		check(worker, true, 5*time.Second)
	})
}

func TestOmniConnectionRetryBeforeWrite(t *testing.T) {
	var n netTrace
	var asking, asked, wrote atomic.Int64
	h := n.hooks(&asking, &asked, &wrote)
	h.GetConn("sub.omniai.cc:443")
	first := asking.Load()
	time.Sleep(3 * time.Millisecond)
	h.GetConn("sub.omniai.cc:443")
	if asked.Load() != first || asking.Load() == first || wrote.Load() != 0 {
		t.Fatal("failed connection counted as local preparation")
	}
}
