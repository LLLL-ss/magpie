package netproxy

import (
	"net/http/httptrace"
	"sync/atomic"
	"testing"
)

// A reused HTTP/2 stream goes through calmAlt without the TLS dialer's GetConn.
func TestCalmReportsEveryRequestOnce(t *testing.T) {
	up, _ := slowH2(t, 0)
	tr := calmTransport(t)
	var first string
	for i := 0; i < 4; i++ {
		var got, get, wrote atomic.Int32
		var reused atomic.Bool
		ctx := httptrace.WithClientTrace(t.Context(), &httptrace.ClientTrace{
			GetConn: func(string) { get.Add(1) },
			GotConn: func(c httptrace.GotConnInfo) {
				if get.Load() != 1 {
					t.Errorf("GotConn before GetConn (count %d)", get.Load())
				}
				got.Add(1)
				reused.Store(c.Reused)
			},
			WroteRequest: func(httptrace.WroteRequestInfo) { wrote.Add(1) },
		})
		proto, conn, err := calmAskOn(tr, ctx, up.URL)
		if i == 0 {
			first = conn
		}
		if err != nil || proto != "HTTP/2.0" || conn == "" || conn != first || get.Load() != 1 || got.Load() != 1 || wrote.Load() != 1 || reused.Load() != (i > 0) {
			t.Fatalf("turn %d on %q: %s, get %d, got %d, wrote %d, reused %v: %v", i, conn, proto, get.Load(), got.Load(), wrote.Load(), reused.Load(), err)
		}
	}
}
