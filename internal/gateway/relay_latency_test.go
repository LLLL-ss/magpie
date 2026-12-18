package gateway

import (
	"net/http/httptrace"
	"sync/atomic"
	"testing"
	"time"

	"github.com/coder/websocket"
	"github.com/yetone/magpie/internal/provider"
)

func TestRelayEarlyEndDoesNotRepeatWholeUpload(t *testing.T) {
	for _, tc := range []struct {
		name, mode string
		code       websocket.StatusCode
		want       int
	}{
		{"no frames", provider.SocketAuto, websocket.StatusNormalClosure, 1},
		{"relay error", provider.SocketAuto, websocket.StatusInternalError, 1},
		{"explicit on", provider.SocketOn, websocket.StatusInternalError, 3},
		{"explicit off", provider.SocketOff, websocket.StatusInternalError, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			socketOn(t)
			f := &fakeSocketBackend{whole: true, closeWith: tc.code, frames: func(socketTurn) []string { return nil }}
			up, asked := relaySocket(t, f, tc.mode)
			for range 3 {
				relayPost(t, relayPing)
			}
			if posts, sockets := f.counts(); posts != 3 || sockets != tc.want || int(asked.Load()) != tc.want {
				t.Fatalf("HTTP %d, WS %d, handshakes %d, want three HTTP and %d WS", posts, sockets, asked.Load(), tc.want)
			}
			if tc.want == 1 {
				host := up.Listener.Addr().String()
				codexShunMu.Lock()
				codexShun[host] = time.Now().Add(-time.Second)
				codexShunMu.Unlock()
				relayPost(t, relayPing)
				if asked.Load() != 2 {
					t.Fatal("a temporary backoff must expire")
				}
			}
		})
	}
}

func TestRelayTooBigStillTakesSmallerMessages(t *testing.T) {
	socketOn(t)
	f := &fakeSocketBackend{whole: true, closeWith: websocket.StatusMessageTooBig, frames: func(socketTurn) []string { return nil }}
	up, _ := relaySocket(t, f, provider.SocketAuto)
	relayPost(t, relayPing)
	host := up.Listener.Addr().String()
	if codexShunned(host) || !codexMessageTooBig(host, 1<<20) || codexMessageTooBig(host, 1) {
		t.Fatal("1009 must be remembered by size alone")
	}
}

func TestTraceFallbackKeepsFirstSendBoundary(t *testing.T) {
	var n netTrace
	var asking, asked, wrote atomic.Int64
	h := n.hooks(&asking, &asked, &wrote)
	h.GetConn("relay")
	h.GotConn(httptrace.GotConnInfo{})
	h.WroteRequest(httptrace.WroteRequestInfo{})
	first := asked.Load()
	// Distinguish clock ticks even on the lower-resolution Windows clock.
	time.Sleep(2 * time.Millisecond)
	h.GetConn("relay")
	h.GotConn(httptrace.GotConnInfo{Reused: true})
	h.WroteRequest(httptrace.WroteRequestInfo{})
	if first == 0 || asked.Load() != first || n.last.getConn.Before(n.first) || n.asks != 2 {
		t.Fatalf("fallback changed start from %d to %d (asks %d)", first, asked.Load(), n.asks)
	}
}

func TestTraceGotWithoutGetStillMeasuresUpload(t *testing.T) {
	var n netTrace
	var asking, asked, wrote atomic.Int64
	began := time.Now()
	h := n.hooks(&asking, &asked, &wrote)
	h.GotConn(httptrace.GotConnInfo{Reused: true})
	h.WroteRequest(httptrace.WroteRequestInfo{})
	net := n.timing(began, 0)
	if asked.Load() < began.UnixNano() || asked.Load() > wrote.Load() || net == nil || net.Asks != 1 || !net.Reused {
		t.Fatalf("missing send boundary %d, net %+v", asked.Load(), net)
	}
}
