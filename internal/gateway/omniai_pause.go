package gateway

import (
	"context"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/yetone/magpie/internal/netproxy"
	"github.com/yetone/magpie/internal/provider"
)

// A 429 for outstanding requests can clear when a stream on that same
// account ends. One completion can shorten at most one already scheduled
// retry. Do not grant slots, extend a pause or change the retry budget.
type omniPauses struct {
	mu    sync.Mutex
	byKey map[string]*omniLane
}
type omniLane struct {
	free    chan struct{}
	readers int
}

func omniNative(c candidate) bool {
	return c.p.ID == "omniai-2" && c.p.Account == nil && c.p.Key != "" && strings.EqualFold(strings.TrimRight(c.p.Responses, "/"), "https://sub.omniai.cc/v1")
}

func omniSlotLimit(status int, h http.Header, body []byte) bool {
	if status != http.StatusTooManyRequests || len(body) == 0 {
		return false
	}
	for k := range h {
		k = strings.ToLower(k)
		if strings.Contains(k, "retry-after") || strings.Contains(k, "reset") {
			return false
		}
	}
	if retryAfterSaid(withCarriedWait(h, body), time.Now()) > 0 || minuteRate(body) || !busy(status, body) {
		return false
	}
	msg := strings.ToLower(string(body))
	if strings.Contains(msg, "retry after") || strings.Contains(msg, "retry in") || strings.Contains(msg, "retry_after") || strings.Contains(msg, "quota") {
		return false
	}
	return concurrentLimit(status, body) || strings.Contains(msg, "too many pending requests")
}

func (p *omniPauses) completed(c candidate) {
	if !omniNative(c) {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if l := p.byKey[c.who()]; l != nil {
		select {
		case l.free <- struct{}{}:
		default:
		}
	}
}

// The channel has no buffer. A completion before the first second, or
// when nobody is waiting, cannot give a future request permission to go.
func (p *omniPauses) watch(key string) (<-chan struct{}, func()) {
	p.mu.Lock()
	if p.byKey == nil {
		p.byKey = make(map[string]*omniLane)
	}
	l := p.byKey[key]
	if l == nil {
		l = &omniLane{free: make(chan struct{})}
		p.byKey[key] = l
	}
	l.readers++
	p.mu.Unlock()
	return l.free, func() {
		p.mu.Lock()
		l.readers--
		if l.readers == 0 {
			delete(p.byKey, key)
		}
		p.mu.Unlock()
	}
}

// For a plain provider only. No group, other key, explicit rest,
// Retry-After, per-minute limit or ordinary overload takes this path.
func (s *Server) waitOmni(ctx context.Context, c candidate, hw *holdWriter, wait time.Duration, plain bool, normal func(time.Duration, <-chan struct{}) bool) (bool, time.Duration) {
	if !plain || wait <= time.Second || !omniNative(c) || !omniSlotLimit(hw.code(), hw.header, hw.errBody()) {
		return normal(wait, nil), wait
	}
	if until, rest := restedUntil(c); rest && until.After(time.Now()) {
		return normal(wait, nil), wait
	}
	start := time.Now()
	if !normal(time.Second, nil) || ctx.Err() != nil {
		return false, time.Since(start)
	}
	wake, done := s.omni.watch(c.who())
	defer done()
	ok := normal(max(0, wait-time.Since(start)), wake)
	return ok && ctx.Err() == nil, min(wait, time.Since(start))
}

// Run the normal global proxy/LAN decision once for the configured native
// provider with catalog refresh enabled. No HTTP request is sent. The
// provider's explicit proxy or direct connection must remain untouched.
func warmOmniProxy(ctx context.Context) {
	p, err := provider.Find("omniai-2")
	if err != nil || p == nil || !omniNative(candidate{p: *p}) || !p.On() || p.ListOff || p.Proxy != "" || ctx.Err() != nil {
		return
	}
	if req, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(p.Responses, "/")+"/responses", nil); err == nil {
		_, _, _ = netproxy.ForRequest(req)
	}
}
