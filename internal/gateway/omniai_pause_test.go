package gateway

import (
	"context"
	"net/http"
	"testing"
	"time"

	"github.com/yetone/magpie/internal/provider"
)

func omniExample() candidate {
	return candidate{p: provider.Provider{ID: "omniai-2", Key: "first", Responses: "https://sub.omniai.cc/v1"}, model: "gpt-6.1-sol"}
}

func TestOmniRetryGuardrails(t *testing.T) {
	for _, tc := range []struct {
		code        int
		msg, header string
		want        bool
	}{
		{429, "Too many pending requests, please retry later", "", true},
		{429, "Account concurrency limit exceeded, please retry later", "", true},
		{429, "Too many pending requests", "Retry-After", false},
		{429, "Too many pending requests", "Retry-After-Ms", false},
		{429, "concurrency limit exceeded", "X-RateLimit-Reset", false},
		{429, "concurrency limit exceeded, retry in 8 seconds", "", false},
		{429, "too many requests", "", false},
		{429, "rate limit per minute", "", false},
		{429, "quota exceeded", "", false},
		{503, "too many pending requests", "", false},
		{403, "concurrency limit exceeded", "", false},
	} {
		h := http.Header{}
		if tc.header != "" {
			h.Set(tc.header, "12")
		}
		if got := omniSlotLimit(tc.code, h, []byte(tc.msg)); got != tc.want {
			t.Errorf("%d %s %s: %v", tc.code, tc.msg, tc.header, got)
		}
	}
	c := omniExample()
	if !omniNative(c) {
		t.Fatal("native missing")
	}
	c.p.Responses += ".invalid"
	if omniNative(c) {
		t.Fatal("wrong endpoint")
	}
}

func TestOmniRetrySingleRelease(t *testing.T) {
	var s Server
	c := omniExample()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	h := &holdWriter{status: 429}
	h.held.WriteString("Account concurrency limit exceeded, please retry later")
	ready := make(chan bool, 2)
	done := make(chan bool, 2)
	for range 2 {
		go func() {
			ok, _ := s.waitOmni(ctx, c, h, 4*time.Second, true, func(d time.Duration, wake <-chan struct{}) bool {
				if wake != nil {
					ready <- true
				}
				return pauseUntilReaddressedSlot(ctx, d, nil, wake)
			})
			done <- ok
		}()
	}
	start := time.Now()
	for range 2 {
		select {
		case <-ready:
		case <-time.After(3 * time.Second):
			t.Fatal("not waiting")
		}
	}
	other := c
	other.p.Key = "different"
	s.omni.completed(other)
	select {
	case <-done:
		t.Fatal("woke another account")
	case <-time.After(30 * time.Millisecond):
	}
	s.omni.completed(c)
	select {
	case ok := <-done:
		if !ok {
			t.Fatal("canceled")
		}
	case <-time.After(time.Second):
		t.Fatal("did not wake")
	}
	t.Logf("one released in %v of 4s", time.Since(start))
	select {
	case <-done:
		t.Fatal("two readers woke")
	case <-time.After(30 * time.Millisecond):
	}
	cancel()
	if <-done {
		t.Fatal("cancellation lost")
	}
	if len(s.omni.byKey) != 0 {
		t.Fatal("leaked watcher")
	}
}

func TestOmniPauseFloorAndExclusions(t *testing.T) {
	var s Server
	c := omniExample()
	for _, tc := range []struct {
		plain  bool
		d      time.Duration
		status int
	}{
		{true, time.Second, 429}, {false, 4 * time.Second, 429}, {true, 2 * time.Second, 502},
	} {
		h := &holdWriter{status: tc.status}
		h.held.WriteString("Too many pending requests, please retry later")
		ok, d := s.waitOmni(context.Background(), c, h, tc.d, tc.plain, func(d time.Duration, ch <-chan struct{}) bool { return ch == nil && d == tc.d })
		if !ok || d != tc.d {
			t.Fatal("unexpected change of scheduled pause")
		}
	}
}
