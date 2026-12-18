package provider

import (
	"context"
	"net/http"
	"strings"
	"testing"
)

func TestXingchiSocketChoice(t *testing.T) {
	for _, tc := range []struct {
		base, mode   string
		socket, shun bool
	}{
		{"https://api.xingchiapi.com/v1", "", false, false},
		{"https://api.xingchiapi.com/", "", false, false},
		{"https://API.XINGCHIAPI.COM/v1/", "", false, false},
		{"https://api.xingchiapi.com/v1", SocketOff, false, false},
		{"https://api.xingchiapi.com/v1", SocketAuto, true, true},
		{"https://api.xingchiapi.com/v1", SocketOn, true, false},
		{"https://api.xingchiapi.com.invalid/v1", "", false, false},
		{"https://api.xingchiapi.com/v2", "", false, false},
		{"https://relay.example/v1", "", false, false},
	} {
		p := Provider{ID: "test", Key: "k", Responses: tc.base, Socket: tc.mode}
		r, err := http.NewRequestWithContext(p.Via(context.Background()), "POST", strings.TrimRight(tc.base, "/")+"/responses", nil)
		if err != nil {
			t.Fatal(err)
		}
		if socket, shun := SocketTurn(r); socket != tc.socket || shun != tc.shun {
			t.Errorf("%q socket=%q got %v/%v want %v/%v", tc.base, tc.mode, socket, shun, tc.socket, tc.shun)
		}
	}
}
