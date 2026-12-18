package gateway

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/tidwall/gjson"

	"github.com/yetone/magpie/internal/provider"
)

func TestXingchiOnlyEarlierInlineImages(t *testing.T) {
	t.Setenv("MAGPIE_XINGCHI_HISTORY_IMAGES", "")
	p := provider.Provider{ID: "api-2", Responses: "https://api.xingchiapi.com/v1", Socket: provider.SocketOff}
	shot := "data:image/png;base64," + shrinkShot(t, "png", 1920, 1080, 81)
	small := "data:image/png;base64," + shrinkShot(t, "png", 200, 150, 82)
	image := func(url string) string { return `{"type":"input_image","image_url":"` + url + `"}` }
	turn := func(content string) string { return `{"role":"user", "content":[` + content + `]}` }
	tool := func(url string) string {
		return `{"type":"function_call_output","call_id":"fc","output":[` + image(url) + `]}`
	}
	keep := image(small) + `,{"type":"input_image","detail":"original","image_url":"` + shot + `"},` + image("https://images.example/img.png") + `,` + image("data:image/png;base64,"+strings.Repeat("!", 380000))
	suffix := `,` + turn(image(shot)+`,{"type":"input_text", "text":"check this"}`) + `,` + tool(shot) + `],"stream":true }`
	body := []byte(`{ "input":[` + turn(image(shot)+`,`+keep) + `,` + tool(shot) + suffix)
	saved := bytes.Clone(body)
	got := imagesShrunk(p, provider.Responses, body)
	if len(got) >= len(body) || !json.Valid(got) {
		t.Fatalf("history did not shrink to valid JSON, %d -> %d", len(body), len(got))
	}
	a := gjson.GetBytes(got, "input.0.content.0.image_url").String()
	b := gjson.GetBytes(got, "input.1.output.0.image_url").String()
	if a == shot || a != b || len(a) >= len(shot)/2 {
		t.Fatalf("old message and tool image lengths %d, %d, original %d", len(a), len(b), len(shot))
	}
	meta, data, ok := strings.Cut(a, ";base64,")
	if !ok {
		t.Fatal("missing data URL")
	}
	cfg, format := shrinkSeen(t, data)
	if meta != "data:image/"+format || cfg.Width != 1600 || cfg.Height != 900 {
		t.Fatalf("wrong MIME or size %s %s %dx%d", meta, format, cfg.Width, cfg.Height)
	}
	if restored := strings.ReplaceAll(string(got), a, shot); restored != string(saved) || !bytes.Equal(saved, body) {
		t.Fatal("changed the input buffer or unrelated bytes")
	}
	if !bytes.HasSuffix(got, []byte(suffix)) || !bytes.Contains(got, []byte(keep)) {
		t.Fatal("changed the current user turn, its tool results, or protected content")
	}
	if again := imagesShrunk(p, provider.Responses, body); !bytes.Equal(again, got) {
		t.Fatal("identical history sent differently")
	}
	t.Logf("two copies: %d -> %d bytes each, complete body %d -> %d", len(shot), len(a), len(body), len(got))
}

func TestXingchiHistoryScope(t *testing.T) {
	t.Setenv("MAGPIE_XINGCHI_HISTORY_IMAGES", "")
	shot := "data:image/jpeg;base64," + shrinkShot(t, "jpeg", 1600, 900, 84)
	part := `{"type":"input_image","image_url":"` + shot + `","detail":"high"}`
	user := `{"type":"message","role":"user","content":[` + part + `]}`
	body := []byte(`{"input":[` + user + `,{"role":"user","content":"next"}]}`)
	p := provider.Provider{ID: "api-2", Responses: "https://api.xingchiapi.com/", Socket: provider.SocketOff}
	unchanged := func(p provider.Provider, proto provider.Protocol, raw []byte) {
		t.Helper()
		saved := bytes.Clone(raw)
		if got := imagesShrunk(p, proto, raw); !bytes.Equal(got, saved) || !bytes.Equal(raw, saved) {
			t.Fatalf("out-of-scope request changed for %q, %q", p.Responses, proto)
		}
	}
	for _, url := range []string{"https://api.xingchiapi.com.invalid/v1", "https://other.invalid/v1", "plugin://xingchi/v1", "https://api.xingchiapi.com/v2", ""} {
		q := p
		q.Responses = url
		unchanged(q, provider.Responses, body)
	}
	unchanged(p, provider.Chat, body)
	unchanged(p, provider.Responses, []byte(`{"input":[`+user+`]}`))
	unchanged(p, provider.Responses, []byte(`{"input":[{"type":"function_call_output","output":[`+part+`]}]}`))
	compact, _ := json.Marshal(codexCompactPrompt)
	unchanged(p, provider.Responses, []byte(`{"input":[`+user+`,{"role":"user","content":`+string(compact)+`}]}`))
	if got := imagesShrunk(p, provider.Responses, body); len(got) >= len(body) {
		t.Fatal("large historical JPEG still sent in full")
	}
	t.Setenv("MAGPIE_XINGCHI_HISTORY_IMAGES", "off")
	unchanged(p, provider.Responses, body)
	p.ImageSide = 512
	got := imagesShrunk(p, provider.Responses, []byte(`{"input":[`+user+`]}`))
	_, data, _ := strings.Cut(gjson.GetBytes(got, "input.0.content.0.image_url").String(), ";base64,")
	if cfg, _ := shrinkSeen(t, data); cfg.Width != 512 {
		t.Fatal("user-specified size lost precedence")
	}
}

// A working socket must keep the original prefix so its next turn can be a delta.
func TestXingchiSocketDeltaAndHTTPBackoff(t *testing.T) {
	socketOn(t)
	t.Setenv("MAGPIE_XINGCHI_HISTORY_IMAGES", "")
	const host = "api.xingchiapi.com"
	f := &fakeSocketBackend{keep: true, whole: true}
	f.frames = keptReply(f)
	asked := httpsAt(t, f, "relay", host, provider.SocketAuto)
	img := "data:image/png;base64," + shrinkShot(t, "png", 780, 500, 14)
	old := `{"type":"message","role":"user","content":[{"type":"input_image","image_url":"` + img + `"}]}`
	first := keptTurn("pic-conv", "relay/m1", old)
	next := keptTurn("pic-conv", "relay/m1", old, asstPong, userAgain)
	relayPost(t, first)
	relayPost(t, next)
	if posts, sockets := f.counts(); posts != 0 || sockets != 2 || asked.Load() != 1 {
		t.Fatalf("HTTP %d, socket %d, handshakes %d", posts, sockets, asked.Load())
	}
	second := gjson.ParseBytes(f.turn(1).msg)
	if second.Get("previous_response_id").String() != "resp-1" || len(second.Get("input").Array()) != 1 || strings.Contains(second.Raw, img) {
		t.Errorf("working WebSocket sent history again (%d bytes)", len(second.Raw))
	}
	p := provider.Provider{ID: "relay", Responses: "https://" + host + "/v1", Socket: provider.SocketAuto}
	shunCodexSocket(host, "test fallback", codexSocketShun)
	if got := imagesShrunk(p, provider.Responses, []byte(next)); len(got) >= len(next) {
		t.Error("HTTP after backoff did not shrink history")
	}
	p.Socket = provider.SocketOn
	if got := imagesShrunk(p, provider.Responses, []byte(next)); string(got) != next {
		t.Error("explicit WebSocket lost original history")
	}
}

func TestXingchiDefaultFirstTurnSentOnce(t *testing.T) {
	socketOn(t)
	f := &fakeSocketBackend{whole: true, frames: func(socketTurn) []string { return nil }}
	asked := httpsAt(t, f, "relay", "api.xingchiapi.com", "")
	relayPost(t, relayPing)
	if posts, sockets := f.counts(); posts != 1 || sockets != 0 || asked.Load() != 0 {
		t.Fatalf("first request sent %d HTTP, %d socket turns on %d handshakes", posts, sockets, asked.Load())
	}
}

func BenchmarkXingchiHistoryWarm(b *testing.B) {
	p := provider.Provider{ID: "api-2", Responses: "https://api.xingchiapi.com/v1", Socket: provider.SocketOff}
	body := imageConversation(provider.Responses, "m", 4)
	first := imagesShrunk(p, provider.Responses, body)
	if len(first) >= len(body) {
		b.Fatal("no compression")
	}
	b.SetBytes(int64(len(body)))
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if !bytes.Equal(imagesShrunk(p, provider.Responses, body), first) {
			b.Fatal("changed history")
		}
	}
}
