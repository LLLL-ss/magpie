package redact

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/base32"
	"encoding/json"
	"slices"
	"strings"
	"testing"
)

// Judge the entire replacement, including its boundaries and the original bytes on restore.
func TestScanBoundaries(t *testing.T) {
	const value = "Qxa782Xv2t79"
	cases := []struct{ name, before, value, after, kind string }{
		{"mixed", "pAsSwOrD = ", value, "\n", "SECRET"},
		{"token", "access_toKeN: '", value, "'", "SECRET"},
		{"header", "aUthOrIzAtIon: ", "Bearer " + value, "\r\n", "SECRET"},
		{"cookie", "CoOkIe: ", "sid=" + value, "\n", "SECRET"},
		{"bare key", "kEy: ", value + "Xt49X", "", "SECRET"},
		{"sentence", "My database password is ", value, ", please rotate it.", "SECRET"},
		{"quoted", "the password is \"", value, "\".", "SECRET"},
		{"google shape", "const k = '", "AIza" + strings.Repeat("1A", 18) + "x", "';", "API_KEY"},
		{"long header", "X-Auth-Key: ", strings.Repeat("X3w2", 62), "\n", "SECRET"},
		{"long cjk", "密钥是 ", strings.Repeat("K2a_", 55), "。", "SECRET"},
		{"cn", "请致电 ", "138 4567 8123", "，谢谢。", "PHONE"},
		{"cn dash", "手机号码：", "159-6789-2134", "。", "PHONE"},
		{"cn intl", "mobile: ", "+86 156 1234 5678", ";", "PHONE"},
		{"us", "call ", "(415) 555-0173", " today", "PHONE"},
		{"us intl", "office ", "+1 415-555-0123", "\n", "PHONE"},
		{"jp", "電話 ", "+81 90-1234-5678", "。", "PHONE"},
		{"uk", "mobile ", "+44 7700 900123", "\n", "PHONE"},
		{"email domain", "cc ", "test.person" + "@notexample.org", ".", "EMAIL"},
		{"hostname", "Hostname: ", "server-notexample.com", "\n", "HOSTNAME"},
		{"ipv4", "client_ip=", "45.33.32.156", ":8443", "IP"},
		{"ipv4 query", "?ip=", "45.33.32.159", "&page=2", "IP"},
		{"ipv6", "connect [", "2607:f8b0:4005:805::200e", "]:443", "IP"},
		{"leap", "生日：", "2000-02-29", "。", "BIRTHDAY"},
		{"prose password", "password is ", value, ".", "SECRET"},
	}
	defer Forget()
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			Forget()
			raw := c.before + c.value + c.after
			var hits []Hit
			o := gatewayOptions()
			o.Seen = func(h Hit) { hits = append(hits, h) }
			out, n := Mask(raw, o)
			if n != 1 || len(hits) != 1 || hits[0].Kind != c.kind || out != c.before+hits[0].Placeholder+c.after || strings.Contains(out, c.value) {
				t.Errorf("wanted one complete %s, got %d replacements in %q", c.kind, n, out)
			}
			if back := Restore(out, false); back != raw {
				t.Errorf("restore changed %q", back)
			}
		})
	}
}

func TestScanKeepsOrdinaryData(t *testing.T) {
	Forget()
	defer Forget()
	for _, s := range []string{
		"用户名说明",
		"order_id=138-4567-8123",
		"订单号 138 4567 8123",
		"trace 138-4567-8123",
		"v1.138-4567-8123",
		"138 4567 8123 bytes",
		"pid=138 4567 8123",
		"receipt 142 3000 8000 1122",
		"count=+1 234 567 8901 ms",
		"id=415-555-0173",
		"id=862-555-0173",
		"trace=99-415-555-0173",
		"order_id=+1 415-555-0173",
		"(123) 456-7890",
		"stamp=2026-12-01T19:52:32",
		"version=45.33.32.156",
		"module==45.33.32.156",
		"ip=10.20.30.40",
		"dns=8.8.8.8",
		"source=192.0.2.21",
		"DOB: 2023-02-29",
		"birthday: 2022-04-31",
		"生日：1900年2月29日",
		"sample" + "@sub.example.net",
		"test" + "@example.org",
		"icon@2x.png",
		"hostname: docs.example.org",
		"the password is optional",
		"password is base64Encode(data)",
		"password is process.env.USER2",
		"password is 2026-07-01",
		"password is reset_token_v2",
		"sort_key=SampleValue17265980",
		"aPi_KeY: getKeyFromEnv2()",
		"src/access_token.go:L1000-L1200",
		"auth_token_expires_at=2026-05-18T09:25:13Z",
		"mailto:test" + "@foo.example.com",
		"max_tokens = 12345678",
	} {
		if out := Preview(s, gatewayOptions()); out != s {
			t.Errorf("%q changed to %q", s, out)
		}
	}
}

func TestScanNestedAndOff(t *testing.T) {
	Forget()
	defer Forget()
	raw := "{\"input\":[{\"type\":\"function_call\",\"call_id\":\"fn_49280\",\"arguments\":\"{\\\"pAsSwOrD\\\":\\\"Yz97164TqX98\\\",\\\"phone\\\":\\\"+86 156 1234 5678\\\",\\\"order_id\\\":\\\"138-4567-8123\\\"}\"}]}"
	for _, o := range []Options{{}, {Secrets: true}, {Personal: true}, gatewayOptions()} {
		out, _ := MaskJSON([]byte(raw), o)
		if !json.Valid(out) || strings.Contains(string(out), "Yz97164TqX98") == o.Secrets || strings.Contains(string(out), "+86 156 1234 5678") == o.Personal || !strings.Contains(string(out), "138-4567-8123") || !strings.Contains(string(out), "fn_49280") {
			t.Errorf("secrets %t personal %t: %s", o.Secrets, o.Personal, out)
		}
		if string(RestoreJSON(out)) != raw {
			t.Error("nested argument could not be restored")
		}
	}
}

func TestScanModelContext(t *testing.T) {
	Forget()
	defer Forget()
	digest := strings.Repeat("a2b5c", 8)
	model := &fakeModel{values: map[string]string{"23 " + digest: "secret"}}
	opts := Options{Secrets: true, Personal: true, Model: model.find}
	for _, text := range []string{"revision 23 " + digest, "助理程序已经更新", "助理工作安排"} {
		if out := Preview(text, opts); out != text {
			t.Errorf("unexpected replacement in %q", text)
		}
	}
	if out := Preview("the password is 23 "+digest, opts); strings.Contains(out, digest) {
		t.Error("a numbered secret following a password cue must be masked")
	}
	if out := Preview("请联系她的助理李娜。", opts); strings.Contains(out, "李娜") {
		t.Error("missed the name after a role")
	}
}

func TestTagCompatibility(t *testing.T) {
	for _, kind := range []string{"PERSON", "SECRET", "PHONE"} {
		for _, value := range []string{"李小雨", "token #27", strings.Repeat("abc09", 4096)} {
			h := hmac.New(sha256.New, key())
			h.Write([]byte(kind + "\x00" + value))
			want := "{{" + kind + "_" + strings.ToLower(base32.StdEncoding.EncodeToString(h.Sum(nil))[:8]) + "}}"
			if tag(kind, value) != want {
				t.Fatal("placeholder differs from previous format")
			}
		}
	}
}

// The fast paths may discard noise. Each accepted capture must be identical
// to applying the same expression to the entire text with the same checks.
func TestCandidateSpansMatchFullScan(t *testing.T) {
	texts := []string{
		"SECRET=AUTH_TOKEN= Abc987654xYz",
		"SERVER_KEY=SERVER_KEY=\"Db8fCE16gHY2qNp\"",
		"call (415) 555-0187 today",
		"UI_PASSWORD= UI_TOKEN=SampleValue174Z DB_PASS=SampleValue17X",
		`{\"key\":\"SampleValue123456789\",\"PiPi_token\":\"TestNotReal38x\"}`,
		"KEY=Something2719 UI_PASSWORD= UI_KEY=TestSample99210\nPASSword: ExampleMimic238\n",
		"Authorization: Bearer TestNotReal38x\nCookie: mock=SampleValue19X\r\n",
		"ssh -i ~/key foo42@devbox987.net\nfoo42@devbox987.net:~$ ls\n",
		"user: skw123\nHostName: devbox987.net\n    User foobar\n",
		"john.doe" + "@mailhost.net ftp://app:SampleA012@devbox987.net:29",
		"s3://docs-test-451/path abfss://docs2026@unitstorage.dfs.core.windows.net/path",
		"((415) 555-0173) / +86 156 1234 5678 / 13800138000 / +81 90-1234-5678",
		"110101199003074514 4111 1111 1111 1111 234-56-7812 00-1A-2b-3C-4d-5E",
		"client_ip=45.33.32.156:8080 [2607:f8b0:4005:805::200e]:5432",
		"clientSecret=Z3" + strings.Repeat("u5", 2048) + "\tTOKEN=SampleValue97",
	}
	captures := func(r rule, s string, matches [][]int) [][2]int {
		var got [][2]int
		for _, m := range matches {
			lo := 0
			if len(m) > 2 {
				lo = 2
			}
			for i := lo; i < len(m); i += 2 {
				a, b := m[i], m[i+1]
				if a < 0 {
					continue
				}
				check := r.ok
				if len(r.groups) > 0 {
					check = r.groupOK[i/2-1]
				}
				if r.takes(s, a, b, check) {
					got = append(got, [2]int{a, b})
				}
				if len(r.groups) == 0 {
					break
				}
			}
		}
		return got
	}
	for i, r := range rules {
		if r.near == nil {
			continue
		}
		for _, part := range texts {
			for _, noise := range []string{"", "  ", "x.42.0: ", "日志：", "\n\t", "id-", "x@x@x ", "= "} {
				s := noise + part + noise + "\n" + part
				want := captures(r, s, r.findAll(s))
				lower := lowerASCII(s)
				var got [][2]int
				if (len(r.markers) == 0 || containsAny(s, r.markers)) && (r.may == nil || r.may(s)) &&
					(len(r.fold) == 0 || containsAny(lower, r.fold)) {
					got = captures(r, s, r.matches(s, lower))
				}
				if !slices.Equal(want, got) {
					t.Errorf("rule %d %s: got %v, full scan %v on %.88q", i, r.kind, got, want, s)
				}
			}
		}
	}
}
