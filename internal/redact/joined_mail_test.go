package redact

import (
	"fmt"
	"strings"
	"testing"
)

func TestJoinedMailMatrix(t *testing.T) {
	locals := []string{"ann", "li.wei", "qa+stage", "data_01", "user-23", "ops", "report", "dev.user42"}
	hosts := []string{"samplebox.org", "workmail.com", "service.net", "studio.dev", "cloud.co.uk", "demo.io", "corp.local", "build.internal"}
	tails := []string{"", "DONE", "CASEAEND", "OK", "ERROR", "RETURN"}
	wrappers := []string{"%s", "联系%s。", "<%s>", "mail: %s, next", "[%s]", "(%s)", "%s\n", "中文：%s！"}
	for _, user := range locals {
		for _, domain := range hosts {
			for _, tail := range tails {
				for j, wrap := range wrappers {
					addr := user + "@" + domain
					in := fmt.Sprintf(wrap, addr+tail)
					t.Run(fmt.Sprintf("%s-%s-%s-%d", user, domain, tail, j), func(t *testing.T) {
						out, n := Mask(in, Options{Personal: true})
						if Restore(out, false) != in {
							t.Fatalf("restore mismatch: %q", out)
						}
						if n != 1 || strings.Contains(out, "@") || !strings.Contains(out, "{{EMAIL_") || !strings.Contains(out, "}}"+tail) {
							t.Fatalf("masked %d: %q", n, out)
						}
					})
				}
			}
		}
	}
}
func TestJoinedMailControls(t *testing.T) {
	for _, s := range []string{"git@github.comDONE", "x@pytest.fixture", "repo@AGENTS.md", "usr@example.orgDONE", "me@corp.invalidOK", "noreply@workmail.orgDONE", "icon@2x.png", "puts@got.plt", "git@workmail.com", "me@workmail.orgdone", "alice@workmail.orgX", "jo@workmail.comOK.foo_1", "obj@functools.cache", "ops@workmail.comAB123"} {
		if out, n := Mask(s, Options{Personal: true}); n != 0 || out != s {
			t.Errorf("%q -> %q", s, out)
		}
	}
	for _, s := range []string{"user@workmail.COM", "user@workmail.cOM", "user@workmail.orgDONE"} {
		if out, n := Mask(s, Options{}); n != 0 || out != s {
			t.Errorf("off %s", out)
		}
	}
}
