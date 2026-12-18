package gateway

import (
	"github.com/yetone/magpie/internal/provider"
	"strings"
	"testing"
)

func TestNamedProviderMatchesCatalogFirst(t *testing.T) {
	setup(t, provider.Chat, &fake{})
	p := provider.Provider{ID: "named", Name: "Named Test", Key: "k", Chat: "http://127.0.0.1:1/v1", Models: []string{"sample", "org/model"}}
	for _, off := range []bool{false, true, false} {
		p.Off = off
		if err := provider.Save(p); err != nil {
			t.Fatal(err)
		}
		names := namesInCatalog()
		for _, id := range []string{"named/other", "named/sample", "named/sample[1m]", "NAMED/other", "Named Test/other", "named/org/model", "org/model", "other/not-here"} {
			base := strings.TrimSuffix(id, "[1m]")
			pid, _, _ := strings.Cut(base, "/")
			v, e := provider.Find(pid)
			want := !names[base] && !(e == nil && v.On())
			if unserved(id) != want {
				t.Fatalf("%s off=%v: want unserved=%v", id, off, want)
			}
		}
	}
}
