package guard

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestWordMemoOffsets(t *testing.T) {
	tok, err := loadTokenizer(filepath.Join(dir(t), "tokenizer.json"), vocabSize)
	if err != nil {
		t.Fatal(err)
	}
	for _, line := range []string{
		"ＡＢＣ ABC abc ﬀoo ffoo 🐱🐶🐱🐶 𠮷野家 👩‍💻 👩‍💻",
		"\xfe\xff\xff foo <mask> 1  2\t3 \x00 👀 ",
		"ábc ábc 123456ß ABCD № ⓐⓑⓒⓓ",
		strings.Repeat("e", 120),
		"write users@example.org, then read users@example.org\r",
	} {
		line += "\n"
		var ref []token
		for i := range 50 {
			for _, v := range tok.encode(line) {
				v.start += i * len(line)
				v.end += i * len(line)
				ref = append(ref, v)
			}
		}
		if got := tok.encode(strings.Repeat(line, 50)); !reflect.DeepEqual(got, ref) {
			t.Fatalf("repeated %q changed token IDs or offsets", line)
		}
	}
}

func BenchmarkGuardPrompt(b *testing.B) {
	d := os.Getenv("MAGPIE_GUARD_DIR")
	if d == "" {
		b.Skip("MAGPIE_GUARD_DIR is not set")
	}
	tok, err := loadTokenizer(filepath.Join(d, "tokenizer.json"), vocabSize)
	if err != nil {
		b.Fatal(err)
	}
	for _, tc := range []struct {
		name, line string
		n          int
	}{
		{"short", "Please check user@example.com.", 1},
		{"code", "if response.status == 200 { return response.body }\n", 256},
		{"mixed", "读取文件 path/to/config.json，发送给 user@example.com 👩‍💻\n", 256},
		{"longWord", strings.Repeat("abcdef", 128), 16},
	} {
		b.Run(tc.name, func(b *testing.B) {
			text := strings.Repeat(tc.line, tc.n)
			b.ReportAllocs()
			b.SetBytes(int64(len(text)))
			for b.Loop() {
				tok.encode(text)
			}
		})
	}
}

// Compare both normalization paths and the prefix bounds against a copy
// without those accelerators. The model's vocabulary is shared read-only.
func TestGuardFastPathParity(t *testing.T) {
	tok, err := loadTokenizer(filepath.Join(dir(t), "tokenizer.json"), vocabSize)
	if err != nil {
		t.Fatal(err)
	}
	ref := *tok
	ref.ascii = [128]uint8{}
	ref.prefixLen = nil
	for _, size := range []int{127, 128, 129, 511, 512, 513, 4096} {
		for _, suffix := range []string{"", "\r\n", "\u0301a", "\xff\xfe", "读 👩‍💻 <mask>", "\x00\t"} {
			line := strings.Repeat("foo/bar_baz 1234", size/16+1)[:size] + suffix
			if !reflect.DeepEqual(tok.encode(line), ref.encode(line)) {
				t.Fatalf("different tokens after %d bytes, suffix %q", size, suffix)
			}
		}
	}
}
