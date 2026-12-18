package guard

import (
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
	for _, line := range []string{"ＡＢＣ ABC abc ﬀoo ffoo 🐱🐶🐱🐶 𠮷野家 👩‍💻 👩‍💻", "\xfe\xff\xff foo <mask> 1  2\t3 \x00 👀 \n", "ábc ábc 123456ß ABCD № ⓐⓑⓒⓓ", strings.Repeat("e", 120)} {
		line += "\n"
		if len(line) > 510 {
			t.Fatal()
		}
		var ref []token
		for i := range 50 {
			for _, v := range tok.encode(line) {
				v.start += i * len(line)
				v.end += i * len(line)
				ref = append(ref, v)
			}
		}
		if !reflect.DeepEqual(tok.encode(strings.Repeat(line, 50)), ref) {
			t.Fatal("offsets differ for repeated words")
		}
	}
}
