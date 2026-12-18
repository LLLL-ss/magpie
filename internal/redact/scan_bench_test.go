package redact

import (
	"fmt"
	"strings"
	"testing"
)

func gatewayOptions() Options {
	return Options{Secrets: true, Personal: true, Route: "bench", Kinds: map[string]bool{
		"ip": true, "userhost": true, "bucket": true,
	}}
}

// Start each iteration without the previous text in the rule cache.
func BenchmarkScanNew(b *testing.B) {
	samples := []struct{ name, text string }{
		{"source", strings.Repeat("func (s *Server) Update(ctx context.Context) error { return s.store.Save(ctx, user.Name) } // 参数校验与错误处理\n", 520)},
		{"logs", strings.Repeat("2026-06-01T08:30:14.210Z INFO user_id=4625411 status=200 ip=10.3.4.1 cache_key=payload trace=95a02c01-65c5-436f-a237-5ee24289c3c4\n", 500)},
		{"mixed", toolOutput(22, 64)},
		{"assignments", strings.Repeat("UI_PASSWORD= UI_ADDR=localhost:8080 UI_TOKEN="+"SampleValue17X\n", 120)},
		{"prose", strings.Repeat("请分析问题原因，补充测试用例，保留原有的配置选项。Please review the code and write a short report.\n", 620)},
	}
	o := gatewayOptions()
	for _, sample := range samples {
		b.Run(sample.name, func(b *testing.B) {
			b.SetBytes(int64(len(sample.text)))
			b.ReportAllocs()
			for b.Loop() {
				resetRuleMemo()
				Preview(sample.text, o)
			}
		})
	}
}

func BenchmarkGatewayMask(b *testing.B) {
	for _, protocol := range sessions {
		for _, cold := range []bool{true, false} {
			name := "history"
			if cold {
				name = "first"
			}
			b.Run(fmt.Sprintf("%s/%s", name, protocol.name), func(b *testing.B) {
				Forget()
				resetRuleMemo()
				o := gatewayOptions()
				body := protocol.body(60, 4)
				if !cold {
					MaskJSON(body, o)
				}
				b.SetBytes(int64(len(body)))
				b.ReportAllocs()
				for b.Loop() {
					if cold {
						resetRuleMemo()
						resetSent()
					}
					MaskJSON(body, o)
				}
			})
		}
	}
}
