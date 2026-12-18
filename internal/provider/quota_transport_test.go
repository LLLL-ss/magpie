package provider

import "testing"

func TestWindowsQuotaTransportWords(t *testing.T) {
	for _, s := range []string{"connectex: No connection could be made because the target machine actively refused it.", "wsarecv: An existing connection was forcibly closed by the remote host.", "connectex: 由于目标计算机积极拒绝，无法连接。", "wsarecv: 远程主机强迫关闭了一个现有的连接。"} {
		if !passing.MatchString(s) {
			t.Errorf("not transient: %s", s)
		}
	}
	for _, s := range []string{"HTTP 401 Unauthorized", "HTTP 403 Forbidden", "account closed", "login refused", "account disabled", "request rejected"} {
		if passing.MatchString(s) {
			t.Errorf("not a transport error: %s", s)
		}
	}
}
