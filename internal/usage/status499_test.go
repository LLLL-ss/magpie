package usage

import (
	"encoding/json"
	"testing"
	"time"
)

// A hidden title may be canceled even when the foreground request succeeds.
// Page totals include turns outside the visible slice and split 499 by purpose.
func TestStatus499ByPurpose(t *testing.T) {
	pageHome(t)
	now := holdClock(t, time.Date(2026, 12, 15, 12, 0, 0, 0, time.Local))
	for i, r := range []Record{
		{Status: 200},
		{Kind: "thread_title", Status: StatusCanceled, ErrType: CanceledErrType},
		{Kind: "thread_title_reconsideration", Status: StatusCanceled, Error: AgentCanceled},
		{Kind: "title_generation", Status: StatusCanceled, Error: "deadline"},
		{Kind: "title", Status: StatusCanceled, ErrType: CanceledErrType},
		{Kind: "thread_description", Status: StatusCanceled, ErrType: CanceledErrType},
		{Kind: "collab_spawn", Status: StatusCanceled, Error: "deadline"},
		{Status: StatusCanceled, ErrType: CanceledErrType, Tries: 2},
		{Status: StatusCanceled, HandedOn: true},
		{Status: 502, Error: "upstream"},
	} {
		r.Time = now.Add(-time.Duration(i+1) * time.Second)
		r.Agent, r.Provider, r.Model = "codex", "relay", "m"
		Append(r)
	}
	for _, tc := range []struct {
		f                         Filter
		main, title, other        int
		calls, canceled, failures int
	}{
		{Filter{}, 1, 4, 2, 9, 5, 3},
		{Filter{Purpose: "unmarked"}, 1, 0, 0, 3, 1, 1},
		{Filter{Purpose: "kind:thread_title"}, 0, 4, 0, 4, 3, 1},
		{Filter{Failed: true}, 0, 1, 1, 3, 0, 3},
	} {
		page := QueryPage(Today, tc.f, 1, 1)
		for _, sum := range []Totals{page.Sum, LedgerOf(Today, tc.f).Sum} {
			data, err := json.Marshal(sum)
			if err != nil {
				t.Fatal(err)
			}
			var fields struct {
				Main  int `json:"main_499"`
				Title int `json:"title_499"`
				Other int `json:"other_499"`
			}
			if err := json.Unmarshal(data, &fields); err != nil {
				t.Fatal(err)
			}
			if sum.Calls != tc.calls || sum.Canceled != tc.canceled || sum.Errors != tc.failures ||
				fields.Main != tc.main || fields.Title != tc.title || fields.Other != tc.other {
				t.Errorf("filter %+v: %s", tc, data)
			}
		}
	}
}
