package tui

import (
	"os/exec"
	"strings"
	"testing"
	"time"

	tea "charm.land/bubbletea/v2"
	"github.com/oscar1223/kiwi/internal/llm/llmtest"
	"github.com/oscar1223/kiwi/internal/permission"
)

// Every message that travels through Events has to re-arm the listener. One
// that does not leaves the UI deaf: the turn finishes, and nothing arrives to
// say so.
func TestCheckpointAndReviewMessagesKeepListening(t *testing.T) {
	cases := map[string]tea.Msg{
		"checkpoint taken":       checkpointTakenMsg{gen: 1, mark: turnMark{ID: "a"}},
		"stale checkpoint taken": checkpointTakenMsg{gen: 0, mark: turnMark{ID: "a"}},
		"checkpoint restored":    checkpointRestoredMsg{undo: true},
		"review requested":       reviewRequestMsg{display: "/review", sent: "review"},
	}
	for name, msg := range cases {
		t.Run(name, func(t *testing.T) {
			m, _ := newTestModel(t, permission.ModeWork)
			m.opts.Agent.Provider = &llmtest.Fake{Steps: []llmtest.Step{{Text: "ok"}}}
			m.gen = 1
			m.marks = []turnMark{{ID: "first"}}

			// Queued first, so it is what the listener picks up whatever else
			// the message sets in motion.
			m.events.ch <- systemMsg{"sentinel"}
			_, cmd := m.Update(msg)

			got := make(chan struct{}, 1)
			lookForSentinel(cmd, got)
			select {
			case <-got:
			case <-time.After(2 * time.Second):
				t.Fatal("nothing was listening for the next event")
			}
		})
	}
}

// lookForSentinel runs a command the way Bubble Tea would, batches included.
func lookForSentinel(cmd tea.Cmd, got chan<- struct{}) {
	if cmd == nil {
		return
	}
	go func() {
		switch msg := cmd().(type) {
		case tea.BatchMsg:
			for _, c := range msg {
				lookForSentinel(c, got)
			}
		case systemMsg:
			if msg.text == "sentinel" {
				got <- struct{}{}
			}
		}
	}()
}

// The other program tests run in a plain temp directory, where checkpoints are
// off. A git repository is where people actually use kiwi.
func TestProgramFinishesATurnInsideAGitRepository(t *testing.T) {
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git is not installed")
	}
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	dir := t.TempDir()
	if out, err := exec.Command("git", "init", "--quiet", dir).CombinedOutput(); err != nil {
		t.Fatalf("git init: %v: %s", err, out)
	}

	out, m := runProgramOpts(t, programOpts{
		steps:   []llmtest.Step{{Text: "all done"}},
		mode:    permission.ModeWork,
		workDir: dir,
		// The empty key only buys time for the snapshot's git commands.
		keys: []string{"hello", "\r", "", ""},
	})

	if len(m.marks) != 1 {
		t.Fatalf("got %d checkpoints, want 1: this test must exercise one", len(m.marks))
	}
	if !strings.Contains(out, "all done") {
		t.Errorf("the answer never reached the screen:\n%s", out)
	}
	if m.busy {
		t.Error("the turn never finished")
	}
}
