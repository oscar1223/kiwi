package tui

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	keybind "charm.land/bubbles/v2/key"
	"charm.land/bubbles/v2/spinner"
	"charm.land/bubbles/v2/textarea"
	"charm.land/bubbles/v2/textinput"
	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"
	"github.com/oscar1223/kiwi/internal/agent"
	"github.com/oscar1223/kiwi/internal/checkpoint"
	"github.com/oscar1223/kiwi/internal/config"
	"github.com/oscar1223/kiwi/internal/llm"
	"github.com/oscar1223/kiwi/internal/permission"
	"github.com/oscar1223/kiwi/internal/prompt"
	"github.com/oscar1223/kiwi/internal/session"
	"github.com/oscar1223/kiwi/internal/telemetry"
	"github.com/oscar1223/kiwi/internal/tools"
)

// Options configures a TUI session.
type Options struct {
	Agent      *agent.Agent
	Broker     *permission.Broker
	WorkDir    string
	ModelLabel string
	// PromptOptions is kept so the system prompt can be rebuilt when the mode
	// changes: the model is told what it is allowed to do.
	PromptOptions prompt.Options
	// Events is the shared stream, already handed to the broker as its
	// permission.Decider.
	Events *Events
	// History seeds the conversation, e.g. from --continue or --resume.
	History []llm.Message
	// Store and SessionID persist every turn. Both nil/empty is valid — the
	// TUI then keeps history in memory only, which is what the tests below
	// use.
	Store     *session.Store
	SessionID string
	// BaseContext seeds every turn's cancellable context. It is where
	// process-wide values live — telemetry's OS-user id, in particular —
	// that a turn's own context.WithCancel must inherit to keep traces
	// attributed correctly. Nil falls back to context.Background(), which is
	// what the tests below use.
	BaseContext context.Context
	// Rebuild reconstructs the agent from current on-disk configuration —
	// model profile, MCP servers, skills — after a /model, /mcp, or /skill
	// change persists something new. Nil is valid: those commands then
	// report success without the agent actually changing underneath them,
	// which is what the tests below rely on.
	Rebuild func() (*agent.Agent, string, error)
	// Todos is the checklist the model keeps with todo_write, so ctrl+t can
	// draw the same list rather than a copy of it. Nil is valid: the list is
	// then simply not shown.
	Todos *tools.TodoList
	// NeedsOnboarding is true when Agent is nil because no model provider is
	// configured yet — the shape of a brand-new install. Init runs the
	// setup wizard instead of the normal banner in that case.
	NeedsOnboarding bool
	// Version is what this build reports, used to check for a newer release in
	// the background. Empty (or "dev") skips the check, which is what the
	// tests below rely on.
	Version string
}

// Model is the Bubble Tea model for Kiwi's terminal interface.
//
// The frame owns the alt screen: the transcript is held unwrapped (see
// transcript) and relaid out whenever the window changes, which is what makes
// a resize correct in both directions. The mouse is captured so the wheel
// always scrolls the transcript (see View).
type Model struct {
	opts   Options
	events *Events

	input   textarea.Model
	spinner spinner.Model

	width  int
	height int

	// transcript is everything printed so far, unwrapped. scroll is how many
	// rows the view is lifted off the bottom; follow keeps it pinned there
	// while output arrives, until the user scrolls up.
	transcript transcript
	scroll     int
	follow     bool

	// sel is the text being selected with the mouse, or the last selection
	// still highlighted. See selection.go.
	sel *selection

	history []llm.Message
	// sessionUsage accumulates token usage across every turn of this TUI
	// session (not the provider's own lifetime total) — "how much have I
	// spent since I opened kiwi", shown in the status line.
	sessionUsage llm.Usage

	// Turn state. gen increments on every turn so events from a cancelled
	// turn can be recognised and dropped.
	busy   bool
	gen    int
	cancel context.CancelFunc
	began  time.Time

	// tail is the incomplete line currently being streamed. Complete lines
	// are filed in the transcript as soon as they arrive.
	tail    string
	inFence bool
	spoke   bool
	// table holds the rows of a markdown table still being streamed, and
	// tablePrefix the marker its first row was printed behind. A table is
	// only laid out once it is complete (see table.go).
	table       []string
	tablePrefix string
	// thinking is set while the model is reasoning; thought holds the tail
	// of that reasoning and thoughtWords how much of it there has been.
	thinking     bool
	thought      string
	thoughtWords int

	pending *permission.Request

	// activePick/activeText hold an open command-flow prompt (from /model,
	// /config, /mcp, /skill, /memory). Mutually exclusive with each other and
	// with pending: only one modal is ever on screen.
	activePick *pickState
	activeText *textState
	// activeQuestion holds an open ask_questions prompt from the model
	// itself (see internal/tools.AskQuestionsTool). Mutually exclusive with
	// the above for the same reason.
	activeQuestion *questionState
	// flowBusy is true while a /model, /config, /mcp, /skill or /memory flow
	// is running in its own goroutine. Gates chat submission and starting a
	// second flow the same way busy gates them for a running turn.
	flowBusy bool

	// cmdSuggestIndex is the highlighted row in the "/" autocomplete list;
	// lastSlashInput is what the input held the last time it was updated, so
	// the index can be reset to 0 exactly when the filtered list changes
	// rather than on every keystroke regardless.
	cmdSuggestIndex int
	lastSlashInput  string
	// mentionIndex and lastMentionInput are the same pair for the "@" file
	// picker. See filepicker.go.
	mentionIndex     int
	lastMentionInput string

	// saveTokens serializes background persistence across turns: each
	// persistTurn call takes the single token before writing and returns it
	// after, so two turns' writes can never interleave even though neither
	// blocks the UI. See persistTurn.
	saveTokens chan struct{}

	// checkpoints snapshots the working tree before each turn that runs, and
	// is nil when that is not possible — no git, or a directory that is not a
	// repository. marks is one entry per turn taken this session, oldest
	// first; undone is what /undo has set aside for /redo. See checkpoints.go.
	checkpoints *checkpoint.Store
	marks       []turnMark
	undone      []turnMark

	// skillCmds caches the user-invocable skills as command entries. A nil
	// pointer means "not loaded"; a pointer to an empty slice means "loaded,
	// there are none" — the distinction is what stops an empty skills
	// directory from being re-read on every keystroke.
	skillCmds *[]commandSpec

	// promptHistory recalls what was sent before, with the arrow keys and
	// ctrl+r. See history.go.
	promptHistory promptHistory

	// queued holds messages typed while a turn was running; showTodos is
	// whether ctrl+t has the checklist open. See shell.go.
	queued        []string
	showTodos     bool
	showShortcuts bool

	// fileIndex caches the "@" picker's scan of the project, so filtering on
	// each keystroke does not re-walk the tree. See filepicker.go.
	fileIndex   []string
	fileIndexAt time.Time

	quitting bool
}

func New(opts Options) *Model {
	ta := textarea.New()
	ta.Placeholder = "Ask anything, or /help"
	ta.ShowLineNumbers = false
	ta.CharLimit = 0
	ta.Prompt = ""
	// The box grows with what is typed, one row per visual line, up to
	// MaxHeight (which resize keeps inside the window). Without this it stays
	// one row tall and scrolls: a wrapped or broken line pushes the one above
	// it out of sight.
	ta.DynamicHeight = true
	ta.MinHeight = 1
	ta.MaxHeight = 12
	// MaxHeight only caps how tall the box is drawn. Left at zero, the widget
	// would also refuse input past MaxHeight lines.
	ta.MaxContentHeight = 1 << 20
	ta.SetHeight(1)
	// enter sends. A newline takes a modifier, with ctrl+j as the one every
	// terminal can deliver.
	ta.KeyMap.InsertNewline = keybind.NewBinding(keybind.WithKeys("shift+enter", "alt+enter", "ctrl+j"))
	// The terminal's own cursor rather than a reverse-video block drawn into
	// the text: it blinks and takes its shape from the user's settings, and it
	// leaves no inverted cell behind to confuse a mouse selection. View is
	// what places it, since a cursor is positioned against the whole frame.
	ta.SetVirtualCursor(false)
	// The widget paints the line the cursor is on with a background of its
	// own — black on a dark terminal — which shows up as a bar behind the text
	// on any terminal whose background is not exactly that black.
	st := ta.Styles()
	st.Focused.CursorLine = lipgloss.NewStyle()
	st.Blurred.CursorLine = lipgloss.NewStyle()
	ta.SetStyles(st)
	ta.Focus()

	sp := spinner.New()
	sp.Spinner = spinner.Points
	sp.Style = lipgloss.NewStyle().Foreground(colKiwi)

	ev := opts.Events
	if ev == nil {
		ev = NewEvents()
	}
	tokens := make(chan struct{}, 1)
	tokens <- struct{}{}
	return &Model{
		opts:          opts,
		events:        ev,
		promptHistory: loadHistory(opts.WorkDir),
		input:         ta,
		spinner:       sp,
		history:       append([]llm.Message(nil), opts.History...),
		saveTokens:    tokens,
		follow:        true,
	}
}

// Transcript renders the whole session as plain rows, for reprinting once the
// alt screen has been torn down and taken the conversation with it.
func (m *Model) Transcript() string {
	rows := m.transcript.render(m.termWidth())
	if len(rows) == 0 {
		return ""
	}
	return strings.Join(rows, "\n") + "\n"
}

// LogAutoDecision forwards a policy decision to the event stream.
func (m *Model) LogAutoDecision(req *permission.Request, allowed bool) {
	m.events.LogAutoDecision(req, allowed)
}

func (m *Model) Init() tea.Cmd {
	if m.opts.NeedsOnboarding {
		// No banner: onboardingFlow opens with its own welcome and takes
		// over immediately, the same way any other flow does — just started
		// automatically instead of waiting for the user to type a command.
		m.runFlow(m.onboardingFlow)
		return tea.Batch(m.events.next(), m.input.Focus(), m.initCheckpoints())
	}
	return tea.Batch(
		m.events.next(),
		m.input.Focus(),
		m.println(banner(m.opts.ModelLabel, m.opts.WorkDir)),
		m.initCheckpoints(),
		checkUpdateCmd(m.opts.Version),
	)
}

func (m *Model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width, m.height = msg.Width, msg.Height
		m.resize()
		// A selection is held in rows of the old layout.
		m.sel = nil
		return m, nil

	case tea.KeyPressMsg:
		return m.onKey(msg)

	case tea.PasteMsg:
		return m, m.onPaste(msg)

	case tea.MouseClickMsg:
		m.onMouseClick(msg)
		return m, nil

	case tea.MouseMotionMsg:
		m.onMouseMotion(msg)
		return m, nil

	case tea.MouseReleaseMsg:
		return m, m.onMouseRelease()

	case tea.MouseWheelMsg:
		// The wheel only ever scrolls the conversation. It used to arrive as
		// bare arrows, which prompt history got to first.
		switch msg.Button {
		case tea.MouseWheelUp:
			m.scrollBy(-wheelRows)
		case tea.MouseWheelDown:
			m.scrollBy(wheelRows)
		}
		return m, nil

	case spinner.TickMsg:
		if !m.busy {
			return m, nil
		}
		var cmd tea.Cmd
		m.spinner, cmd = m.spinner.Update(msg)
		return m, cmd

	case textDeltaMsg:
		if msg.gen != m.gen {
			return m, m.events.next()
		}
		m.stopThinking()
		return m, tea.Batch(m.stream(msg.delta), m.events.next())

	case reasoningDeltaMsg:
		if msg.gen == m.gen && m.busy {
			m.think(msg.delta)
		}
		return m, m.events.next()

	case toolCallMsg:
		if msg.gen != m.gen {
			return m, m.events.next()
		}
		m.stopThinking()
		return m, tea.Batch(
			tea.Sequence(m.flushTail(), m.println(renderToolCall(msg.call))),
			m.events.next(),
		)

	case toolResultMsg:
		if msg.gen != m.gen {
			return m, m.events.next()
		}
		return m, tea.Batch(
			m.println(renderToolResult(msg.output, msg.isErr)),
			m.events.next(),
		)

	case turnDoneMsg:
		if msg.gen != m.gen {
			return m, m.events.next()
		}
		// Applied immediately and in memory: the next turn must see what just
		// happened regardless of how long persisting it to disk takes.
		m.history = append(m.history, msg.messages...)
		m.sessionUsage.InputTokens += msg.usage.InputTokens
		m.sessionUsage.OutputTokens += msg.usage.OutputTokens
		m.busy = false
		m.stopThinking()
		if m.cancel != nil {
			m.cancel()
			m.cancel = nil
		}
		return m, tea.Batch(
			tea.Sequence(m.flushTail(), m.println("")),
			m.persistTurn(msg.gen, msg.messages),
			m.events.next(),
			m.notifyDone(),
			// Anything typed while this turn was running goes now, as one
			// message. It has to come after busy is cleared, or submit would
			// queue it again.
			m.flushQueue(),
		)

	case turnErrMsg:
		if msg.gen != m.gen {
			return m, m.events.next()
		}
		// A failed turn does not send what was queued: the queue was written
		// about work that did not happen, and the user should decide rather
		// than have it forwarded onto an error.
		return m, tea.Batch(m.endTurn(msg.err), m.events.next(), m.notifyDone())

	case historyPersistedMsg:
		if msg.err != nil {
			return m, tea.Batch(
				m.println(styleWarn.Render("  (session not saved: "+msg.err.Error()+")")),
				m.events.next(),
			)
		}
		// A newer turn may already be running by the time this returns: only
		// adopt the (possibly compacted) result while it is still current,
		// never regress history that has since moved on. Skipping a stale
		// compaction is harmless — it durably landed on disk regardless, and
		// the next compaction cycle will catch up.
		if msg.gen == m.gen && msg.history != nil {
			m.history = msg.history
		}
		return m, m.events.next()

	case permissionMsg:
		// A pending request is answered before another can arrive, because
		// Update is the only consumer and it parks here until resolved.
		m.pending = msg.req
		return m, tea.Batch(m.println(renderPermissionPrompt(msg.req)), m.events.next())

	case autoDecisionMsg:
		return m, tea.Batch(m.println(renderAutoDecision(msg.req, msg.allowed)), m.events.next())

	case *pickRequest:
		m.activePick = &pickState{req: msg}
		return m, m.events.next()

	case *textRequest:
		ti := textinput.New()
		ti.SetVirtualCursor(false)
		ti.Placeholder = msg.placeholder
		ti.SetValue(msg.defaultVal)
		if msg.secret {
			ti.EchoMode = textinput.EchoPassword
		}
		ti.Focus()
		ti.SetWidth(max(20, m.width-4))
		m.activeText = &textState{req: msg, input: ti}
		return m, m.events.next()

	case *questionRequest:
		m.activeQuestion = &questionState{req: msg}
		return m, m.events.next()

	case systemMsg:
		return m, tea.Batch(m.println(bullet(styleDim.Render("·"), styleDim.Render(msg.text))), m.events.next())

	case errMsg:
		return m, tea.Batch(m.println(bullet(styleErr.Render("✗"), styleErr.Render(msg.err.Error()))), m.events.next())

	case updateAvailableMsg:
		// Arrives a moment after the banner, since the lookup runs in the
		// background. No events.next() here: this is not a turn event.
		return m, m.println(updateNotice(string(msg)))

	case printLinesMsg:
		prints := make([]tea.Cmd, 0, len(msg.lines))
		for _, l := range msg.lines {
			prints = append(prints, m.println(l))
		}
		return m, tea.Batch(tea.Sequence(prints...), m.events.next())

	case clearHistoryMsg:
		m.history = nil
		return m, tea.Batch(m.println(styleDim.Render("  memory cleared")), m.events.next())

	case historyCompactedMsg:
		m.history = msg.history
		line := sprintf("  compacted: %d messages → %d", msg.before, len(msg.history))
		return m, tea.Batch(m.println(styleDim.Render(line)), m.events.next())

	case sessionSwitchedMsg:
		m.opts.SessionID = msg.sessionID
		m.history = msg.history
		line := styleDim.Render("  switched to session " + msg.sessionID + " (" + msg.title + ")")
		return m, tea.Batch(m.println(line), m.events.next())

	case requestRebuildMsg:
		return m, tea.Batch(m.rebuildAgent(), m.events.next())

	case agentRebuiltMsg:
		m.forgetSkillCommands()
		m.opts.Agent = msg.agent
		m.opts.ModelLabel = msg.modelLabel
		return m, tea.Batch(m.println(styleDim.Render("  reloaded: "+msg.modelLabel)), m.events.next())

	case editorRequestMsg:
		if msg.err != nil {
			return m, m.println(styleErr.Render("  editor: " + msg.err.Error()))
		}
		// Trimmed here rather than only where the file is read: every editor
		// adds a trailing newline, and this is the single point where the
		// editor's text enters the model.
		m.setInput(strings.TrimRight(msg.text, "\n"))
		return m, nil

	case shellResultMsg:
		return m, m.println(renderShellResult(msg))

	case reviewRequestMsg:
		return m, tea.Batch(m.startTurn(msg.display, msg.sent, nil, nil), m.events.next())

	case checkpointReadyMsg:
		return m, m.onCheckpointReady(msg)

	case checkpointTakenMsg:
		// A checkpoint from a cancelled turn is dropped the same way its
		// output is: /undo must line up with the turns still on screen.
		if msg.gen == m.gen {
			m.marks = append(m.marks, msg.mark)
			// Any redo history belongs to a timeline that no longer exists
			// once new work lands on top of it.
			m.undone = nil
		}
		return m, m.events.next()

	case checkpointRestoredMsg:
		return m, tea.Batch(m.onCheckpointRestored(msg), m.events.next())

	case flowDoneMsg:
		m.flowBusy = false
		return m, m.events.next()
	}

	var cmd tea.Cmd
	m.input, cmd = m.input.Update(msg)
	return m, cmd
}

func (m *Model) onKey(msg tea.KeyPressMsg) (tea.Model, tea.Cmd) {
	key := msg.String()
	// Typing moves on from whatever was selected.
	m.sel = nil

	// A pending permission prompt captures the keyboard: nothing else should
	// happen while a tool is blocked waiting for an answer.
	if m.pending != nil {
		switch key {
		case "y", "Y", "enter":
			req := m.pending
			m.pending = nil
			req.Allow()
			return m, m.println(styleDim.Render("  approved"))
		case "n", "N", "esc", "ctrl+c":
			req := m.pending
			m.pending = nil
			req.Deny()
			return m, m.println(styleDim.Render("  denied"))
		}
		return m, nil
	}

	if m.activePick != nil {
		return m, m.onPickKey(key)
	}
	if m.activeText != nil {
		return m, m.onTextKey(msg, key)
	}
	if m.activeQuestion != nil {
		return m, m.onQuestionKey(msg, key)
	}
	// Reverse search owns the keyboard while it is open, the same way the
	// modals above do.
	if cmd, handled := m.onSearchKey(msg, key); handled {
		return m, cmd
	}

	// File picker: while a mention is being typed, the arrows browse the
	// matches and tab or enter completes one. Same shape as the slash
	// autocomplete below, and mutually exclusive with it — an input cannot be
	// both "/" and a mention.
	if paths := m.fileSuggestionsFor(); len(paths) > 0 {
		if m.input.Value() != m.lastMentionInput {
			m.mentionIndex = 0
			m.lastMentionInput = m.input.Value()
		}
		if m.mentionIndex >= len(paths) {
			m.mentionIndex = len(paths) - 1
		}
		switch key {
		case "up":
			if m.mentionIndex > 0 {
				m.mentionIndex--
			}
			return m, nil
		case "down":
			if m.mentionIndex < len(paths)-1 {
				m.mentionIndex++
			}
			return m, nil
		case "tab":
			m.completeMention(paths[m.mentionIndex])
			m.lastMentionInput = m.input.Value()
			return m, nil
		case "enter":
			// Once the mention already names a real file, enter submits.
			// Typing the whole path by hand and pressing enter has to send
			// the message, not silently swap in whichever match happens to
			// be highlighted — the same rule the slash autocomplete follows
			// for a command name typed in full.
			if !m.mentionIsComplete() {
				m.completeMention(paths[m.mentionIndex])
				m.lastMentionInput = m.input.Value()
				return m, nil
			}
		case "esc":
			// Dismiss the picker without touching the draft: the mention is
			// finished, the user just does not want the list any more.
			m.setInput(m.input.Value() + " ")
			return m, nil
		}
	}

	// Slash-command autocomplete: while the input is "/" plus an unfinished
	// command name, arrows browse the filtered list and enter/tab complete
	// to the highlighted one instead of submitting. Once the text exactly
	// matches a known command, enter falls through to the normal submit path
	// below — typing the whole thing by hand and hitting enter must still
	// just run it.
	if suggestions := m.slashSuggestions(); len(suggestions) > 0 {
		if m.input.Value() != m.lastSlashInput {
			m.cmdSuggestIndex = 0
			m.lastSlashInput = m.input.Value()
		}
		if m.cmdSuggestIndex >= len(suggestions) {
			m.cmdSuggestIndex = len(suggestions) - 1
		}
		switch key {
		case "up":
			if m.cmdSuggestIndex > 0 {
				m.cmdSuggestIndex--
			}
			return m, nil
		case "down":
			if m.cmdSuggestIndex < len(suggestions)-1 {
				m.cmdSuggestIndex++
			}
			return m, nil
		case "tab":
			m.input.SetValue(suggestions[m.cmdSuggestIndex].Name + " ")
			m.input.CursorEnd()
			return m, nil
		case "enter":
			if !isKnownCommand(m.input.Value()) {
				m.input.SetValue(suggestions[m.cmdSuggestIndex].Name + " ")
				m.input.CursorEnd()
				return m, nil
			}
			// Falls through to the ordinary "enter" case below: the text
			// already names a real command, so run it.
		}
	}

	// Scrolling the transcript from the keyboard. pgup/pgdown and
	// shift+arrows are unambiguous and always scroll; the wheel is handled in
	// Update.
	switch key {
	case "pgup":
		m.scrollBy(-m.pageRows())
		return m, nil
	case "pgdown":
		m.scrollBy(m.pageRows())
		return m, nil
	case "shift+up":
		m.scrollBy(-1)
		return m, nil
	case "shift+down":
		m.scrollBy(1)
		return m, nil
	case "up", "down":
		// Bare arrows only reach the transcript when the input cannot use
		// them itself, so a multi-line prompt still navigates its own text.
		//
		// Recall comes first: an arrow at a single-line prompt is far more
		// often "give me back what I typed before" than "scroll up one row",
		// and shift+up/down and pgup/pgdn above still scroll unambiguously.
		if m.wantsHistory(key) {
			return m, m.recallPrompt(key == "up")
		}
		if !m.inputWantsArrow(key) {
			if key == "up" {
				m.scrollBy(-1)
			} else {
				m.scrollBy(1)
			}
			return m, nil
		}
	}

	switch key {
	case "ctrl+c":
		if m.busy {
			return m, m.cancelTurn()
		}
		m.quitting = true
		return m, tea.Quit

	case "ctrl+r":
		if !m.busy && !m.flowBusy {
			return m, m.startSearch()
		}

	case "ctrl+d":
		if m.input.Value() == "" {
			m.quitting = true
			return m, tea.Quit
		}

	case "esc":
		if len(m.queued) > 0 {
			m.queued = nil
			return m, m.println(styleDim.Render("  queued messages discarded"))
		}
		if m.busy {
			return m, m.cancelTurn()
		}
		return m, nil

	case "shift+tab":
		if m.flowBusy || m.opts.Agent == nil {
			// No agent yet (onboarding still running) means applyMode below
			// would dereference a nil Agent.System — and switching modes
			// mid-flow makes no sense regardless of whether an agent exists.
			return m, nil
		}
		next := m.opts.Broker.Mode().Next()
		m.opts.Broker.SetMode(next)
		m.applyMode(next)
		return m, m.println(renderModeChange(next))

	case "ctrl+t":
		return m, m.toggleTodos()

	case "?":
		// Only on an empty prompt: "?" is an ordinary character the rest of
		// the time, and stealing it would make the input unusable for
		// questions.
		if m.input.Value() == "" {
			return m, m.toggleShortcuts()
		}

	case "ctrl+e":
		if !m.busy && !m.flowBusy {
			return m, m.composeInEditor()
		}

	case "enter":
		if m.flowBusy || m.opts.Agent == nil {
			return m, nil
		}
		text := strings.TrimSpace(m.input.Value())
		if text == "" {
			return m, nil
		}
		m.input.Reset()
		m.promptHistory.reset()
		if m.busy {
			// Typed while the model is working. It used to be dropped in
			// silence, which is the worst of the options available.
			return m, m.enqueue(text)
		}
		if strings.HasPrefix(text, "!") {
			return m, m.shellCommand(text)
		}
		m.promptHistory.record(text)
		return m, m.submit(text)
	}

	var cmd tea.Cmd
	before := m.input.Value()
	m.input, cmd = m.input.Update(msg)
	// Editing a recalled prompt makes it the draft. Without this, the down
	// arrow after an edit would restore the stashed draft over the top of
	// what was just typed.
	if m.input.Value() != before {
		m.promptHistory.pos = len(m.promptHistory.entries)
	}
	return m, cmd
}

// submit starts a new turn from what the user typed.
func (m *Model) submit(text string) tea.Cmd {
	// Sending something is a statement that you want to see what comes back,
	// so it always returns to the newest output — whether it runs a command
	// or starts a turn.
	m.scrollToBottom()

	if cmd, handled := m.command(text); handled {
		return cmd
	}

	// The model gets the file contents; the transcript keeps what the user
	// actually typed, so the transcript stays readable no matter how much was
	// attached.
	sent, attached, missing := expandFileMentions(m.opts.WorkDir, text)
	return m.startTurn(text, sent, attached, missing)
}

// startTurn runs one turn, showing display in the transcript while sending
// sent to the model.
//
// The two are separate because they diverge in both directions: an @mention
// sends far more than it shows, and a command like /init shows two words while
// sending a page of instructions. Collapsing them would make one of those
// unreadable.
func (m *Model) startTurn(display, sent string, attached, missing []string) tea.Cmd {
	m.gen++
	gen := m.gen
	m.busy = true
	m.began = time.Now()
	m.spoke = false
	m.tail = ""
	m.inFence = false
	m.table, m.tablePrefix = nil, ""
	m.stopThinking()

	base := m.opts.BaseContext
	if base == nil {
		base = context.Background()
	}
	base = telemetry.WithSessionID(base, m.opts.SessionID)
	ctx, cancel := context.WithCancel(base)
	m.cancel = cancel

	history := append([]llm.Message(nil), m.history...)
	// The checkpoint has to land before the agent's first edit, so it runs at
	// the head of the turn's goroutine rather than alongside it. Everything it
	// needs was captured on this goroutine; see snapshotFn.
	snapshot := m.snapshotFn(gen, display)
	agentRef, events := m.opts.Agent, m.events
	go func() {
		snapshot(ctx)
		runTurn(ctx, agentRef, gen, sent, history, events)
	}()

	lines := []string{bullet(styleUser.Render(">"), styleUser.Render(display))}
	if len(attached) > 0 {
		lines = append(lines, styleDim.Render("  attached "+strings.Join(attached, ", ")))
	}
	if len(missing) > 0 {
		// Worth saying out loud: a question about a file that was never
		// attached looks identical to one that was, until the answer is wrong.
		lines = append(lines, styleWarn.Render("  could not read "+strings.Join(missing, ", ")))
	}

	return tea.Batch(
		m.println(strings.Join(lines, "\n")),
		m.spinner.Tick,
	)
}

// persistTurn saves one turn's messages in the background and reports the
// resulting history (compacted, if that fired) via historyPersistedMsg.
//
// It never blocks Update: the token channel serializes writes across
// goroutines by itself, so turns started back-to-back by a fast typist still
// land on disk in order without the UI ever waiting on I/O or on a
// summarization call to the model.
func (m *Model) persistTurn(gen int, turnMessages []llm.Message) tea.Cmd {
	store := m.opts.Store
	if store == nil {
		return nil
	}
	sessionID := m.opts.SessionID
	provider := m.opts.Agent.Provider
	tokens := m.saveTokens

	return func() tea.Msg {
		<-tokens
		defer func() { tokens <- struct{}{} }()

		history, err := session.Persist(context.Background(), store, sessionID, provider, turnMessages)
		if err != nil {
			return historyPersistedMsg{gen: gen, err: err}
		}
		return historyPersistedMsg{gen: gen, history: history}
	}
}

// cancelTurn tears down the running turn. Bumping the generation makes every
// event still in flight irrelevant, and cancelling the context stops the model
// stream and kills any child process a tool started.
// onPickKey drives an open picker: arrows move the highlight, enter resolves
// it, esc cancels. Resolving files a one-line record in the transcript — the
// same reason permission answers are printed — so what was chosen has a
// permanent trace, not just a state that vanished with the modal.
func (m *Model) onPickKey(key string) tea.Cmd {
	p := m.activePick
	if p.req.filter {
		switch {
		case key == "backspace":
			if q := []rune(p.query); len(q) > 0 {
				p.setQuery(string(q[:len(q)-1]))
			}
			return nil
		case key == "space":
			p.setQuery(p.query + " ")
			return nil
		case len([]rune(key)) == 1:
			p.setQuery(p.query + key)
			return nil
		case key == "enter" && len(p.visible()) == 0:
			return nil
		}
	}
	switch key {
	case "up", "k":
		p.up()
		if p.req.onHighlight != nil {
			p.req.onHighlight(p.selected().Value)
		}
		return nil
	case "down", "j":
		p.down()
		if p.req.onHighlight != nil {
			p.req.onHighlight(p.selected().Value)
		}
		return nil
	case "enter":
		m.activePick = nil
		choice := p.selected()
		p.req.resp <- pickResult{value: choice.Value, ok: true}
		return m.println(bullet(styleDim.Render("·"), styleDim.Render(p.req.title+": "+choice.Label)))
	case "esc", "ctrl+c":
		m.activePick = nil
		if p.req.onCancel != nil {
			p.req.onCancel()
		}
		p.req.resp <- pickResult{ok: false}
		return m.println(styleDim.Render("  cancelled"))
	}
	return nil
}

// onPaste routes a bracketed-paste event to whichever text field is actually
// on screen. Bubbletea delivers paste as its own tea.PasteMsg rather than a
// tea.KeyPressMsg, so without this it always fell through to Update's default
// case and landed in m.input — the bottom chat box — even while a text prompt
// like the MCP "Environment variables" field was open and visibly focused.
func (m *Model) onPaste(msg tea.PasteMsg) tea.Cmd {
	var cmd tea.Cmd
	switch {
	case m.activeText != nil:
		m.activeText.input, cmd = m.activeText.input.Update(msg)
	case m.activeQuestion != nil && m.activeQuestion.otherActive:
		m.activeQuestion.otherInput, cmd = m.activeQuestion.otherInput.Update(msg)
	case m.activePick != nil && m.activePick.req.filter:
		m.activePick.setQuery(m.activePick.query + strings.TrimSpace(msg.Content))
	case m.activePick != nil || m.pending != nil:
		// Neither has anywhere to put pasted text.
	default:
		m.input, cmd = m.input.Update(msg)
	}
	return cmd
}

// onTextKey drives an open text prompt: everything but enter/esc is handed to
// the embedded textinput.
func (m *Model) onTextKey(msg tea.KeyPressMsg, key string) tea.Cmd {
	t := m.activeText
	switch key {
	case "enter":
		m.activeText = nil
		value := t.input.Value()
		t.req.resp <- textResult{value: value, ok: true}
		shown := value
		switch {
		case t.req.secret && value != "":
			shown = styleDim.Render("••••••••")
		case shown == "":
			shown = styleDim.Render("(empty)")
		}
		return m.println(bullet(styleDim.Render("·"), styleDim.Render(t.req.title+": ")+shown))
	case "esc", "ctrl+c":
		m.activeText = nil
		t.req.resp <- textResult{ok: false}
		return m.println(styleDim.Render("  cancelled"))
	}
	var cmd tea.Cmd
	t.input, cmd = t.input.Update(msg)
	return cmd
}

// onQuestionKey drives an open ask_questions prompt. Single-select: arrows
// move the highlight, enter resolves with that option (or, on the trailing
// "Other" row, opens a text field first). Multi-select: space toggles the
// highlighted option — including "Other", which opens the text field the
// same way — and enter confirms whatever is toggled; enter with nothing
// toggled falls back to the highlighted row, so a multi-select question
// still answers in one keystroke when the user only wants one thing.
func (m *Model) onQuestionKey(msg tea.KeyPressMsg, key string) tea.Cmd {
	qs := m.activeQuestion

	if qs.otherActive {
		switch key {
		case "enter":
			text := strings.TrimSpace(qs.otherInput.Value())
			qs.otherActive = false
			if text == "" {
				return nil
			}
			qs.otherText = text
			if qs.req.q.MultiSelect {
				qs.setSelected(qs.otherIndex(), true)
				return nil
			}
			return m.resolveQuestion([]string{text})
		case "esc", "ctrl+c":
			qs.otherActive = false
			return nil
		}
		var cmd tea.Cmd
		qs.otherInput, cmd = qs.otherInput.Update(msg)
		return cmd
	}

	switch key {
	case "up", "k":
		qs.up()
		return nil
	case "down", "j":
		qs.down()
		return nil
	case "esc", "ctrl+c":
		m.activeQuestion = nil
		qs.req.resp <- questionResult{ok: false}
		return m.println(styleDim.Render("  cancelled"))
	case "space":
		if !qs.req.q.MultiSelect {
			return nil
		}
		if qs.index == qs.otherIndex() {
			qs.openOtherInput(m.width)
			return nil
		}
		qs.setSelected(qs.index, !qs.selected[qs.index])
		return nil
	case "enter":
		if qs.index == qs.otherIndex() && (!qs.req.q.MultiSelect || !qs.selected[qs.otherIndex()]) {
			qs.openOtherInput(m.width)
			return nil
		}
		if qs.req.q.MultiSelect {
			values := qs.selectedLabels()
			if qs.selected[qs.otherIndex()] {
				values = append(values, qs.otherText)
			}
			if len(values) == 0 {
				values = []string{qs.req.q.Options[qs.index].Label}
			}
			return m.resolveQuestion(values)
		}
		return m.resolveQuestion([]string{qs.req.q.Options[qs.index].Label})
	}
	return nil
}

// resolveQuestion closes the current ask_questions prompt with the given
// values, printing the same one-line record a pick or text answer leaves.
func (m *Model) resolveQuestion(values []string) tea.Cmd {
	qs := m.activeQuestion
	m.activeQuestion = nil
	qs.req.resp <- questionResult{values: values, ok: true}
	line := qs.req.q.Question + ": " + strings.Join(values, ", ")
	return m.println(bullet(styleDim.Render("·"), styleDim.Render(line)))
}

func (m *Model) cancelTurn() tea.Cmd {
	if m.cancel != nil {
		m.cancel()
		m.cancel = nil
	}
	m.gen++
	m.busy = false
	m.flushTable()
	m.stopThinking()
	tail := m.tail
	m.tail = ""

	var cmds []tea.Cmd
	if tail != "" {
		cmds = append(cmds, m.println(styleKiwi.Render("  "+tail)))
	}
	cmds = append(cmds, m.println(styleWarn.Render("  cancelled")))
	return tea.Sequence(cmds...)
}

func (m *Model) endTurn(err error) tea.Cmd {
	m.busy = false
	if m.cancel != nil {
		m.cancel()
		m.cancel = nil
	}

	cmds := []tea.Cmd{m.flushTail()}
	if err != nil {
		if errors.Is(err, context.Canceled) {
			cmds = append(cmds, m.println(styleWarn.Render("  cancelled")))
		} else {
			cmds = append(cmds, m.println(bullet(styleErr.Render("✗"), styleErr.Render(err.Error()))))
		}
	}
	cmds = append(cmds, m.println("")) // breathing room before the next turn
	return tea.Sequence(cmds...)
}

// stream appends a delta and files any lines it completed.
func (m *Model) stream(delta string) tea.Cmd {
	m.tail += delta
	if !strings.Contains(m.tail, "\n") {
		return nil
	}

	parts := strings.Split(m.tail, "\n")
	complete, remainder := parts[:len(parts)-1], parts[len(parts)-1]
	m.tail = remainder

	for _, line := range complete {
		m.record(line)
	}
	return nil
}

// flushTail files the last partial line at the end of a turn.
func (m *Model) flushTail() tea.Cmd {
	// A table is held back until it ends, and an answer that ends on one
	// has no line after it to end it.
	defer m.flushTable()
	if m.tail == "" {
		return nil
	}
	line := m.tail
	m.tail = ""
	m.record(line)
	return nil
}

// flushTable files the table being streamed, if there is one.
func (m *Model) flushTable() {
	if len(m.table) == 0 {
		return
	}
	m.transcript.add(entry{kind: entryTable, table: m.table, prefix: m.tablePrefix})
	m.table, m.tablePrefix = nil, ""
}

// record files one line of assistant output in the transcript.
//
// It is the only place the fence state moves, because it is the only one that
// sees every line exactly once: the live tail is re-rendered on every delta
// (see styleLine) and must not toggle anything. Resolving the fence here
// rather than at render time is what lets the transcript be rewrapped as often
// as the window changes without the fences walking.
func (m *Model) record(line string) {
	line = cleanLine(line)
	prefix := "  "
	if !m.spoke {
		prefix = styleKiwi.Render("● ")
		m.spoke = true
	}

	if !m.inFence && isTableRow(line) {
		if len(m.table) == 0 {
			m.tablePrefix = prefix
		}
		m.table = append(m.table, line)
		return
	}
	m.flushTable()

	switch {
	case strings.HasPrefix(strings.TrimSpace(line), "```"):
		m.inFence = !m.inFence
		m.transcript.add(entry{kind: entryFence, text: line, prefix: prefix})
	case m.inFence:
		m.transcript.add(entry{kind: entryCode, text: line, prefix: prefix})
	default:
		m.transcript.add(entry{kind: entryProse, text: line, prefix: prefix})
	}
}

// println files already-styled text in the transcript.
//
// It keeps its name and its tea.Cmd result because three dozen call sites
// compose it with other commands. Nothing reaches the terminal directly any
// more — the frame is redrawn from the transcript — so the command is nil and
// the ordering that used to come from tea.Sequence now comes from the order
// the calls are evaluated in.
func (m *Model) println(s string) tea.Cmd {
	m.transcript.addStyled(s)
	return nil
}

// renderTail draws the sentence currently being streamed.
//
// It is wrapped rather than truncated — it is the text being written, and it
// has to stay readable past one row — and then capped to the rows the window
// can spare. The last rows are the ones kept, because that is where the text
// is arriving; nothing is lost either way, since every line is filed in the
// transcript in full the moment its newline arrives.
func (m *Model) renderTail() string {
	tail := cleanLine(m.tail)
	lines := strings.Split(wrapIndent("  ", hangingIndent(tail), m.styleLine(tail), m.textWidth()), "\n")
	if limit := m.tailRows(); len(lines) > limit {
		lines = lines[len(lines)-limit:]
	}
	return strings.Join(lines, "\n")
}

// tailRows is how many rows the tail may occupy: what is left of the window
// once the spinner, the status line and the input have taken theirs.
func (m *Model) tailRows() int {
	if m.height <= 0 {
		return fallbackTailRows
	}
	// One row each for the spinner and the status line, one for the prompt,
	// and the rest of the input's own height.
	reserved := 3 + m.input.Height()
	return max(1, min(m.height-reserved, fallbackTailRows))
}

// listRows is how many rows a picker's option list may occupy. An unknown
// window height means no cap: it is what the tests run with, and a list that
// is too long there is a visible bug rather than a corrupted frame.
func (m *Model) listRows() int {
	if m.height <= 0 {
		return 1 << 30
	}
	// The title, the status line, the prompt, and room to breathe.
	return max(2, m.height-5)
}

// styleLine styles one line of assistant output for the fence state as it
// currently stands, without changing it.
func (m *Model) styleLine(line string) string {
	if m.inFence {
		return styleCode.Render(line)
	}
	return renderMarkdown(line, styleKiwi)
}

// pageRows is how far pgup/pgdown move: a screenful less a couple of rows, so
// something stays on screen to anchor the eye.
func (m *Model) pageRows() int {
	return max(1, m.viewportHeight()-2)
}

// viewportHeight is how many rows the transcript gets in the current window.
func (m *Model) viewportHeight() int {
	bottom, _, _ := m.bottomBlock(m.termWidth())
	return max(1, m.height-len(bottom))
}

// inputWantsArrow reports whether the prompt itself should consume an up or
// down arrow, which it should only while there is another line of its own to
// move onto.
func (m *Model) inputWantsArrow(key string) bool {
	if m.input.LineCount() <= 1 {
		return false
	}
	if key == "up" {
		return m.input.Line() > 0
	}
	return m.input.Line() < m.input.LineCount()-1
}

// scrollBy moves the transcript view by n rows.
//
// Reaching the bottom re-arms follow mode, so scrolling back down to catch up
// with a running turn also resumes tracking it; scrolling up anywhere else
// drops out of it, which is what stops the view from yanking itself back to
// the bottom on the next delta.
func (m *Model) scrollBy(n int) {
	height := m.viewportHeight()
	total := len(m.transcriptRows(m.termWidth()))
	maxScroll := max(0, total-height)

	to := min(maxScroll, max(0, m.scrollOffset(total, height)+n))
	m.scroll = to
	m.follow = to >= maxScroll
}

// wheelRows is how far one notch of the wheel moves the transcript.
const wheelRows = 3

// scrollToBottom re-pins the view to the newest output.
func (m *Model) scrollToBottom() {
	m.follow = true
	m.scroll = 0
}

// resize re-lays out the live area for the current terminal size.
//
// Both bounds matter. The width keeps the input from spilling past the right
// edge, which would cost the renderer a row it has not accounted for; the
// height caps how far the input may grow, so a long prompt in a short window
// cannot push the whole frame off screen.
func (m *Model) resize() {
	m.input.SetWidth(max(10, m.termWidth()-4))

	// Rows reserved for everything the input shares the frame with: the
	// status line, the suggestion list, and a little room to breathe.
	const chrome = 4
	maxInput := 12
	if m.height > 0 {
		maxInput = min(maxInput, max(1, m.height-chrome))
	}
	m.input.MaxHeight = maxInput
	if m.input.Height() > maxInput {
		m.input.SetHeight(maxInput)
	}
}

// applyMode rebuilds the system prompt so the model knows what it may do.
func (m *Model) applyMode(mode permission.Mode) {
	opts := m.opts.PromptOptions
	opts.ModeInstructions = mode.Instructions()
	m.opts.Agent.System = prompt.Build(opts)
	// The budget follows the mode: switching into Work mid-session is a
	// statement that the turn should be allowed to run long.
	m.opts.Agent.MaxSteps = mode.MaxSteps()
}

func (m *Model) View() tea.View {
	width := m.termWidth()

	// The bottom block is laid out first: whatever it needs is what the
	// transcript above it does not get. Sizing them the other way round is
	// how a tall input or a long picker ends up shoving the prompt off the
	// screen.
	bottom, cursorRow, cursorCol := m.bottomBlock(width)
	top := m.viewportBlock(width, max(1, m.height-len(bottom)))

	rows := append(top, bottom...)
	v := tea.NewView(strings.Join(rows, "\n"))

	// Own the whole screen. The transcript is redrawn from unwrapped entries,
	// so a resize relays it out correctly instead of inheriting breaks
	// measured against the old window.
	v.AltScreen = true
	// Captured so the wheel is a real wheel event and always scrolls the
	// transcript. Uncaptured, the terminal sent it as arrow keys, which could
	// not be told apart from the ones that recall earlier prompts. It also
	// takes selection away from the terminal, so Kiwi does that itself (see
	// selection.go); the terminal's own is still there behind its bypass
	// modifier (option in iTerm2 and Ghostty, fn in Terminal.app).
	v.MouseMode = tea.MouseModeCellMotion
	v.WindowTitle = windowTitle(m.opts.WorkDir)

	// A cursor is positioned against the frame, not against the widget that
	// owns it, so it has to be pushed down by everything drawn above.
	if c := m.activeCursor(); c != nil {
		c.Y += len(top) + cursorRow
		c.X += cursorCol
		v.Cursor = c
	}
	return v
}

// activeCursor is the cursor of whichever input currently has focus.
func (m *Model) activeCursor() *tea.Cursor {
	switch {
	case m.activeText != nil:
		return m.activeText.input.Cursor()
	case m.activeQuestion != nil && m.activeQuestion.otherActive:
		return m.activeQuestion.otherInput.Cursor()
	case m.blocked():
		return nil
	default:
		return m.input.Cursor()
	}
}

// blocked reports whether something modal is waiting on the user, in which
// case the ordinary prompt is not drawn.
func (m *Model) blocked() bool {
	return m.pending != nil || m.activePick != nil ||
		m.activeText != nil || m.activeQuestion != nil
}

// bottomBlock draws everything pinned below the transcript: the separator, the
// input or whatever modal has replaced it, and the status line last.
//
// It also returns where the focused input starts inside the block — the row
// it opens on and the column its text begins at — which is what the cursor has
// to be offset by.
func (m *Model) bottomBlock(width int) (rows []string, cursorRow, cursorCol int) {
	if m.busy && m.thinking {
		rows = append(rows, m.thinkingRow(width))
	} else if m.busy {
		rows = append(rows, fit(sprintf("%s %s",
			m.spinner.View(),
			styleDim.Render(sprintf("working… %s · esc to cancel", elapsed(m.began)))), width))
	}

	switch {
	case m.pending != nil:
		rows = append(rows, fit(styleWarn.Render("  allow? [y/N] "), width))
	case m.activePick != nil:
		rows = append(rows, splitRows(renderPick(m.activePick, width, m.listRows()))...)
	case m.activeText != nil:
		rows = append(rows, splitRows(renderTextPrompt(m.activeText, width))...)
		// Both modal prompts draw their input as the last row of the block,
		// behind the same two-column gutter as everything else.
		cursorRow, cursorCol = len(rows)-1, gutter
	case m.activeQuestion != nil:
		rows = append(rows, splitRows(renderQuestion(m.activeQuestion, width))...)
		cursorRow, cursorCol = len(rows)-1, gutter
	default:
		above := append(m.renderShortcuts(width), m.renderTodos(width)...)
		// Only the first row carries the marker. The rest are indented by
		// its width so every line of the input starts in the same column,
		// which is the column the cursor is offset to below.
		prompt := splitRows(m.input.View())
		for i, row := range prompt {
			if i == 0 {
				prompt[i] = stylePrompt.Render(promptMarker) + row
			} else {
				prompt[i] = strings.Repeat(" ", lipgloss.Width(promptMarker)) + row
			}
		}
		below := m.renderQueued(width)
		if line := m.searchLine(); line != "" {
			below = append(below, splitRows(line)...)
		} else if paths := m.fileSuggestionsFor(); len(paths) > 0 {
			below = append(below, splitRows(renderFileSuggestions(paths, m.mentionIndex, width))...)
		} else if suggestions := m.slashSuggestions(); len(suggestions) > 0 {
			below = append(below, splitRows(renderSlashSuggestions(suggestions, m.cmdSuggestIndex, width))...)
		}

		// A block taller than the window would push the frame past the top
		// of the screen, and what goes is the transcript. So the extras give
		// way first — the panels above the prompt, then the tail of whatever
		// is listed below it — keeping one row of transcript, the separator,
		// the prompt and the status line.
		if m.height > 0 {
			room := m.height - 1 - len(rows) - 1 - 1 - len(prompt)
			below = below[:min(len(below), max(0, room))]
			room -= len(below)
			above = above[max(0, len(above)-max(0, room)):]
		}

		rows = append(rows, above...)
		rows = append(rows, styleDim.Render(strings.Repeat("─", width)))
		cursorRow, cursorCol = len(rows), lipgloss.Width(promptMarker)
		rows = append(rows, prompt...)
		rows = append(rows, below...)
	}

	return append(rows, m.statusLine()), cursorRow, cursorCol
}

// viewportBlock draws the visible slice of the transcript, padded to fill
// exactly height rows so the block below it stays pinned to the bottom of the
// screen whether the conversation is long or empty.
func (m *Model) viewportBlock(width, height int) []string {
	content := m.transcriptRows(width)
	start := m.scrollOffset(len(content), height)

	out := make([]string, height)
	for i := range out {
		if src := start + i; src < len(content) {
			out[i] = content[src]
			if m.sel != nil {
				out[i] = m.sel.highlight(out[i], src)
			}
		}
	}
	return out
}

// transcriptRows is the transcript plus the sentence currently streaming,
// which is shown in place at the end rather than in a region of its own.
func (m *Model) transcriptRows(width int) []string {
	rows := m.transcript.screen(width)
	if m.tail == "" && len(m.table) == 0 {
		return rows
	}
	// Copied rather than appended in place: the slice returned above is the
	// transcript's own cache, and growing it would write into it.
	out := make([]string, 0, len(rows)+1)
	out = append(out, rows...)
	// A table still arriving is drawn as it stands, so it grows in place
	// rather than appearing all at once when it ends.
	for _, row := range renderTable(m.table, m.tablePrefix, width) {
		out = append(out, wrapStyled(row, width)...)
	}
	if m.tail != "" {
		out = append(out, wrapStyled(m.renderTail(), width)...)
	}
	return out
}

// scrollOffset is the first transcript row visible in a window of the given
// height.
//
// It clamps rather than mutating m.scroll: View runs on every frame and on
// every streamed delta, and a View that edits the model is a View whose output
// depends on how many times it has been called.
func (m *Model) scrollOffset(total, height int) int {
	maxScroll := max(0, total-height)
	if m.follow {
		return maxScroll
	}
	return min(max(0, m.scroll), maxScroll)
}

func splitRows(s string) []string { return strings.Split(s, "\n") }

// renderPick draws an arrow-navigable list: the highlighted option gets the
// kiwi-coloured marker, everything else stays dim.
func renderPick(p *pickState, width, rows int) string {
	var b strings.Builder
	hint := "  (↑↓ enter · esc cancels)"
	if p.req.filter {
		hint = "  (↑↓ enter · type to filter · esc cancels)"
	}
	b.WriteString(fit(styleWarn.Render("  "+p.req.title)+styleDim.Render(hint), width))
	b.WriteString("\n")
	if p.query != "" {
		b.WriteString(fit(styleDim.Render("  filter: ")+p.query, width))
		b.WriteString("\n")
		rows = max(1, rows-1)
	}
	options := p.visible()
	if len(options) == 0 {
		b.WriteString(fit(styleDim.Render("    nothing matches — backspace to widen it"), width))
		b.WriteString("\n")
		return b.String()
	}
	start, end := listWindow(len(options), p.index, rows)
	for i := start; i < end; i++ {
		// Rows are truncated rather than wrapped: a list whose row count
		// depends on how long its labels are is a list that jumps around
		// under the cursor.
		if i == p.index {
			b.WriteString(fit(styleKiwi.Render("  ▸ "+options[i].Label), width))
		} else {
			b.WriteString(fit(styleDim.Render("    "+options[i].Label), width))
		}
		b.WriteString("\n")
	}
	if hidden := len(options) - (end - start); hidden > 0 {
		b.WriteString(fit(styleDim.Render(sprintf("    … %d more", hidden)), width))
		b.WriteString("\n")
	}
	return b.String()
}

// listWindow picks the slice of a list to show when it does not fit, keeping
// the highlighted row inside it — a list that scrolls the cursor off screen is
// a list you cannot navigate.
func listWindow(count, index, limit int) (start, end int) {
	if limit < 1 {
		limit = 1
	}
	if count <= limit {
		return 0, count
	}
	// One row goes to the "… n more" line, so the window is one shorter.
	limit = max(1, limit-1)
	start = max(0, min(index-limit/2, count-limit))
	return start, start + limit
}

func renderTextPrompt(t *textState, width int) string {
	var b strings.Builder
	b.WriteString(fit(styleWarn.Render("  "+t.req.title)+
		styleDim.Render("  (enter confirms · esc cancels)"), width))
	b.WriteString("\n  ")
	b.WriteString(t.input.View())
	return b.String()
}

// renderQuestion draws one ask_questions prompt: an arrow-navigable list
// like renderPick, plus checkboxes when the question is multi-select and a
// trailing "Other" row that switches to free-text entry.
func renderQuestion(qs *questionState, width int) string {
	q := qs.req.q
	var b strings.Builder
	hint := "  (↑↓ enter · esc cancels)"
	if q.MultiSelect {
		hint = "  (↑↓ space toggles · enter confirms · esc cancels)"
	}
	// The question itself is the one thing here worth wrapping: it can be a
	// whole sentence, and cutting it off would hide what is being asked.
	b.WriteString(wrapIndent("  ", 0, styleWarn.Render(q.Question), max(minWidth-gutter, width-gutter)))
	b.WriteString(fit(styleDim.Render(hint), width))
	b.WriteString("\n")

	if qs.otherActive {
		b.WriteString(styleDim.Render("    type your own answer"))
		b.WriteString("\n  ")
		b.WriteString(qs.otherInput.View())
		return b.String()
	}

	for i, opt := range q.Options {
		line := opt.Label
		if opt.Description != "" {
			line += " — " + opt.Description
		}
		b.WriteString(renderQuestionRow(checkbox(q.MultiSelect, qs.selected[i])+line, i == qs.index, width))
	}

	other := "Other (type your own)"
	if qs.otherText != "" {
		other += ": " + qs.otherText
	}
	b.WriteString(renderQuestionRow(checkbox(q.MultiSelect, qs.selected[qs.otherIndex()])+other, qs.index == qs.otherIndex(), width))
	return b.String()
}

func checkbox(multiSelect, checked bool) string {
	switch {
	case !multiSelect:
		return ""
	case checked:
		return "[x] "
	default:
		return "[ ] "
	}
}

func renderQuestionRow(line string, highlighted bool, width int) string {
	if highlighted {
		return fit(styleKiwi.Render("  ▸ "+line), width) + "\n"
	}
	return fit(styleDim.Render("    "+line), width) + "\n"
}

// maxSlashSuggestions caps how many rows the "/" autocomplete shows at once,
// so a broad query (bare "/") does not push the input off screen.
const maxSlashSuggestions = 6

func renderSlashSuggestions(suggestions []commandSpec, index int, width int) string {
	shown := suggestions
	if len(shown) > maxSlashSuggestions {
		shown = shown[:maxSlashSuggestions]
	}
	if index < 0 || index >= len(shown) {
		index = 0
	}
	var b strings.Builder
	for i, c := range shown {
		line := sprintf("%-12s %s", c.Name, c.Desc)
		if i == index {
			b.WriteString(fit(styleKiwi.Render("  ▸ "+line), width))
		} else {
			b.WriteString(fit(styleDim.Render("    "+line), width))
		}
		if i < len(shown)-1 {
			b.WriteString("\n")
		}
	}
	if len(suggestions) > maxSlashSuggestions {
		fmt.Fprintf(&b, "\n%s", styleDim.Render(sprintf("    … %d more", len(suggestions)-maxSlashSuggestions)))
	}
	return b.String()
}

func (m *Model) statusLine() string {
	mode := m.opts.Broker.Mode()
	parts := []string{
		modeStyle(mode).Render(mode.Label()),
		styleDim.Render(m.opts.ModelLabel),
	}
	if think := m.reasoningLabel(); think != "" {
		parts = append(parts, styleDim.Render(think))
	}
	if config.IsDev() {
		// A development build keeps its own sessions and settings; saying so
		// up front stops it being mistaken for the release you actually use.
		parts = append([]string{lipgloss.NewStyle().Foreground(colWarn).Bold(true).Render("DEV")}, parts...)
	}
	if len(m.history) > 0 {
		parts = append(parts, styleDim.Render(sprintf("%d msgs", len(m.history))))
	}
	if total := m.sessionUsage.InputTokens + m.sessionUsage.OutputTokens; total > 0 {
		parts = append(parts, styleDim.Render(formatTokenCount(total)+" tok"))
	}
	if used, window := m.contextUsage(); window > 0 && used > 0 {
		parts = append(parts, m.contextStyle(used, window).Render(
			sprintf("ctx %d%%", percentOf(used, window))))
	}
	line := strings.Join(parts, styleDim.Render(" · "))
	width := m.termWidth()
	hint := styleDim.Render("shift+tab: mode")
	if m.sel != nil && m.sel.copied > 0 {
		hint = styleTool.Render(sprintf("copied %d chars", m.sel.copied))
	}
	gap := width - lipgloss.Width(line) - lipgloss.Width(hint)
	if gap < 1 {
		// Too narrow for both: the state is worth more than the shortcut, so
		// the hint goes and what is left is cut to the window rather than
		// wrapping onto a row the renderer has not reserved.
		return fit(line, width)
	}
	return line + strings.Repeat(" ", gap) + hint
}

// formatTokenCount renders a token total compactly for the status line:
// exact below 1000, one decimal of "k" above it — precise enough to be
// useful, short enough to leave room for everything else on the line.
func formatTokenCount(n int) string {
	if n < 1000 {
		return sprintf("%d", n)
	}
	return sprintf("%.1fk", float64(n)/1000)
}

// contextUsage estimates how much of the model's context window the next
// request will occupy: the stored conversation plus the system prompt, which
// carries the project instructions, memory, skills and every tool schema and
// is often the larger half early in a session.
//
// It is an estimate (see llm.EstimateMessageTokens) rather than the provider's
// own count, because the number is wanted *before* the next request is sent —
// the point is to warn while there is still room to act on the warning.
func (m *Model) contextUsage() (used, window int) {
	window = llm.ContextWindow(m.opts.ModelLabel)
	used = llm.EstimateMessageTokens(m.history)
	if m.opts.Agent != nil {
		used += llm.EstimateTokens(m.opts.Agent.System)
	}
	return used, window
}

// contextStyle escalates as the window fills. The thresholds sit either side
// of the automatic compaction point: by the time history alone is half the
// window, the next persisted turn will summarize it, and the user is better
// off knowing that is about to happen than discovering it afterwards.
func (m *Model) contextStyle(used, window int) lipgloss.Style {
	switch pct := percentOf(used, window); {
	case pct >= 80:
		return styleWarn
	case pct >= 50:
		return styleKiwi
	default:
		return styleDim
	}
}

func percentOf(part, whole int) int {
	if whole <= 0 {
		return 0
	}
	return part * 100 / whole
}

func elapsed(since time.Time) string {
	d := time.Since(since).Round(time.Second)
	if d < time.Minute {
		return sprintf("%ds", int(d.Seconds()))
	}
	return d.String()
}

var welcomePrompts = []string{
	"explain this repository",
	"fix the failing test",
	"add a README",
}

// windowTitle names the terminal tab or window: the kiwi, then the project,
// so a row of tabs says which one is which.
func windowTitle(workDir string) string {
	if workDir == "" {
		return "🥝 kiwi"
	}
	return "🥝 kiwi · " + filepath.Base(workDir)
}

func banner(model, workDir string) string {
	title := lipgloss.NewStyle().Foreground(colKiwi).Bold(true).Render("🥝 kiwi")

	modes := sprintf("  %s confirms everything · %s is read-only · %s applies edits — cycle with %s",
		modeStyle(permission.ModeAsk).Render("ask"),
		modeStyle(permission.ModePlan).Render("plan"),
		modeStyle(permission.ModeWork).Render("work"),
		styleDim.Render("shift+tab"))

	var examples strings.Builder
	examples.WriteString(styleDim.Render("  try:"))
	for _, p := range welcomePrompts {
		examples.WriteString(sprintf(" \"%s\"", p))
	}

	hint := styleDim.Render("  type ") + styleUser.Render("/") + styleDim.Render(" to see all commands")

	return sprintf("\n%s  %s\n%s\n%s\n%s\n%s\n",
		title,
		styleDim.Render(model),
		styleDim.Render("  "+workDir),
		modes,
		examples.String(),
		hint)
}

func renderToolCall(call llm.ToolCall) string {
	summary := toolSummary(call.Name, call.Input)
	line := styleTool.Render(call.Name)
	if summary != "" {
		line += " " + styleToolArgs.Render(summary)
	}
	return bullet(styleTool.Render("⏺"), line)
}

func renderToolResult(output string, isErr bool) string {
	style, marker := styleDim, "  ↳"
	if isErr {
		style, marker = styleErr, "  ✗"
	}
	return sprintf("%s %s", styleDim.Render(marker), style.Render(oneLine(output, 160)))
}

func renderModeChange(mode permission.Mode) string {
	return bullet(styleDim.Render("·"),
		modeStyle(mode).Render(mode.Label()+" mode")+" "+styleDim.Render(modeHint(mode)))
}

func modeHint(mode permission.Mode) string {
	switch mode {
	case permission.ModePlan:
		return "read-only; edits blocked"
	case permission.ModeWork:
		return "edits, safe commands and MCP apply without asking"
	default:
		return "every action is confirmed"
	}
}

func renderAutoDecision(req *permission.Request, allowed bool) string {
	verb, style := "blocked", styleWarn
	if allowed {
		verb, style = "auto-approved", styleDim
	}
	return sprintf("  %s %s",
		style.Render(verb+" ("+req.Mode.Label()+")"),
		styleDim.Render(oneLine(req.Detail, 100)))
}

func renderPermissionPrompt(req *permission.Request) string {
	var b strings.Builder

	marker := styleWarn.Render("?")
	title := req.Detail
	if req.Dangerous {
		title = styleErr.Render("⚠ ") + title
	}
	b.WriteString(bullet(marker, styleWarn.Render(title)))

	if req.Diff != "" {
		b.WriteString("\n")
		b.WriteString(renderDiff(req.Diff, 40))
	}
	return b.String()
}

// command handles slash commands typed into the prompt.
// commandSpec is one entry in the "/" autocomplete list and in /help's
// command table — the single source of truth for both, so they cannot drift
// apart.
type commandSpec struct {
	Name string
	Desc string
}

var commandRegistry = []commandSpec{
	{"/ask", "switch to ask mode — confirm everything"},
	{"/plan", "switch to plan mode — read-only"},
	{"/work", "switch to work mode — edits apply automatically"},
	{"/settings", "open the settings menu"},
	{"/model", "switch or manage model profiles"},
	{"/reasoning", "how hard the model thinks (off … max)"},
	{"/config", "manage .env variables"},
	{"/mcp", "manage MCP servers"},
	{"/doctor", "which ways of reaching the internet work here"},
	{"/skill", "manage skills"},
	{"/theme", "switch the colour theme"},
	{"/sessions", "switch between saved conversations"},
	{"/memory", "view or edit what kiwi remembers"},
	{"/init", "write or refresh the project instructions file"},
	{"/status", "everything about this session in one place"},
	{"/context", "what is filling the context window"},
	{"/tools", "list tools, or switch one off for this session"},
	{"/review", "review the current changes with a separate agent"},
	{"/undo", "undo the last turn — files and conversation"},
	{"/redo", "redo what /undo took away"},
	{"/diff", "show what changed this session (/diff turn for the last one)"},
	{"/compact", "summarize the conversation to free up context"},
	{"/clear", "forget the conversation"},
	{"/help", "show this list"},
	{"/quit", "exit kiwi"},
}

// filterCommands returns registry entries whose name contains q as a
// substring (case-insensitive), or every entry when q is empty — so typing
// bare "/" shows the full list, narrowing as more is typed.
func filterCommands(q string) []commandSpec {
	return filterAmong(commandRegistry, q)
}

// filterAmong is filterCommands over an arbitrary list, so the autocomplete can
// include user-invocable skills without them leaking into the static registry.
func filterAmong(list []commandSpec, q string) []commandSpec {
	q = strings.ToLower(strings.TrimPrefix(q, "/"))
	if q == "" {
		return list
	}
	var out []commandSpec
	for _, c := range list {
		if strings.Contains(strings.ToLower(strings.TrimPrefix(c.Name, "/")), q) {
			out = append(out, c)
		}
	}
	return out
}

// isKnownCommand reports whether text is exactly one registered command name
// (arguments after a space are fine — /ask and /ask now both count).
func isKnownCommand(text string) bool {
	name := strings.Fields(strings.TrimSpace(text))
	if len(name) == 0 {
		return false
	}
	for _, c := range commandRegistry {
		if c.Name == name[0] {
			return true
		}
	}
	return false
}

// slashSuggestions returns the autocomplete list for the current input, or
// nil when it does not apply — not focused on a "/"-prefixed command, or
// another modal already owns the keyboard.
func (m *Model) slashSuggestions() []commandSpec {
	if m.pending != nil || m.activePick != nil || m.activeText != nil || m.activeQuestion != nil {
		return nil
	}
	if m.promptHistory.search != nil {
		return nil
	}
	v := m.input.Value()
	if !strings.HasPrefix(v, "/") || strings.ContainsAny(v, " \n") {
		return nil
	}
	return filterAmong(append(append([]commandSpec(nil), commandRegistry...), m.skillCommands()...), v)
}

func (m *Model) command(text string) (tea.Cmd, bool) {
	if !strings.HasPrefix(text, "/") {
		return nil, false
	}
	switch strings.Fields(text)[0] {
	case "/help":
		return m.println(helpText(m.skillCommands()...)), true
	case "/clear":
		m.history = nil
		m.transcript.reset()
		m.spoke = false
		return m.println(banner(m.opts.ModelLabel, m.opts.WorkDir)), true
	case "/ask", "/plan", "/work":
		mode := permission.Mode(strings.TrimPrefix(strings.Fields(text)[0], "/"))
		m.opts.Broker.SetMode(mode)
		m.applyMode(mode)
		return m.println(renderModeChange(mode)), true
	case "/quit", "/exit":
		m.quitting = true
		return tea.Quit, true
	case "/model":
		return m.runFlow(m.modelFlow), true
	case "/reasoning":
		return m.reasoningCommand(text), true
	case "/config":
		return m.runFlow(m.configFlow), true
	case "/mcp":
		return m.runFlow(m.mcpFlow), true
	case "/doctor":
		return m.runFlow(m.doctorFlow), true
	case "/skill":
		return m.runFlow(m.skillFlow), true
	case "/theme":
		return m.runFlow(m.themeFlow), true
	case "/sessions":
		return m.runFlow(m.sessionsFlow), true
	case "/compact":
		snapshot := append([]llm.Message(nil), m.history...)
		return m.runFlow(func(ctx context.Context) { m.compactFlow(ctx, snapshot) }), true

	case "/memory":
		snapshot := append([]llm.Message(nil), m.history...)
		return m.runFlow(func(ctx context.Context) { m.memoryFlow(ctx, snapshot) }), true
	case "/settings":
		return m.runFlow(m.settingsFlow), true
	case "/review":
		st := m.checkpointState()
		args := strings.Join(strings.Fields(text)[1:], " ")
		return m.runFlow(func(ctx context.Context) { m.reviewFlow(ctx, st, args) }), true
	case "/undo":
		st := m.checkpointState()
		return m.runFlow(func(ctx context.Context) { m.undoFlow(ctx, st) }), true
	case "/redo":
		st := m.checkpointState()
		return m.runFlow(func(ctx context.Context) { m.redoFlow(ctx, st) }), true
	case "/init":
		return m.initFlow(), true
	case "/context":
		return m.contextFlow(), true
	case "/tools":
		return m.runFlow(m.toolsFlow), true
	case "/status":
		st := m.checkpointState()
		return m.runFlow(func(ctx context.Context) { m.statusFlow(ctx, st) }), true
	case "/diff":
		st := m.checkpointState()
		arg := strings.Join(strings.Fields(text)[1:], " ")
		return m.runFlow(func(ctx context.Context) { m.diffFlow(ctx, st, arg) }), true
	}

	// Not one of Kiwi's own: a user-invocable skill may still claim it.
	fields := strings.Fields(text)
	if cmd, ok := m.skillCommand(strings.TrimPrefix(fields[0], "/"), strings.Join(fields[1:], " ")); ok {
		return cmd, true
	}
	return m.println(styleErr.Render("  unknown command: " + text)), true
}

// runFlow launches a /model, /config, /mcp, /skill or /memory flow in its own
// goroutine. Flows read like a straight-line script — ask this, act on that —
// by blocking on Events.Pick/Text/Confirm the same way a tool call blocks on
// permission.Broker.Ask; Update stays the only goroutine that ever touches
// Model state, everything a flow decides comes back as a message.
func (m *Model) runFlow(fn func(ctx context.Context)) tea.Cmd {
	m.flowBusy = true
	base := m.opts.BaseContext
	if base == nil {
		base = context.Background()
	}
	ctx, cancel := context.WithCancel(base)
	go func() {
		defer cancel()
		fn(ctx)
		m.events.send(context.Background(), flowDoneMsg{})
	}()
	return nil
}

// rebuildAgent asks Options.Rebuild (if any) to reconstruct the agent from
// current on-disk config, off the Update goroutine — MCP servers reconnect
// over real subprocesses, which must never block the UI.
func (m *Model) rebuildAgent() tea.Cmd {
	rebuild := m.opts.Rebuild
	if rebuild == nil {
		return nil
	}
	return func() tea.Msg {
		a, label, err := rebuild()
		if err != nil {
			return errMsg{err}
		}
		return agentRebuiltMsg{agent: a, modelLabel: label}
	}
}

// applyRebuild is rebuildAgent's synchronous twin: it runs Options.Rebuild
// directly instead of wrapping it in a tea.Cmd, and sends the resulting
// message itself. Only the onboarding wizard uses it, and only because it
// must: the wizard's flow goroutine sends agentRebuiltMsg before it returns,
// and runFlow only sends flowDoneMsg after that — since both land on the
// same FIFO channel from the same goroutine, agentRebuiltMsg is guaranteed
// to reach Update before flowBusy clears, so there is no window where the
// user could submit a chat turn against a still-nil Agent. Routing through
// the async rebuildAgent Cmd instead would reopen exactly that window.
//
// It reports whether there is a working agent at the end.
func (m *Model) applyRebuild(ctx context.Context) bool {
	rebuild := m.opts.Rebuild
	if rebuild == nil {
		return false
	}
	a, label, err := rebuild()
	if err != nil {
		m.events.send(ctx, errMsg{err})
		return false
	}
	m.events.send(ctx, agentRebuiltMsg{agent: a, modelLabel: label})
	return true
}

// keybindRows are the non-slash keybindings /help lists after the command
// table — commandRegistry is the source of truth for the commands
// themselves, so that list and the "/" autocomplete can never drift apart.
var keybindRows = [][2]string{
	{"/ (typing)", "autocomplete commands as you type"},
	{"↑ ↓", "recall an earlier prompt"},
	{"wheel pgup", "scroll the conversation"},
	{"shift+enter", "new line (or ctrl+j)"},
	{"drag", "select text and copy it"},
	{"ctrl+r", "search earlier prompts"},
	{"ctrl+t", "show or hide the task list"},
	{"!command", "run a shell command without a turn"},
	{"ctrl+e", "compose the prompt in $EDITOR"},
	{"@", "pick a file to attach"},
	{"?", "show or hide this panel"},
	{"shift+tab", "cycle mode"},
	{"↑↓ enter esc", "navigate a menu"},
	{"esc", "cancel the running turn"},
	{"ctrl+c", "cancel, or exit when idle"},
}

func helpText(extra ...commandSpec) string {
	var b strings.Builder
	for _, c := range append(append([]commandSpec(nil), commandRegistry...), extra...) {
		fmt.Fprintf(&b, "  %s  %s\n",
			styleTool.Render(fmt.Sprintf("%-18s", c.Name)),
			styleDim.Render(c.Desc))
	}
	for _, r := range keybindRows {
		fmt.Fprintf(&b, "  %s  %s\n",
			styleTool.Render(fmt.Sprintf("%-18s", r[0])),
			styleDim.Render(r[1]))
	}
	return b.String()
}
