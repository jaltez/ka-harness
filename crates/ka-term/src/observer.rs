//! The observe-only TUI behind `ka attach` (roadmap 9.6). Renders a
//! live `ka serve` session over SSE: title bar (session · title),
//! streaming transcript rows (text, reasoning, tool calls and their
//! results), a todos side panel, and a footer with presence chips
//! (`busy · N attached · model · mode · ctx`) — the ka chrome
//! vocabulary, one file, no input path to the engine. Prompting stays
//! on the server's HTTP API; this surface exists to watch.

use crossterm::event::{Event as TermEvent, KeyCode, KeyEventKind, KeyModifiers};
use futures_util::StreamExt;
use ka_protocol::{DeltaKind, Event, TodoItem};
use ratatui::layout::Constraint;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::Line;
use ratatui::widgets::{List, ListItem, Paragraph, Wrap};
use tokio::sync::mpsc;

/// One rendered transcript row (already display-shaped).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Row {
    pub text: String,
    pub dim: bool,
    pub accent: Option<Color>,
}

/// Rows retained before the oldest are drained (unbounded growth guard).
const MAX_ROWS: usize = 10_000;

/// Width of the todos side panel.
const TODOS_WIDTH: u16 = 30;

/// The body only splits into transcript + todos once the terminal is
/// this wide; narrower screens keep the whole body for the transcript.
const TODOS_MIN_WIDTH: u16 = 72;

/// The observer's whole state — kept pure so the event → row mapping
/// is testable without a terminal.
#[derive(Debug, Default)]
pub struct ObserverState {
    pub rows: Vec<Row>,
    /// Assistant text still being streamed (flushed into rows when the
    /// next tool call / turn boundary arrives).
    pending: String,
    /// Reasoning still being streamed (flushed into dim rows when the
    /// next non-thought event arrives).
    pending_thought: String,
    pub busy: bool,
    pub attached: usize,
    pub session: String,
    pub title: String,
    pub model: String,
    /// Active permission mode (`Event::ModeChanged`); empty until the
    /// engine announces one.
    pub mode: String,
    /// Last context meter: tokens in context, and the window (0 = unknown).
    pub context_used: u64,
    pub context_window: u64,
    /// The model's live todo list (`Event::Todos`).
    pub todos: Vec<TodoItem>,
    /// Row of the newest tool-call header — `CallFinished` marks it red
    /// when the call failed.
    last_call_row: Option<usize>,
    /// False once the stream closed (footer shows it).
    pub ended: bool,
}

impl ObserverState {
    pub fn new(session: &str) -> Self {
        Self {
            session: session.to_string(),
            ..Default::default()
        }
    }

    fn flush_pending(&mut self) {
        if !self.pending.is_empty() {
            let text = std::mem::take(&mut self.pending);
            for line in text.lines() {
                self.push(cap_width(line), false, None);
            }
        }
    }

    /// Land the reasoning streamed so far as dim rows under the ✻ head.
    fn flush_thought(&mut self) {
        if self.pending_thought.is_empty() {
            return;
        }
        let text = std::mem::take(&mut self.pending_thought);
        for (i, line) in text.lines().enumerate() {
            let head = if i == 0 {
                format!("{} ", crate::icons::thought())
            } else {
                "  ".to_string()
            };
            self.push(format!("{head}{}", cap_width(line)), true, None);
        }
    }

    /// Stream closed: flush the last partial assistant text and
    /// reasoning — neither may vanish — and mark the state ended.
    fn close(&mut self) {
        self.flush_thought();
        self.flush_pending();
        self.ended = true;
    }

    fn push(&mut self, text: String, dim: bool, accent: Option<Color>) {
        self.rows.push(Row { text, dim, accent });
        if self.rows.len() > MAX_ROWS {
            let excess = self.rows.len() - MAX_ROWS;
            self.rows.drain(..excess);
            // the marked call row moved with the drain, or fell off
            self.last_call_row = self.last_call_row.and_then(|i| i.checked_sub(excess));
        }
    }

    /// Context use as a whole percent of the window; `None` without a
    /// known window.
    fn context_pct(&self) -> Option<u64> {
        (self.context_window > 0)
            .then(|| self.context_used.saturating_mul(100) / self.context_window)
    }
}

/// Fold one engine event into observer state (pure; testable).
pub fn apply_event(state: &mut ObserverState, evt: &Event) {
    // a thought stream ends at the next non-thought event, the way text
    // ends at a tool call or a turn boundary
    if !matches!(
        evt,
        Event::Delta {
            kind: DeltaKind::Thought(_)
        }
    ) {
        state.flush_thought();
    }
    match evt {
        Event::Replay { messages } => {
            state.rows.clear();
            state.last_call_row = None;
            for m in messages {
                if m.digest {
                    state.push("⋯ digest ⋯".to_string(), true, None);
                    continue;
                }
                match m.role.as_str() {
                    "user" => state.push(
                        format!("❯ {}", first_line(&m.content)),
                        false,
                        Some(Color::Blue),
                    ),
                    "assistant" => {
                        if let Some(thinking) = &m.thinking
                            && !thinking.is_empty()
                        {
                            for (i, line) in thinking.lines().enumerate() {
                                let head = if i == 0 {
                                    format!("{} ", crate::icons::thought())
                                } else {
                                    "  ".to_string()
                                };
                                state.push(format!("{head}{}", cap_width(line)), true, None);
                            }
                        }
                        for line in m.content.lines() {
                            state.push(cap_width(line), false, None);
                        }
                        for call in &m.calls {
                            state.push(
                                format!(
                                    "  {} {}",
                                    crate::icons::tool_icon(&call.tool),
                                    call.detail
                                ),
                                true,
                                if call.is_error {
                                    Some(Color::Red)
                                } else {
                                    None
                                },
                            );
                            if let Some(result) = &call.result {
                                state.push(format!("    {result}"), true, None);
                            }
                        }
                    }
                    other => {
                        state.push(format!("[{other}] {}", first_line(&m.content)), true, None)
                    }
                }
            }
        }
        Event::SessionInfo { id } => state.session = id.clone(),
        Event::Title { title } if !title.is_empty() => state.title = title.clone(),
        Event::ModelChanged { selector } => state.model = selector.clone(),
        Event::ModeChanged { mode } => {
            state.mode = crate::icons::mode_word(*mode).to_string();
        }
        Event::ContextMeter { used, window } => {
            state.context_used = *used;
            state.context_window = *window;
        }
        Event::Todos { items } => state.todos = items.clone(),
        Event::TurnStarted { .. } => state.busy = true,
        Event::Idle => state.busy = false,
        Event::Presence { busy, attached } => {
            state.busy = *busy;
            state.attached = *attached;
        }
        Event::Delta {
            kind: DeltaKind::Text(t),
        } => state.pending.push_str(t),
        Event::Delta {
            kind: DeltaKind::Thought(t),
        } => state.pending_thought.push_str(t),
        Event::Delta {
            kind: DeltaKind::Call { .. },
        } => {}
        Event::CallStarted { tool, detail, .. } => {
            state.flush_pending();
            state.push(
                format!("{} {}", crate::icons::tool_icon(tool), detail),
                true,
                None,
            );
            state.last_call_row = Some(state.rows.len() - 1);
        }
        Event::CallFinished { ok, .. } => {
            // a failed call marks its header; a clean one just forgets it
            if let Some(row) = state.last_call_row.take()
                && !*ok
                && let Some(header) = state.rows.get_mut(row)
            {
                header.accent = Some(Color::Red);
            }
        }
        Event::CallOutput {
            excerpt, is_error, ..
        } => {
            let head = first_line(excerpt);
            state.push(format!("  {head}"), true, is_error.then_some(Color::Red));
        }
        Event::Ask { questions, .. } => {
            state.flush_pending();
            if let Some(q) = questions.first() {
                state.push(
                    format!("❓ {} (the writer decides)", q.text),
                    false,
                    Some(Color::Yellow),
                );
            }
        }
        Event::TurnFinished { stop, .. } => {
            state.flush_pending();
            let (mark, label) = match stop {
                ka_protocol::Stop::Done => ("✓", "done"),
                ka_protocol::Stop::Aborted => ("◐", "aborted"),
                ka_protocol::Stop::Error => ("✗", "error"),
                ka_protocol::Stop::Length => ("·", "stopped at output limit"),
                ka_protocol::Stop::MaxSteps => ("·", "stopped at max steps"),
            };
            state.push(format!("{mark} turn {label}"), true, None);
        }
        Event::Note { message } => state.push(format!("· {message}"), true, None),
        Event::Error { message, .. } => {
            state.flush_pending();
            state.push(format!("✗ {message}"), false, Some(Color::Red));
        }
        Event::DigestStarted => state.push("⋯ digesting context…".to_string(), true, None),
        Event::DigestFinished { .. } => state.push("⋯ digest complete".to_string(), true, None),
        Event::ShellOutput { command, .. } => state.push(format!("! {command}"), true, None),
        _ => {}
    }
}

fn first_line(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(cap_width)
        .unwrap_or_default()
}

/// Trim one line and cap it at 160 chars (grapheme-ish: chars), marking
/// truncation with an ellipsis — every transcript row passes through this.
fn cap_width(line: &str) -> String {
    let trimmed = line.trim();
    let mut chars = trimmed.chars();
    let capped: String = chars.by_ref().take(160).collect();
    if chars.next().is_some() {
        format!("{capped}…")
    } else {
        capped
    }
}

/// The read-only run loop: consume engine events, redraw, quit on
/// q/Esc/Ctrl-C. PgUp/PgDn (and ↑/↓) scroll; any new event re-pins to
/// the bottom (an observer wants the live tail).
pub async fn run(events: mpsc::Receiver<Event>, session: &str, addr: &str) -> std::io::Result<()> {
    let mut terminal = setup();
    let result = event_loop(events, session, addr, &mut terminal).await;
    restore(terminal)?;
    result
}

/// Pure scroll math: `scrollback` is the top visible row (`None` = pinned
/// to the live tail), `rows` the transcript length, `height` the full
/// terminal height (content is `height - 2` chrome rows). Up steps one
/// content page back (clamped at the top); Down steps forward and
/// re-pins to the tail (`None`) once the bottom is reached — at the
/// tail already, Down is a no-op.
fn scroll(scrollback: Option<usize>, rows: usize, height: usize, up: bool) -> Option<usize> {
    let content = height.saturating_sub(2).max(1);
    let bottom = rows.saturating_sub(content);
    if up {
        let next = scrollback.unwrap_or(bottom).saturating_sub(content);
        Some(next.min(bottom))
    } else {
        let top = scrollback?;
        let next = top.saturating_add(content);
        (next < bottom).then_some(next)
    }
}

async fn event_loop(
    mut events: mpsc::Receiver<Event>,
    session: &str,
    addr: &str,
    terminal: &mut ratatui::DefaultTerminal,
) -> std::io::Result<()> {
    let mut state = ObserverState::new(session);
    let mut term_events = crossterm::event::EventStream::new();
    let mut scrollback: Option<usize> = None;
    let mut redraw = true;
    loop {
        if redraw {
            draw(terminal, &state, addr, scrollback)?;
            redraw = false;
        }
        tokio::select! {
            maybe = events.recv() => match maybe {
                Some(evt) => {
                    apply_event(&mut state, &evt);
                    scrollback = None; // live tail
                    redraw = true;
                }
                None => {
                    state.close();
                    draw(terminal, &state, addr, scrollback)?;
                    break;
                }
            },
            key = term_events.next() => {
                let Some(Ok(key)) = key else { break };
                match key {
                    TermEvent::Key(k) if k.kind == KeyEventKind::Press => match k.code {
                        KeyCode::Char('q') | KeyCode::Esc => break,
                        KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => break,
                        KeyCode::PageUp | KeyCode::Up | KeyCode::PageDown | KeyCode::Down => {
                            let height =
                                terminal.size().map(|s| s.height as usize).unwrap_or(20);
                            scrollback = scroll(
                                scrollback,
                                state.rows.len(),
                                height,
                                matches!(k.code, KeyCode::PageUp | KeyCode::Up),
                            );
                            redraw = true;
                        }
                        _ => {}
                    },
                    TermEvent::Resize(_, _) => redraw = true,
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

fn setup() -> ratatui::DefaultTerminal {
    // ratatui::init mirrors the main TUI: raw mode + alternate screen +
    // a panic hook that restores the terminal; ratatui::restore undoes it
    ratatui::init()
}

fn restore(_terminal: ratatui::DefaultTerminal) -> std::io::Result<()> {
    ratatui::restore();
    Ok(())
}

fn draw<B: ratatui::backend::Backend>(
    terminal: &mut ratatui::Terminal<B>,
    state: &ObserverState,
    addr: &str,
    scrollback: Option<usize>,
) -> std::io::Result<()> {
    terminal
        .draw(|frame| {
            let area = frame.area();
            let chunks = ratatui::layout::Layout::vertical([
                Constraint::Length(1),
                Constraint::Min(1),
                Constraint::Length(1),
            ])
            .split(area);

            // title: session · title · model
            let title_text = if state.title.is_empty() {
                format!(" ka attach · {} @ {}", state.session, addr)
            } else {
                format!(
                    " ka attach · {} · {} @ {}",
                    state.session, state.title, addr
                )
            };
            frame.render_widget(
                Paragraph::new(Line::styled(
                    title_text,
                    Style::default().add_modifier(Modifier::BOLD),
                )),
                chunks[0],
            );

            // body: the transcript, plus the todo list beside it once
            // there is room for both
            let (body, todos) = split_body(chunks[1], state);
            frame.render_widget(transcript(state, body, scrollback), body);
            if let Some(area) = todos {
                frame.render_widget(todo_list(state), area);
            }

            // footer: presence chips + hints
            let busy = if state.busy { "busy" } else { "idle" };
            let mut footer = format!(
                " ◉ {busy} · {} {} attached",
                crate::icons::agents(),
                state.attached
            );
            if !state.model.is_empty() {
                footer.push_str(&format!(" · {}", state.model));
            }
            if !state.mode.is_empty() {
                footer.push_str(&format!(" · {}", state.mode));
            }
            if let Some(pct) = state.context_pct() {
                footer.push_str(&format!(" · ctx {pct}%"));
            }
            if state.ended {
                footer.push_str(" · stream ended");
            }
            footer.push_str("  (q quit · PgUp/PgDn scroll · read-only)");
            frame.render_widget(
                Paragraph::new(Line::styled(footer, Style::default().fg(Color::DarkGray))),
                chunks[2],
            );
        })
        .map(|_| ())
}

/// Where the body goes: the whole area while no todos exist (or the
/// terminal is too narrow), else the transcript with a todos panel
/// beside it.
fn split_body(
    area: ratatui::layout::Rect,
    state: &ObserverState,
) -> (ratatui::layout::Rect, Option<ratatui::layout::Rect>) {
    if state.todos.is_empty() || area.width < TODOS_MIN_WIDTH {
        return (area, None);
    }
    let split =
        ratatui::layout::Layout::horizontal([Constraint::Min(1), Constraint::Length(TODOS_WIDTH)])
            .split(area);
    (split[0], Some(split[1]))
}

/// The transcript: a scroll window over the rows; `None` = live tail.
fn transcript<'a>(
    state: &'a ObserverState,
    area: ratatui::layout::Rect,
    scrollback: Option<usize>,
) -> Paragraph<'a> {
    let height = area.height as usize;
    let visible: Vec<Line> = if state.rows.len() <= height {
        state.rows.iter().map(styled_row).collect::<Vec<_>>()
    } else {
        let start = match scrollback {
            Some(top) => top.min(state.rows.len() - height),
            None => state.rows.len() - height,
        };
        state.rows[start..start + height]
            .iter()
            .map(styled_row)
            .collect::<Vec<_>>()
    };
    Paragraph::new(visible).wrap(Wrap { trim: false })
}

/// The todo panel: a dim header, then `[x]`/`[ ]` rows in display order.
fn todo_list(state: &ObserverState) -> List<'_> {
    let mut items = vec![ListItem::new(Line::styled(
        " todos",
        Style::default()
            .fg(Color::DarkGray)
            .add_modifier(Modifier::BOLD),
    ))];
    for item in &state.todos {
        let mark = match item.state {
            ka_protocol::TodoState::Done => "[x]",
            ka_protocol::TodoState::InProgress => "[~]",
            ka_protocol::TodoState::Blocked => "[!]",
            ka_protocol::TodoState::Pending => "[ ]",
        };
        items.push(ListItem::new(format!("{mark} {}", cap_width(&item.text))));
    }
    List::new(items)
}

fn styled_row(row: &Row) -> Line<'static> {
    let mut style = Style::default();
    if row.dim {
        style = style.fg(Color::DarkGray);
    }
    if let Some(color) = row.accent {
        style = style.fg(color);
    }
    Line::styled(row.text.clone(), style)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    fn replay(messages: Vec<ka_protocol::ReplayedMessage>) -> Event {
        Event::Replay { messages }
    }

    fn turn_finished() -> Event {
        Event::TurnFinished {
            stop: ka_protocol::Stop::Done,
            usage: Default::default(),
        }
    }

    /// Everything a terminal would show, row by row.
    fn screen(state: &ObserverState) -> Vec<String> {
        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(100, 12)).unwrap();
        draw(&mut terminal, state, "127.0.0.1:8417", None).unwrap();
        let buffer = terminal.backend().buffer().clone();
        let width = buffer.area.width as usize;
        buffer
            .content
            .chunks(width)
            .map(|row| {
                row.iter()
                    .map(|cell| cell.symbol())
                    .collect::<String>()
                    .trim_end()
                    .to_string()
            })
            .collect()
    }

    #[test]
    fn events_fold_into_rows_and_presence() {
        let mut state = ObserverState::new("s7");
        apply_event(
            &mut state,
            &replay(vec![
                ka_protocol::ReplayedMessage {
                    role: "user".into(),
                    content: "fix the parser".into(),
                    digest: false,
                    thinking: None,
                    calls: vec![],
                },
                ka_protocol::ReplayedMessage {
                    role: "assistant".into(),
                    content: "done".into(),
                    digest: false,
                    thinking: None,
                    calls: vec![ka_protocol::ReplayedCall {
                        id: "c1".into(),
                        tool: "bash".into(),
                        detail: "cargo test".into(),
                        result: Some("ok".into()),
                        is_error: false,
                    }],
                },
            ]),
        );
        assert!(state.rows.iter().any(|r| r.text.contains("fix the parser")));
        assert!(state.rows.iter().any(|r| r.text.contains("cargo test")));
        // live streaming flushes on turn boundaries
        apply_event(
            &mut state,
            &Event::Delta {
                kind: DeltaKind::Text("partial answer".into()),
            },
        );
        apply_event(&mut state, &turn_finished());
        assert!(state.rows.iter().any(|r| r.text.contains("partial answer")));
        // presence chips drive the footer state
        apply_event(
            &mut state,
            &Event::Presence {
                busy: true,
                attached: 2,
            },
        );
        assert!(state.busy && state.attached == 2);
        apply_event(&mut state, &Event::Idle);
        assert!(!state.busy);
        // asks are visible but explicitly not answerable here
        apply_event(
            &mut state,
            &Event::Ask {
                id: ka_protocol::AskId("ask-1".into()),
                questions: vec![ka_protocol::AskQuestion {
                    text: "run `rm -rf /tmp/x`?".into(),
                    options: vec!["allow".into()],
                    detail: None,
                    args: None,
                }],
            },
        );
        assert!(
            state
                .rows
                .iter()
                .any(|r| r.text.contains("the writer decides"))
        );
    }

    /// The observer shows what the session is: reasoning, the context
    /// meter, the permission mode, the todo list, and which tool calls
    /// failed.
    #[test]
    fn thought_context_mode_todos_and_failed_calls_are_shown() {
        let mut state = ObserverState::new("s");
        apply_event(
            &mut state,
            &Event::Delta {
                kind: DeltaKind::Thought("weighing ".into()),
            },
        );
        apply_event(
            &mut state,
            &Event::Delta {
                kind: DeltaKind::Thought("options".into()),
            },
        );
        assert!(state.rows.is_empty(), "streaming thought stays pending");
        // a text delta after the thought lands the thought rows first
        apply_event(
            &mut state,
            &Event::Delta {
                kind: DeltaKind::Text("here is the answer".into()),
            },
        );
        let thought = state.rows[0].text.clone();
        assert!(
            thought.contains("weighing options") && thought.contains(&crate::icons::thought()),
            "{thought}"
        );
        assert!(state.rows[0].dim, "reasoning renders dim");

        // context meter + mode ride the footer chips
        apply_event(
            &mut state,
            &Event::ContextMeter {
                used: 50_000,
                window: 200_000,
            },
        );
        apply_event(
            &mut state,
            &Event::ModeChanged {
                mode: ka_protocol::Mode::Ask,
            },
        );
        assert_eq!(
            (state.context_used, state.context_window),
            (50_000, 200_000)
        );
        assert_eq!(state.mode, "ask");
        assert_eq!(state.context_pct(), Some(25));

        // todos: whole-list replacement
        apply_event(
            &mut state,
            &Event::Todos {
                items: vec![TodoItem {
                    text: "ship it".into(),
                    state: ka_protocol::TodoState::Done,
                    confidence: None,
                }],
            },
        );
        assert_eq!(state.todos.len(), 1);

        // a failed call marks its header row; a clean one does not
        apply_event(
            &mut state,
            &Event::CallStarted {
                tool: "bash".into(),
                id: "c9".into(),
                detail: "cargo test".into(),
            },
        );
        apply_event(
            &mut state,
            &Event::CallOutput {
                tool: "bash".into(),
                id: "c9".into(),
                excerpt: "error: linking failed".into(),
                is_error: true,
                spill: None,
            },
        );
        apply_event(&mut state, &turn_finished());
        apply_event(
            &mut state,
            &Event::CallFinished {
                tool: "bash".into(),
                id: "c9".into(),
                ok: false,
            },
        );
        let header = state
            .rows
            .iter()
            .find(|r| r.text.contains("cargo test"))
            .unwrap();
        assert_eq!(header.accent, Some(Color::Red), "a failed call turns red");
        apply_event(
            &mut state,
            &Event::CallStarted {
                tool: "read".into(),
                id: "c10".into(),
                detail: "src/lib.rs".into(),
            },
        );
        apply_event(
            &mut state,
            &Event::CallFinished {
                tool: "read".into(),
                id: "c10".into(),
                ok: true,
            },
        );
        let clean = state
            .rows
            .iter()
            .find(|r| r.text.contains("src/lib.rs"))
            .unwrap();
        assert_eq!(clean.accent, None, "a clean call stays unmarked");

        // the screen carries the chips and the todo panel
        apply_event(
            &mut state,
            &Event::Presence {
                busy: false,
                attached: 1,
            },
        );
        let rows = screen(&state);
        let footer = rows.last().unwrap();
        assert!(footer.contains("· ask · ctx 25%"), "{footer}");
        assert!(footer.contains("1 attached"), "{footer}");
        assert!(rows.iter().any(|r| r.contains("[x] ship it")), "{rows:?}");
        assert!(
            rows.iter().any(|r| r.contains("here is the answer")),
            "{rows:?}"
        );
        assert!(
            rows.iter().any(|r| r.contains(&crate::icons::thought())),
            "{rows:?}"
        );
    }

    /// Replay rows carry the thinking the strand recorded.
    #[test]
    fn replay_renders_recorded_thinking() {
        let mut state = ObserverState::new("s");
        apply_event(
            &mut state,
            &replay(vec![ka_protocol::ReplayedMessage {
                role: "assistant".into(),
                content: "answer".into(),
                digest: false,
                thinking: Some("first principles".into()),
                calls: vec![],
            }]),
        );
        let thinking = state.rows[0].text.clone();
        assert!(
            thinking.contains("first principles") && thinking.contains(&crate::icons::thought()),
            "{thinking}"
        );
        assert_eq!(state.rows[1].text, "answer");
    }

    #[test]
    fn close_flushes_the_partial_tail() {
        // the engine stream died mid-text: the partial row must land,
        // not vanish with the channel
        let mut state = ObserverState::new("s");
        apply_event(
            &mut state,
            &Event::Delta {
                kind: DeltaKind::Thought("half a thought".into()),
            },
        );
        apply_event(
            &mut state,
            &Event::Delta {
                kind: DeltaKind::Text("partial tail".into()),
            },
        );
        assert!(
            !state.rows.iter().any(|r| r.text.contains("partial tail")),
            "streaming text stays pending"
        );
        state.close();
        assert!(state.ended);
        assert!(
            state.rows.iter().any(|r| r.text.contains("half a thought")),
            "the partial thought must not vanish on close: {:?}",
            state.rows
        );
        assert!(
            state.rows.iter().any(|r| r.text.contains("partial tail")),
            "the last partial assistant text must not vanish on close"
        );
    }

    #[test]
    fn down_at_live_tail_is_a_no_op() {
        // already pinned to the newest rows: Down/PageDown must not jump
        // to the top of the transcript
        assert_eq!(scroll(None, 500, 24, false), None);
        assert_eq!(scroll(None, 10, 24, false), None); // shorter than a page too
    }

    #[test]
    fn up_from_tail_steps_a_page_and_down_re_pins() {
        // content height = 24 - 2 chrome rows = 22; bottom top-row = 478
        let up = scroll(None, 500, 24, true);
        assert_eq!(up, Some(456));
        // paging forward from there lands exactly on the tail again
        assert_eq!(scroll(up, 500, 24, false), None);
        // a partial step down clamps at the bottom rather than past it
        assert_eq!(scroll(Some(470), 500, 24, false), None);
        // up clamps at the top of the transcript
        assert_eq!(scroll(Some(5), 500, 24, true), Some(0));
        assert_eq!(scroll(Some(0), 500, 24, true), Some(0));
    }

    #[test]
    fn rows_are_width_capped_and_ring_bounded() {
        let mut state = ObserverState::new("s");
        apply_event(
            &mut state,
            &Event::Delta {
                kind: DeltaKind::Text("x".repeat(400)),
            },
        );
        apply_event(&mut state, &turn_finished());
        let capped = state
            .rows
            .iter()
            .find(|r| r.text.starts_with('x'))
            .map(|r| r.text.clone())
            .unwrap_or_default();
        assert_eq!(capped.chars().count(), 161); // 160 + ellipsis
        // the ring drains the oldest rows once past the cap
        for i in 0..(MAX_ROWS + 5) {
            state.push(format!("r{i}"), true, None);
        }
        assert_eq!(state.rows.len(), MAX_ROWS);
        assert_eq!(state.rows[0].text, "r5");
    }

    /// The todo panel needs room: a narrow body keeps the transcript.
    #[test]
    fn todos_panel_only_when_there_is_room() {
        let mut state = ObserverState::new("s");
        let wide = ratatui::layout::Rect::new(0, 0, 100, 10);
        assert_eq!(split_body(wide, &state), (wide, None), "no todos, no panel");
        state.todos = vec![TodoItem {
            text: "one".into(),
            state: ka_protocol::TodoState::Pending,
            confidence: None,
        }];
        let (body, todos) = split_body(wide, &state);
        assert_eq!(todos.map(|t| t.width), Some(TODOS_WIDTH));
        assert_eq!(body.width, 100 - TODOS_WIDTH);
        let narrow = ratatui::layout::Rect::new(0, 0, 40, 10);
        assert_eq!(split_body(narrow, &state), (narrow, None));
    }
}
