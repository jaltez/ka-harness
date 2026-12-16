//! Interactive ratatui dashboard for `ka board`.
//!
//! Pure local readdir polling (500ms) over `<KA_DATA_DIR>/live/` — zero
//! daemons, zero network, zero extra dependencies. Enter only leaves the
//! dashboard once the caller's `can_open` check clears the selected row;
//! a refusal is shown in the footer and the board stays up.

use std::collections::HashSet;
use std::io::{self, Stdout};
use std::path::Path;
use std::time::{Duration, Instant};

use crossterm::event::{self, Event as TermEvent, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ka_strand::presence::{LiveSession, LiveState, prune_stale_entries, sort_sessions};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Cell, Paragraph, Row, Table, TableState, Wrap};

const POLL_INTERVAL: Duration = Duration::from_millis(500);

/// Outcome of the interactive `ka board` TUI.
#[derive(Debug, Clone, PartialEq)]
pub enum BoardAction {
    /// User quit (`q` / `Esc` / `Ctrl-C`).
    Quit,
    /// User pressed `Enter` on a session to jump/resume or attach.
    Open(LiveSession),
}

/// Guard that restores raw mode and leaves the alternate screen on drop.
struct ScreenGuard;

impl ScreenGuard {
    fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        if let Err(err) = execute!(stdout, EnterAlternateScreen) {
            let _ = disable_raw_mode();
            return Err(err);
        }
        Ok(Self)
    }
}

impl Drop for ScreenGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let mut stdout = io::stdout();
        let _ = execute!(stdout, LeaveAlternateScreen);
    }
}

fn load_sessions(
    live_dir: &Path,
    all_recent: bool,
    recent_fn: &dyn Fn() -> Vec<LiveSession>,
) -> Vec<LiveSession> {
    let mut sessions = prune_stale_entries(live_dir).unwrap_or_default();
    if all_recent {
        let mut seen: HashSet<String> = sessions.iter().map(|s| s.strand_id.clone()).collect();
        for recent in recent_fn() {
            if seen.insert(recent.strand_id.clone()) {
                sessions.push(recent);
            }
        }
        sort_sessions(&mut sessions);
    }
    sessions
}

fn badge_cell(state: LiveState) -> Cell<'static> {
    let (text, style) = match state {
        LiveState::Blocked => (
            "● BLOCKED",
            Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
        ),
        LiveState::Working => (
            "▸ WORKING",
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        ),
        LiveState::Error => (
            "✕ ERROR",
            Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
        ),
        LiveState::Idle => ("○ IDLE", Style::default().fg(Color::Cyan)),
        LiveState::Done => ("✓ DONE", Style::default().fg(Color::Green)),
    };
    Cell::from(text).style(style)
}

fn project_label(session: &LiveSession) -> String {
    let base = Path::new(&session.cwd)
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(&session.cwd);
    match &session.branch {
        Some(branch) if !branch.is_empty() => format!("{base}@{branch}"),
        _ => base.to_string(),
    }
}

fn render_board(
    frame: &mut ratatui::Frame<'_>,
    sessions: &[LiveSession],
    table_state: &mut TableState,
    notice: Option<&str>,
) {
    // a refusal has a sentence to wrap; the idle footer is a single line
    let footer_height = if notice.is_some() { 6 } else { 3 };
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(5),
            Constraint::Length(footer_height),
        ])
        .split(frame.area());

    let blocked = sessions
        .iter()
        .filter(|s| s.state == LiveState::Blocked)
        .count();
    let working = sessions
        .iter()
        .filter(|s| s.state == LiveState::Working)
        .count();
    let idle = sessions
        .iter()
        .filter(|s| matches!(s.state, LiveState::Idle | LiveState::Done))
        .count();

    let header = Paragraph::new(Line::from(vec![
        Span::styled(
            " ka board ",
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(format!(
            "  {blocked} blocked · {working} working · {idle} idle/done   "
        )),
        Span::styled(
            "[j/k] move  [Enter] open  [r] refresh  [q] quit",
            Style::default().fg(Color::DarkGray),
        ),
    ]))
    .block(Block::default().borders(Borders::ALL));
    frame.render_widget(header, chunks[0]);

    if sessions.is_empty() {
        let empty = Paragraph::new(
            "No live ka sessions found. Start a session in another terminal or pass --all-recent.",
        )
        .style(Style::default().fg(Color::DarkGray))
        .block(Block::default().borders(Borders::ALL).title(" Sessions "));
        frame.render_widget(empty, chunks[1]);
    } else {
        let header_row = Row::new([
            Cell::from("STATUS"),
            Cell::from("PROJECT / BRANCH"),
            Cell::from("TITLE"),
            Cell::from("MODEL"),
            Cell::from("TURNS"),
            Cell::from("COST"),
        ])
        .style(
            Style::default()
                .fg(Color::White)
                .add_modifier(Modifier::BOLD),
        );

        let rows = sessions.iter().map(|s| {
            Row::new([
                badge_cell(s.state),
                Cell::from(project_label(s)),
                Cell::from(s.title.clone()),
                Cell::from(s.model.clone()),
                Cell::from(s.turns.to_string()),
                Cell::from(format!("${:.2}", s.cost_usd)),
            ])
        });

        let table = Table::new(
            rows,
            [
                Constraint::Length(11),
                Constraint::Percentage(22),
                Constraint::Percentage(34),
                Constraint::Percentage(18),
                Constraint::Length(6),
                Constraint::Length(8),
            ],
        )
        .header(header_row)
        .block(Block::default().borders(Borders::ALL).title(" Sessions "))
        .row_highlight_style(
            Style::default()
                .bg(Color::DarkGray)
                .add_modifier(Modifier::BOLD),
        );
        frame.render_stateful_widget(table, chunks[1], table_state);
    }

    let detail = table_state
        .selected()
        .and_then(|i| sessions.get(i))
        .map(|s| {
            if let Some(reason) = &s.blocked_reason {
                Line::from(vec![
                    Span::styled(
                        "BLOCKED: ",
                        Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
                    ),
                    Span::raw(reason.clone()),
                ])
            } else {
                Line::from(format!(
                    "id: {}  pid: {}  cwd: {}",
                    s.strand_id, s.pid, s.cwd
                ))
            }
        })
        .unwrap_or_else(|| Line::from("Select a session and press Enter to open."));

    let footer = match notice {
        Some(reason) => Paragraph::new(reason)
            .wrap(Wrap { trim: false })
            .style(Style::default().fg(Color::Yellow))
            .block(Block::default().borders(Borders::ALL).title(" Not opened ")),
        None => Paragraph::new(detail).block(Block::default().borders(Borders::ALL)),
    };
    frame.render_widget(footer, chunks[2]);
}

/// Run the interactive `ka board` ratatui dashboard.
///
/// `can_open` vets the selected row before the dashboard yields it: an
/// `Err` reason is shown in the footer and the board stays up instead of
/// opening the session.
pub fn run_board_tui(
    live_dir: &Path,
    all_recent: bool,
    recent_fn: impl Fn() -> Vec<LiveSession>,
    can_open: &dyn Fn(&LiveSession) -> Result<(), String>,
) -> io::Result<BoardAction> {
    let _guard = ScreenGuard::enter()?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal: Terminal<CrosstermBackend<Stdout>> = Terminal::new(backend)?;

    let mut sessions = load_sessions(live_dir, all_recent, &recent_fn);
    let mut table_state = TableState::default();
    if !sessions.is_empty() {
        table_state.select(Some(0));
    }
    let mut notice: Option<String> = None;
    let mut last_poll = Instant::now();

    loop {
        terminal
            .draw(|frame| render_board(frame, &sessions, &mut table_state, notice.as_deref()))?;

        let timeout = POLL_INTERVAL.saturating_sub(last_poll.elapsed());
        if event::poll(timeout)? {
            if let TermEvent::Key(key) = event::read()? {
                if key.kind != KeyEventKind::Press {
                    continue;
                }
                match key.code {
                    KeyCode::Char('q') | KeyCode::Esc => return Ok(BoardAction::Quit),
                    KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                        return Ok(BoardAction::Quit);
                    }
                    KeyCode::Char('j') | KeyCode::Down => {
                        notice = None;
                        if !sessions.is_empty() {
                            let next = table_state
                                .selected()
                                .map(|i| (i + 1) % sessions.len())
                                .unwrap_or(0);
                            table_state.select(Some(next));
                        }
                    }
                    KeyCode::Char('k') | KeyCode::Up => {
                        notice = None;
                        if !sessions.is_empty() {
                            let prev = table_state
                                .selected()
                                .map(|i| if i == 0 { sessions.len() - 1 } else { i - 1 })
                                .unwrap_or(0);
                            table_state.select(Some(prev));
                        }
                    }
                    KeyCode::Char('r') => {
                        notice = None;
                        sessions = load_sessions(live_dir, all_recent, &recent_fn);
                        clamp_selection(&mut table_state, sessions.len());
                        last_poll = Instant::now();
                    }
                    KeyCode::Enter => {
                        if let Some(selected) = table_state.selected().and_then(|i| sessions.get(i))
                        {
                            match can_open(selected) {
                                Ok(()) => return Ok(BoardAction::Open(selected.clone())),
                                Err(reason) => notice = Some(reason),
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        if last_poll.elapsed() >= POLL_INTERVAL {
            sessions = load_sessions(live_dir, all_recent, &recent_fn);
            clamp_selection(&mut table_state, sessions.len());
            last_poll = Instant::now();
        }
    }
}

fn clamp_selection(state: &mut TableState, len: usize) {
    if len == 0 {
        state.select(None);
    } else {
        let idx = state.selected().unwrap_or(0).min(len - 1);
        state.select(Some(idx));
    }
}
