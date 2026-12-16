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

use crate::color_depth::{Depth, terminal_depth};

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

/// A palette color on this terminal: through the active theme, then
/// fitted to the depth, so the board wears the TUI's look.
fn ink(color: Color) -> Color {
    terminal_depth().fit(crate::theme::resolve(color))
}

/// The selected row. Color alone cannot carry it: under
/// [`Depth::Mono`] every background is stripped, so the highlight is
/// reverse video there.
fn highlight_style(depth: Depth) -> Style {
    let base = Style::new()
        .fg(depth.fit(crate::theme::resolve(crate::palette::SEL_FG)))
        .bg(depth.fit(crate::theme::resolve(crate::palette::SEL_BG)))
        .add_modifier(Modifier::BOLD);
    if depth == Depth::Mono {
        Style::new().add_modifier(Modifier::BOLD | Modifier::REVERSED)
    } else {
        base
    }
}

fn border() -> Style {
    Style::new().fg(ink(crate::palette::BORDER))
}

/// The state a badge spells out. The word carries the meaning; the
/// color only repeats it, so the board reads the same with every
/// color stripped. Shared with the TUI's `/board` modal.
pub fn badge_text(state: LiveState) -> &'static str {
    match state {
        LiveState::Blocked => "● BLOCKED",
        LiveState::Working => "▸ WORKING",
        LiveState::Error => "✕ ERROR",
        LiveState::Idle => "○ IDLE",
        LiveState::Done => "✓ DONE",
    }
}

pub fn badge_style(state: LiveState) -> Style {
    let color = match state {
        LiveState::Blocked | LiveState::Error => crate::palette::ERR,
        LiveState::Working => crate::palette::WARN,
        LiveState::Idle => crate::palette::TOOL,
        LiveState::Done => crate::palette::OK,
    };
    let style = Style::default().fg(ink(color));
    match state {
        LiveState::Idle | LiveState::Done => style,
        _ => style.add_modifier(Modifier::BOLD),
    }
}

fn badge_cell(state: LiveState) -> Cell<'static> {
    Cell::from(badge_text(state)).style(badge_style(state))
}

/// One line, cut to `max` characters with an ellipsis.
fn flat_cut(text: &str, max: usize) -> String {
    let flat: String = text
        .chars()
        .map(|c| if matches!(c, '\n' | '\r') { ' ' } else { c })
        .collect();
    if flat.chars().count() <= max {
        return flat;
    }
    let mut out: String = flat.chars().take(max.saturating_sub(1)).collect();
    out.push('…');
    out
}

/// The board's row for one session as plain text, for surfaces that
/// list live sessions without the table: the badge, the project, the
/// title and the model flattened and cut to their columns, the turns
/// and the cost.
pub fn session_row(session: &LiveSession) -> (String, LiveState) {
    let row = format!(
        "{:<11}  {:<24}  {:<30}  {:<18} {:>5} {:>8.2}",
        badge_text(session.state),
        flat_cut(&project_label(session), 24),
        flat_cut(&session.title, 30),
        flat_cut(&session.model, 18),
        session.turns,
        session.cost_usd
    );
    (row, session.state)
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
                .fg(ink(crate::palette::CHIP_FG))
                .bg(ink(crate::palette::ACCENT))
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("  {blocked} blocked · {working} working · {idle} idle/done   "),
            Style::default().fg(ink(crate::palette::FG)),
        ),
        Span::styled(
            "[j/k] move  [Enter] open  [r] refresh  [q] quit",
            Style::default().fg(ink(crate::palette::META)),
        ),
    ]))
    .block(
        Block::default()
            .borders(Borders::ALL)
            .border_style(border())
            .title_style(Style::new().fg(ink(crate::palette::META))),
    );
    frame.render_widget(header, chunks[0]);

    if sessions.is_empty() {
        let empty = Paragraph::new(
            "No live ka sessions found. Start a session in another terminal or pass --all-recent.",
        )
        .style(Style::default().fg(ink(crate::palette::META)))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(border())
                .title_style(Style::new().fg(ink(crate::palette::META)))
                .title(" Sessions "),
        );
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
                .fg(ink(crate::palette::STRONG))
                .add_modifier(Modifier::BOLD),
        );

        let rows = sessions.iter().map(|s| {
            Row::new([
                badge_cell(s.state),
                Cell::from(project_label(s)),
                Cell::from(flat_cut(&s.title, usize::MAX)),
                Cell::from(flat_cut(&s.model, usize::MAX)),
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
        .style(
            Style::new()
                .bg(ink(crate::palette::BG))
                .fg(ink(crate::palette::FG)),
        )
        .header(header_row)
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(border())
                .title_style(Style::new().fg(ink(crate::palette::META)))
                .title(" Sessions "),
        )
        .row_highlight_style(highlight_style(terminal_depth()));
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
                        Style::default()
                            .fg(ink(crate::palette::ERR))
                            .add_modifier(Modifier::BOLD),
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

    // a sentence either way: the reason for a refusal, the session's
    // own line, never a message that only a color tells
    let footer = match notice {
        Some(reason) => Paragraph::new(reason)
            .wrap(Wrap { trim: false })
            .style(Style::default().fg(ink(crate::palette::WARN)))
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(border())
                    .title_style(Style::new().fg(ink(crate::palette::META)))
                    .title(" Not opened "),
            ),
        None => Paragraph::new(detail).block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(border()),
        ),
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
    // best effort: the `[tui] theme` the TUI would wear here, and the
    // built-in palette when the config or the theme does not load
    let cwd = std::env::current_dir().unwrap_or_else(|_| Path::new(".").to_path_buf());
    if let Ok(surface) = crate::theme::surface_config(&cwd)
        && let Some(name) = surface.tui().theme.as_deref()
        && let Ok(theme) = crate::theme::load(name, &cwd, crate::theme::surface_trusted(&cwd))
    {
        crate::theme::apply(Some(&theme));
    }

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

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    fn session(state: LiveState) -> LiveSession {
        LiveSession {
            strand_id: "s1".into(),
            pid: 7,
            cwd: "/home/u/ka".into(),
            branch: Some("gap-wp08".into()),
            title: "Fix the\nboard row text".into(),
            model: "zai/glm".into(),
            state,
            blocked_reason: Some("waiting on approval".into()),
            turns: 12,
            cost_usd: 1.5,
            serve_url: None,
            updated_ms: 0,
        }
    }

    #[test]
    fn badge_text_spells_the_state() {
        assert_eq!(badge_text(LiveState::Blocked), "● BLOCKED");
        assert_eq!(badge_text(LiveState::Working), "▸ WORKING");
        assert_eq!(badge_text(LiveState::Error), "✕ ERROR");
        assert_eq!(badge_text(LiveState::Idle), "○ IDLE");
        assert_eq!(badge_text(LiveState::Done), "✓ DONE");
    }

    #[test]
    fn session_row_aligns_columns_and_flattens() {
        let (row, state) = session_row(&session(LiveState::Blocked));
        assert_eq!(state, LiveState::Blocked);
        // the badge column is 11 wide, then two spaces before each of the next columns
        assert!(
            row.starts_with(&format!(
                "{:<11}  {:<24}  {:<30}  ",
                "● BLOCKED", "ka@gap-wp08", "Fix the board row text"
            )),
            "{row}"
        );
        assert!(
            row.ends_with(&format!("{:<18} {:>5} {:>8.2}", "zai/glm", 12, 1.5)),
            "{row}"
        );
        // long text is cut with an ellipsis, after flattening
        let long = LiveSession {
            title: format!("{}\r{}", "é".repeat(29), "tail"),
            model: "m".repeat(19),
            ..session(LiveState::Done)
        };
        let (row, _) = session_row(&long);
        assert!(row.contains(&format!("{}…  ", "é".repeat(29))), "{row}");
        assert!(row.contains(&format!("{}… ", "m".repeat(17))), "{row}");
        assert!(!row.contains('\r') && !row.contains('\n'));
    }

    #[test]
    fn highlight_is_visible_without_color() {
        let mono = highlight_style(Depth::Mono);
        assert!(mono.add_modifier.contains(Modifier::REVERSED));
        assert!(matches!(mono.bg, None | Some(Color::Reset)));
        let full = highlight_style(Depth::TrueColor);
        assert_eq!(full.bg, Some(crate::palette::SEL_BG));
        assert!(!full.add_modifier.contains(Modifier::REVERSED));
    }

    #[test]
    fn board_reads_with_every_color_stripped() {
        let sessions = vec![session(LiveState::Blocked)];
        let mut table_state = TableState::default();
        table_state.select(Some(0));
        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(100, 16)).unwrap();
        terminal
            .draw(|frame| render_board(frame, &sessions, &mut table_state, None))
            .unwrap();
        let shown: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect();
        for text in [
            badge_text(LiveState::Blocked),
            "BLOCKED: ",
            "waiting on approval",
            "1 blocked · 0 working · 0 idle/done",
            "ka@gap-wp08",
        ] {
            assert!(shown.contains(text), "missing {text:?} in:\n{shown}");
        }
    }
}
