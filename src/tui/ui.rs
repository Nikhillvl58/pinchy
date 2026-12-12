//! Drawing: a scrollable transcript, an input box, and a status bar.

use super::{App, Speaker};
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};
use ratatui::Frame;

/// Draw the whole interface.
pub fn draw(frame: &mut Frame, app: &mut App) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(3),
            Constraint::Length(3),
            Constraint::Length(1),
        ])
        .split(frame.area());

    draw_transcript(frame, app, chunks[0]);
    draw_input(frame, app, chunks[1]);
    draw_status(frame, app, chunks[2]);
}

/// The conversation so far.
fn draw_transcript(frame: &mut Frame, app: &mut App, area: Rect) {
    let mut lines: Vec<Line> = Vec::new();
    for entry in &app.entries {
        let style = match entry.speaker {
            Speaker::User => Style::default().fg(Color::Cyan),
            Speaker::Assistant => Style::default().fg(Color::Green),
            Speaker::Tool => Style::default().fg(Color::DarkGray),
        };
        let prefix = prefix_for(entry.speaker);
        for (index, line) in entry.text.split('\n').enumerate() {
            let head = if index == 0 {
                Span::styled(prefix, style.add_modifier(Modifier::BOLD))
            } else {
                Span::raw("       ")
            };
            lines.push(Line::from(vec![head, Span::styled(line, style)]));
        }
        lines.push(Line::raw(""));
    }
    if let Some(stream) = &app.streaming {
        if !stream.is_empty() {
            lines.push(Line::from(vec![
                Span::styled(
                    "pinchy › ",
                    Style::default()
                        .fg(Color::Green)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::raw(stream.clone()),
                Span::styled(" ▌", Style::default().add_modifier(Modifier::SLOW_BLINK)),
            ]));
        }
    }

    // Keep the newest content visible unless the reader scrolled up.
    let height = area.height.saturating_sub(2) as usize;
    let wrapped = lines.len();
    let max_scroll = wrapped.saturating_sub(height) as u16;
    if app.follow {
        app.scroll = max_scroll;
    } else {
        app.scroll = app.scroll.min(max_scroll);
    }

    let transcript = Paragraph::new(lines)
        .block(Block::default().borders(Borders::ALL).title(Span::styled(
            " conversation ",
            Style::default().add_modifier(Modifier::BOLD),
        )))
        .wrap(Wrap { trim: false })
        .scroll((app.scroll, 0));
    frame.render_widget(transcript, area);
}

fn prefix_for(speaker: Speaker) -> &'static str {
    match speaker {
        Speaker::User => "you › ",
        Speaker::Assistant => "pinchy › ",
        Speaker::Tool => "  ",
    }
}

/// The single-line input box.
fn draw_input(frame: &mut Frame, app: &App, area: Rect) {
    let input = Paragraph::new(app.input.as_str()).block(
        Block::default()
            .borders(Borders::ALL)
            .title(Span::styled(
                " ask pinchy ",
                Style::default().add_modifier(Modifier::BOLD),
            ))
            .border_style(Style::default().fg(if app.busy {
                Color::DarkGray
            } else {
                Color::Blue
            })),
    );
    frame.render_widget(input, area);

    // Park the terminal cursor on the character being edited.
    let column = area.width.saturating_sub(2).min(app.cursor as u16 + 1);
    frame.set_cursor_position((area.x + column, area.y + 1));
}

/// Model, state, and the tool currently running.
fn draw_status(frame: &mut Frame, app: &App, area: Rect) {
    let tool = app
        .pending_tool
        .as_ref()
        .map(|name| format!(" · tool: {name}"))
        .unwrap_or_default();
    // Nothing to show until the first turn finishes.
    let tokens = if app.tokens == 0 {
        String::new()
    } else {
        format!(" · {} tokens", app.tokens)
    };
    let status = Line::from(vec![
        Span::styled(
            " pinchy ",
            Style::default()
                .fg(Color::Black)
                .bg(Color::Blue)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(format!(" {} ", app.target)),
        Span::styled(
            format!(" {} ", app.status),
            Style::default().fg(status_color(app)),
        ),
        Span::raw(tool),
        Span::raw(tokens),
        Span::raw(" · Esc quit · PgUp/PgDn scroll "),
    ]);
    frame.render_widget(Paragraph::new(status), area);
}

fn status_color(app: &App) -> Color {
    match app.status.as_str() {
        "ready" => Color::Green,
        "failed" => Color::Red,
        "thinking" | "streaming" | "running a tool" => Color::Yellow,
        _ => Color::Gray,
    }
}
