//! The terminal UI: transcript, input box, status bar.
//!
//! The agent runs in a background Tokio task and talks to the UI through
//! an unbounded channel, so model streaming never blocks key handling.

pub mod events;
pub mod ui;

use crate::agent::{Agent, AgentEvent};
use crate::config::Config;
use crate::llm::Backends;
use crate::providers::ModelRef;
use crate::tools::ToolRegistry;
use anyhow::Result;
use crossterm::event::{Event, EventStream, KeyCode, KeyModifiers};
use futures_util::StreamExt;
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;
use tokio::sync::mpsc::UnboundedSender;

/// What the UI is showing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Speaker {
    User,
    Assistant,
    Tool,
}

/// One completed (or in-flight) block in the transcript.
#[derive(Debug, Clone)]
pub struct Entry {
    pub speaker: Speaker,
    pub text: String,
}

impl Entry {
    fn new(speaker: Speaker, text: impl Into<String>) -> Self {
        Self {
            speaker,
            text: text.into(),
        }
    }
}

/// Interactive application state.
pub struct App {
    /// `provider:model` currently in use, shown in the status bar.
    pub target: String,
    pub input: String,
    pub cursor: usize,
    pub entries: Vec<Entry>,
    /// In-flight assistant text, flushed into the transcript on completion.
    pub streaming: Option<String>,
    pub scroll: u16,
    pub follow: bool,
    pub busy: bool,
    pub status: String,
    pub pending_tool: Option<String>,
    pub should_quit: bool,
    /// Tokens spent in this session, shown in the status bar.
    pub tokens: u32,
}

impl App {
    fn new(target: String) -> Self {
        Self {
            target,
            input: String::new(),
            cursor: 0,
            entries: vec![Entry::new(
                Speaker::Assistant,
                "pinchy ready. Ask for something, or Esc to leave.",
            )],
            streaming: None,
            scroll: 0,
            follow: true,
            busy: false,
            status: "ready".to_string(),
            pending_tool: None,
            should_quit: false,
            tokens: 0,
        }
    }

    fn submit(&mut self) -> Option<String> {
        let prompt = std::mem::take(&mut self.input);
        self.cursor = 0;
        let prompt = prompt.trim().to_string();
        if prompt.is_empty() || self.busy {
            return None;
        }
        self.entries.push(Entry::new(Speaker::User, prompt.clone()));
        Some(prompt)
    }

    /// Move the in-flight assistant text into the transcript.
    fn flush_stream(&mut self) {
        if let Some(text) = self.streaming.take() {
            if !text.is_empty() {
                self.entries.push(Entry::new(Speaker::Assistant, text));
            }
        }
    }

    fn push_tool(&mut self, text: String) {
        self.entries.push(Entry::new(Speaker::Tool, text));
    }

    fn apply(&mut self, event: AgentEvent) {
        match event {
            AgentEvent::Token(text) => {
                let stream = self.streaming.get_or_insert_with(String::new);
                stream.push_str(&text);
                self.status = "streaming".to_string();
            }
            AgentEvent::ToolCall { name, args } => {
                self.flush_stream();
                self.push_tool(format!("▶ {name} {args}"));
                self.pending_tool = Some(name);
                self.status = "running a tool".to_string();
            }
            AgentEvent::ToolResult { name, ok, preview } => {
                let outcome = if ok { "ok" } else { "error" };
                self.push_tool(format!("■ {name} [{outcome}] {preview}"));
                self.pending_tool = None;
                self.status = "thinking".to_string();
            }
            AgentEvent::Done { content, usage } => {
                let streamed = self.streaming.take().unwrap_or_default();
                let text = if !streamed.is_empty() {
                    streamed
                } else {
                    content
                };
                if !text.is_empty() {
                    self.entries.push(Entry::new(Speaker::Assistant, text));
                }
                self.busy = false;
                self.status = "ready".to_string();
                // The turn's usage rides along on Done; add it to the
                // session total the status bar shows.
                self.tokens = self.tokens.saturating_add(usage.total());
            }
            AgentEvent::Failed(error) => {
                self.flush_stream();
                self.push_tool(format!("✖ {error}"));
                self.busy = false;
                self.status = "failed".to_string();
            }
        }
    }
}

/// Restore the terminal however we leave this function.
struct TerminalGuard;

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = crossterm::terminal::disable_raw_mode();
        let _ = crossterm::execute!(std::io::stdout(), crossterm::terminal::LeaveAlternateScreen);
    }
}

/// Run the interactive agent.
pub async fn run(config: Config, backends: Backends, reference: ModelRef) -> Result<()> {
    crossterm::terminal::enable_raw_mode()?;
    let _guard = TerminalGuard;
    crossterm::execute!(std::io::stdout(), crossterm::terminal::EnterAlternateScreen)?;

    let backend = CrosstermBackend::new(std::io::stdout());
    let mut terminal = Terminal::new(backend)?;
    terminal.clear()?;

    let mut app = App::new(reference.to_string());
    let mut provider = reference.provider.clone();
    let mut model = reference.model.clone();
    let (event_tx, mut event_rx) = tokio::sync::mpsc::unbounded_channel::<AgentEvent>();
    let mut keys = EventStream::new();

    loop {
        terminal.draw(|frame| ui::draw(frame, &mut app))?;

        tokio::select! {
            maybe_key = keys.next() => {
                match maybe_key {
                    Some(Ok(Event::Key(key))) => handle_key(
                &mut app,
                key.code,
                key.modifiers,
                &event_tx,
                &config,
                &backends,
                &mut provider,
                &mut model,
            ),
                    Some(Ok(_)) => {}
                    Some(Err(error)) => {
                        app.status = format!("input error: {error}");
                    }
                    None => break,
                }
            }
            maybe_event = event_rx.recv() => {
                if let Some(event) = maybe_event {
                    app.apply(event);
                }
            }
        }

        if app.should_quit {
            break;
        }
    }

    Ok(())
}

/// Map a key press to an action.
#[allow(clippy::too_many_arguments)]
fn handle_key(
    app: &mut App,
    code: KeyCode,
    modifiers: KeyModifiers,
    event_tx: &UnboundedSender<AgentEvent>,
    config: &Config,
    backends: &Backends,
    provider: &mut String,
    model: &mut String,
) {
    match code {
        KeyCode::Esc => app.should_quit = true,
        KeyCode::Char('c') if modifiers.contains(KeyModifiers::CONTROL) => app.should_quit = true,
        KeyCode::Char('l') if modifiers.contains(KeyModifiers::CONTROL) => {
            app.entries.clear();
            app.scroll = 0;
            app.follow = true;
        }
        KeyCode::Enter => {
            if app.input.starts_with("/model") {
                // /model provider:model — switch without leaving the TUI.
                let requested = app.input.trim_start_matches("/model").trim().to_string();
                app.input.clear();
                app.cursor = 0;
                match requested.split_once(':') {
                    Some((new_provider, new_model))
                        if !new_provider.is_empty() && !new_model.is_empty() =>
                    {
                        if backends.for_provider(new_provider).is_ok() {
                            *provider = new_provider.to_string();
                            *model = new_model.to_string();
                            app.target = format!("{provider}:{model}");
                            app.status = format!("switched to {}", app.target);
                        } else {
                            app.status = format!("unknown provider `{new_provider}`");
                        }
                    }
                    _ => app.status = "usage: /model provider:model".to_string(),
                }
                return;
            }
            if let Some(prompt) = app.submit() {
                launch(app, event_tx, config, backends, provider, model, prompt);
            }
        }
        KeyCode::Backspace => {
            if app.cursor > 0 {
                app.cursor -= 1;
                app.input.remove(app.cursor);
            }
        }
        KeyCode::Delete => {
            if app.cursor < app.input.len() {
                app.input.remove(app.cursor);
            }
        }
        KeyCode::Left => app.cursor = app.cursor.saturating_sub(1),
        KeyCode::Right => {
            app.cursor = (app.cursor + 1).min(app.input.len());
        }
        KeyCode::Home => app.cursor = 0,
        KeyCode::End => app.cursor = app.input.len(),
        KeyCode::PageUp => {
            app.follow = false;
            app.scroll = app.scroll.saturating_add(5);
        }
        KeyCode::PageDown => {
            app.scroll = app.scroll.saturating_sub(5);
            if app.scroll == 0 {
                app.follow = true;
            }
        }
        KeyCode::Char(character) => {
            app.input.insert(app.cursor, character);
            app.cursor += character.len_utf8();
        }
        _ => {}
    }
}

/// Start a turn in the background.
#[allow(clippy::too_many_arguments)]
fn launch(
    app: &mut App,
    event_tx: &UnboundedSender<AgentEvent>,
    config: &Config,
    backends: &Backends,
    provider: &str,
    model: &str,
    prompt: String,
) {
    app.busy = true;
    app.status = "thinking".to_string();
    app.follow = true;

    let backends = backends.clone();
    let provider = provider.to_string();
    let model = model.to_string();
    let tools = ToolRegistry::from_config(config);
    let system_prompt = config.system_prompt.clone();
    let max_iterations = config.max_iterations;
    let event_tx = event_tx.clone();

    tokio::spawn(async move {
        let mut agent = Agent::new(
            backends,
            provider,
            model,
            tools,
            system_prompt,
            max_iterations,
        );
        if let Err(error) = agent
            .run(prompt, |event| {
                let _ = event_tx.send(event);
            })
            .await
        {
            let _ = event_tx.send(AgentEvent::Failed(error.to_string()));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::Usage;
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    /// The whole UI, rendered row by row into an in-memory terminal.
    fn rows(app: &mut App, width: u16, height: u16) -> Vec<String> {
        let mut terminal =
            Terminal::new(TestBackend::new(width, height)).expect("the test terminal builds");
        let frame = terminal
            .draw(|frame| ui::draw(frame, app))
            .expect("the UI draws");
        frame
            .buffer
            .content
            .chunks(width as usize)
            .map(|row| row.iter().map(|cell| cell.symbol()).collect::<String>())
            .collect()
    }

    /// The status bar — the last row of the rendered frame.
    fn status_line(app: &mut App) -> String {
        let mut rendered = rows(app, 90, 6);
        rendered.pop().unwrap_or_default()
    }

    fn done(tokens: u32) -> AgentEvent {
        AgentEvent::Done {
            content: "answered".to_string(),
            usage: Usage {
                prompt_tokens: tokens / 2,
                completion_tokens: tokens - tokens / 2,
            },
        }
    }

    #[test]
    fn the_status_bar_starts_quiet() {
        let mut app = App::new("fake:fake-model".to_string());
        let line = status_line(&mut app);
        assert!(line.contains("fake:fake-model"), "{line}");
        assert!(line.contains("ready"), "{line}");
        assert!(!line.contains("tokens"), "nothing was spent yet: {line}");
    }

    #[test]
    fn the_status_bar_shows_usage_after_a_turn() {
        let mut app = App::new("fake:fake-model".to_string());
        app.apply(done(42));
        assert_eq!(app.tokens, 42);
        let line = status_line(&mut app);
        assert!(line.contains("42 tokens"), "{line}");
        assert!(line.contains("ready"), "{line}");
    }

    #[test]
    fn usage_accumulates_across_turns() {
        let mut app = App::new("fake:fake-model".to_string());
        app.apply(done(30));
        app.apply(done(12));
        assert_eq!(app.tokens, 42);
        assert!(status_line(&mut app).contains("42 tokens"));
    }

    #[test]
    fn a_failed_turn_leaves_the_count_alone() {
        let mut app = App::new("fake:fake-model".to_string());
        app.apply(done(30));
        app.apply(AgentEvent::Failed("boom".to_string()));
        assert_eq!(app.tokens, 30);
        assert_eq!(app.status, "failed");
        assert!(status_line(&mut app).contains("30 tokens"));
    }
}
