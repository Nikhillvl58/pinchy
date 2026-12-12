//! The terminal UI: transcript, input box, status bar.
//!
//! The agent runs in a background Tokio task and talks to the UI through
//! an unbounded channel, so model streaming never blocks key handling.

pub mod events;
pub mod ui;

use crate::agent::message::{Message, Role};
use crate::agent::{Agent, AgentEvent};
use crate::config::Config;
use crate::llm::Backends;
use crate::providers::ModelRef;
use crate::session::SessionLog;
use crate::tools::ToolRegistry;
use anyhow::Result;
use crossterm::event::{Event, EventStream, KeyCode, KeyModifiers};
use futures_util::StreamExt;
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;
use serde_json::Value;
use std::sync::{Arc, Mutex};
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
    /// Id of the session this conversation is saved to, if any.
    pub session: String,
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
}

impl App {
    fn new(target: String) -> Self {
        let mut app = Self::blank(target);
        app.entries.push(Entry::new(
            Speaker::Assistant,
            "pinchy ready. Ask for something, or Esc to leave.",
        ));
        app
    }

    /// State with an empty transcript: a resumed session fills it.
    fn blank(target: String) -> Self {
        Self {
            target,
            session: String::new(),
            input: String::new(),
            cursor: 0,
            entries: Vec::new(),
            streaming: None,
            scroll: 0,
            follow: true,
            busy: false,
            status: "ready".to_string(),
            pending_tool: None,
            should_quit: false,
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

    /// A transcript restored from a saved session, with a line saying so.
    fn restored(target: String, session: &str, messages: &[Message]) -> Self {
        let turns = messages
            .iter()
            .filter(|message| message.role == Role::User)
            .count();
        let mut app = Self::blank(target);
        app.session = session.to_string();
        app.entries.push(Entry::new(
            Speaker::Assistant,
            format!("resumed session {session} — {turns} turn(s) restored"),
        ));
        app.entries.extend(entries_from_messages(messages));
        app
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
            AgentEvent::Done { content, .. } => {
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
///
/// `log` carries the conversation being saved: a run that resumes a
/// session starts from its restored messages and keeps appending.
pub async fn run(
    config: Config,
    backends: Backends,
    reference: ModelRef,
    log: Arc<Mutex<SessionLog>>,
) -> Result<()> {
    crossterm::terminal::enable_raw_mode()?;
    let _guard = TerminalGuard;
    crossterm::execute!(std::io::stdout(), crossterm::terminal::EnterAlternateScreen)?;

    let backend = CrosstermBackend::new(std::io::stdout());
    let mut terminal = Terminal::new(backend)?;
    terminal.clear()?;

    // A resumed session comes back as a transcript the reader can scroll.
    let mut app = {
        let guard = log.lock().unwrap();
        match guard.session() {
            restored if !restored.turns.is_empty() => {
                App::restored(reference.to_string(), &restored.id, &restored.messages())
            }
            _ => App::new(reference.to_string()),
        }
    };
    if app.session.is_empty() {
        app.session = log.lock().unwrap().id().to_string();
    }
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
                &log,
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
    log: &Arc<Mutex<SessionLog>>,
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
                launch(
                    app, event_tx, config, backends, provider, model, prompt, log,
                );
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

/// Start a turn in the background, saving it when it finishes.
#[allow(clippy::too_many_arguments)]
fn launch(
    app: &mut App,
    event_tx: &UnboundedSender<AgentEvent>,
    config: &Config,
    backends: &Backends,
    provider: &str,
    model: &str,
    prompt: String,
    log: &Arc<Mutex<SessionLog>>,
) {
    app.busy = true;
    app.status = "thinking".to_string();
    app.follow = true;

    let backends = backends.clone();
    let provider = provider.to_string();
    let model = model.to_string();
    let system_prompt = config.system_prompt.clone();
    let max_iterations = config.max_iterations;
    let event_tx = event_tx.clone();
    let owned_config = config.clone();
    let log = Arc::clone(log);

    tokio::spawn(async move {
        // MCP servers connect inside the turn's task: their spawned
        // processes live for the turn, and a slow server never blocks
        // the interface.
        let tools = ToolRegistry::from_config_with_mcp(&owned_config).await;
        // Pick up whatever the session already holds: the first turn of
        // a fresh session starts from nothing, a resumed one from its
        // saved history.
        let conversation = log.lock().unwrap().conversation();
        let mut agent = if conversation.is_empty() {
            Agent::new(
                backends,
                provider,
                model,
                tools,
                system_prompt,
                max_iterations,
            )
        } else {
            Agent::with_conversation(
                backends,
                provider,
                model,
                tools,
                conversation,
                max_iterations,
            )
        };
        let before = agent.messages().len();
        let outcome = agent
            .run(prompt.clone(), |event| {
                let _ = event_tx.send(event);
            })
            .await;
        if let Err(error) = log.lock().unwrap().record_turn(
            before,
            agent.messages(),
            &prompt,
            agent.usage(),
            outcome.is_err(),
            &agent.target(),
        ) {
            let _ = event_tx.send(AgentEvent::Failed(format!("saving session: {error}")));
        }
        if let Err(error) = outcome {
            let _ = event_tx.send(AgentEvent::Failed(error.to_string()));
        }
    });
}

/// Replay saved messages as transcript entries, the way the live UI
/// shows them: tool calls and their results as one grey line each.
fn entries_from_messages(messages: &[Message]) -> Vec<Entry> {
    let mut entries = Vec::new();
    for message in messages {
        match message.role {
            // The persona is plumbing, not part of the conversation.
            Role::System => {}
            Role::User => entries.push(Entry::new(Speaker::User, message.content.clone())),
            Role::Assistant => {
                if !message.content.is_empty() {
                    entries.push(Entry::new(Speaker::Assistant, message.content.clone()));
                }
                for call in &message.tool_calls {
                    entries.push(Entry::new(
                        Speaker::Tool,
                        format!(
                            "▶ {} {}",
                            call.function.name,
                            one_line_json(&call.function.arguments_object())
                        ),
                    ));
                }
            }
            Role::Tool => entries.push(Entry::new(
                Speaker::Tool,
                format!(
                    "■ {} {}",
                    message.tool_name.as_deref().unwrap_or("tool"),
                    first_line(&message.content)
                ),
            )),
        }
    }
    entries
}

/// Compact single-line JSON, for a restored tool call's arguments.
fn one_line_json(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| value.to_string())
}

/// The first line of a saved tool result; long output stays off screen.
fn first_line(text: &str) -> &str {
    text.lines().next().unwrap_or("")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conversation() -> Vec<Message> {
        vec![
            Message::system("be helpful"),
            Message::user("read Cargo.toml"),
            Message {
                role: Role::Assistant,
                content: String::new(),
                tool_name: None,
                tool_call_id: None,
                tool_calls: vec![crate::agent::message::ToolCall {
                    id: Some("call_1".to_string()),
                    function: crate::agent::message::FunctionCall {
                        name: "read_file".to_string(),
                        arguments: serde_json::json!({"path": "Cargo.toml"}),
                    },
                }],
            },
            crate::agent::message::Message::tool_result(
                &crate::agent::message::ToolCall {
                    id: Some("call_1".to_string()),
                    function: crate::agent::message::FunctionCall {
                        name: "read_file".to_string(),
                        arguments: serde_json::Value::Null,
                    },
                },
                "[package]\nname = \"pinchy\"\nversion = \"0.1.0\"",
            ),
            Message {
                role: Role::Assistant,
                content: "The crate is named pinchy.".to_string(),
                tool_name: None,
                tool_call_id: None,
                tool_calls: Vec::new(),
            },
        ]
    }

    #[test]
    fn restored_sessions_replay_as_a_transcript() {
        let app = App::restored(
            "ollama:m".to_string(),
            "20261212-195230-48291",
            &conversation(),
        );
        assert_eq!(app.session, "20261212-195230-48291");
        assert_eq!(app.target, "ollama:m");
        // A notice, the user's prompt, the tool call, its result and the answer.
        assert_eq!(app.entries.len(), 5);
        assert!(app.entries[0].text.contains("resumed session 20261212"));
        assert_eq!(app.entries[1].speaker, Speaker::User);
        assert_eq!(app.entries[1].text, "read Cargo.toml");
        assert_eq!(app.entries[2].speaker, Speaker::Tool);
        assert!(app.entries[2].text.contains("read_file"));
        // Only the first line of a long tool result is shown.
        assert_eq!(app.entries[3].text, "■ read_file [package]");
        assert_eq!(app.entries[4].speaker, Speaker::Assistant);
        assert_eq!(app.entries[4].text, "The crate is named pinchy.");
    }

    #[test]
    fn the_system_prompt_never_shows_in_the_transcript() {
        let entries = entries_from_messages(&[Message::system("be helpful"), Message::user("hi")]);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].speaker, Speaker::User);
    }
}
