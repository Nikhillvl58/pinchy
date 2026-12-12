//! The terminal UI: transcript, input box, status bar.
//!
//! The agent runs in a background Tokio task and talks to the UI through
//! an unbounded channel, so model streaming never blocks key handling.

pub mod events;
pub mod ui;

use crate::agent::message::{Message, Role};
use crate::agent::{Agent, AgentEvent};
use crate::approvals::{Answerer, ApprovalPolicy, ApprovalRequest, Approvals, Choice};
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
    /// Who answers approval prompts (absent when everything is
    /// pre-approved, in which case no prompt is ever raised).
    answerer: Option<Answerer>,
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
    /// A tool call waiting for a y/n. While this is set the turn is
    /// stopped and the keys below answer it instead of typing.
    pub pending_approval: Option<ApprovalRequest>,
    pub should_quit: bool,
    /// Tokens spent in this session, shown in the status bar.
    pub tokens: u32,
}

impl App {
    fn new(target: String, answerer: Option<Answerer>) -> Self {
        let mut app = Self::blank(target, answerer);
        app.entries.push(Entry::new(
            Speaker::Assistant,
            "pinchy ready. Ask for something, or Esc to leave.",
        ));
        app
    }

    /// State with an empty transcript: a resumed session fills it.
    fn blank(target: String, answerer: Option<Answerer>) -> Self {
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
            pending_approval: None,
            answerer,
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

    /// A transcript restored from a saved session, with a line saying so.
    fn restored(target: String, session: &str, messages: &[Message]) -> Self {
        let turns = messages
            .iter()
            .filter(|message| message.role == Role::User)
            .count();
        let mut app = Self::blank(target, None);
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
            AgentEvent::ApprovalRequested { name, args } => {
                self.pending_approval = Some(ApprovalRequest::new(name, args));
                self.pending_tool = self.pending_approval.as_ref().map(|ask| ask.tool.clone());
                self.status = "approval needed".to_string();
            }
            AgentEvent::ApprovalGranted { name, by } => {
                self.pending_approval = None;
                self.push_tool(format!("✔ {name} — approved by {by}"));
                self.status = "running a tool".to_string();
            }
            AgentEvent::ApprovalDenied { name, by } => {
                self.pending_approval = None;
                self.push_tool(format!("✖ {name} — not approved by {by}; it did not run"));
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
///
/// `log` carries the conversation being saved: a run that resumes a
/// session starts from its restored messages and keeps appending.
/// `pre_approved` is `--yes`: the approval policy still decides which
/// tools need a yes, but the answer is already in hand, so no prompt is
/// drawn. Otherwise every tool the policy gates stops the turn and
/// waits for a key press.
pub async fn run(
    config: Config,
    backends: Backends,
    reference: ModelRef,
    log: Arc<Mutex<SessionLog>>,
    pre_approved: bool,
) -> Result<()> {
    crossterm::terminal::enable_raw_mode()?;
    let _guard = TerminalGuard;
    crossterm::execute!(std::io::stdout(), crossterm::terminal::EnterAlternateScreen)?;

    let backend = CrosstermBackend::new(std::io::stdout());
    let mut terminal = Terminal::new(backend)?;
    terminal.clear()?;

    let policy = ApprovalPolicy::from_config(&config.approvals);
    let (approvals, answerer) = if pre_approved {
        (Approvals::pre_approved(policy), None)
    } else {
        let link = crate::approvals::ApprovalLink::new();
        let answerer = link.answerer;
        (
            Approvals::interactive(policy, std::sync::Arc::new(link.asker)),
            Some(answerer),
        )
    };

    // A resumed session comes back as a transcript the reader can scroll.
    let mut app = {
        let guard = log.lock().unwrap();
        match guard.session() {
            restored if !restored.turns.is_empty() => {
                App::restored(reference.to_string(), &restored.id, &restored.messages())
            }
            _ => App::new(reference.to_string(), answerer),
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
                        &approvals,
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
    approvals: &Approvals,
    provider: &mut String,
    model: &mut String,
    log: &Arc<Mutex<SessionLog>>,
) {
    // An approval prompt owns the keyboard until it is answered: the
    // agent turn is waiting on this key press.
    if app.pending_approval.is_some() {
        let choice = match code {
            KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter => Choice::Once,
            KeyCode::Char('a') | KeyCode::Char('A') => Choice::Always,
            // `n`, Esc, or anything else: no.
            _ => Choice::Never,
        };
        let answered = app
            .answerer
            .as_ref()
            .map(|answerer| answerer.respond(choice))
            .unwrap_or(false);
        if answered {
            let tool = app
                .pending_approval
                .take()
                .map(|ask| ask.tool)
                .unwrap_or_default();
            let granted = choice != Choice::Never;
            app.pending_tool = granted.then_some(tool);
            app.status = if granted {
                "approving a tool".to_string()
            } else {
                "refusing a tool".to_string()
            };
        } else {
            // The agent is not waiting any more (the turn moved on).
            app.pending_approval = None;
            app.status = "the agent moved on".to_string();
        }
        return;
    }
    match code {
        KeyCode::Esc => app.should_quit = true,
        // Ctrl+C leaves even while an approval prompt is up.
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
                    app, event_tx, config, backends, approvals, provider, model, prompt, log,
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
    approvals: &Approvals,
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
    let approvals = approvals.clone();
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
        }
        .with_approvals(approvals);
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

    use crate::approvals::{Answer, ApprovalLink, ApprovalRequest, Approver, Interactive};
    use crate::llm::Usage;
    use crate::session::SessionLog;
    use ratatui::backend::TestBackend;
    use serde_json::json;
    use std::sync::Arc;

    /// A throwaway session log, so key handling can be driven the same
    /// way the real event loop drives it.
    fn test_log() -> Arc<Mutex<SessionLog>> {
        let dir = std::env::temp_dir().join(format!("pinchy-tui-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let store = crate::session::SessionStore::new(&dir);
        Arc::new(Mutex::new(SessionLog::new(store, 8)))
    }

    /// An app with one approval prompt on screen, plus the agent's end
    /// of the conversation, so a key press can be checked end to end.
    fn asking() -> (App, Arc<Interactive>) {
        let ApprovalLink { asker, answerer } = ApprovalLink::new();
        let mut app = App::new("ollama:test".to_string(), Some(answerer));
        app.apply(AgentEvent::ApprovalRequested {
            name: "write_file".to_string(),
            args: json!({"path": "note.txt", "content": "hello"}),
        });
        (app, Arc::new(asker))
    }

    /// Everything drawn, as text.
    fn rendered(app: &mut App) -> String {
        let mut terminal = Terminal::new(TestBackend::new(70, 14)).unwrap();
        terminal.draw(|frame| ui::draw(frame, app)).unwrap();
        terminal
            .backend()
            .buffer()
            .content()
            .chunks(70)
            .map(|row| {
                row.iter()
                    .map(|cell| cell.symbol())
                    .collect::<String>()
                    .trim_end()
                    .to_string()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn the_prompt_shows_the_tool_its_arguments_and_the_keys() {
        let (mut app, _asker) = asking();
        assert_eq!(app.status, "approval needed");

        let screen = rendered(&mut app);
        assert!(screen.contains("allow"), "{screen}");
        assert!(screen.contains("write_file"), "{screen}");
        assert!(
            screen.contains("note.txt"),
            "the arguments are shown: {screen}"
        );
        assert!(screen.contains("[y] once"), "{screen}");
        assert!(screen.contains("[a] always this session"), "{screen}");
        assert!(screen.contains("[n] no"), "{screen}");
    }

    #[tokio::test]
    async fn a_key_press_answers_the_waiting_agent() {
        let (mut app, asker) = asking();

        let (event_tx, _event_rx) = tokio::sync::mpsc::unbounded_channel();
        let config = Config::default();
        let backends = Backends::empty();
        let approvals = Approvals::unrestricted();
        let mut provider = "ollama".to_string();
        let mut model = "test".to_string();
        let log = test_log();
        let request = ApprovalRequest::new("write_file", json!({"path": "note.txt"}));

        // `a` means yes, and stop asking about this tool this session.
        handle_key(
            &mut app,
            KeyCode::Char('a'),
            KeyModifiers::NONE,
            &event_tx,
            &config,
            &backends,
            &approvals,
            &mut provider,
            &mut model,
            &log,
        );
        assert!(app.pending_approval.is_none(), "the prompt is answered");
        assert_eq!(app.status, "approving a tool");
        assert_eq!(
            asker.ask(&request).await,
            Answer::Approved("you, always this session".to_string())
        );
        // Remembered: the same tool does not prompt again.
        assert_eq!(
            asker.ask(&request).await,
            Answer::Approved("you, earlier this session".to_string())
        );
    }

    #[tokio::test]
    async fn n_refuses_and_the_agent_is_told() {
        let (mut app, asker) = asking();

        let (event_tx, _event_rx) = tokio::sync::mpsc::unbounded_channel();
        let config = Config::default();
        let backends = Backends::empty();
        let approvals = Approvals::unrestricted();
        let mut provider = "ollama".to_string();
        let mut model = "test".to_string();
        let log = test_log();

        handle_key(
            &mut app,
            KeyCode::Char('n'),
            KeyModifiers::NONE,
            &event_tx,
            &config,
            &backends,
            &approvals,
            &mut provider,
            &mut model,
            &log,
        );
        assert!(app.pending_approval.is_none());
        assert_eq!(app.status, "refusing a tool");
        let answer = asker
            .ask(&ApprovalRequest::new("write_file", json!({})))
            .await;
        assert_eq!(answer, Answer::Denied("you".to_string()));
    }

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
        let mut app = App::new("fake:fake-model".to_string(), None);
        let line = status_line(&mut app);
        assert!(line.contains("fake:fake-model"), "{line}");
        assert!(line.contains("ready"), "{line}");
        assert!(!line.contains("tokens"), "nothing was spent yet: {line}");
    }

    #[test]
    fn the_status_bar_shows_usage_after_a_turn() {
        let mut app = App::new("fake:fake-model".to_string(), None);
        app.apply(done(42));
        assert_eq!(app.tokens, 42);
        let line = status_line(&mut app);
        assert!(line.contains("42 tokens"), "{line}");
        assert!(line.contains("ready"), "{line}");
    }

    #[test]
    fn usage_accumulates_across_turns() {
        let mut app = App::new("fake:fake-model".to_string(), None);
        app.apply(done(30));
        app.apply(done(12));
        assert_eq!(app.tokens, 42);
        assert!(status_line(&mut app).contains("42 tokens"));
    }

    #[test]
    fn a_failed_turn_leaves_the_count_alone() {
        let mut app = App::new("fake:fake-model".to_string(), None);
        app.apply(done(30));
        app.apply(AgentEvent::Failed("boom".to_string()));
        assert_eq!(app.tokens, 30);
        assert_eq!(app.status, "failed");
        assert!(status_line(&mut app).contains("30 tokens"));
    }
}
