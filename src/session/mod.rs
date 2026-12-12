//! Conversation persistence: every completed turn is written to disk as
//! JSONL, so a session can be listed, read by other tools, and resumed
//! later — in the TUI or with `--print`.
//!
//! One file per session lives in the pinchy state directory
//! (`<config dir>/pinchy/sessions`, or `$PINCHY_SESSION_DIR`):
//!
//! ```text
//! 20261212-195230-48291.jsonl
//! {"type":"header","id":"20261212-195230-48291","started_at":"2026-12-12T19:52:30.412",
//!  "model":"ollama:qwen2.5-coder:7b","system_prompt":"You are pinchy…"}
//! {"type":"turn","at":"2026-12-12T19:53:04.118","prompt":"read Cargo.toml",
//!  "usage":{"prompt_tokens":41,"completion_tokens":17},"failed":false,
//!  "messages":[{"role":"user","content":"read Cargo.toml"},
//!              {"role":"assistant","tool_calls":[…]},
//!              {"role":"tool","tool_name":"read_file","content":"[package]\n…"},
//!              {"role":"assistant","content":"The crate is named pinchy."}]}
//! ```
//!
//! The first line is the header; every later line is one completed turn
//! holding the messages that turn produced — the user prompt, the
//! assistant's tool calls, the tool results and the final answer. One
//! JSON object per line keeps the file append-friendly and readable by
//! anything that reads JSONL.
//!
//! History stays bounded: only the most recent
//! [`Config::max_history_turns`](crate::config::Config::max_history_turns)
//! turns are written, oldest dropped first.

use crate::agent::message::{Message, Role};
use crate::llm::Usage;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Environment variable that relocates the session directory.
pub const DIR_ENV: &str = "PINCHY_SESSION_DIR";

/// Turns a saved session keeps by default. Older turns are dropped
/// first, so a session that runs for weeks cannot grow without bound.
pub const DEFAULT_MAX_HISTORY_TURNS: usize = 50;

/// Where sessions live when nothing says otherwise.
pub fn default_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os(DIR_ENV) {
        if !dir.is_empty() {
            return Ok(PathBuf::from(dir));
        }
    }
    let base = dirs::config_dir().context("no config directory on this platform")?;
    Ok(base.join("pinchy").join("sessions"))
}

/// Sessions on disk: one JSONL file per id.
#[derive(Debug, Clone)]
pub struct SessionStore {
    dir: PathBuf,
}

impl SessionStore {
    /// A store rooted at `dir`.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    /// The store at [`default_dir`].
    pub fn open_default() -> Result<Self> {
        Ok(Self::new(default_dir()?))
    }

    /// The directory holding the session files.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The file a session with this id lives in.
    pub fn path(&self, id: &str) -> Result<PathBuf> {
        Ok(self.dir.join(format!("{}.jsonl", checked_id(id)?)))
    }

    /// Write the session back: header plus its bounded turns.
    pub fn save(&self, session: &Session) -> Result<()> {
        std::fs::create_dir_all(&self.dir)
            .with_context(|| format!("creating {}", self.dir.display()))?;
        let path = self.path(&session.id)?;
        let mut text = String::new();
        text.push_str(&line(&Record::Header(session.header()))?);
        for turn in &session.turns {
            text.push_str(&line(&Record::Turn(turn.clone()))?);
        }
        // Write beside the target, then swap it in, so a crash mid-write
        // leaves the previous file intact.
        let temp = path.with_extension("jsonl.tmp");
        std::fs::write(&temp, text).with_context(|| format!("writing {}", temp.display()))?;
        std::fs::rename(&temp, &path).with_context(|| format!("saving {}", path.display()))?;
        Ok(())
    }

    /// Read one session back.
    pub fn load(&self, id: &str) -> Result<Session> {
        let path = self.path(id)?;
        if !path.is_file() {
            bail!("no saved session `{id}` — `pinchy sessions` lists what is saved");
        }
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading session {}", path.display()))?;
        Session::from_jsonl(&text).with_context(|| format!("parsing session {}", path.display()))
    }

    /// Every session in the store, most recently updated first. A file
    /// that will not parse is left out: a listing is a nicety, not a gate.
    pub fn summaries(&self) -> Vec<SessionSummary> {
        let mut summaries: Vec<SessionSummary> = self
            .read_sessions()
            .into_iter()
            .filter_map(Result::ok)
            .map(|file| {
                let mut summary = file.session.summary();
                summary.mtime = file.mtime;
                summary
            })
            .collect();
        // Ties on the millisecond timestamp are broken by the file's
        // mtime, so a later save always lists first, and the (random)
        // id only ever breaks a true tie.
        summaries.sort_by(|a, b| {
            (b.updated_at.as_str(), b.mtime, b.id.as_str()).cmp(&(
                a.updated_at.as_str(),
                a.mtime,
                a.id.as_str(),
            ))
        });
        summaries
    }

    /// The most recently updated session, if any. Unlike
    /// [`SessionStore::summaries`] this reports unreadable files, so
    /// `--continue` never silently resumes the wrong conversation.
    pub fn latest_id(&self) -> Result<Option<String>> {
        let mut newest: Option<SessionSummary> = None;
        for file in self.read_sessions() {
            let file = file?;
            let mut summary = file.session.summary();
            summary.mtime = file.mtime;
            let better = match &newest {
                None => true,
                Some(current) => {
                    (
                        summary.updated_at.as_str(),
                        summary.mtime,
                        summary.id.as_str(),
                    ) > (
                        current.updated_at.as_str(),
                        current.mtime,
                        current.id.as_str(),
                    )
                }
            };
            if better {
                newest = Some(summary);
            }
        }
        Ok(newest.map(|summary| summary.id))
    }

    /// Every readable session file, in directory order, with the file's
    /// modification time so callers can break `updated_at` ties.
    fn read_sessions(&self) -> Vec<Result<SessionFile>> {
        let Ok(entries) = std::fs::read_dir(&self.dir) else {
            return Vec::new();
        };
        entries
            .filter_map(Result::ok)
            .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "jsonl"))
            .map(|entry| {
                let path = entry.path();
                let mtime = std::fs::metadata(&path)
                    .and_then(|meta| meta.modified())
                    .unwrap_or(std::time::UNIX_EPOCH);
                let text = std::fs::read_to_string(&path)
                    .with_context(|| format!("reading session {}", path.display()))?;
                let session = Session::from_jsonl(&text)
                    .with_context(|| format!("parsing session {}", path.display()))?;
                Ok(SessionFile { session, mtime })
            })
            .collect()
    }
}

/// One session file as read from disk: the parsed session plus the
/// file's modification time.
struct SessionFile {
    session: Session,
    mtime: std::time::SystemTime,
}

/// A saved conversation: its header plus its turns.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Session {
    /// Filename-safe id, assigned at creation.
    pub id: String,
    /// When the session started, `YYYY-MM-DDTHH:MM:SS.mmm`.
    pub started_at: String,
    /// The `provider:model` last used in this session.
    pub model: String,
    /// The system prompt the conversation started from.
    pub system_prompt: String,
    /// Completed turns, oldest first.
    #[serde(default)]
    pub turns: Vec<Turn>,
}

/// The header line of a session file.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct SessionHeader {
    id: String,
    started_at: String,
    model: String,
    system_prompt: String,
}

/// One JSONL record in a session file.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum Record {
    Header(SessionHeader),
    Turn(Turn),
}

/// One completed turn: what the user asked and everything that came back.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Turn {
    /// When the turn finished, `YYYY-MM-DDTHH:MM:SS.mmm`.
    pub at: String,
    /// The user's prompt for this turn.
    pub prompt: String,
    /// The messages this turn produced: the user message, the
    /// assistant's tool calls, the tool results, the final answer.
    pub messages: Vec<Message>,
    /// Tokens this turn consumed.
    #[serde(default)]
    pub usage: Usage,
    /// True when the turn ended in an error instead of an answer.
    #[serde(default)]
    pub failed: bool,
}

/// What `pinchy sessions` prints about one session.
#[derive(Debug, Clone)]
pub struct SessionSummary {
    pub id: String,
    pub started_at: String,
    pub updated_at: String,
    /// The file's modification time, used only to break ties on the
    /// (millisecond) `updated_at` so a later save sorts first.
    pub mtime: std::time::SystemTime,
    pub model: String,
    pub turns: usize,
    pub messages: usize,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

impl Session {
    /// A fresh session aimed at `model` with `system_prompt`.
    pub fn new(model: impl Into<String>, system_prompt: impl Into<String>) -> Self {
        Self {
            id: new_id(),
            started_at: stamp(),
            model: model.into(),
            system_prompt: system_prompt.into(),
            turns: Vec::new(),
        }
    }

    /// Remember a finished turn.
    pub fn record_turn(
        &mut self,
        prompt: &str,
        messages: Vec<Message>,
        usage: Usage,
        failed: bool,
    ) {
        self.turns.push(Turn {
            at: stamp(),
            prompt: prompt.to_string(),
            messages,
            usage,
            failed,
        });
    }

    /// Drop the oldest turns so a long-running session stays bounded.
    pub fn trim_to(&mut self, max_turns: usize) {
        if self.turns.len() > max_turns {
            let excess = self.turns.len() - max_turns;
            self.turns.drain(..excess);
        }
    }

    /// The conversation to replay: system prompt first, then every saved
    /// turn. A turn that stopped between a tool call and its result is
    /// trimmed at the tail, because providers reject that shape.
    pub fn messages(&self) -> Vec<Message> {
        let mut messages = Vec::with_capacity(1 + self.message_count());
        messages.push(Message::system(self.system_prompt.clone()));
        for turn in &self.turns {
            messages.extend(turn.messages.iter().cloned());
        }
        close_open_tool_calls(messages)
    }

    /// How many messages the saved turns hold.
    pub fn message_count(&self) -> usize {
        self.turns.iter().map(|turn| turn.messages.len()).sum()
    }

    /// When this session was last touched.
    pub fn updated_at(&self) -> &str {
        self.turns
            .last()
            .map(|turn| turn.at.as_str())
            .unwrap_or(self.started_at.as_str())
    }

    /// The header line this session writes.
    fn header(&self) -> SessionHeader {
        SessionHeader {
            id: self.id.clone(),
            started_at: self.started_at.clone(),
            model: self.model.clone(),
            system_prompt: self.system_prompt.clone(),
        }
    }

    /// Parse a whole session file.
    fn from_jsonl(text: &str) -> Result<Self> {
        let mut header: Option<SessionHeader> = None;
        let mut turns = Vec::new();
        for (index, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let record: Record = serde_json::from_str(line)
                .with_context(|| format!("line {} of the session file", index + 1))?;
            match record {
                Record::Header(found) => {
                    if header.is_some() {
                        bail!("a session file has one header, not two");
                    }
                    header = Some(found);
                }
                Record::Turn(turn) => turns.push(turn),
            }
        }
        let header = header.context("session file has no header")?;
        Ok(Self {
            id: header.id,
            started_at: header.started_at,
            model: header.model,
            system_prompt: header.system_prompt,
            turns,
        })
    }

    /// The `pinchy sessions` row for this session.
    fn summary(&self) -> SessionSummary {
        let mut summary = SessionSummary {
            id: self.id.clone(),
            started_at: self.started_at.clone(),
            updated_at: self.updated_at().to_string(),
            model: self.model.clone(),
            turns: self.turns.len(),
            messages: self.message_count(),
            prompt_tokens: 0,
            completion_tokens: 0,
            mtime: std::time::UNIX_EPOCH,
        };
        for turn in &self.turns {
            summary.prompt_tokens += turn.usage.prompt_tokens;
            summary.completion_tokens += turn.usage.completion_tokens;
        }
        summary
    }
}

/// A session as a run sees it: nothing is written until the first turn
/// finishes, so opening pinchy and leaving again saves nothing.
#[derive(Debug)]
pub struct SessionLog {
    store: SessionStore,
    session: Session,
    max_turns: usize,
}

impl SessionLog {
    /// Start logging a new session.
    pub fn new(store: SessionStore, max_turns: usize) -> Self {
        Self {
            store,
            session: Session::new(String::new(), String::new()),
            max_turns,
        }
    }

    /// Continue an existing session, keeping its id and start time.
    pub fn resumed(session: Session, store: SessionStore, max_turns: usize) -> Self {
        Self {
            store,
            session,
            max_turns,
        }
    }

    /// The session in progress.
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// Its id, known before the first turn completes.
    pub fn id(&self) -> &str {
        &self.session.id
    }

    /// The conversation an agent should pick up. Empty until a turn has
    /// been recorded, which is when a fresh run starts from scratch.
    pub fn conversation(&self) -> Vec<Message> {
        if self.session.turns.is_empty() {
            return Vec::new();
        }
        self.session.messages()
    }

    /// Save a finished turn.
    ///
    /// `before` is the conversation length the turn started from and
    /// `after` the whole conversation afterwards, so the turn's own
    /// messages are the slice between them. `model` is the
    /// `provider:model` the turn actually ran on.
    pub fn record_turn(
        &mut self,
        before: usize,
        after: &[Message],
        prompt: &str,
        usage: Usage,
        failed: bool,
        model: &str,
    ) -> Result<()> {
        anyhow::ensure!(
            before <= after.len(),
            "conversation shrank from {before} to {} messages",
            after.len()
        );
        // The first message is always the system prompt: the agent seeds
        // it, and a resumed conversation carries it in its history.
        let system_prompt = after
            .first()
            .filter(|message| message.role == Role::System)
            .map(|message| message.content.clone())
            .unwrap_or_default();
        if self.session.system_prompt.is_empty() {
            self.session.system_prompt = system_prompt;
        }
        self.session.model = model.to_string();
        let messages = after[before..].to_vec();
        self.session.record_turn(prompt, messages, usage, failed);
        self.session.trim_to(self.max_turns);
        self.store.save(&self.session)
    }
}

/// A timestamp good enough for a session log, with the milliseconds
/// that keep two turns in the same second in order:
/// `YYYY-MM-DDTHH:MM:SS.mmm`.
fn stamp() -> String {
    let millis = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis())
        .unwrap_or(0);
    format!("{}.{:03}", crate::company::now_stamp(), millis % 1000)
}

/// Ids sort by age: `YYYYMMDD-HHMMSS-nnnnn`.
fn new_id() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.subsec_nanos())
        .unwrap_or(0);
    format!("{}-{:05}", id_stamp(), nanos % 100_000)
}

/// The shared timestamp, folded into something filename-safe.
fn id_stamp() -> String {
    let digits: String = crate::company::now_stamp()
        .chars()
        .filter(char::is_ascii_digit)
        .collect();
    match (digits.get(..8), digits.get(8..14)) {
        (Some(date), Some(time)) => format!("{date}-{time}"),
        _ => "session".to_string(),
    }
}

/// Ids become file names, so keep them boring.
fn checked_id(raw: &str) -> Result<&str> {
    anyhow::ensure!(!raw.is_empty(), "session id is empty");
    anyhow::ensure!(raw.len() <= 64, "session id `{raw}` is too long");
    anyhow::ensure!(
        raw.chars()
            .all(|character| character.is_ascii_alphanumeric()
                || character == '-'
                || character == '_'),
        "session id `{raw}` has characters a file name cannot hold"
    );
    Ok(raw)
}

/// One JSONL line, newline included.
fn line(record: &Record) -> Result<String> {
    let mut text = serde_json::to_string(record).context("serialising session record")?;
    text.push('\n');
    Ok(text)
}

/// Drop the tail of a conversation that ends mid tool call: a turn can
/// fail after the model asked for a tool but before the result came
/// back, and no provider accepts a call with no answer.
fn close_open_tool_calls(mut messages: Vec<Message>) -> Vec<Message> {
    while !tool_calls_are_answered(&messages) {
        if messages.pop().is_none() {
            break;
        }
    }
    messages
}

/// True when every assistant tool call has a matching tool result.
fn tool_calls_are_answered(messages: &[Message]) -> bool {
    let mut waiting: Vec<String> = Vec::new();
    for message in messages {
        match message.role {
            Role::Assistant => {
                for call in &message.tool_calls {
                    waiting.push(call.call_id());
                }
            }
            Role::Tool => {
                if let Some(id) = &message.tool_call_id {
                    waiting.retain(|pending| pending != id);
                }
            }
            _ => {}
        }
    }
    waiting.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::{Agent, AgentEvent};
    use crate::llm::{Backends, ChatClient, ChatRequest, ChatResponse};
    use crate::tools::ToolRegistry;
    use async_trait::async_trait;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    fn assistant(content: &str) -> Message {
        Message {
            role: Role::Assistant,
            content: content.to_string(),
            tool_name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        }
    }

    fn assistant_reading(path: &str) -> Message {
        Message {
            role: Role::Assistant,
            content: String::new(),
            tool_name: None,
            tool_call_id: None,
            tool_calls: vec![crate::agent::message::ToolCall {
                id: Some("call_1".to_string()),
                function: crate::agent::message::FunctionCall {
                    name: "read_file".to_string(),
                    arguments: serde_json::json!({"path": path}),
                },
            }],
        }
    }

    fn tool_result(name: &str, content: &str) -> Message {
        crate::agent::message::Message::tool_result(
            &crate::agent::message::ToolCall {
                id: Some("call_1".to_string()),
                function: crate::agent::message::FunctionCall {
                    name: name.to_string(),
                    arguments: serde_json::Value::Null,
                },
            },
            content,
        )
    }

    fn store(name: &str) -> (SessionStore, PathBuf) {
        let dir =
            std::env::temp_dir().join(format!("pinchy-session-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        (SessionStore::new(&dir), dir)
    }

    fn sample() -> Session {
        let mut session = Session::new("ollama:qwen2.5-coder:7b", "be helpful");
        session.record_turn(
            "read Cargo.toml",
            vec![
                Message::user("read Cargo.toml"),
                assistant_reading("Cargo.toml"),
                tool_result("read_file", "[package]\nname = \"pinchy\""),
                assistant("The crate is named pinchy."),
            ],
            Usage {
                prompt_tokens: 41,
                completion_tokens: 17,
            },
            false,
        );
        session
    }

    #[test]
    fn saves_and_loads_the_whole_conversation() {
        let (store, dir) = store("round-trip");
        let session = sample();
        store.save(&session).unwrap();

        let path = dir.join(format!("{}.jsonl", session.id));
        assert!(path.is_file(), "session file written: {}", path.display());
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.lines().count() == 2, "header plus one turn: {text}");
        assert!(text.starts_with("{\"type\":\"header\""), "{text}");
        assert!(text.contains("\"type\":\"turn\""), "{text}");

        let loaded = store.load(&session.id).unwrap();
        assert_eq!(loaded.id, session.id);
        assert_eq!(loaded.model, "ollama:qwen2.5-coder:7b");
        assert_eq!(loaded.system_prompt, "be helpful");
        assert_eq!(loaded.turns.len(), 1);
        assert_eq!(loaded.turns[0].prompt, "read Cargo.toml");
        assert_eq!(loaded.turns[0].usage.completion_tokens, 17);
        assert!(!loaded.turns[0].failed);

        // The replayed conversation is the system prompt, then the turn.
        let messages = loaded.messages();
        assert_eq!(messages.len(), 5);
        assert_eq!(messages[0].role, Role::System);
        assert_eq!(messages[0].content, "be helpful");
        assert_eq!(messages[1].content, "read Cargo.toml");
        assert_eq!(messages[2].tool_calls.len(), 1);
        assert_eq!(messages[2].tool_calls[0].function.name, "read_file");
        assert_eq!(messages[3].role, Role::Tool);
        assert_eq!(messages[4].content, "The crate is named pinchy.");
    }

    #[test]
    fn trims_to_the_cap_keeping_the_newest_turns() {
        let mut session = Session::new("ollama:m", "system");
        for index in 0..5 {
            session.record_turn(
                &format!("prompt {index}"),
                vec![Message::user(format!("prompt {index}")), assistant("ok")],
                Usage::default(),
                false,
            );
        }
        session.trim_to(3);
        assert_eq!(session.turns.len(), 3);
        assert_eq!(session.turns[0].prompt, "prompt 2");
        assert_eq!(session.turns[2].prompt, "prompt 4");
        assert_eq!(session.updated_at(), session.turns[2].at);
    }

    #[test]
    fn caps_written_history_at_the_bound() {
        let (store, _dir) = store("cap");
        let mut log = SessionLog::new(store.clone(), 2);
        let system = Message::system("system");
        for index in 0..4 {
            let mut after = vec![system.clone(), Message::user(format!("p{index}"))];
            after.push(assistant(&format!("a{index}")));
            log.record_turn(
                1,
                &after,
                &format!("p{index}"),
                Usage::default(),
                false,
                "ollama:m",
            )
            .unwrap();
        }
        let loaded = store.load(log.id()).unwrap();
        assert_eq!(loaded.turns.len(), 2, "only the newest turns are kept");
        assert_eq!(loaded.turns[0].prompt, "p2");
        assert_eq!(loaded.turns[1].prompt, "p3");
    }

    #[test]
    fn writes_nothing_until_a_turn_finishes() {
        let (store, dir) = store("lazy");
        let log = SessionLog::new(store.clone(), 5);
        assert!(!log.id().is_empty(), "the id exists up front");
        assert!(log.conversation().is_empty());
        assert_eq!(
            std::fs::read_dir(&dir).unwrap().count(),
            0,
            "no file is written for a session nobody used"
        );
    }

    #[test]
    fn listings_sort_newest_first_and_count_turns() {
        let (store, _dir) = store("listing");
        let first = sample();
        store.save(&first).unwrap();
        let mut second = Session::new("groq:llama", "system");
        for index in 0..2 {
            second.record_turn(
                &format!("q{index}"),
                vec![Message::user("q"), assistant("a")],
                Usage {
                    prompt_tokens: 1,
                    completion_tokens: 2,
                },
                false,
            );
        }
        store.save(&second).unwrap();

        let summaries = store.summaries();
        assert_eq!(summaries.len(), 2);
        assert_eq!(summaries[0].id, second.id, "most recently updated first");
        assert_eq!(summaries[0].turns, 2);
        assert_eq!(summaries[0].messages, 4);
        assert_eq!(summaries[0].prompt_tokens, 2);
        assert_eq!(summaries[0].model, "groq:llama");
        assert_eq!(
            store.latest_id().unwrap().as_deref(),
            Some(second.id.as_str())
        );
    }

    #[test]
    fn latest_follows_the_last_update_not_the_oldest_session() {
        let (store, _dir) = store("latest");
        let mut first = sample();
        store.save(&first).unwrap();
        let second = Session::new("ollama:m", "system");
        store.save(&second).unwrap();

        // A late turn on the older session makes it the most recent.
        first.record_turn(
            "and one more",
            vec![Message::user("and one more"), assistant("done")],
            Usage::default(),
            false,
        );
        store.save(&first).unwrap();
        assert_eq!(
            store.latest_id().unwrap().as_deref(),
            Some(first.id.as_str())
        );
    }

    #[test]
    fn a_turn_that_stopped_mid_tool_call_is_trimmed_on_replay() {
        let mut session = Session::new("ollama:m", "system");
        session.record_turn(
            "read the file",
            vec![
                Message::user("read the file"),
                assistant_reading("Cargo.toml"),
                // The model asked for a tool and the run died here.
            ],
            Usage::default(),
            true,
        );
        let messages = session.messages();
        assert_eq!(messages.len(), 2, "the dangling call is dropped");
        assert_eq!(messages[1].role, Role::User);
    }

    #[test]
    fn unknown_and_unsafe_ids_fail_loudly() {
        let (store, _dir) = store("ids");
        let error = store.load("nope").unwrap_err().to_string();
        assert!(error.contains("no saved session `nope`"), "{error}");
        for bad in ["../etc/passwd", "a/b", "with dot", ""] {
            assert!(store.path(bad).is_err(), "`{bad}` must be refused");
        }
    }

    #[test]
    fn corrupt_files_do_not_break_the_listing() {
        let (store, dir) = store("corrupt");
        store.save(&sample()).unwrap();
        std::fs::write(dir.join("broken.jsonl"), "not json at all\n").unwrap();
        std::fs::write(dir.join("empty.jsonl"), "").unwrap();
        std::fs::write(dir.join("ignored.txt"), "not a session").unwrap();
        assert_eq!(store.summaries().len(), 1, "only the good file is listed");
        assert!(store.latest_id().is_err(), "strict readers say why");
    }

    #[test]
    fn the_env_variable_moves_the_directory() {
        let previous = std::env::var_os(DIR_ENV);
        let moved = std::env::temp_dir().join(format!("pinchy-moved-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&moved);
        std::env::set_var(DIR_ENV, &moved);
        let dir = default_dir().unwrap();
        std::env::remove_var(DIR_ENV);
        if let Some(previous) = previous {
            std::env::set_var(DIR_ENV, previous);
        }
        assert_eq!(dir, moved);
        let _ = std::fs::remove_dir_all(&moved);
    }

    // ---- the resume path, driven by a stubbed client -------------------

    /// A backend that answers from a script: no network, no server.
    struct StubClient {
        replies: Mutex<VecDeque<ChatResponse>>,
        /// Message count of every request it saw.
        seen: Mutex<Vec<usize>>,
    }

    impl StubClient {
        fn new(replies: Vec<ChatResponse>) -> Arc<Self> {
            Arc::new(Self {
                replies: Mutex::new(replies.into_iter().collect()),
                seen: Mutex::new(Vec::new()),
            })
        }

        fn seen(&self) -> Vec<usize> {
            self.seen.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl ChatClient for StubClient {
        async fn chat(
            &self,
            request: &ChatRequest,
            _on_event: &mut (dyn FnMut(AgentEvent) + Send),
        ) -> Result<ChatResponse> {
            self.seen.lock().unwrap().push(request.messages.len());
            self.replies
                .lock()
                .unwrap()
                .pop_front()
                .context("stub client ran out of scripted replies")
        }
    }

    fn reply(content: &str) -> ChatResponse {
        ChatResponse {
            content: content.to_string(),
            tool_calls: Vec::new(),
            usage: Usage {
                prompt_tokens: 7,
                completion_tokens: 9,
            },
        }
    }

    /// Run one turn the way the CLI and the TUI do, logging as they do.
    async fn turn(log: &mut SessionLog, backends: &Backends, prompt: &str) -> Result<String> {
        let conversation = log.conversation();
        let mut agent = if conversation.is_empty() {
            Agent::new(
                backends.clone(),
                "stub",
                "m",
                ToolRegistry::default(),
                "you are pinchy",
                4,
            )
        } else {
            Agent::with_conversation(
                backends.clone(),
                "stub",
                "m",
                ToolRegistry::default(),
                conversation,
                4,
            )
        };
        let before = agent.messages().len();
        let outcome = agent.run(prompt, |_| {}).await;
        log.record_turn(
            before,
            agent.messages(),
            prompt,
            agent.usage(),
            outcome.is_err(),
            &agent.target(),
        )?;
        outcome
    }

    #[tokio::test]
    async fn a_resumed_agent_sees_the_saved_conversation() {
        let (store, _dir) = store("resume");
        let mut log = SessionLog::new(store.clone(), 10);

        let mut backends = Backends::empty();
        let stubs = StubClient::new(vec![reply("first answer"), reply("second answer")]);
        backends.insert("stub", stubs.clone()).unwrap();

        turn(&mut log, &backends, "first prompt").await.unwrap();
        turn(&mut log, &backends, "second prompt").await.unwrap();

        // The second call was sent the first prompt's answer too.
        // The system prompt and the user message are sent together, so the
        // conversation grows one turn (two messages) at a time.
        assert_eq!(stubs.seen(), vec![2, 4], "history grows between turns");

        // What survives on disk is what the next run replays.
        let id = log.id().to_string();
        drop(log);
        let reloaded = store.load(&id).unwrap();
        assert_eq!(reloaded.model, "stub:m");
        assert_eq!(reloaded.turns.len(), 2);
        assert_eq!(reloaded.turns[0].usage.prompt_tokens, 7);
        let messages = reloaded.messages();
        assert_eq!(messages.len(), 5);
        assert_eq!(messages[0].content, "you are pinchy");
        assert_eq!(messages[1].content, "first prompt");
        assert_eq!(messages[2].content, "first answer");
        assert_eq!(messages[3].content, "second prompt");
        assert_eq!(messages[4].content, "second answer");

        // And replaying it into a fresh log keeps the model's view intact.
        let mut resumed = SessionLog::resumed(reloaded, store, 10);
        turn(&mut resumed, &backends, "third prompt")
            .await
            .unwrap_err();
        assert_eq!(
            stubs.seen(),
            vec![2, 4, 6],
            "the third call carries the whole restored conversation"
        );
    }
}
