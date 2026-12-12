//! The agent loop: talk to the model, run the tools it asks for, repeat
//! until it answers without calling anything.

pub mod message;

use crate::approvals::{Answer, ApprovalRequest, Approvals};
use crate::llm::{Backends, ChatRequest, ChatResponse, Usage};
use crate::tools::ToolRegistry;
use anyhow::{bail, Context, Result};
use message::{Message, ToolCall};
use serde_json::Value;
use std::sync::Arc;

/// Something happened while the agent works. The TUI renders these; the
/// one-shot printer writes them to stdout/stderr.
#[derive(Debug, Clone)]
pub enum AgentEvent {
    /// A piece of the assistant's answer arrived.
    Token(String),
    /// The model asked for a tool.
    ToolCall { name: String, args: String },
    /// The tool finished (`ok` is false when it errored).
    ToolResult {
        name: String,
        ok: bool,
        preview: String,
    },
    /// The approval policy wants a yes for this call before it runs.
    ApprovalRequested { name: String, args: Value },
    /// Someone (or `--yes`) approved the call; it runs now.
    ApprovalGranted { name: String, by: String },
    /// The call was refused. It did not run, and the refusal is what
    /// the model sees as the tool's result.
    ApprovalDenied { name: String, by: String },
    /// The turn finished; `content` is the final answer.
    Done { content: String, usage: Usage },
    /// The turn failed; the string is the error chain.
    Failed(String),
}

/// A single agent session: model target, tools, approvals and
/// conversation state.
pub struct Agent {
    backends: Backends,
    provider: String,
    model: String,
    tools: ToolRegistry,
    approvals: Approvals,
    messages: Vec<Message>,
    max_iterations: usize,
    last_usage: Usage,
}

impl Agent {
    /// Create an agent seeded with a system prompt.
    pub fn new(
        backends: Backends,
        provider: impl Into<String>,
        model: impl Into<String>,
        tools: ToolRegistry,
        system_prompt: impl Into<String>,
        max_iterations: usize,
    ) -> Self {
        Self {
            backends,
            provider: provider.into(),
            model: model.into(),
            tools,
            approvals: Approvals::unrestricted(),
            messages: vec![Message::system(system_prompt)],
            max_iterations,
            last_usage: Usage::default(),
        }
    }

    /// Create an agent mid-conversation, aimed at a persisted
    /// conversation: the system prompt is already the first message, so
    /// nothing is seeded here.
    pub fn with_conversation(
        backends: Backends,
        provider: impl Into<String>,
        model: impl Into<String>,
        tools: ToolRegistry,
        messages: Vec<Message>,
        max_iterations: usize,
    ) -> Self {
        Self {
            backends,
            provider: provider.into(),
            model: model.into(),
            tools,
            approvals: Approvals::unrestricted(),
            messages,
            max_iterations,
            last_usage: Usage::default(),
        }
    }

    /// Attach an approval policy. Without one the agent runs its tools
    /// unattended, which is right for embedders that gate tools
    /// themselves and for tests that have no one to ask.
    pub fn with_approvals(mut self, approvals: Approvals) -> Self {
        self.approvals = approvals;
        self
    }

    /// The approval policy this agent enforces.
    pub fn approvals(&self) -> &Approvals {
        &self.approvals
    }

    /// Add a user turn and drive the loop until the model answers with
    /// plain text. Every interesting moment is reported through
    /// `on_event`; the final answer text is also returned.
    pub async fn run<F>(&mut self, prompt: impl Into<String>, mut on_event: F) -> Result<String>
    where
        F: FnMut(AgentEvent) + Send,
    {
        self.messages.push(Message::user(prompt));
        self.last_usage = Usage::default();

        for iteration in 0..self.max_iterations {
            let client = self.backends.for_provider(&self.provider)?;
            let request = ChatRequest {
                model: self.model.clone(),
                messages: self.messages.clone(),
                tools: self.tools.schemas(),
            };
            let assistant: ChatResponse = client
                .chat(&request, &mut |event| on_event(event))
                .await
                .with_context(|| format!("model call {iteration} failed"))?;
            self.last_usage.prompt_tokens += assistant.usage.prompt_tokens;
            self.last_usage.completion_tokens += assistant.usage.completion_tokens;

            if assistant.tool_calls.is_empty() {
                let content = assistant.content;
                self.messages.push(Message {
                    role: message::Role::Assistant,
                    content: content.clone(),
                    tool_name: None,
                    tool_call_id: None,
                    tool_calls: Vec::new(),
                });
                on_event(AgentEvent::Done {
                    content: content.clone(),
                    usage: self.last_usage,
                });
                return Ok(content);
            }

            let calls = assistant.tool_calls.clone();
            self.messages.push(Message {
                role: message::Role::Assistant,
                content: assistant.content.clone(),
                tool_name: None,
                tool_call_id: None,
                tool_calls: calls.clone(),
            });

            for call in &calls {
                let result = self.execute_call(call, &mut on_event).await;
                self.messages.push(Message::tool_result(
                    call,
                    result.unwrap_or_else(|err| err.to_string()),
                ));
            }
        }

        let error = format!(
            "stopped after {} model/tool round trips without a final answer",
            self.max_iterations
        );
        on_event(AgentEvent::Failed(error.clone()));
        anyhow::bail!(error)
    }

    /// Run one tool call, reporting start and finish, and return the
    /// text the model should see.
    ///
    /// When the approval policy needs a yes, the turn waits for it —
    /// the model's key press in the TUI, or a refusal when nobody can
    /// be asked. A refused call never runs: the model gets the refusal
    /// as the tool's error, so the answer you read says what did not
    /// happen rather than quietly skipping it.
    async fn execute_call<F>(&self, call: &ToolCall, on_event: &mut F) -> Result<String>
    where
        F: FnMut(AgentEvent),
    {
        let name = call.function.name.clone();
        let args = call.function.arguments_object();
        on_event(AgentEvent::ToolCall {
            name: name.clone(),
            args: compact_json(&args),
        });
        if self.approvals.requires(&name) {
            let request = ApprovalRequest::new(name.clone(), args.clone());
            on_event(AgentEvent::ApprovalRequested {
                name: name.clone(),
                args: args.clone(),
            });
            match self.approvals.ask(&request).await {
                Answer::Approved(by) => {
                    on_event(AgentEvent::ApprovalGranted {
                        name: name.clone(),
                        by,
                    });
                }
                Answer::Denied(by) => {
                    on_event(AgentEvent::ApprovalDenied {
                        name: name.clone(),
                        by: by.clone(),
                    });
                    bail!("`{name}` was not approved by {by}, so it did not run");
                }
                Answer::Unavailable => {
                    on_event(AgentEvent::ApprovalDenied {
                        name: name.clone(),
                        by: "nobody to ask".to_string(),
                    });
                    bail!(
                        "`{name}` needs approval and nobody is here to ask: \
                         run with --yes, or add `{name}` to approvals.auto in pinchy.toml"
                    );
                }
            }
        }
        let outcome = self.tools.execute(&name, args).await;
        let (ok, text) = match &outcome {
            Ok(text) => (true, text.clone()),
            Err(err) => (false, format!("error: {err}")),
        };
        on_event(AgentEvent::ToolResult {
            name,
            ok,
            preview: preview(&text),
        });
        outcome
    }

    /// The conversation so far (system prompt first).
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// Tokens consumed across every call in this agent's lifetime.
    pub fn usage(&self) -> Usage {
        self.last_usage
    }

    /// Swap the model this agent talks to (provider and/or model).
    pub fn set_target(&mut self, provider: impl Into<String>, model: impl Into<String>) {
        self.provider = provider.into();
        self.model = model.into();
    }

    /// The `provider:model` this agent is aimed at.
    pub fn target(&self) -> String {
        format!("{}:{}", self.provider, self.model)
    }
}

/// Share a registry between the company runner and its agents.
pub type SharedRegistry = Arc<ToolRegistry>;

/// One-line JSON for display in the event stream.
fn compact_json(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| value.to_string())
}

/// Trim tool output for the status line; full text still goes to the model.
fn preview(text: &str) -> String {
    // Leave room for the ellipsis so the result never exceeds 160 bytes.
    const LIMIT: usize = 157;
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.len() > LIMIT {
        let boundary = collapsed
            .char_indices()
            .map(|(index, _)| index)
            .take_while(|index| *index <= LIMIT)
            .last()
            .unwrap_or(0);
        format!("{}…", &collapsed[..boundary])
    } else {
        collapsed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::approvals::{ApprovalPolicy, Approvals};
    use crate::config::{ApprovalsConfig, Config};
    use crate::llm::testing::{answer, tool_call};
    use message::Role;
    use serde_json::json;

    fn backends_with(turns: Vec<ChatResponse>) -> Backends {
        let mut backends = Backends::empty();
        backends
            .insert(
                "test",
                crate::llm::testing::ScriptedClient::new(turns).shared(),
            )
            .unwrap();
        backends
    }

    /// A fresh, empty directory for tools to write into.
    fn scratch(name: &str) -> std::path::PathBuf {
        static COUNTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let unique = COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("pinchy-approvals-{name}-{unique}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn agent(backends: Backends, approvals: Approvals) -> Agent {
        Agent::new(
            backends,
            "test",
            "test-model",
            ToolRegistry::from_config(&Config::default()),
            "be careful",
            4,
        )
        .with_approvals(approvals)
    }

    fn default_policy() -> ApprovalPolicy {
        ApprovalPolicy::from_config(&ApprovalsConfig::default())
    }

    #[tokio::test]
    async fn a_refused_tool_never_runs_and_the_model_is_told() {
        let dir = scratch("refused");
        let file = dir.join("note.txt");
        let backends = backends_with(vec![
            tool_call(
                "write_file",
                json!({"path": file.to_string_lossy(), "content": "should not exist"}),
            ),
            answer("I was not allowed to write the file."),
        ]);
        let mut agent = agent(backends, Approvals::unattended(default_policy()));

        let mut events = Vec::new();
        let answer = agent
            .run("write a note", |event| events.push(event))
            .await
            .unwrap();
        assert_eq!(answer, "I was not allowed to write the file.");
        assert!(!file.exists(), "a refused tool must not have run");
        assert!(
            events.iter().any(|event| matches!(
                event,
                AgentEvent::ApprovalDenied { name, .. } if name == "write_file"
            )),
            "the refusal is reported: {events:?}"
        );
        assert!(
            !events.iter().any(|event| matches!(
                event,
                AgentEvent::ToolResult { name, ok, .. } if name == "write_file" && *ok
            )),
            "no successful tool result may be reported"
        );

        // The refusal reaches the model as the tool's error, so the
        // conversation says what did not happen.
        let tool_message = agent
            .messages()
            .iter()
            .find(|message| message.role == Role::Tool)
            .expect("the tool call is answered");
        assert!(
            tool_message.content.contains("needs approval"),
            "{}",
            tool_message.content
        );
        assert!(
            tool_message.content.contains("--yes"),
            "{}",
            tool_message.content
        );
    }

    #[tokio::test]
    async fn pre_approval_runs_the_same_tool() {
        let dir = scratch("pre-approved");
        let file = dir.join("note.txt");
        let backends = backends_with(vec![
            tool_call(
                "write_file",
                json!({"path": file.to_string_lossy(), "content": "written under --yes"}),
            ),
            answer("written"),
        ]);
        let mut agent = agent(backends, Approvals::pre_approved(default_policy()));

        let mut events = Vec::new();
        agent
            .run("write a note", |event| events.push(event))
            .await
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            "written under --yes"
        );
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::ApprovalGranted { name, by } if name == "write_file" && by == "--yes"
        )));
    }

    #[tokio::test]
    async fn auto_tools_ask_for_nothing() {
        let dir = scratch("auto");
        let file = dir.join("note.txt");
        std::fs::write(&file, "already here").unwrap();
        let backends = backends_with(vec![
            tool_call("read_file", json!({"path": file.to_string_lossy()})),
            answer("read it"),
        ]);
        // Nobody to ask at all: an auto tool must still work.
        let mut agent = agent(backends, Approvals::unattended(default_policy()));

        let mut events = Vec::new();
        agent
            .run("read the note", |event| events.push(event))
            .await
            .unwrap();
        assert!(
            !events.iter().any(|event| matches!(
                event,
                AgentEvent::ApprovalRequested { .. }
                    | AgentEvent::ApprovalDenied { .. }
                    | AgentEvent::ApprovalGranted { .. }
            )),
            "no approval traffic for an auto tool: {events:?}"
        );
    }

    #[tokio::test]
    async fn a_refusal_does_not_end_the_turn() {
        let dir = scratch("refusal-continues");
        let file = dir.join("note.txt");
        let backends = backends_with(vec![
            tool_call("run_command", json!({"command": "echo should not run"})),
            answer("the command was refused, so I stopped"),
        ]);
        let mut agent = Agent::new(
            backends,
            "test",
            "test-model",
            ToolRegistry::from_config(&Config::from_toml("[tools]\nshell = true").unwrap()),
            "system",
            4,
        )
        .with_approvals(Approvals::unattended(default_policy()));

        let answer = agent.run("run echo", |_| {}).await.unwrap();
        assert_eq!(answer, "the command was refused, so I stopped");
        assert!(!file.exists());
    }

    #[test]
    fn preview_trims_and_collapses() {
        let text = "line one\n\nline    two";
        assert_eq!(preview(text), "line one line two");

        let long = "x".repeat(500);
        let shown = preview(&long);
        assert!(shown.len() <= 160);
        assert!(shown.ends_with('…'));
    }

    #[test]
    fn compact_json_is_single_line() {
        let value = serde_json::json!({"path": "src", "depth": 2});
        assert_eq!(compact_json(&value), "{\"depth\":2,\"path\":\"src\"}");
    }

    #[test]
    fn conversation_starts_with_system_prompt() {
        let agent = Agent::new(
            Backends::empty(),
            "ollama",
            "test-model",
            ToolRegistry::default(),
            "be helpful",
            3,
        );
        let messages = agent.messages();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, message::Role::System);
        assert_eq!(messages[0].content, "be helpful");
        assert_eq!(agent.target(), "ollama:test-model");
    }

    #[test]
    fn resumes_a_persisted_conversation() {
        let conversation: Vec<Message> = serde_json::from_value(serde_json::json!([
            {"role": "system", "content": "be helpful"},
            {"role": "user", "content": "earlier question"},
            {"role": "assistant", "content": "earlier answer"}
        ]))
        .unwrap();
        let agent = Agent::with_conversation(
            Backends::empty(),
            "ollama",
            "m",
            ToolRegistry::default(),
            conversation.clone(),
            3,
        );
        assert_eq!(agent.messages().len(), 3);
        assert_eq!(agent.messages()[0].role, message::Role::System);
        assert_eq!(agent.messages()[1].content, "earlier question");
        assert_eq!(agent.messages()[2].role, message::Role::Assistant);
        // Nothing extra is seeded: what was saved is what is replayed.
        assert_eq!(agent.messages().len(), conversation.len());
    }

    #[test]
    fn target_can_be_swapped() {
        let mut agent = Agent::new(
            Backends::empty(),
            "ollama",
            "a",
            ToolRegistry::default(),
            "system",
            1,
        );
        agent.set_target("groq", "llama-3.3-70b-versatile");
        assert_eq!(agent.target(), "groq:llama-3.3-70b-versatile");
    }
}
