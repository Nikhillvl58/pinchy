//! The agent loop: talk to the model, run the tools it asks for, repeat
//! until it answers without calling anything.

pub mod message;

use crate::llm::{Backends, ChatRequest, ChatResponse, Usage};
use crate::tools::ToolRegistry;
use anyhow::{Context, Result};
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
    /// The turn finished; `content` is the final answer.
    Done { content: String, usage: Usage },
    /// The turn failed; the string is the error chain.
    Failed(String),
}

/// A single agent session: model target, tools, and conversation state.
pub struct Agent {
    backends: Backends,
    provider: String,
    model: String,
    tools: ToolRegistry,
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
            messages,
            max_iterations,
            last_usage: Usage::default(),
        }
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
