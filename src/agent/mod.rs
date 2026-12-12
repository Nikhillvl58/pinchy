//! The agent loop: talk to the model, run the tools it asks for, repeat
//! until it answers without calling anything.

pub mod message;

use crate::llm::ollama::OllamaClient;
use crate::llm::ChatClient;
use crate::tools::ToolRegistry;
use anyhow::{Context, Result};
use message::{Message, ToolCall};
use serde_json::Value;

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
    Done { content: String },
    /// The turn failed; the string is the error chain.
    Failed(String),
}

/// A single agent session: model client, tools, and conversation state.
pub struct Agent {
    client: OllamaClient,
    tools: ToolRegistry,
    messages: Vec<Message>,
    max_iterations: usize,
}

impl Agent {
    /// Create an agent seeded with a system prompt.
    pub fn new(
        client: OllamaClient,
        tools: ToolRegistry,
        system_prompt: impl Into<String>,
        max_iterations: usize,
    ) -> Self {
        Self {
            client,
            tools,
            messages: vec![Message::system(system_prompt)],
            max_iterations,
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

        for iteration in 0..self.max_iterations {
            let schemas = self.tools.schemas();
            let assistant = self
                .client
                .chat_stream(&self.messages, &schemas, &mut |event| on_event(event))
                .await
                .with_context(|| format!("model call {iteration} failed"))?;

            if assistant.tool_calls.is_empty() {
                let content = assistant.content.clone();
                self.messages.push(assistant);
                on_event(AgentEvent::Done {
                    content: content.clone(),
                });
                return Ok(content);
            }

            let calls = assistant.tool_calls.clone();
            self.messages.push(assistant);

            for call in &calls {
                let result = self.execute_call(call, &mut on_event).await;
                self.messages.push(Message::tool_result(
                    &call.function.name,
                    result.unwrap_or_else(|err| format!("error: {err}")),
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
}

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
        assert!(shown.len() <= 161);
        assert!(shown.ends_with('…'));
    }

    #[test]
    fn compact_json_is_single_line() {
        let value = serde_json::json!({"path": "src", "depth": 2});
        assert_eq!(compact_json(&value), "{\"depth\":2,\"path\":\"src\"}");
    }

    #[test]
    fn conversation_starts_with_system_prompt() {
        // Agent::new needs a client; construct it against the default endpoint
        // but never touch the network in this test.
        let client = OllamaClient::new("http://localhost:11434", "test-model");
        let agent = Agent::new(client, ToolRegistry::default(), "be helpful", 3);
        let messages = agent.messages();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, message::Role::System);
        assert_eq!(messages[0].content, "be helpful");
    }
}
