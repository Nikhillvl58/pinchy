//! A model that answers from a script, for tests and for embedders
//! that want to drive pinchy's loop without a server.
//!
//! ```rust
//! use pinchy::llm::{testing::ScriptedClient, Backends};
//!
//! let mut backends = Backends::empty();
//! backends
//!     .insert("fake", ScriptedClient::answer("hello").shared())
//!     .unwrap();
//! assert!(backends.for_provider("fake").is_ok());
//! ```

use super::{ChatClient, ChatRequest, ChatResponse, Usage};
use crate::agent::AgentEvent;
use anyhow::Result;
use async_trait::async_trait;
use serde_json::Value;
use std::sync::{Arc, Mutex};

/// One scripted turn that asks the model's question: a single tool call.
pub fn tool_call(name: &str, arguments: Value) -> ChatResponse {
    ChatResponse {
        content: String::new(),
        tool_calls: vec![crate::agent::message::ToolCall {
            id: Some("call_scripted".to_string()),
            function: crate::agent::message::FunctionCall {
                name: name.to_string(),
                arguments,
            },
        }],
        usage: Usage::default(),
    }
}

/// One scripted turn that answers with plain text.
pub fn answer(content: &str) -> ChatResponse {
    ChatResponse {
        content: content.to_string(),
        tool_calls: Vec::new(),
        usage: Usage::default(),
    }
}

/// A backend that replays a list of turns, one per `chat`. When the
/// script runs out it answers with plain text, so a turn always ends.
pub struct ScriptedClient {
    turns: Mutex<Vec<ChatResponse>>,
}

impl ScriptedClient {
    /// Replay exactly these turns, in order.
    pub fn new(turns: Vec<ChatResponse>) -> Self {
        Self {
            turns: Mutex::new(turns),
        }
    }

    /// Ask for one tool, then answer: the shape an approval test needs.
    pub fn tool_then_answer(tool: &str, arguments: Value, reply: &str) -> Self {
        Self::new(vec![tool_call(tool, arguments), answer(reply)])
    }

    /// Answer the first question with plain text.
    pub fn answer(content: &str) -> Self {
        Self::new(vec![answer(content)])
    }

    /// Box it as a client ready for [`Backends::insert`](super::Backends::insert).
    pub fn shared(self) -> Arc<dyn ChatClient> {
        Arc::new(self)
    }
}

#[async_trait]
impl ChatClient for ScriptedClient {
    async fn chat(
        &self,
        _request: &ChatRequest,
        _on_event: &mut (dyn FnMut(AgentEvent) + Send),
    ) -> Result<ChatResponse> {
        let mut turns = self.turns.lock().unwrap();
        if turns.is_empty() {
            return Ok(answer("the script ran out"));
        }
        Ok(turns.remove(0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn replays_turns_then_answers() {
        let client = ScriptedClient::new(vec![
            tool_call("read_file", serde_json::json!({"path": "Cargo.toml"})),
            answer("done"),
        ]);
        let request = ChatRequest {
            model: "test".to_string(),
            messages: Vec::new(),
            tools: Vec::new(),
        };
        let mut sink = |_: AgentEvent| {};
        let first = client.chat(&request, &mut sink).await.unwrap();
        assert_eq!(first.tool_calls.len(), 1);
        assert_eq!(first.tool_calls[0].function.name, "read_file");
        let second = client.chat(&request, &mut sink).await.unwrap();
        assert_eq!(second.content, "done");
        let third = client.chat(&request, &mut sink).await.unwrap();
        assert_eq!(third.content, "the script ran out");
    }
}
