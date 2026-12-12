//! Model backends. The agent only needs one method — stream a chat
//! completion with optional tool schemas — so adding another backend
//! (OpenAI, llama.cpp server, …) is a matter of another impl.

pub mod ollama;

use crate::agent::message::Message;
use anyhow::Result;
use serde_json::Value;

/// A streaming chat backend.
#[async_trait::async_trait]
pub trait ChatClient: Send + Sync {
    /// Send the conversation (plus tool schemas) and stream the reply.
    /// Implementations report content deltas through `on_event` and
    /// return the fully assembled assistant message.
    async fn chat_stream(
        &self,
        messages: &[Message],
        tools: &[Value],
        on_event: &mut (dyn FnMut(crate::agent::AgentEvent) + Send),
    ) -> Result<Message>;
}
