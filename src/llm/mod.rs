//! Model backends. Every backend speaks the same request/response
//! shape, so the agent loop and the tool registry are provider-agnostic.
//! [`testing`] has a backend that answers from a script.

pub mod anthropic;
pub mod ollama;
pub mod openai;
pub mod testing;

/// Shared SSE frame parsing for the streaming backends.
pub use ollama::sse_data_lines;

use crate::agent::message::{Message, ToolCall};
use crate::providers::{ModelRef, ProviderConfig, ProviderKind};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::Arc;

/// The message a provider's error body carries, if any.
///
/// Both dialects put it under `error.message`; a non-JSON body falls
/// back to its own text so a plain-text or HTML error still reaches
/// the user instead of a bare status code.
pub fn error_message(body: &str) -> Option<String> {
    let parsed: Value = serde_json::from_str(body).ok()?;
    // OpenAI-compatible servers use `error.message`; NVIDIA NIM and some
    // others answer with a top-level `detail` string instead.
    if let Some(message) = parsed.get("error").and_then(|error| error.get("message")) {
        return message.as_str().map(str::to_string);
    }
    parsed.get("detail")?.as_str().map(str::to_string)
}

/// True when an error body is a server refusing `stream_options` — the
/// way NVIDIA NIM answers a field it does not implement.
pub fn rejects_stream_options(body: &str) -> bool {
    let text = body.to_ascii_lowercase();
    text.contains("stream_options") || text.contains("stream options")
}

/// A failed HTTP response, reported with the provider's own message:
/// a status code alone rarely says what to do about it.
pub async fn http_error_for_status(
    response: reqwest::Response,
    url: &str,
) -> Result<reqwest::Response> {
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let body = response.text().await.unwrap_or_default();
    let detail = error_message(&body).or_else(|| {
        let trimmed = body.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    });
    match detail {
        Some(detail) => anyhow::bail!("POST {url} failed with {status}: {detail}"),
        None => anyhow::bail!("POST {url} failed with {status}"),
    }
}

/// What a turn consumed.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

impl Usage {
    pub fn total(&self) -> u32 {
        self.prompt_tokens + self.completion_tokens
    }
}

/// One model call.
#[derive(Debug, Clone)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub tools: Vec<Value>,
}

/// The assembled assistant turn.
#[derive(Debug, Clone)]
pub struct ChatResponse {
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub usage: Usage,
}

/// A streaming chat backend.
#[async_trait::async_trait]
pub trait ChatClient: Send + Sync {
    /// Send the conversation and stream the reply. Content deltas are
    /// reported through `on_event`; the assembled turn comes back.
    async fn chat(
        &self,
        request: &ChatRequest,
        on_event: &mut (dyn FnMut(crate::agent::AgentEvent) + Send),
    ) -> Result<ChatResponse>;
}

/// A boxed backend plus the provider name it belongs to.
#[derive(Clone)]
pub struct Backends {
    inner: Arc<std::collections::HashMap<String, Arc<dyn ChatClient>>>,
}

impl Backends {
    /// Empty set (tests, offline tools).
    pub fn empty() -> Self {
        Self {
            inner: Arc::new(std::collections::HashMap::new()),
        }
    }

    /// Build a client for one provider configuration.
    pub fn add(&mut self, name: &str, config: &ProviderConfig) -> Result<()> {
        let client: Arc<dyn ChatClient> = match config.kind {
            ProviderKind::Ollama => Arc::new(ollama::OllamaClient::new(
                &config.base_url,
                config.api_key(),
            )),
            ProviderKind::Openai => Arc::new(openai::OpenAiClient::new(
                &config.base_url,
                config.api_key(),
            )?),
            ProviderKind::Anthropic => Arc::new(anthropic::AnthropicClient::new(
                &config.base_url,
                config.api_key(),
            )?),
        };
        self.insert(name, client)
    }

    /// Insert an already-built client. Tests (and embedders with their
    /// own transport) use this instead of [`Backends::add`].
    pub fn insert(&mut self, name: &str, client: Arc<dyn ChatClient>) -> Result<()> {
        Arc::get_mut(&mut self.inner)
            .context("clients are shared")
            .map(|map| {
                map.insert(name.to_string(), client);
            })
    }

    /// Look up the client for `provider`.
    pub fn for_provider(&self, provider: &str) -> Result<Arc<dyn ChatClient>> {
        self.inner
            .get(provider)
            .cloned()
            .with_context(|| format!("no client configured for provider `{provider}`"))
    }
}

/// A provider and model the agent should talk to.
#[derive(Debug, Clone)]
pub struct Target {
    pub reference: ModelRef,
}

impl Target {
    pub fn parse(raw: &str, default_provider: &str, known: &[String]) -> Result<Self> {
        Ok(Self {
            reference: ModelRef::parse(raw, default_provider, known)?,
        })
    }

    pub fn display(&self) -> String {
        self.reference.to_string()
    }
}

/// Ask a provider which models it serves. Discovery is best-effort:
/// providers that don't expose a models endpoint simply return nothing.
pub async fn discover_models(config: &ProviderConfig) -> Result<Vec<String>> {
    match config.kind {
        ProviderKind::Ollama => ollama::list_models(config).await,
        ProviderKind::Openai => openai::OpenAiClient::list_models(config).await,
        ProviderKind::Anthropic => Ok(Vec::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_detail_field_nvidia_nim_style() {
        assert_eq!(
            error_message(r#"{"detail": "Model nvidia/nope not found"}"#).as_deref(),
            Some("Model nvidia/nope not found")
        );
        // OpenAI's shape still wins when both appear.
        assert_eq!(
            error_message(r#"{"error": {"message": "real one"}, "detail": "other"}"#).as_deref(),
            Some("real one")
        );
    }

    #[test]
    fn recognizes_a_server_refusing_stream_options() {
        assert!(rejects_stream_options(
            r#"{"detail": "stream_options is not supported with this model"}"#
        ));
        assert!(rejects_stream_options(
            r#"{"error": "unknown field stream_options"}"#
        ));
        assert!(!rejects_stream_options(r#"{"detail": "rate limited"}"#));
        assert!(!rejects_stream_options(
            r#"{"error": {"message": "bad model"}}"#
        ));
    }

    #[test]
    fn reads_the_message_out_of_a_provider_error_body() {
        assert_eq!(
            error_message(r#"{"error": {"message": "rate limited", "type": "rate_limit"}}"#)
                .as_deref(),
            Some("rate limited"),
        );
        // Nothing to say about a body that has no message in it.
        assert_eq!(error_message(r#"{"error": {"type": "rate_limit"}}"#), None);
        assert_eq!(error_message("not json at all"), None);
    }
}
