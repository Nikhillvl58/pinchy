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
use serde_json::Value;
use std::sync::Arc;

/// What a turn consumed.
#[derive(Debug, Clone, Copy, Default)]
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
        Arc::get_mut(&mut self.inner)
            .context("clients are shared")
            .map(|map| {
                map.insert(name.to_string(), client);
            })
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
