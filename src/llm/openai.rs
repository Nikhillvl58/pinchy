//! OpenAI-compatible backend: `POST {base_url}/chat/completions`, SSE.
//!
//! One client covers OpenAI, Groq, OpenRouter, DeepSeek, xAI, and local
//! OpenAI-compatible servers (llama.cpp, LM Studio, vLLM) — anything that
//! speaks the `/chat/completions` dialect with `data:`-framed SSE.

use crate::agent::message::{Role, ToolCall};
use crate::llm::{sse_data_lines, ChatClient, ChatRequest, ChatResponse, Usage};
use crate::providers::ProviderConfig;
use anyhow::{Context, Result};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use std::time::Duration;

/// Client for one OpenAI-compatible endpoint (any model per request).
#[derive(Clone)]
pub struct OpenAiClient {
    http: reqwest::Client,
    base_url: String,
    api_key: Option<String>,
}

impl OpenAiClient {
    pub fn new(base_url: &str, api_key: Option<String>) -> Result<Self> {
        anyhow::ensure!(
            base_url.starts_with("http://") || base_url.starts_with("https://"),
            "provider base_url must start with http:// or https://"
        );
        Ok(Self {
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(600))
                .build()
                .expect("reqwest client builds"),
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key,
        })
    }

    /// List models via the OpenAI-compatible `/models` endpoint.
    pub async fn list_models(config: &ProviderConfig) -> Result<Vec<String>> {
        let url = format!("{}/models", config.base_url.trim_end_matches('/'));
        let mut request = reqwest::Client::new().get(&url);
        if let Some(key) = config.api_key() {
            request = request.bearer_auth(key);
        }
        let response = request
            .send()
            .await
            .with_context(|| format!("GET {url} failed"))?;
        if !response.status().is_success() {
            // Many compatible servers don't implement /models; not an error.
            return Ok(Vec::new());
        }
        let body: Value = response
            .json()
            .await
            .context("decoding /models body")
            .unwrap_or(Value::Null);
        Ok(body
            .get("data")
            .and_then(Value::as_array)
            .map(|models| {
                models
                    .iter()
                    .filter_map(|model| model.get("id").and_then(Value::as_str))
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default())
    }
}

/// One `data:` line of the completion stream.
#[derive(Debug, Default, Deserialize)]
struct CompletionChunk {
    #[serde(default)]
    choices: Vec<ChunkChoice>,
    #[serde(default)]
    usage: Option<ChunkUsage>,
}

#[derive(Debug, Default, Deserialize)]
struct ChunkChoice {
    #[serde(default)]
    delta: ChunkDelta,
}

#[derive(Debug, Default, Deserialize)]
struct ChunkDelta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<Value>,
}

#[derive(Debug, Default, Deserialize)]
struct ChunkUsage {
    #[serde(default)]
    prompt_tokens: Option<u32>,
    #[serde(default)]
    completion_tokens: Option<u32>,
}

/// Convert our conversation to the OpenAI wire format.
fn to_wire(request: &ChatRequest) -> Result<Value> {
    let mut messages = Vec::new();
    for message in &request.messages {
        match message.role {
            Role::System | Role::User => messages.push(json!({
                "role": wire_role(message.role),
                "content": message.content,
            })),
            Role::Assistant => {
                let mut wire = json!({
                    "role": "assistant",
                    "content": message.content,
                });
                if !message.tool_calls.is_empty() {
                    let calls: Vec<Value> = message
                        .tool_calls
                        .iter()
                        .map(|call| {
                            json!({
                                "id": call.call_id(),
                                "type": "function",
                                "function": {
                                    "name": call.function.name,
                                    // OpenAI wants arguments as a JSON *string*.
                                    "arguments": arguments_string(&call.function.arguments),
                                }
                            })
                        })
                        .collect();
                    wire["tool_calls"] = json!(calls);
                }
                messages.push(wire);
            }
            Role::Tool => messages.push(json!({
                "role": "tool",
                "tool_call_id": message.tool_call_id.clone().unwrap_or_default(),
                "content": message.content,
            })),
        }
    }

    let mut body = json!({
        "model": request.model,
        "messages": messages,
        "stream": true,
        // Ask for the usage block in the final streamed chunk.
        "stream_options": {"include_usage": true},
    });
    if !request.tools.is_empty() {
        body["tools"] = json!(request.tools);
    }
    Ok(body)
}

fn wire_role(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

fn arguments_string(arguments: &Value) -> String {
    match arguments {
        Value::String(raw) => raw.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

#[async_trait::async_trait]
impl ChatClient for OpenAiClient {
    async fn chat(
        &self,
        request: &ChatRequest,
        on_event: &mut (dyn FnMut(crate::agent::AgentEvent) + Send),
    ) -> Result<ChatResponse> {
        let url = format!("{}/chat/completions", self.base_url);
        let body = to_wire(request)?;
        let mut http = self.http.post(&url).json(&body);
        if let Some(key) = &self.api_key {
            http = http.bearer_auth(key);
        }
        let response = http
            .send()
            .await
            .with_context(|| format!("POST {url} failed"))?;
        let response = response
            .error_for_status()
            .with_context(|| format!("POST {url} returned an error"))?;

        let mut stream = response.bytes_stream();
        let mut buffer: Vec<u8> = Vec::new();
        let mut content = String::new();
        let mut usage = Usage::default();
        // Tool-call fragments, keyed by their stream index.
        let mut calls: std::collections::BTreeMap<usize, ToolCall> =
            std::collections::BTreeMap::new();

        while let Some(chunk) = stream.next().await {
            let chunk = chunk.context("reading model stream")?;
            buffer.extend_from_slice(&chunk);
            // SSE frames are separated by a blank line; collect them, then
            // pull every `data:` line out of the buffer.
            while let Some(position) = find_frame_end(&buffer) {
                let frame: Vec<u8> = buffer.drain(..position).collect();
                let text = String::from_utf8_lossy(&frame);
                for line in sse_data_lines(&text) {
                    let parsed: CompletionChunk = match serde_json::from_str(&line) {
                        Ok(parsed) => parsed,
                        Err(_) => continue,
                    };
                    if let Some(error) = parsed_error(&line) {
                        anyhow::bail!("model reported an error: {error}");
                    }
                    for choice in &parsed.choices {
                        if let Some(delta) = &choice.delta.content {
                            if !delta.is_empty() {
                                content.push_str(delta);
                                on_event(crate::agent::AgentEvent::Token(delta.clone()));
                            }
                        }
                        for call in &choice.delta.tool_calls {
                            merge_tool_call(&mut calls, call);
                        }
                    }
                    if let Some(reported) = parsed.usage {
                        if let Some(count) = reported.prompt_tokens {
                            usage.prompt_tokens = count;
                        }
                        if let Some(count) = reported.completion_tokens {
                            usage.completion_tokens = count;
                        }
                    }
                }
            }
        }

        Ok(ChatResponse {
            content,
            tool_calls: calls.into_values().collect(),
            usage,
        })
    }
}

/// Find the end of a complete SSE frame (a blank line), if buffered.
fn find_frame_end(buffer: &[u8]) -> Option<usize> {
    let mut index = 0;
    while index + 1 < buffer.len() {
        if buffer[index] == b'\n' && buffer[index + 1] == b'\n' {
            return Some(index + 2);
        }
        index += 1;
    }
    None
}

/// A server-sent error object, normalized out of the frame text.
fn parsed_error(line: &str) -> Option<String> {
    let value: Value = serde_json::from_str(line).ok()?;
    value
        .get("error")
        .and_then(|error| error.get("message"))
        .and_then(Value::as_str)
        .map(str::to_string)
}

/// Fold one streamed tool-call fragment into the accumulator.
fn merge_tool_call(calls: &mut std::collections::BTreeMap<usize, ToolCall>, raw: &Value) {
    let index = raw.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
    let entry = calls.entry(index).or_insert_with(|| ToolCall {
        id: None,
        function: crate::agent::message::FunctionCall {
            name: String::new(),
            arguments: Value::Null,
        },
    });
    if let Some(id) = raw.get("id").and_then(Value::as_str) {
        entry.id = Some(id.to_string());
    }
    if let Some(function) = raw.get("function") {
        if let Some(name) = function.get("name").and_then(Value::as_str) {
            if !name.is_empty() {
                entry.function.name.push_str(name);
            }
        }
        if let Some(fragment) = function.get("arguments").and_then(Value::as_str) {
            match &mut entry.function.arguments {
                Value::String(existing) => existing.push_str(fragment),
                _ => entry.function.arguments = Value::String(fragment.to_string()),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::message::{FunctionCall, Message};

    #[test]
    fn converts_conversation_to_wire_format() {
        let request = ChatRequest {
            model: "gpt-5.2".to_string(),
            messages: vec![
                Message::system("be terse"),
                Message::user("hello"),
                Message {
                    role: Role::Assistant,
                    content: String::new(),
                    tool_name: None,
                    tool_call_id: None,
                    tool_calls: vec![ToolCall {
                        id: Some("call_1".to_string()),
                        function: FunctionCall {
                            name: "read_file".to_string(),
                            arguments: serde_json::json!({"path": "Cargo.toml"}),
                        },
                    }],
                },
                Message::tool_result(
                    &ToolCall {
                        id: Some("call_1".to_string()),
                        function: FunctionCall {
                            name: "read_file".to_string(),
                            arguments: serde_json::json!({}),
                        },
                    },
                    "file text",
                ),
            ],
            tools: vec![serde_json::json!({"type": "function", "function": {"name": "read_file"}})],
        };
        let wire = to_wire(&request).unwrap();
        assert_eq!(wire["model"], serde_json::json!("gpt-5.2"));
        assert_eq!(wire["stream"], serde_json::json!(true));
        assert_eq!(
            wire["stream_options"]["include_usage"],
            serde_json::json!(true)
        );
        assert_eq!(
            wire["tools"][0]["function"]["name"],
            serde_json::json!("read_file")
        );

        let messages = wire["messages"].as_array().unwrap();
        assert_eq!(messages[0]["role"], serde_json::json!("system"));
        // Object arguments become a JSON string on the wire.
        assert_eq!(
            messages[2]["tool_calls"][0]["function"]["arguments"],
            serde_json::json!("{\"path\":\"Cargo.toml\"}")
        );
        // Tool results carry the call id they answer.
        assert_eq!(messages[3]["role"], serde_json::json!("tool"));
        assert_eq!(messages[3]["tool_call_id"], serde_json::json!("call_1"));
    }

    #[test]
    fn extracts_sse_data_lines() {
        let text = "data: {\"a\":1}\n\ndata: [DONE]\n\n";
        assert_eq!(sse_data_lines(text), vec!["{\"a\":1}".to_string()]);
    }

    #[test]
    fn merges_streamed_tool_call_fragments() {
        let mut calls = std::collections::BTreeMap::new();
        merge_tool_call(
            &mut calls,
            &serde_json::json!({"index": 0, "id": "call_9", "function": {"name": "read_", "arguments": ""}}),
        );
        merge_tool_call(
            &mut calls,
            &serde_json::json!({"index": 0, "function": {"name": "file", "arguments": "{\"pa"}}),
        );
        merge_tool_call(
            &mut calls,
            &serde_json::json!({"index": 0, "function": {"arguments": "th\":1}"}}),
        );
        let call = &calls[&0];
        assert_eq!(call.id.as_deref(), Some("call_9"));
        assert_eq!(call.function.name, "read_file");
        assert_eq!(
            call.function.arguments_object()["path"],
            serde_json::json!(1)
        );
    }

    #[test]
    fn surfaces_server_errors() {
        let line = r#"{"error": {"message": "context length exceeded"}}"#;
        assert_eq!(
            parsed_error(line).as_deref(),
            Some("context length exceeded")
        );
        assert_eq!(parsed_error(r#"{"choices": []}"#), None);
    }
}
