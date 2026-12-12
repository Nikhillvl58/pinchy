//! Anthropic backend: `POST {base_url}/v1/messages`, SSE.
//!
//! Anthropic's dialect differs from OpenAI's: the system prompt is a
//! top-level field, tool calls are `tool_use` content blocks with an
//! `input` object, and tool results come back as `tool_result` blocks in
//! a `user` message. This adapter translates both directions.

use crate::agent::message::{FunctionCall, Role, ToolCall};
use crate::llm::{ChatClient, ChatRequest, ChatResponse, Usage};
use crate::providers::ProviderConfig;
use anyhow::{Context, Result};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use std::time::Duration;

/// Client for the Anthropic Messages API (any model per request).
#[derive(Clone)]
pub struct AnthropicClient {
    http: reqwest::Client,
    base_url: String,
    api_key: Option<String>,
}

impl AnthropicClient {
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
}

/// Anthropic has no public models endpoint; discovery is a no-op.
pub async fn list_models(_config: &ProviderConfig) -> Result<Vec<String>> {
    Ok(Vec::new())
}

/// Convert our conversation to the Anthropic wire format.
fn to_wire(request: &ChatRequest) -> Result<Value> {
    let mut system = String::new();
    let mut messages = Vec::new();
    for message in &request.messages {
        match message.role {
            Role::System => {
                if !system.is_empty() {
                    system.push('\n');
                }
                system.push_str(&message.content);
            }
            Role::User => messages.push(json!({
                "role": "user",
                "content": message.content,
            })),
            Role::Assistant => {
                let mut blocks = Vec::new();
                if !message.content.is_empty() {
                    blocks.push(json!({"type": "text", "text": message.content}));
                }
                for call in &message.tool_calls {
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": call.call_id(),
                        "name": call.function.name,
                        "input": call.function.arguments_object(),
                    }));
                }
                messages.push(json!({
                    "role": "assistant",
                    "content": if blocks.len() == 1 && message.tool_calls.is_empty() {
                        blocks[0]["text"].clone()
                    } else {
                        json!(blocks)
                    },
                }));
            }
            Role::Tool => {
                // Tool results arrive as `user` messages with tool_result blocks.
                let block = json!({
                    "type": "tool_result",
                    "tool_use_id": message.tool_call_id.clone().unwrap_or_default(),
                    "content": message.content,
                });
                // Consecutive tool results share one user message.
                match messages.last_mut() {
                    Some(last)
                        if last["role"] == json!("user")
                            && last["content"].is_array()
                            && last["content"].as_array().is_some_and(|blocks| {
                                blocks
                                    .last()
                                    .is_some_and(|block| block["type"] == json!("tool_result"))
                            }) =>
                    {
                        if let Some(blocks) = last["content"].as_array_mut() {
                            blocks.push(block);
                        }
                    }
                    _ => messages.push(json!({
                        "role": "user",
                        "content": json!([block]),
                    })),
                }
            }
        }
    }

    let mut body = json!({
        "model": request.model,
        "max_tokens": 8192,
        "messages": messages,
        "stream": true,
    });
    if !system.is_empty() {
        body["system"] = json!(system);
    }
    if !request.tools.is_empty() {
        let tools: Vec<Value> = request
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool["function"]["name"],
                    "description": tool["function"]["description"],
                    "input_schema": tool["function"]["parameters"],
                })
            })
            .collect();
        body["tools"] = json!(tools);
    }
    Ok(body)
}

/// One `data:` line of an Anthropic event stream.
#[derive(Debug, Default, Deserialize)]
struct StreamEvent {
    #[serde(default)]
    r#type: String,
    #[serde(default)]
    index: Option<usize>,
    #[serde(default)]
    content_block: Option<Value>,
    #[serde(default)]
    delta: Option<Value>,
    #[serde(default)]
    message: Option<Value>,
    #[serde(default)]
    usage: Option<Value>,
}

/// A tool_use block being streamed in.
#[derive(Default)]
struct ToolUseBlock {
    id: String,
    name: String,
    input_json: String,
}

#[async_trait::async_trait]
impl ChatClient for AnthropicClient {
    async fn chat(
        &self,
        request: &ChatRequest,
        on_event: &mut (dyn FnMut(crate::agent::AgentEvent) + Send),
    ) -> Result<ChatResponse> {
        let url = format!("{}/v1/messages", self.base_url);
        let body = to_wire(request)?;
        let mut http = self
            .http
            .post(&url)
            .header("anthropic-version", "2023-06-01")
            .json(&body);
        if let Some(key) = &self.api_key {
            http = http.header("x-api-key", key);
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
        let mut tool_blocks: std::collections::BTreeMap<usize, ToolUseBlock> =
            std::collections::BTreeMap::new();

        while let Some(chunk) = stream.next().await {
            let chunk = chunk.context("reading model stream")?;
            buffer.extend_from_slice(&chunk);
            while let Some(position) = buffer.iter().position(|byte| *byte == b'\n') {
                let line: Vec<u8> = buffer.drain(..=position).collect();
                let line = String::from_utf8_lossy(&line);
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                // Anthropic frames each event as `event: <name>` + `data: {...}`.
                let Some(data) = line.strip_prefix("data:") else {
                    continue;
                };
                let event: StreamEvent = match serde_json::from_str(data.trim()) {
                    Ok(event) => event,
                    Err(_) => continue,
                };
                match event.r#type.as_str() {
                    "content_block_start" => {
                        let block = event.content_block.as_ref();
                        if block
                            .and_then(|block| block.get("type"))
                            .and_then(Value::as_str)
                            == Some("tool_use")
                        {
                            let index = event.index.unwrap_or(tool_blocks.len());
                            tool_blocks.entry(index).or_default().id = block
                                .and_then(|block| block.get("id"))
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string();
                            tool_blocks.entry(index).or_default().name = block
                                .and_then(|block| block.get("name"))
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string();
                        }
                    }
                    "content_block_delta" => {
                        if let Some(delta) = &event.delta {
                            match delta.get("type").and_then(Value::as_str) {
                                Some("text_delta") => {
                                    if let Some(text) = delta.get("text").and_then(Value::as_str) {
                                        content.push_str(text);
                                        on_event(crate::agent::AgentEvent::Token(text.to_string()));
                                    }
                                }
                                Some("input_json_delta") => {
                                    if let Some(fragment) =
                                        delta.get("partial_json").and_then(Value::as_str)
                                    {
                                        let index = event.index.unwrap_or(0);
                                        tool_blocks
                                            .entry(index)
                                            .or_default()
                                            .input_json
                                            .push_str(fragment);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    "message_start" => {
                        if let Some(input) = event
                            .message
                            .as_ref()
                            .and_then(|message| message.get("usage"))
                            .and_then(|usage| usage.get("input_tokens"))
                            .and_then(Value::as_u64)
                        {
                            usage.prompt_tokens = input as u32;
                        }
                    }
                    "message_delta" => {
                        if let Some(output) = event
                            .usage
                            .as_ref()
                            .and_then(|usage| usage.get("output_tokens"))
                            .and_then(Value::as_u64)
                        {
                            usage.completion_tokens = output as u32;
                        }
                    }
                    "error" => {
                        let message = event
                            .delta
                            .as_ref()
                            .and_then(|delta| delta.get("error"))
                            .and_then(|error| error.get("message"))
                            .and_then(Value::as_str)
                            .unwrap_or("unknown error");
                        anyhow::bail!("model reported an error: {message}");
                    }
                    _ => {}
                }
            }
        }

        let tool_calls = tool_blocks
            .into_iter()
            .filter(|(_, block)| !block.name.is_empty())
            .map(|(_, block)| {
                let arguments = if block.input_json.trim().is_empty() {
                    Value::Null
                } else {
                    serde_json::from_str(&block.input_json).unwrap_or(Value::Null)
                };
                ToolCall {
                    id: Some(block.id),
                    function: FunctionCall {
                        name: block.name,
                        arguments,
                    },
                }
            })
            .collect();

        Ok(ChatResponse {
            content,
            tool_calls,
            usage,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::message::Message;

    #[test]
    fn converts_conversation_to_wire_format() {
        let request = ChatRequest {
            model: "claude-sonnet-4-5".to_string(),
            messages: vec![
                Message::system("be terse"),
                Message::user("hello"),
                Message::tool_result(
                    &ToolCall {
                        id: Some("toolu_1".to_string()),
                        function: FunctionCall {
                            name: "read_file".to_string(),
                            arguments: serde_json::json!({}),
                        },
                    },
                    "file text",
                ),
            ],
            tools: vec![serde_json::json!({
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "read a file",
                    "parameters": {"type": "object"}
                }
            })],
        };
        let wire = to_wire(&request).unwrap();
        assert_eq!(wire["model"], serde_json::json!("claude-sonnet-4-5"));
        // System prompt is top-level, not a message.
        assert_eq!(wire["system"], serde_json::json!("be terse"));
        let messages = wire["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0]["role"], serde_json::json!("user"));
        // Tool results become a user message with tool_result blocks.
        assert_eq!(messages[1]["role"], serde_json::json!("user"));
        assert_eq!(
            messages[1]["content"][0]["type"],
            serde_json::json!("tool_result")
        );
        assert_eq!(
            messages[1]["content"][0]["tool_use_id"],
            serde_json::json!("toolu_1")
        );
        // Tools use Anthropic's shape.
        assert_eq!(wire["tools"][0]["name"], serde_json::json!("read_file"));
        assert_eq!(
            wire["tools"][0]["input_schema"],
            serde_json::json!({"type": "object"})
        );
    }

    #[test]
    fn assistant_tool_calls_become_tool_use_blocks() {
        let request = ChatRequest {
            model: "claude-sonnet-4-5".to_string(),
            messages: vec![Message {
                role: Role::Assistant,
                content: "checking".to_string(),
                tool_name: None,
                tool_call_id: None,
                tool_calls: vec![ToolCall {
                    id: Some("toolu_2".to_string()),
                    function: FunctionCall {
                        name: "read_file".to_string(),
                        arguments: serde_json::json!({"path": "Cargo.toml"}),
                    },
                }],
            }],
            tools: Vec::new(),
        };
        let wire = to_wire(&request).unwrap();
        let blocks = wire["messages"][0]["content"].as_array().unwrap();
        assert_eq!(blocks[0]["type"], serde_json::json!("text"));
        assert_eq!(blocks[1]["type"], serde_json::json!("tool_use"));
        assert_eq!(blocks[1]["id"], serde_json::json!("toolu_2"));
        assert_eq!(
            blocks[1]["input"],
            serde_json::json!({"path": "Cargo.toml"})
        );
    }
}
