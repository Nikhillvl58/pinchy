//! Anthropic backend: `POST {base_url}/v1/messages`, SSE.
//!
//! Anthropic's dialect differs from OpenAI's: the system prompt is a
//! top-level field, tool calls are `tool_use` content blocks with an
//! `input` object, and tool results come back as `tool_result` blocks in
//! a `user` message. This adapter translates both directions.

use crate::agent::message::{FunctionCall, Role, ToolCall};
use crate::agent::AgentEvent;
use crate::llm::{http_error_for_status, ChatClient, ChatRequest, ChatResponse, Usage};
use crate::providers::ProviderConfig;
use anyhow::{Context, Result};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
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
    /// Present on `error` events, at the top level of the event.
    #[serde(default)]
    error: Option<Value>,
}

/// A tool_use block being streamed in.
#[derive(Default)]
struct ToolUseBlock {
    id: String,
    name: String,
    /// The `input` object from `content_block_start`, for servers that
    /// send the arguments whole instead of streaming fragments.
    input: Value,
    /// Concatenated `input_json_delta` fragments.
    input_json: String,
}

/// The assistant turn, assembled from a stream of Anthropic events.
#[derive(Default)]
struct StreamedTurn {
    content: String,
    usage: Usage,
    /// tool_use blocks, keyed by their content-block index.
    blocks: BTreeMap<usize, ToolUseBlock>,
    /// Events that decoded as JSON, so an empty stream is distinguishable
    /// from a turn that simply had nothing to say.
    events: usize,
}

impl StreamedTurn {
    /// Fold one line of the stream into the turn. Non-`data:` lines
    /// (the `event:` half of a frame, blank separators) are skipped.
    fn push_line(
        &mut self,
        line: &str,
        on_event: &mut (dyn FnMut(AgentEvent) + Send),
    ) -> Result<()> {
        let Some(data) = line.strip_prefix("data:") else {
            return Ok(());
        };
        let Ok(event) = serde_json::from_str::<StreamEvent>(data.trim()) else {
            return Ok(());
        };
        self.events += 1;
        match event.r#type.as_str() {
            "content_block_start" => {
                let Some(block) = event.content_block.as_ref() else {
                    return Ok(());
                };
                if block.get("type").and_then(Value::as_str) != Some("tool_use") {
                    return Ok(());
                }
                let index = event.index.unwrap_or(self.blocks.len());
                let entry = self.blocks.entry(index).or_default();
                entry.id = block
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                entry.name = block
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                if let Some(input) = block.get("input") {
                    if !input.is_null() {
                        entry.input = input.clone();
                    }
                }
            }
            "content_block_delta" => {
                if let Some(delta) = &event.delta {
                    match delta.get("type").and_then(Value::as_str) {
                        Some("text_delta") => {
                            if let Some(text) = delta.get("text").and_then(Value::as_str) {
                                self.content.push_str(text);
                                on_event(AgentEvent::Token(text.to_string()));
                            }
                        }
                        Some("input_json_delta") => {
                            if let Some(fragment) =
                                delta.get("partial_json").and_then(Value::as_str)
                            {
                                let index = event.index.unwrap_or(0);
                                self.blocks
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
                    self.usage.prompt_tokens = input as u32;
                }
            }
            "message_delta" => {
                if let Some(output) = event
                    .usage
                    .as_ref()
                    .and_then(|usage| usage.get("output_tokens"))
                    .and_then(Value::as_u64)
                {
                    self.usage.completion_tokens = output as u32;
                }
            }
            "error" => {
                let message = event
                    .error
                    .as_ref()
                    .and_then(|error| error.get("message"))
                    .and_then(Value::as_str)
                    .or_else(|| event.error.as_ref().and_then(Value::as_str))
                    .unwrap_or("unknown error");
                anyhow::bail!("model reported an error: {message}");
            }
            _ => {}
        }
        Ok(())
    }

    /// The finished turn. A stream that carried nothing at all is an
    /// error, not a silent empty answer.
    fn finish(self) -> Result<ChatResponse> {
        if self.events == 0 && self.content.is_empty() && self.blocks.is_empty() {
            anyhow::bail!("model stream ended without any content");
        }
        let tool_calls = self
            .blocks
            .into_iter()
            .filter(|(_, block)| !block.name.is_empty())
            .map(|(_, block)| {
                // Streamed fragments win; a whole `input` object is the
                // fallback for servers that never send any.
                let arguments = serde_json::from_str::<Value>(&block.input_json)
                    .ok()
                    .filter(Value::is_object)
                    .unwrap_or(block.input);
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
            content: self.content,
            tool_calls,
            usage: self.usage,
        })
    }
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
        let response = http_error_for_status(response, &url).await?;

        let mut stream = response.bytes_stream();
        let mut buffer: Vec<u8> = Vec::new();
        let mut turn = StreamedTurn::default();

        while let Some(chunk) = stream.next().await {
            let chunk = chunk.context("reading model stream")?;
            buffer.extend_from_slice(&chunk);
            // Anthropic frames each event as `event: <name>` + `data: {...}`,
            // one line at a time.
            while let Some(position) = buffer.iter().position(|byte| *byte == b'\n') {
                let line: Vec<u8> = buffer.drain(..=position).collect();
                let line = String::from_utf8_lossy(&line);
                turn.push_line(line.trim(), on_event)?;
            }
        }
        // A stream may end without the final newline.
        if !buffer.is_empty() {
            let line = String::from_utf8_lossy(&buffer);
            turn.push_line(line.trim(), on_event)?;
        }

        turn.finish()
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

    /// Fold a whole Anthropic event stream the way the client does.
    fn stream_body(body: &str) -> Result<ChatResponse> {
        let mut turn = StreamedTurn::default();
        let mut events: Vec<AgentEvent> = Vec::new();
        let mut sink = |event: AgentEvent| events.push(event);
        for line in body.lines() {
            turn.push_line(line.trim(), &mut sink)?;
        }
        turn.finish()
    }

    #[test]
    fn reassembles_text_and_usage_from_an_event_stream() {
        let body = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":41,\"output_tokens\":1}}}\n",
            "\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello \"}}\n",
            "\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"there\"}}\n",
            "\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":17}}\n",
            "\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );
        let turn = stream_body(body).unwrap();
        assert_eq!(turn.content, "Hello there");
        assert_eq!(
            (turn.usage.prompt_tokens, turn.usage.completion_tokens),
            (41, 17)
        );
        assert!(turn.tool_calls.is_empty());
    }

    #[test]
    fn stitches_streamed_tool_arguments() {
        let body = concat!(
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_9\",\"name\":\"read_file\",\"input\":{}}}\n",
            "\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\"}}\n",
            "\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"Cargo.toml\\\"}\"}}\n",
            "\n",
        );
        let turn = stream_body(body).unwrap();
        let call = turn.tool_calls.first().expect("the tool call is kept");
        assert_eq!(call.id.as_deref(), Some("toolu_9"));
        assert_eq!(call.function.name, "read_file");
        assert_eq!(
            call.function.arguments_object()["path"],
            serde_json::json!("Cargo.toml")
        );
    }

    #[test]
    fn whole_input_objects_are_kept() {
        // No input_json_delta at all: the arguments arrived on content_block_start.
        let body = concat!(
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"read_file\",\"input\":{\"path\":\"Cargo.toml\"}}}\n",
            "\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        );
        let turn = stream_body(body).unwrap();
        assert_eq!(
            turn.tool_calls[0].function.arguments_object()["path"],
            serde_json::json!("Cargo.toml")
        );
    }

    #[test]
    fn parallel_tool_use_blocks_stay_apart() {
        let body = concat!(
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_a\",\"name\":\"read_file\",\"input\":{\"path\":\"a\"}}}\n",
            "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_b\",\"name\":\"list_dir\",\"input\":{\"path\":\".\"}}}\n",
        );
        let turn = stream_body(body).unwrap();
        let names: Vec<&str> = turn
            .tool_calls
            .iter()
            .map(|call| call.function.name.as_str())
            .collect();
        assert_eq!(
            names,
            vec!["read_file", "list_dir"],
            "blocks keep their index order"
        );
    }

    #[test]
    fn an_error_event_carries_its_own_message() {
        let body = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":9,\"output_tokens\":1}}}\n\n",
            "event: error\n",
            "data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}\n\n",
        );
        let error = stream_body(body).unwrap_err().to_string();
        assert!(error.contains("Overloaded"), "{error}");
    }

    #[test]
    fn an_empty_stream_is_an_error_not_a_blank_answer() {
        assert!(stream_body("").is_err());
        assert!(stream_body("event: ping\ndata: not json\n\n").is_err());
        // Keep-alive pings with no content are an empty answer, not a crash.
        let turn = stream_body("event: ping\ndata: {\"type\":\"ping\"}\n\n").unwrap();
        assert!(turn.content.is_empty());
        assert!(turn.tool_calls.is_empty());
    }

    #[test]
    fn non_data_lines_are_ignored() {
        let body = concat!(
            ": keep-alive comment\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n",
            "\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );
        assert_eq!(stream_body(body).unwrap().content, "ok");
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
