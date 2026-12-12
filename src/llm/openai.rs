//! OpenAI-compatible backend: `POST {base_url}/chat/completions`, SSE.
//!
//! One client covers OpenAI, Groq, OpenRouter, DeepSeek, xAI, and local
//! OpenAI-compatible servers (llama.cpp, LM Studio, vLLM) — anything that
//! speaks the `/chat/completions` dialect with `data:`-framed SSE.

use crate::agent::message::{Role, ToolCall};
use crate::agent::AgentEvent;
use crate::llm::{
    http_error_for_status, sse_data_lines, ChatClient, ChatRequest, ChatResponse, Usage,
};
use crate::providers::ProviderConfig;
use anyhow::{Context, Result};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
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

    /// POST one chat body, without checking the status.
    async fn post_chat(&self, url: &str, body: &Value) -> Result<reqwest::Response> {
        let mut http = self.http.post(url).json(body);
        if let Some(key) = &self.api_key {
            http = http.bearer_auth(key);
        }
        http.send()
            .await
            .with_context(|| format!("POST {url} failed"))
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
        let mut response = self.post_chat(&url, &body).await?;

        // Some OpenAI-compatible servers (NVIDIA NIM among them) refuse
        // `stream_options` outright. Retry once without it: usage counts
        // are lost, but the turn still answers instead of dying.
        if response.status() == reqwest::StatusCode::BAD_REQUEST {
            let body_text = response.text().await.unwrap_or_default();
            if crate::llm::rejects_stream_options(&body_text) {
                let trimmed = body_text.clone();
                let mut retry = body.clone();
                retry
                    .as_object_mut()
                    .map(|map| map.remove("stream_options"));
                let retried = self.post_chat(&url, &retry).await?;
                if retried.status().is_success() {
                    response = retried;
                } else {
                    let detail =
                        crate::llm::error_message(&trimmed).unwrap_or_else(|| trimmed.clone());
                    anyhow::bail!("POST {url} failed: {detail}");
                }
            } else {
                let detail = crate::llm::error_message(&body_text).unwrap_or(body_text);
                anyhow::bail!("POST {url} failed: {detail}");
            }
        }
        let response = http_error_for_status(response, &url).await?;

        let mut stream = response.bytes_stream();
        let mut buffer: Vec<u8> = Vec::new();
        let mut turn = StreamedTurn::default();

        while let Some(chunk) = stream.next().await {
            let chunk = chunk.context("reading model stream")?;
            buffer.extend_from_slice(&chunk);
            // SSE frames are separated by a blank line; collect them, then
            // pull every `data:` line out of each frame.
            while let Some(position) = find_frame_end(&buffer) {
                let frame = drain_frame(&mut buffer, position);
                turn.push(&frame, on_event)?;
            }
        }
        // A server may close the connection without the final blank line.
        if !buffer.is_empty() {
            turn.push(&strip_carriage_returns(&buffer), on_event)?;
        }

        turn.finish()
    }
}

/// The assistant turn, assembled from a stream of SSE frames.
#[derive(Default)]
struct StreamedTurn {
    content: String,
    usage: Usage,
    /// Tool-call fragments, keyed by their stream index.
    calls: BTreeMap<usize, ToolCall>,
    /// Frames that decoded as JSON, so an empty stream is distinguishable
    /// from a turn that simply had nothing to say.
    frames: usize,
}

impl StreamedTurn {
    /// Fold one complete SSE frame into the turn.
    fn push(&mut self, frame: &str, on_event: &mut (dyn FnMut(AgentEvent) + Send)) -> Result<()> {
        for line in sse_data_lines(frame) {
            let parsed: CompletionChunk = match serde_json::from_str(&line) {
                Ok(parsed) => parsed,
                Err(_) => continue,
            };
            self.frames += 1;
            if let Some(error) = parsed_error(&line) {
                anyhow::bail!("model reported an error: {error}");
            }
            for choice in &parsed.choices {
                if let Some(delta) = &choice.delta.content {
                    if !delta.is_empty() {
                        self.content.push_str(delta);
                        on_event(AgentEvent::Token(delta.clone()));
                    }
                }
                for call in &choice.delta.tool_calls {
                    merge_tool_call(&mut self.calls, call);
                }
            }
            if let Some(reported) = parsed.usage {
                if let Some(count) = reported.prompt_tokens {
                    self.usage.prompt_tokens = count;
                }
                if let Some(count) = reported.completion_tokens {
                    self.usage.completion_tokens = count;
                }
            }
        }
        Ok(())
    }

    /// The finished turn. A stream that carried nothing at all is an
    /// error, not a silent empty answer.
    fn finish(self) -> Result<ChatResponse> {
        if self.frames == 0 && self.content.is_empty() && self.calls.is_empty() {
            anyhow::bail!("model stream ended without any content");
        }
        Ok(ChatResponse {
            content: self.content,
            tool_calls: self.calls.into_values().collect(),
            usage: self.usage,
        })
    }
}

/// Take one complete frame out of `buffer`.
fn drain_frame(buffer: &mut Vec<u8>, position: usize) -> String {
    let frame: Vec<u8> = buffer.drain(..position).collect();
    strip_carriage_returns(&frame).into_owned()
}

/// Buffered bytes as text, without the CR bytes SSE framing carries: a
/// CRLF-terminated server would otherwise leave `\r` at the end of every
/// line, and `\r\n` between frames would hide the blank line that ends one.
fn strip_carriage_returns(buffer: &[u8]) -> std::borrow::Cow<'_, str> {
    if buffer.contains(&b'\r') {
        let stripped: Vec<u8> = buffer
            .iter()
            .copied()
            .filter(|byte| *byte != b'\r')
            .collect();
        String::from_utf8_lossy(&stripped).into_owned().into()
    } else {
        String::from_utf8_lossy(buffer)
    }
}

/// Find the end of a complete SSE frame, if buffered.
///
/// A frame ends at a blank line, and the spec allows LF, CR or CRLF
/// line terminators, so all three are accepted: real servers and the
/// proxies in front of them do frame with CRLF. A trailing CR is held
/// back, because it may still turn out to be the first half of a CRLF
/// split across two network reads.
fn find_frame_end(buffer: &[u8]) -> Option<usize> {
    let mut index = 0;
    let mut line_start = 0;
    while index < buffer.len() {
        match buffer[index] {
            b'\n' => {
                if index == line_start {
                    return Some(index + 1);
                }
                index += 1;
                line_start = index;
            }
            b'\r' => {
                let crlf = buffer.get(index + 1) == Some(&b'\n');
                // A CR as the last buffered byte is ambiguous: wait for more.
                if !crlf && index + 1 == buffer.len() {
                    return None;
                }
                if index == line_start {
                    return Some(index + if crlf { 2 } else { 1 });
                }
                index += if crlf { 2 } else { 1 };
                line_start = index;
            }
            _ => index += 1,
        }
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
///
/// Servers stream `arguments` as a JSON *string*, in fragments, but some
/// send a whole object instead; both are accepted, and the string form
/// is left a string so `arguments_object` parses it once it is complete.
fn merge_tool_call(calls: &mut BTreeMap<usize, ToolCall>, raw: &Value) {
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
        match function.get("arguments") {
            Some(Value::String(fragment)) => match &mut entry.function.arguments {
                Value::String(existing) => existing.push_str(fragment),
                _ => entry.function.arguments = Value::String(fragment.clone()),
            },
            // An object (or any other non-string form) arrives whole.
            Some(arguments) if !arguments.is_null() && entry.function.arguments.is_null() => {
                entry.function.arguments = arguments.clone();
            }
            _ => {}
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

    /// Fold a whole SSE body the way the streaming loop does, frame by frame.
    fn stream_body(body: &str) -> Result<ChatResponse> {
        let mut buffer = body.as_bytes().to_vec();
        let mut turn = StreamedTurn::default();
        let mut events: Vec<AgentEvent> = Vec::new();
        let mut sink = |event: AgentEvent| events.push(event);
        while let Some(position) = find_frame_end(&buffer) {
            let frame = drain_frame(&mut buffer, position);
            turn.push(&frame, &mut sink)?;
        }
        if !buffer.is_empty() {
            turn.push(&strip_carriage_returns(&buffer), &mut sink)?;
        }
        turn.finish()
    }

    #[test]
    fn reassembles_a_whole_chat_stream() {
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"world\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":31,\"completion_tokens\":8}}\n\n",
            "data: [DONE]\n\n",
        );
        let turn = stream_body(body).unwrap();
        assert_eq!(turn.content, "Hello world");
        assert_eq!(
            (turn.usage.prompt_tokens, turn.usage.completion_tokens),
            (31, 8)
        );
        assert!(turn.tool_calls.is_empty());
    }

    #[test]
    fn crlf_framed_frames_are_framed_too() {
        // Proxies in front of a model server routinely re-frame SSE as CRLF.
        let body = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\r\n\r\n".to_owned()
            + "data: [DONE]\r\n\r\n";
        assert_eq!(stream_body(&body).unwrap().content, "hi");
    }

    #[test]
    fn a_crlf_pair_split_across_reads_reassembles() {
        // The CR lands at the end of one network read and the LF at the
        // start of the next: the frame must not be cut in half, and the
        // trailing CRLF must not be mistaken for a frame end on its own.
        let body = "data: {\"choices\":[{\"delta\":{\"content\":\"split\"}}]}\r\n\r\n";
        let cut = body.rfind("\r\n\r\n").unwrap();
        let reads = [&body[..cut + 1], &body[cut + 1..]];
        let mut buffer: Vec<u8> = Vec::new();
        let mut turn = StreamedTurn::default();
        let mut frames = 0;
        let mut sink = |_: AgentEvent| {};
        for read in reads {
            buffer.extend_from_slice(read.as_bytes());
            while let Some(position) = find_frame_end(&buffer) {
                let frame = drain_frame(&mut buffer, position);
                turn.push(&frame, &mut sink).unwrap();
                frames += 1;
            }
            // Nothing is complete until the second read lands.
            assert!(buffer.is_empty() || frames == 0);
        }
        assert_eq!(frames, 1, "exactly one frame came out of the two reads");
        assert_eq!(turn.content, "split");
    }

    #[test]
    fn the_last_frame_survives_a_stream_that_ends_early() {
        // No blank line after the final frame: the server just hung up.
        let body = "data: {\"choices\":[{\"delta\":{\"content\":\"tail\"}}]}\n\n".to_owned()
            + "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":2}}\n";
        let turn = stream_body(&body).unwrap();
        assert_eq!(turn.content, "tail");
        assert_eq!(
            (turn.usage.prompt_tokens, turn.usage.completion_tokens),
            (7, 2)
        );
    }

    #[test]
    fn object_arguments_stream_through() {
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_o\",",
            "\"function\":{\"name\":\"read_file\",\"arguments\":{\"path\":\"Cargo.toml\"}}}]}}]}\n\n",
            "data: [DONE]\n\n",
        );
        let turn = stream_body(body).unwrap();
        let call = turn.tool_calls.first().expect("the tool call is kept");
        assert_eq!(call.id.as_deref(), Some("call_o"));
        assert_eq!(call.function.name, "read_file");
        assert_eq!(
            call.function.arguments_object()["path"],
            serde_json::json!("Cargo.toml")
        );
    }

    #[test]
    fn an_empty_stream_is_an_error_not_a_blank_answer() {
        assert!(stream_body("data: [DONE]\n\n").is_err());
        assert!(stream_body("").is_err());
    }

    #[test]
    fn a_server_error_inside_the_stream_fails_the_turn() {
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"half\"}}]}\n\n",
            "data: {\"error\":{\"message\":\"context length exceeded\"}}\n\n",
        );
        let error = stream_body(body).unwrap_err().to_string();
        assert!(error.contains("context length exceeded"), "{error}");
    }

    #[test]
    fn malformed_frames_are_skipped_not_fatal() {
        let body = concat!(
            "data: not json at all\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"recovered\"}}]}\n\n",
        );
        assert_eq!(stream_body(body).unwrap().content, "recovered");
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
