//! Ollama backend: `POST {endpoint}/api/chat` with `stream: true`.
//!
//! Ollama replies with newline-delimited JSON. Each line carries a piece
//! of the assistant message; tool calls arrive as complete objects inside
//! the `message` payload, though some models stream `arguments` as a
//! string in fragments, which we stitch back together here.

use crate::agent::message::{FunctionCall, ToolCall};
use crate::llm::{ChatClient, ChatRequest, ChatResponse, Usage};
use crate::providers::ProviderConfig;
use anyhow::{Context, Result};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use std::time::Duration;

/// HTTP client for one Ollama server and model.
#[derive(Clone)]
pub struct OllamaClient {
    http: reqwest::Client,
    endpoint: String,
    model: String,
    api_key: Option<String>,
}

/// The slice of an NDJSON line we care about.
#[derive(Debug, Default, Deserialize)]
struct ChatChunk {
    #[serde(default)]
    message: ChunkMessage,
    #[serde(default)]
    done: bool,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    prompt_eval_count: Option<u32>,
    #[serde(default)]
    eval_count: Option<u32>,
}

#[derive(Debug, Default, Deserialize)]
struct ChunkMessage {
    #[serde(default)]
    content: String,
    #[serde(default)]
    tool_calls: Vec<Value>,
}

/// Streaming tool calls, reassembled by position.
#[derive(Default)]
struct ToolCallAccumulator {
    slots: Vec<Option<ToolCall>>,
    partial: Vec<String>,
}

impl ToolCallAccumulator {
    fn push(&mut self, index: usize, name: &str, arguments: &Value) {
        while self.slots.len() <= index {
            self.slots.push(None);
            self.partial.push(String::new());
        }
        if self.slots[index].is_none() {
            self.slots[index] = Some(ToolCall {
                id: None,
                function: FunctionCall {
                    name: name.to_string(),
                    arguments: Value::Null,
                },
            });
        }
        let function = &mut self.slots[index].as_mut().unwrap().function;
        if function.name.is_empty() && !name.is_empty() {
            function.name = name.to_string();
        }
        match arguments {
            Value::String(fragment) => match &mut function.arguments {
                Value::String(existing) => existing.push_str(fragment),
                _ => {
                    self.partial[index].push_str(fragment);
                    function.arguments = Value::String(self.partial[index].clone());
                }
            },
            other => {
                if function.arguments.is_null() {
                    function.arguments = other.clone();
                }
            }
        }
    }

    fn finish(self) -> Vec<ToolCall> {
        self.slots.into_iter().flatten().collect()
    }
}

impl OllamaClient {
    pub fn new(endpoint: &str, api_key: Option<String>) -> Self {
        Self {
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(600))
                .build()
                .expect("reqwest client builds"),
            endpoint: endpoint.trim_end_matches('/').to_string(),
            // The model travels with each request; this client is per-provider.
            model: String::new(),
            api_key,
        }
    }

    /// Which model this client asks for by default.
    pub fn model(&self) -> &str {
        &self.model
    }
}

/// Ask an Ollama server for its models.
pub async fn list_models(config: &ProviderConfig) -> Result<Vec<String>> {
    let url = format!("{}/api/tags", config.base_url.trim_end_matches('/'));
    let mut request = reqwest::Client::new().get(&url);
    if let Some(key) = config.api_key() {
        request = request.bearer_auth(key);
    }
    let body: Value = request
        .send()
        .await
        .with_context(|| format!("GET {url} failed"))?
        .error_for_status()
        .with_context(|| format!("GET {url} returned an error"))?
        .json()
        .await
        .context("decoding /api/tags body")?;
    Ok(body
        .get("models")
        .and_then(Value::as_array)
        .map(|models| {
            models
                .iter()
                .filter_map(|model| model.get("name").and_then(Value::as_str))
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default())
}

#[async_trait::async_trait]
impl ChatClient for OllamaClient {
    async fn chat(
        &self,
        request: &ChatRequest,
        on_event: &mut (dyn FnMut(crate::agent::AgentEvent) + Send),
    ) -> Result<ChatResponse> {
        let url = format!("{}/api/chat", self.endpoint);
        let mut body = json!({
            "model": request.model,
            "messages": request.messages,
            "stream": true,
        });
        if !request.tools.is_empty() {
            body["tools"] = json!(request.tools);
        }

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
        let mut calls = ToolCallAccumulator::default();
        let mut usage = Usage::default();
        let mut saw_done = false;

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
                let parsed: ChatChunk = match serde_json::from_str(line) {
                    Ok(parsed) => parsed,
                    Err(_) => continue,
                };
                if let Some(error) = parsed.error {
                    anyhow::bail!("model reported an error: {error}");
                }
                if !parsed.message.content.is_empty() {
                    content.push_str(&parsed.message.content);
                    on_event(crate::agent::AgentEvent::Token(
                        parsed.message.content.clone(),
                    ));
                }
                collect_tool_calls(&parsed.message.tool_calls, &mut calls);
                if let Some(count) = parsed.prompt_eval_count {
                    usage.prompt_tokens = count;
                }
                if let Some(count) = parsed.eval_count {
                    usage.completion_tokens = count;
                }
                if parsed.done {
                    saw_done = true;
                }
            }
        }

        let tool_calls = calls.finish();
        if !saw_done && content.is_empty() && tool_calls.is_empty() {
            anyhow::bail!("model stream ended without any content");
        }

        Ok(ChatResponse {
            content,
            tool_calls,
            usage,
        })
    }
}

/// Fold a chunk's `tool_calls` array into the accumulator.
fn collect_tool_calls(raw: &[Value], accumulator: &mut ToolCallAccumulator) {
    for (position, call) in raw.iter().enumerate() {
        let Some(function) = call.get("function") else {
            continue;
        };
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let arguments = function.get("arguments").cloned().unwrap_or(Value::Null);
        accumulator.push(position, name, &arguments);
    }
}

/// Split an SSE payload (`data: {...}` lines) into its JSON lines,
/// dropping the terminating `data: [DONE]`.
pub fn sse_data_lines(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .map(str::trim)
        .filter(|line| !line.is_empty() && *line != "[DONE]")
        .map(str::to_string)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_all(lines: &[&str]) -> (String, Vec<ToolCall>) {
        let mut calls = ToolCallAccumulator::default();
        let mut content = String::new();
        for line in lines {
            let chunk: ChatChunk = serde_json::from_str(line).unwrap();
            content.push_str(&chunk.message.content);
            collect_tool_calls(&chunk.message.tool_calls, &mut calls);
        }
        (content, calls.finish())
    }

    #[test]
    fn reassembles_streamed_content() {
        let (content, calls) = parse_all(&[
            r#"{"message":{"role":"assistant","content":"Hello "},"done":false}"#,
            r#"{"message":{"role":"assistant","content":"world"},"done":false}"#,
            r#"{"message":{"role":"assistant","content":""},"done":true}"#,
        ]);
        assert_eq!(content, "Hello world");
        assert!(calls.is_empty());
    }

    #[test]
    fn collects_tool_calls_with_object_arguments() {
        let (content, calls) = parse_all(&[
            r#"{"message":{"role":"assistant","content":""},"done":false}"#,
            r#"{"message":{"role":"assistant","tool_calls":[{"function":{"name":"read_file","arguments":{"path":"Cargo.toml"}}}]},"done":true}"#,
        ]);
        assert_eq!(content, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "read_file");
        assert_eq!(
            calls[0].function.arguments_object()["path"],
            serde_json::json!("Cargo.toml")
        );
    }

    #[test]
    fn stitches_stringified_argument_fragments() {
        let (_, calls) = parse_all(&[
            r#"{"message":{"role":"assistant","tool_calls":[{"function":{"name":"write_file","arguments":"{\"path\":"}}]},"done":false}"#,
            r#"{"message":{"role":"assistant","tool_calls":[{"function":{"name":"","arguments":"\"a.txt\"}"}}]},"done":true}"#,
        ]);
        assert_eq!(calls.len(), 1);
        let args: Value = serde_json::from_str(
            calls[0]
                .function
                .arguments
                .as_str()
                .expect("arguments stay a string until parsed"),
        )
        .unwrap();
        assert_eq!(args["path"], serde_json::json!("a.txt"));
    }

    #[test]
    fn reads_usage_counts() {
        let chunk: ChatChunk = serde_json::from_str(
            r#"{"message":{"content":""},"prompt_eval_count":41,"eval_count":17,"done":true}"#,
        )
        .unwrap();
        assert_eq!(chunk.prompt_eval_count, Some(41));
        assert_eq!(chunk.eval_count, Some(17));
    }
}
