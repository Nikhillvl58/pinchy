//! Ollama backend: `POST {endpoint}/api/chat` with `stream: true`.
//!
//! Ollama replies with newline-delimited JSON. Each line carries a piece
//! of the assistant message; tool calls arrive as complete objects inside
//! the `message` payload, though some models stream `arguments` as a
//! string in fragments, which we stitch back together here.

use crate::agent::message::{FunctionCall, Message, ToolCall};
use crate::llm::ChatClient;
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
    /// String fragments seen so far per slot.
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
            // Fragments of a JSON string streamed across chunks.
            Value::String(fragment) => match &mut function.arguments {
                Value::String(existing) => existing.push_str(fragment),
                // Null so far: start the fragment buffer here.
                _ => {
                    self.partial[index].push_str(fragment);
                    function.arguments = Value::String(self.partial[index].clone());
                }
            },
            // A complete object: keep the first one we see.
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
    pub fn new(endpoint: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(600))
                .build()
                .expect("reqwest client builds"),
            endpoint: endpoint.into().trim_end_matches('/').to_string(),
            model: model.into(),
        }
    }

    /// The model tag this client talks to.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// List the models the server knows about (`/api/tags`).
    pub async fn list_models(&self) -> Result<Vec<String>> {
        let url = format!("{}/api/tags", self.endpoint);
        let body: Value = self
            .http
            .get(&url)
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
}

#[async_trait::async_trait]
impl ChatClient for OllamaClient {
    async fn chat_stream(
        &self,
        messages: &[Message],
        tools: &[Value],
        on_event: &mut (dyn FnMut(crate::agent::AgentEvent) + Send),
    ) -> Result<Message> {
        let url = format!("{}/api/chat", self.endpoint);
        let mut body = json!({
            "model": self.model,
            "messages": messages,
            "stream": true,
        });
        if !tools.is_empty() {
            body["tools"] = json!(tools);
        }

        let response = self
            .http
            .post(&url)
            .json(&body)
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
        let mut saw_done = false;

        while let Some(chunk) = stream.next().await {
            let chunk = chunk.context("reading model stream")?;
            buffer.extend_from_slice(&chunk);
            // Consume every complete line currently buffered.
            while let Some(position) = buffer.iter().position(|byte| *byte == b'\n') {
                let line: Vec<u8> = buffer.drain(..=position).collect();
                let line = String::from_utf8_lossy(&line);
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let parsed: ChatChunk = match serde_json::from_str(line) {
                    Ok(parsed) => parsed,
                    // Tolerate a truncated final line; the loop ends on `done`.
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
                if parsed.done {
                    saw_done = true;
                }
            }
        }

        let tool_calls = calls.finish();
        if !saw_done && content.is_empty() && tool_calls.is_empty() {
            anyhow::bail!("model stream ended without any content");
        }

        Ok(Message {
            role: crate::agent::message::Role::Assistant,
            content,
            tool_name: None,
            tool_calls,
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
            json!("Cargo.toml")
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
        assert_eq!(args["path"], json!("a.txt"));
    }
}
