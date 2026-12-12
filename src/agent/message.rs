//! Conversation messages. The wire shape is Ollama-compatible, with
//! the extra fields OpenAI-style providers need (tool-call ids) kept
//! optional so they serialise away for backends that don't use them.

use serde::{Deserialize, Serialize};

/// Who produced a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// A single tool invocation requested by the model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    /// Provider-assigned id (OpenAI-style). Synthesized when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub function: FunctionCall,
}

impl ToolCall {
    /// This call's id, synthesizing a stable one when the model didn't
    /// send one (Ollama doesn't).
    pub fn call_id(&self) -> String {
        self.id
            .clone()
            .unwrap_or_else(|| format!("call_{}", self.function.name))
    }
}

/// The function name plus the (possibly streamed) arguments.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    /// Ollama sends arguments as a JSON object, but some models stream
    /// them as a string that still needs parsing.
    #[serde(default)]
    pub arguments: serde_json::Value,
}

impl FunctionCall {
    /// Normalize `arguments` to an object, parsing the string form if needed.
    pub fn arguments_object(&self) -> serde_json::Value {
        match &self.arguments {
            serde_json::Value::String(raw) => {
                serde_json::from_str(raw).unwrap_or(serde_json::Value::Null)
            }
            other => other.clone(),
        }
    }
}

/// One conversation turn.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub content: String,
    /// Set on `role: "tool"` messages so the model knows which call this answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    /// Which assistant tool call a `role: "tool"` message answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Set on `role: "assistant"` messages that request tool calls.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
            tool_name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
            tool_name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        }
    }

    /// A tool's result, tagged with the call it answers.
    pub fn tool_result(call: &ToolCall, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            tool_name: Some(call.function.name.clone()),
            tool_call_id: Some(call.call_id()),
            tool_calls: Vec::new(),
        }
    }

    /// Compact single-line rendering used in logs and tests.
    pub fn one_line(&self) -> String {
        let head = match self.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        };
        let first = self.content.lines().next().unwrap_or("");
        format!("{head}: {first}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assistant_with_tools() -> serde_json::Value {
        serde_json::json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "function": {
                    "name": "read_file",
                    "arguments": {"path": "README.md"}
                }
            }]
        })
    }

    #[test]
    fn parses_ollama_assistant_tool_call() {
        let message: Message =
            serde_json::from_value(assistant_with_tools()).expect("tool call message parses");
        assert_eq!(message.role, Role::Assistant);
        assert_eq!(message.tool_calls.len(), 1);
        let call = &message.tool_calls[0];
        assert_eq!(call.function.name, "read_file");
        assert_eq!(
            call.function.arguments_object()["path"],
            serde_json::json!("README.md")
        );
    }

    #[test]
    fn parses_stringified_arguments() {
        let raw = serde_json::json!({
            "role": "assistant",
            "tool_calls": [{
                "function": {
                    "name": "list_dir",
                    "arguments": "{\"path\": \".\"}"
                }
            }]
        });
        let message: Message = serde_json::from_value(raw).unwrap();
        assert_eq!(
            message.tool_calls[0].function.arguments_object()["path"],
            serde_json::json!(".")
        );
    }

    fn tool_call(name: &str) -> ToolCall {
        ToolCall {
            id: Some("call_abc".to_string()),
            function: FunctionCall {
                name: name.to_string(),
                arguments: serde_json::json!({"path": "Cargo.toml"}),
            },
        }
    }

    #[test]
    fn parses_and_synthesizes_call_ids() {
        let with_id: ToolCall = serde_json::from_value(serde_json::json!({
            "id": "call_xyz",
            "function": {"name": "read_file", "arguments": {}}
        }))
        .unwrap();
        assert_eq!(with_id.call_id(), "call_xyz");
        assert_eq!(tool_call("read_file").call_id(), "call_abc");
        // No id at all: synthesized from the function name, stable per call.
        let without: ToolCall = serde_json::from_value(serde_json::json!({
            "function": {"name": "list_dir", "arguments": {}}
        }))
        .unwrap();
        assert_eq!(without.call_id(), "call_list_dir");
    }

    #[test]
    fn round_trips_tool_result() {
        let message = Message::tool_result(&tool_call("read_file"), "file contents here");
        let json = serde_json::to_value(&message).unwrap();
        assert_eq!(json["role"], serde_json::json!("tool"));
        assert_eq!(json["tool_name"], serde_json::json!("read_file"));
        assert_eq!(json["tool_call_id"], serde_json::json!("call_abc"));
        let back: Message = serde_json::from_value(json).unwrap();
        assert_eq!(back.content, "file contents here");
    }

    #[test]
    fn user_message_omits_tool_fields_on_the_wire() {
        let json = serde_json::to_value(Message::user("hi")).unwrap();
        assert_eq!(json, serde_json::json!({"role": "user", "content": "hi"}));
    }
}
