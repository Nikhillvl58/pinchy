//! Conversation messages in the shape Ollama's `/api/chat` expects.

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
    pub function: FunctionCall,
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
            tool_calls: Vec::new(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
            tool_name: None,
            tool_calls: Vec::new(),
        }
    }

    /// A tool's result, tagged with the call it answers.
    pub fn tool_result(name: &str, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            tool_name: Some(name.to_string()),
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

    #[test]
    fn round_trips_tool_result() {
        let message = Message::tool_result("read_file", "file contents here");
        let json = serde_json::to_value(&message).unwrap();
        assert_eq!(json["role"], serde_json::json!("tool"));
        assert_eq!(json["tool_name"], serde_json::json!("read_file"));
        let back: Message = serde_json::from_value(json).unwrap();
        assert_eq!(back.content, "file contents here");
    }

    #[test]
    fn user_message_omits_tool_fields_on_the_wire() {
        let json = serde_json::to_value(Message::user("hi")).unwrap();
        assert_eq!(json, serde_json::json!({"role": "user", "content": "hi"}));
    }
}
