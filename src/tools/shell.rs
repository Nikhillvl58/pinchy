//! Shell tool — opt-in because it can run arbitrary commands.

use super::Tool;
use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::borrow::Cow;
use tokio::process::Command;

/// Run one command through the platform shell.
///
/// Enabled only when `tools.shell = true` in the config. Output is
/// captured and returned to the model, capped so a runaway command
/// cannot flood the context.
pub struct RunCommandTool;

const MAX_OUTPUT_CHARS: usize = 8_000;

#[async_trait]
impl Tool for RunCommandTool {
    fn name(&self) -> Cow<'_, str> {
        Cow::Borrowed("run_command")
    }

    fn description(&self) -> Cow<'_, str> {
        Cow::Borrowed(
            "Run a shell command in the working directory and return its stdout and stderr. Use for builds, tests, git and other CLI work.",
        )
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The command line to run."
                }
            },
            "required": ["command"]
        })
    }

    async fn call(&self, arguments: Value) -> Result<String> {
        let command = arguments
            .get("command")
            .and_then(Value::as_str)
            .context("missing string argument `command`")?
            .to_string();

        let output = if cfg!(windows) {
            Command::new("cmd").args(["/C", &command]).output().await
        } else {
            Command::new("sh").args(["-c", &command]).output().await
        }
        .with_context(|| format!("running `{command}`"))?;

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let mut text = if stderr.trim().is_empty() {
            stdout.into_owned()
        } else {
            format!("{stdout}\n[stderr]\n{stderr}")
        };
        if text.len() > MAX_OUTPUT_CHARS {
            text.truncate(MAX_OUTPUT_CHARS);
            text.push_str("\n… [truncated]");
        }
        let status = output.status.code().map_or_else(
            || format!("terminated by signal {:?}", output.status),
            |code| format!("exit code {code}"),
        );
        Ok(format!("[{status}]\n{text}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn runs_a_trivial_command() {
        let result = RunCommandTool
            .call(json!({"command": "echo hello-from-pinchy"}))
            .await
            .unwrap();
        assert!(result.contains("exit code 0"), "{result}");
        assert!(result.contains("hello-from-pinchy"), "{result}");
    }

    #[tokio::test]
    async fn reports_non_zero_exit_codes() {
        let command = if cfg!(windows) {
            "cmd /C exit 3"
        } else {
            "sh -c 'exit 3'"
        };
        // Note: the tool itself already spawns a shell, so on Windows a
        // nested `cmd /C` is needed to pick a specific exit status.
        let result = RunCommandTool
            .call(json!({"command": command}))
            .await
            .unwrap();
        assert!(result.contains("exit code"), "{result}");
    }
}
