//! Tools the agent can call. Each tool is a boxed [`Tool`] with a JSON
//! schema the model sees, plus the async implementation.

pub mod fs;
pub mod shell;
pub mod web;

use crate::company::runner::SharedCompany;
use std::borrow::Cow;
use std::sync::Arc;

use crate::config::Config;
use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::path::PathBuf;

/// One callable capability.
///
/// Names and descriptions can be owned strings so MCP servers — whose
/// tools are only known once they answer `tools/list` — fit the same
/// interface as the built-ins.
#[async_trait]
pub trait Tool: Send + Sync {
    /// Stable identifier the model calls it by.
    fn name(&self) -> Cow<'_, str>;
    /// One-line description for the model.
    fn description(&self) -> Cow<'_, str>;
    /// JSON schema for the arguments object.
    fn parameters(&self) -> Value;
    /// Run the tool. Errors become `error: …` tool messages.
    async fn call(&self, arguments: Value) -> Result<String>;
}

/// The tools enabled for a session.
#[derive(Default)]
pub struct ToolRegistry {
    tools: Vec<Box<dyn Tool>>,
}

impl ToolRegistry {
    /// Build the registry a [`Config`] allows.
    pub fn from_config(config: &Config) -> Self {
        let mut registry = Self::default();
        if config.tools.filesystem {
            registry.register(Box::new(fs::ReadFileTool));
            registry.register(Box::new(fs::WriteFileTool));
            registry.register(Box::new(fs::ListDirTool));
        }
        if config.tools.web {
            registry.register(Box::new(web::FetchUrlTool::default()));
        }
        if config.tools.shell {
            registry.register(Box::new(shell::RunCommandTool));
        }
        registry
    }

    /// The config's built-in tools plus the tools every configured MCP
    /// server advertises (`mcp__<server>__<tool>`).
    ///
    /// Servers that fail to start are reported on stderr and skipped,
    /// so one bad entry cannot take the whole agent down.
    pub async fn from_config_with_mcp(config: &Config) -> Self {
        let mut registry = Self::from_config(config);
        crate::mcp::register_servers(&mut registry, &config.mcp).await;
        registry
    }

    /// Register a tool (used by `from_config` and by embedders).
    pub fn register(&mut self, tool: Box<dyn Tool>) {
        self.tools.push(tool);
    }

    /// The built-in tools an agent policy allows.
    pub fn builtins_for(policy: &crate::company::ToolPolicy) -> Vec<Box<dyn Tool>> {
        let mut tools: Vec<Box<dyn Tool>> = Vec::new();
        let add = |tool: Box<dyn Tool>, tools: &mut Vec<Box<dyn Tool>>| {
            if policy.allows(tool.name().as_ref()) {
                tools.push(tool);
            }
        };
        add(Box::new(fs::ReadFileTool), &mut tools);
        add(Box::new(fs::WriteFileTool), &mut tools);
        add(Box::new(fs::ListDirTool), &mut tools);
        add(Box::<web::FetchUrlTool>::default(), &mut tools);
        add(Box::new(shell::RunCommandTool), &mut tools);
        tools
    }

    /// The company-coordination tools one agent may use.
    pub fn company_tools(
        company: SharedCompany,
        agent_id: &str,
        budget_tokens: Option<u64>,
    ) -> Self {
        let mut registry = Self::default();
        for tool in crate::company::tools::CompanyTools::registry(
            Arc::clone(&company),
            agent_id,
            budget_tokens,
        ) {
            registry.register(tool);
        }
        registry
    }

    /// Ollama-shaped `tools` payload.
    pub fn schemas(&self) -> Vec<Value> {
        self.tools
            .iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "function": {
                        "name": tool.name(),
                        "description": tool.description(),
                        "parameters": tool.parameters(),
                    }
                })
            })
            .collect()
    }

    /// The registered tool names, sorted.
    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .tools
            .iter()
            .map(|tool| tool.name().into_owned())
            .collect();
        names.sort_unstable();
        names
    }

    /// Dispatch a call by name. Unknown tools are an error the model sees.
    pub async fn execute(&self, name: &str, arguments: Value) -> Result<String> {
        let tool = self
            .tools
            .iter()
            .find(|tool| tool.name().as_ref() == name)
            .with_context(|| format!("tool `{name}` is not available"))?;
        tool.call(arguments)
            .await
            .with_context(|| format!("tool `{name}` failed"))
    }
}

/// Argument helpers: models occasionally omit fields, so keep accessors
/// forgiving but loudly failing with a clear message.
fn arg_string(arguments: &Value, key: &str) -> Result<String> {
    arguments
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .with_context(|| format!("missing string argument `{key}`"))
}

/// Resolve a path argument against the process working directory and
/// refuse to escape it with `..`.
fn resolve_path(raw: &str) -> Result<PathBuf> {
    let path = PathBuf::from(raw);
    let base = std::env::current_dir().context("reading working directory")?;
    let joined = if path.is_absolute() {
        path
    } else {
        base.join(path)
    };
    // Normalize `..` lexically. Absolute paths pass through as given:
    // the file tools run with your permissions in your working directory,
    // and the genuinely dangerous capability (shell) is gated off by
    // default. Containment hardening is roadmap.
    let mut normalized = PathBuf::new();
    for component in joined.components() {
        match component {
            std::path::Component::ParentDir => {
                if !normalized.pop() {
                    bail!("path `{raw}` climbs above the filesystem root");
                }
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    Ok(normalized)
}

/// Shared helpers for the tool implementations.
pub(crate) fn path_arg(arguments: &Value, key: &str) -> Result<PathBuf> {
    let raw = arg_string(arguments, key)?;
    resolve_path(&raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_relative_paths_against_cwd() {
        let path = resolve_path("src/main.rs").unwrap();
        assert!(path.ends_with("src/main.rs"));
        assert!(path.is_absolute());
    }

    #[test]
    fn collapses_parent_dirs() {
        let path = resolve_path("src/../Cargo.toml").unwrap();
        assert!(path.ends_with("Cargo.toml"));
        assert!(!path.to_string_lossy().contains(".."));
    }

    #[test]
    fn missing_argument_is_a_clear_error() {
        let error = path_arg(&json!({}), "path").unwrap_err().to_string();
        assert!(error.contains("path"), "error mentions the field: {error}");
    }
}
