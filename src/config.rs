use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Full configuration for a pinchy session.
///
/// Every field can be set in `pinchy.toml`; anything omitted keeps its
/// default. The file is looked up in this order:
///
/// 1. the path passed to [`Config::load`] (i.e. `--config`)
/// 2. `./pinchy.toml` in the working directory
/// 3. `$XDG_CONFIG_HOME`/`pinchy/pinchy.toml` (or the platform equivalent)
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Ollama model tag, e.g. `qwen2.5-coder:7b`.
    pub model: String,
    /// Base URL of the Ollama server.
    pub endpoint: String,
    /// System prompt prepended to every conversation.
    pub system_prompt: String,
    /// Hard cap on model→tool round trips per user turn.
    pub max_iterations: usize,
    /// Which tool families the agent may use.
    pub tools: ToolsConfig,
    /// Which tools need a yes before they run.
    pub approvals: ApprovalsConfig,
}

/// Per-tool approval lists.
///
/// A tool name in `require` needs a yes before it runs; a name in
/// `auto` never asks. `require` wins when a name is in both, and any
/// name in neither needs a yes — which is how tools from an MCP server
/// stay gated until you list them. Entries ending in `*` match by
/// prefix, so `mcp_*` covers every MCP tool.
///
/// These lists replace the defaults wholesale: name every tool you
/// want unattended, including pinchy's own company tools if you run a
/// team. See [`crate::approvals::AUTO_APPROVED`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ApprovalsConfig {
    pub auto: Vec<String>,
    pub require: Vec<String>,
}

/// Toggles for the built-in tool families.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolsConfig {
    pub filesystem: bool,
    pub web: bool,
    /// Shell access is opt-in: it can run arbitrary commands.
    pub shell: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model: "qwen2.5-coder:7b".to_string(),
            endpoint: "http://localhost:11434".to_string(),
            system_prompt: DEFAULT_SYSTEM_PROMPT.to_string(),
            max_iterations: 12,
            tools: ToolsConfig::default(),
            approvals: ApprovalsConfig::default(),
        }
    }
}

impl Default for ApprovalsConfig {
    fn default() -> Self {
        Self {
            auto: crate::approvals::AUTO_APPROVED
                .iter()
                .map(|tool| tool.to_string())
                .collect(),
            require: crate::approvals::REQUIRES_APPROVAL
                .iter()
                .map(|tool| tool.to_string())
                .collect(),
        }
    }
}

impl Default for ToolsConfig {
    fn default() -> Self {
        Self {
            filesystem: true,
            web: true,
            shell: false,
        }
    }
}

const DEFAULT_SYSTEM_PROMPT: &str = "\
You are pinchy, a coding agent running in the user's terminal.
You have a small set of tools. Use them when they genuinely help:
read files before editing them, keep edits minimal, and explain what
you changed. Prefer doing the work over describing it.";

impl Config {
    /// Load configuration, falling back to the well-known locations and
    /// finally to [`Config::default`].
    pub fn load(explicit: Option<&Path>) -> Result<Self> {
        if let Some(path) = explicit {
            return Self::from_file(path);
        }
        let local = PathBuf::from("pinchy.toml");
        if local.is_file() {
            return Self::from_file(&local);
        }
        if let Some(dir) = dirs::config_dir() {
            let path = dir.join("pinchy").join("pinchy.toml");
            if path.is_file() {
                return Self::from_file(&path);
            }
        }
        Ok(Self::default())
    }

    /// Read and parse a single TOML file into a [`Config`].
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading config file {}", path.display()))?;
        Self::from_toml(&text)
    }

    /// Parse a TOML string into a [`Config`]. Parsing is separate from
    /// [`Config::validate`] so callers can report all problems at once.
    pub fn from_toml(text: &str) -> Result<Self> {
        let config: Config = toml::from_str(text).context("parsing pinchy.toml")?;
        Ok(config)
    }

    /// Reject configurations that cannot possibly work.
    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!(
            self.endpoint.starts_with("http://") || self.endpoint.starts_with("https://"),
            "endpoint must start with http:// or https://"
        );
        anyhow::ensure!(
            self.max_iterations >= 1,
            "max_iterations must be at least 1"
        );
        anyhow::ensure!(!self.model.trim().is_empty(), "model must not be empty");
        for (list, label) in [
            (&self.approvals.auto, "approvals.auto"),
            (&self.approvals.require, "approvals.require"),
        ] {
            anyhow::ensure!(
                list.iter().all(|entry| !entry.trim().is_empty()),
                "{label} must not contain an empty tool name"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_sane() {
        let config = Config::default();
        assert_eq!(config.model, "qwen2.5-coder:7b");
        assert_eq!(config.endpoint, "http://localhost:11434");
        assert!(config.tools.filesystem);
        assert!(!config.tools.shell, "shell must stay opt-in");
        config.validate().unwrap();
    }

    #[test]
    fn parses_partial_toml() {
        let config = Config::from_toml(
            r#"
            model = "llama3.1:8b"
            [tools]
            shell = true
            "#,
        )
        .unwrap();
        assert_eq!(config.model, "llama3.1:8b");
        assert!(config.tools.shell);
        // untouched fields keep their defaults
        assert_eq!(config.max_iterations, 12);
        assert!(config.tools.web);
    }

    #[test]
    fn rejects_bad_endpoint() {
        let config = Config::from_toml("endpoint = \"localhost:11434\"").unwrap();
        assert!(config.validate().is_err());
    }

    #[test]
    fn rejects_zero_iterations() {
        let config = Config::from_toml("max_iterations = 0").unwrap();
        assert!(config.validate().is_err());
    }

    #[test]
    fn approval_defaults_gate_the_dangerous_tools() {
        let config = Config::default();
        assert!(config.approvals.auto.contains(&"read_file".to_string()));
        assert!(config.approvals.require.contains(&"write_file".to_string()));
        assert!(config
            .approvals
            .require
            .contains(&"run_command".to_string()));
        config.validate().unwrap();
    }

    #[test]
    fn parses_an_approvals_block() {
        let config = Config::from_toml(
            r#"
            [approvals]
            auto = ["read_file", "mcp_*"]
            require = ["write_file"]
            "#,
        )
        .unwrap();
        assert_eq!(config.approvals.auto, vec!["read_file", "mcp_*"]);
        assert_eq!(config.approvals.require, vec!["write_file"]);
        // The omitted list keeps its defaults.
        assert!(config
            .approvals
            .require
            .iter()
            .any(|tool| tool == "write_file"));
        let policy = crate::approvals::ApprovalPolicy::from_config(&config.approvals);
        assert!(policy.requires("write_file"));
        assert!(!policy.requires("mcp_github_create_issue"));
    }

    #[test]
    fn an_empty_approvals_entry_is_rejected() {
        let config = Config::from_toml(
            r#"
            [approvals]
            auto = ["read_file", ""]
            "#,
        )
        .unwrap();
        let error = config.validate().unwrap_err().to_string();
        assert!(error.contains("approvals.auto"), "{error}");
    }
}
