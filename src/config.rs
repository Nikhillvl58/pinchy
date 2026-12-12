use anyhow::{bail, Context, Result};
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
    /// Turns a saved session keeps; the oldest are dropped first.
    pub max_history_turns: usize,
    /// Which tool families the agent may use.
    pub tools: ToolsConfig,
    /// External MCP servers whose tools join the registry.
    pub mcp: McpConfig,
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
            max_history_turns: crate::session::DEFAULT_MAX_HISTORY_TURNS,
            tools: ToolsConfig::default(),
            mcp: McpConfig::default(),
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

/// MCP servers to connect at startup, from `[[mcp.servers]]` in
/// `pinchy.toml`. Each server's tools land in the ToolRegistry as
/// `mcp__<server>__<tool>`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct McpConfig {
    #[serde(default)]
    pub servers: Vec<McpServerConfig>,
}

/// One MCP server: a stdio process to spawn, or an HTTP endpoint that
/// speaks JSON-RPC over POST.
///
/// ```toml
/// [[mcp.servers]]
/// name = "nanolize"
/// command = "nanolize"
/// args = ["serve"]
///
/// [[mcp.servers]]
/// name = "remote"
/// url = "https://mcp.example.com/mcp"
/// ```
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct McpServerConfig {
    /// Short name the tools are namespaced under (`mcp__<name>__<tool>`).
    pub name: String,
    /// Command to spawn for a stdio server (together with `args`).
    pub command: Option<String>,
    /// Arguments passed to `command`.
    pub args: Vec<String>,
    /// URL of a streamable-HTTP server; an alternative to `command`.
    pub url: Option<String>,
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
        anyhow::ensure!(
            self.max_history_turns >= 1,
            "max_history_turns must be at least 1"
        );
        anyhow::ensure!(!self.model.trim().is_empty(), "model must not be empty");
        let mut seen: Vec<&str> = Vec::new();
        for server in &self.mcp.servers {
            server
                .validate()
                .with_context(|| format!("mcp.servers entry `{}`", server.name))?;
            anyhow::ensure!(
                !seen.contains(&server.name.as_str()),
                "mcp.servers has more than one entry named `{}`",
                server.name
            );
            seen.push(&server.name);
        }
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

impl McpServerConfig {
    /// Reject entries that cannot possibly work: exactly one of
    /// `command` (a stdio server) or `url` (an HTTP server), a non-empty
    /// name, and an http(s) URL when the url form is used.
    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!(!self.name.trim().is_empty(), "a server needs a name");
        match (&self.command, &self.url) {
            (Some(_), Some(_)) => bail!(
                "server `{}` has both `command` and `url`: pick one transport",
                self.name
            ),
            (None, None) => bail!(
                "server `{}` needs either `command` (stdio) or `url` (HTTP)",
                self.name
            ),
            (Some(_), None) => Ok(()),
            (None, Some(url)) => {
                anyhow::ensure!(
                    url.starts_with("http://") || url.starts_with("https://"),
                    "url must start with http:// or https://"
                );
                Ok(())
            }
        }
    }

    /// Whether this server is reachedable over stdio or HTTP.
    pub fn is_http(&self) -> bool {
        self.command.is_none() && self.url.is_some()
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

    const MCP_TOML: &str = r#"
        [[mcp.servers]]
        name = "nanolize"
        command = "nanolize"
        args = ["serve"]

        [[mcp.servers]]
        name = "remote"
        url = "https://mcp.example.com/mcp"
    "#;

    #[test]
    fn parses_mcp_servers_both_transports() {
        let config = Config::from_toml(MCP_TOML).unwrap();
        assert_eq!(config.mcp.servers.len(), 2);
        let stdio = &config.mcp.servers[0];
        assert_eq!(stdio.name, "nanolize");
        assert_eq!(stdio.command.as_deref(), Some("nanolize"));
        assert_eq!(stdio.args, vec!["serve".to_string()]);
        assert!(!stdio.is_http());
        let http = &config.mcp.servers[1];
        assert_eq!(http.url.as_deref(), Some("https://mcp.example.com/mcp"));
        assert!(http.is_http());
        config.validate().unwrap();
    }

    #[test]
    fn history_is_bounded_by_default() {
        let config = Config::default();
        assert!(config.max_history_turns >= 1);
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
    }

    #[test]
    fn no_mcp_servers_by_default() {
        assert!(Config::default().mcp.servers.is_empty());
    }

    #[test]
    fn rejects_a_server_with_both_transports() {
        let config = Config::from_toml(
            r#"
            [[mcp.servers]]
            name = "confused"
            command = "server"
            url = "https://mcp.example.com/mcp"
            "#,
        )
        .unwrap();
        let error = format!("{:#}", config.validate().unwrap_err());
        assert!(error.contains("both"), "{error}");
    }

    #[test]
    fn rejects_a_server_with_no_transport() {
        let config = Config::from_toml(
            r#"
            [[mcp.servers]]
            name = "nowhere"
            "#,
        )
        .unwrap();
        let error = format!("{:#}", config.validate().unwrap_err());
        assert!(error.contains("either"), "{error}");
    }

    #[test]
    fn rejects_a_server_without_a_name() {
        let config = Config::from_toml(
            r#"
            [[mcp.servers]]
            command = "server"
            "#,
        )
        .unwrap();
        let error = format!("{:#}", config.validate().unwrap_err());
        assert!(error.contains("name"), "{error}");
    }

    #[test]
    fn rejects_duplicate_server_names() {
        let config = Config::from_toml(
            r#"
            [[mcp.servers]]
            name = "twice"
            command = "a"

            [[mcp.servers]]
            name = "twice"
            command = "b"
            "#,
        )
        .unwrap();
        let error = format!("{:#}", config.validate().unwrap_err());
        assert!(error.contains("more than one"), "{error}");
    }

    #[test]
    fn rejects_a_non_http_url() {
        let config = Config::from_toml(
            r#"
            [[mcp.servers]]
            name = "ftp"
            url = "ftp://example.com/mcp"
            "#,
        )
        .unwrap();
        assert!(config.validate().is_err());
    }

    #[test]
    fn rejects_zero_history_turns() {
        let config = Config::from_toml("max_history_turns = 0").unwrap();
        assert!(config.validate().is_err());
    }

    #[test]
    fn parses_history_bound_from_toml() {
        let config = Config::from_toml("max_history_turns = 5").unwrap();
        assert_eq!(config.max_history_turns, 5);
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
