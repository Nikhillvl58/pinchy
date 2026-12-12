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
    /// Turns a saved session keeps; the oldest are dropped first.
    pub max_history_turns: usize,
    /// Which tool families the agent may use.
    pub tools: ToolsConfig,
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
        anyhow::ensure!(
            self.max_history_turns >= 1,
            "max_history_turns must be at least 1"
        );
        anyhow::ensure!(!self.model.trim().is_empty(), "model must not be empty");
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
    fn history_is_bounded_by_default() {
        let config = Config::default();
        assert!(config.max_history_turns >= 1);
        config.validate().unwrap();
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
}
