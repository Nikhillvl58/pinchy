//! Model providers: Ollama, any OpenAI-compatible endpoint, and Anthropic.
//!
//! Providers live in a `providers.json` file next to `pinchy.toml` (or
//! wherever `--providers` points), so bringing your own model is a JSON
//! edit, not a code change:
//!
//! ```json
//! {
//!   "providers": {
//!     "ollama":   { "kind": "ollama", "base_url": "http://localhost:11434" },
//!     "groq":     { "kind": "openai", "base_url": "https://api.groq.com/openai/v1",
//!                   "api_key_env": "GROQ_API_KEY" },
//!     "claude":   { "kind": "anthropic", "api_key_env": "ANTHROPIC_API_KEY" }
//!   }
//! }
//! ```
//!
//! Models can be listed explicitly, or captured: pinchy asks the
//! provider (`/api/tags`, `/models`) and remembers what it saw in
//! `models-captured.json`, so an agent can be pointed at a model the
//! provider has without hard-coding it anywhere.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// What API dialect a provider speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProviderKind {
    Ollama,
    /// OpenAI-compatible `/chat/completions` (OpenAI, Groq, OpenRouter,
    /// DeepSeek, xAI, llama.cpp, LM Studio, vLLM, …).
    Openai,
    /// Anthropic's `/v1/messages` API.
    Anthropic,
}

/// One provider's settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderConfig {
    pub kind: ProviderKind,
    #[serde(default)]
    pub base_url: String,
    /// Name of the environment variable holding the API key. The key
    /// itself never goes in the file.
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// Models to offer. Empty means "whatever we can discover".
    #[serde(default)]
    pub models: Vec<String>,
}

impl ProviderConfig {
    /// Resolve the API key from the environment, if this provider needs one.
    pub fn api_key(&self) -> Option<String> {
        let variable = self.api_key_env.as_ref()?;
        match std::env::var(variable) {
            Ok(key) if !key.trim().is_empty() => Some(key),
            _ => None,
        }
    }

    /// True when the provider needs a key that isn't set.
    pub fn missing_api_key(&self) -> bool {
        matches!(self.kind, ProviderKind::Openai | ProviderKind::Anthropic)
            && self.api_key().is_none()
    }
}

/// The whole `providers.json` document.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProvidersFile {
    #[serde(default)]
    pub providers: BTreeMap<String, ProviderConfig>,
}

impl ProvidersFile {
    /// Parse a providers document from a JSON string.
    pub fn from_json(text: &str) -> Result<Self> {
        serde_json::from_str(text).context("parsing providers.json")
    }
}

/// Where pinchy looked for provider and captured-model files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProvidersSource {
    /// The `--providers` path (or its default location).
    File,
    /// The `[providers]` table inside `pinchy.toml`.
    Toml,
    /// Nothing configured; built-in defaults only.
    Builtin,
}

/// Providers plus how they were loaded.
#[derive(Debug, Clone)]
pub struct Providers {
    pub file: ProvidersFile,
    pub source: ProvidersSource,
}

impl Providers {
    /// Load with the usual search order: explicit path, `./providers.json`,
    /// then the config directory. Returns defaults when nothing exists.
    pub fn load(explicit: Option<&Path>) -> Result<Self> {
        let mut candidate: Option<PathBuf> = explicit.map(Path::to_path_buf);
        if candidate.is_none() {
            let local = PathBuf::from("providers.json");
            if local.is_file() {
                candidate = Some(local);
            }
        }
        if candidate.is_none() {
            if let Some(dir) = dirs::config_dir() {
                let path = dir.join("pinchy").join("providers.json");
                if path.is_file() {
                    candidate = Some(path);
                }
            }
        }
        let Some(path) = candidate else {
            return Ok(Self {
                file: Self::builtin(),
                source: ProvidersSource::Builtin,
            });
        };
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading providers file {}", path.display()))?;
        let file: ProvidersFile = serde_json::from_str(&text).context("parsing providers.json")?;
        Ok(Self {
            file,
            source: ProvidersSource::File,
        })
    }

    /// The always-available fallback: local Ollama.
    pub fn builtin() -> ProvidersFile {
        let mut providers = BTreeMap::new();
        providers.insert(
            "ollama".to_string(),
            ProviderConfig {
                kind: ProviderKind::Ollama,
                base_url: "http://localhost:11434".to_string(),
                api_key_env: None,
                models: Vec::new(),
            },
        );
        ProvidersFile { providers }
    }

    /// Look up a provider, falling back to the built-in Ollama.
    pub fn get(&self, name: &str) -> Result<ProviderConfig> {
        self.file
            .providers
            .get(name)
            .cloned()
            .with_context(|| format!("no provider named `{name}` is configured"))
    }

    /// Provider names, sorted.
    pub fn names(&self) -> Vec<String> {
        self.file.providers.keys().cloned().collect()
    }

    /// One `provider:model` string per configured or captured model.
    pub fn model_ids(&self, captured: &CapturedModels) -> Vec<String> {
        let mut ids = Vec::new();
        for (provider, config) in &self.file.providers {
            let models = if config.models.is_empty() {
                captured.for_provider(provider)
            } else {
                config.models.clone()
            };
            for model in models {
                ids.push(format!("{provider}:{model}"));
            }
        }
        ids.sort();
        ids
    }
}

/// Models pinchy has actually seen a provider serve. `capture` fills it;
/// `providers.model_ids` reads it, so a model used once is offered after.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CapturedModels {
    #[serde(default)]
    pub providers: BTreeMap<String, Vec<String>>,
}

impl CapturedModels {
    /// Load captured models from `~/.pinchy/models-captured.json`
    /// (or the platform config dir). Missing file means "none captured".
    pub fn load() -> Self {
        let Some(path) = Self::path() else {
            return Self::default();
        };
        match std::fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str(&text).unwrap_or_default(),
            Err(_) => Self::default(),
        }
    }

    /// Remember `models` for a provider, keeping what was already there.
    pub fn capture(&mut self, provider: &str, models: &[String]) {
        let entry = self.providers.entry(provider.to_string()).or_default();
        for model in models {
            if !entry.iter().any(|known| known == model) {
                entry.push(model.clone());
            }
        }
        entry.sort();
        entry.dedup();
    }

    /// The models captured for one provider.
    pub fn for_provider(&self, provider: &str) -> Vec<String> {
        self.providers.get(provider).cloned().unwrap_or_default()
    }

    /// The models captured for one provider, newest first.
    pub fn recent_for_provider(&self, provider: &str) -> Vec<String> {
        let mut models = self.for_provider(provider);
        models.reverse();
        models
    }

    /// Write the file back (best effort; capture is a nicety, not a gate).
    pub fn save(&self) {
        let Some(path) = Self::path() else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(
            &path,
            serde_json::to_string_pretty(self).unwrap_or_default(),
        );
    }

    fn path() -> Option<PathBuf> {
        dirs::config_dir().map(|dir| dir.join("pinchy").join("models-captured.json"))
    }
}

/// A `provider:model` selector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRef {
    pub provider: String,
    pub model: String,
}

impl ModelRef {
    /// Parse a model reference.
    ///
    /// `provider:model` is only read as a provider reference when the part
    /// before the colon is a configured provider — that keeps bare model
    /// tags like `qwen2.5-coder:7b` working against the default provider.
    pub fn parse(raw: &str, default_provider: &str, known: &[String]) -> Result<Self> {
        if raw.is_empty() {
            anyhow::bail!("expected a model as `provider:model`, got nothing");
        }
        if let Some((head, tail)) = raw.split_once(':') {
            if known.iter().any(|provider| provider == head) {
                if tail.is_empty() {
                    anyhow::bail!("provider `{head}` needs a model after the colon");
                }
                return Ok(Self {
                    provider: head.to_string(),
                    model: tail.to_string(),
                });
            }
        }
        Ok(Self {
            provider: default_provider.to_string(),
            model: raw.to_string(),
        })
    }
}

impl std::fmt::Display for ModelRef {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}:{}", self.provider, self.model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn providers() -> Providers {
        Providers {
            file: ProvidersFile::from_json(
                r#"{
                    "providers": {
                        "ollama": {"kind": "ollama", "base_url": "http://localhost:11434"},
                        "groq": {"kind": "openai", "base_url": "https://api.groq.com/openai/v1",
                                 "api_key_env": "GROQ_API_KEY"},
                        "claude": {"kind": "anthropic", "api_key_env": "ANTHROPIC_API_KEY"}
                    }
                }"#,
            )
            .unwrap(),
            source: ProvidersSource::File,
        }
    }

    #[test]
    fn parses_providers_json() {
        let providers = providers();
        assert_eq!(
            providers.names(),
            vec!["claude", "groq", "ollama"],
            "names come out sorted"
        );
        let groq = providers.get("groq").unwrap();
        assert_eq!(groq.kind, ProviderKind::Openai);
        assert_eq!(groq.api_key_env.as_deref(), Some("GROQ_API_KEY"));
    }

    #[test]
    fn unknown_provider_is_an_error() {
        let error = providers().get("nope").unwrap_err().to_string();
        assert!(error.contains("nope"), "{error}");
    }

    #[test]
    fn model_ids_use_explicit_lists() {
        let mut providers = providers();
        providers.file.providers.get_mut("groq").unwrap().models =
            vec!["llama-3.3-70b-versatile".to_string()];
        let captured = CapturedModels::default();
        assert_eq!(
            providers.model_ids(&captured),
            vec!["groq:llama-3.3-70b-versatile"]
        );
    }

    #[test]
    fn model_ids_fall_back_to_captured() {
        let mut captured = CapturedModels::default();
        captured.capture("ollama", &["qwen2.5-coder:7b".to_string()]);
        assert_eq!(
            providers().model_ids(&captured),
            vec!["ollama:qwen2.5-coder:7b"]
        );
    }

    #[test]
    fn capture_dedupes_and_keeps_older_models() {
        let mut captured = CapturedModels::default();
        captured.capture("ollama", &["a".to_string(), "b".to_string()]);
        captured.capture("ollama", &["b".to_string(), "c".to_string()]);
        assert_eq!(captured.for_provider("ollama"), vec!["a", "b", "c"]);
        assert_eq!(captured.recent_for_provider("ollama"), vec!["c", "b", "a"]);
    }

    fn known() -> Vec<String> {
        vec!["ollama".to_string(), "groq".to_string()]
    }

    #[test]
    fn parses_provider_model_selectors() {
        let reference =
            ModelRef::parse("groq:llama-3.3-70b-versatile", "ollama", &known()).unwrap();
        assert_eq!(reference.provider, "groq");
        assert_eq!(reference.model, "llama-3.3-70b-versatile");
        assert_eq!(reference.to_string(), "groq:llama-3.3-70b-versatile");
    }

    #[test]
    fn bare_model_with_a_tag_uses_the_default_provider() {
        // `qwen2.5-coder` is not a provider, so the colon is a model tag.
        let reference = ModelRef::parse("qwen2.5-coder:7b", "ollama", &known()).unwrap();
        assert_eq!(reference.provider, "ollama");
        assert_eq!(reference.model, "qwen2.5-coder:7b");
    }

    #[test]
    fn bare_model_without_a_tag_uses_the_default_provider() {
        let reference = ModelRef::parse("llama3.1", "groq", &known()).unwrap();
        assert_eq!(reference.provider, "groq");
        assert_eq!(reference.model, "llama3.1");
    }

    #[test]
    fn rejects_empty_selectors() {
        assert!(ModelRef::parse("", "ollama", &known()).is_err());
        assert!(ModelRef::parse("ollama:", "ollama", &known()).is_err());
    }

    #[test]
    fn keyless_local_providers_are_ready() {
        let providers = providers();
        assert!(!providers.get("ollama").unwrap().missing_api_key());
        assert!(providers.get("groq").unwrap().missing_api_key());
    }
}
