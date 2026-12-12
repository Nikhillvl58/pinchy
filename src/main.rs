//! pinchy's command line entry point.
//!
//! Two modes:
//!
//! - interactive (default): the streaming TUI
//! - `--print "prompt"`: one shot, plain text on stdout — handy for
//!   scripts, CI, and a quick smoke test that the model server answers

use anyhow::{Context, Result};
use clap::Parser;
use pinchy::agent::{Agent, AgentEvent};
use pinchy::config::Config;
use pinchy::llm::ollama::OllamaClient;
use pinchy::tools::ToolRegistry;
use std::io::Write as _;
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(
    name = "pinchy",
    version,
    about = "A small, fast AI coding agent that lives in your terminal",
    long_about = None,
)]
struct Cli {
    /// Ask one question and print the answer (no TUI).
    #[arg(short, long)]
    print: Option<String>,

    /// Model tag to use, e.g. "qwen2.5-coder:7b".
    #[arg(short, long)]
    model: Option<String>,

    /// Ollama server base URL.
    #[arg(short, long)]
    endpoint: Option<String>,

    /// Path to a pinchy.toml config file.
    #[arg(short, long)]
    config: Option<PathBuf>,

    /// List the models the server can serve and exit.
    #[arg(short = 'l', long)]
    models: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    let mut config = Config::load(cli.config.as_deref())?;
    if let Some(model) = cli.model {
        config.model = model;
    }
    if let Some(endpoint) = cli.endpoint {
        config.endpoint = endpoint;
    }
    config.validate()?;

    if cli.models {
        let client = OllamaClient::new(&config.endpoint, &config.model);
        let models = client
            .list_models()
            .await
            .context("listing models from the server")?;
        if models.is_empty() {
            println!("no models reported by {}", config.endpoint);
        } else {
            for model in models {
                println!("{model}");
            }
        }
        return Ok(());
    }

    match cli.print {
        Some(prompt) => run_once(&config, prompt).await,
        None => pinchy::tui::run(config).await,
    }
}

/// Non-interactive mode: stream to stdout, log tool use to stderr.
async fn run_once(config: &Config, prompt: String) -> Result<()> {
    let client = OllamaClient::new(&config.endpoint, &config.model);
    let tools = ToolRegistry::from_config(config);
    let max_iterations = config.max_iterations;
    let system_prompt = config.system_prompt.clone();

    let mut agent = Agent::new(client, tools, system_prompt, max_iterations);
    let answer = agent
        .run(prompt, |event| match event {
            AgentEvent::Token(text) => print!("{text}"),
            AgentEvent::ToolCall { name, args } => eprintln!("[tool] {name} {args}"),
            AgentEvent::ToolResult { name, ok, preview } => {
                let outcome = if ok { "ok" } else { "error" };
                eprintln!("[tool] {name} [{outcome}] {preview}");
            }
            AgentEvent::Done { .. } => println!(),
            AgentEvent::Failed(error) => eprintln!("[error] {error}"),
        })
        .await?;

    let _ = std::io::stdout().flush();
    if answer.is_empty() {
        eprintln!("model returned an empty answer");
    }
    Ok(())
}
