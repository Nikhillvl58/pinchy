//! pinchy's command line entry point.
//!
//! Three modes:
//!
//! - interactive (default): the streaming TUI
//! - `--print "prompt"`: one shot, plain text on stdout
//! - company commands (`hire`, `task`, `run`, `board`, …): run a team of
//!   agents, paperclip-style, from the same binary

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use pinchy::agent::{Agent, AgentEvent};
use pinchy::approvals::{ApprovalPolicy, Approvals};
use pinchy::company::board;
use pinchy::company::ops;
use pinchy::company::runner::{self, SharedCompany};
use pinchy::company::{Agent as TeamAgent, AgentState, RunRecord, ToolPolicy};
use pinchy::config::Config;
use pinchy::llm::{discover_models, Backends};
use pinchy::providers::{CapturedModels, ModelRef, Providers};
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::Arc;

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

    /// Model to use, as `provider:model` or a bare model name.
    #[arg(short, long)]
    model: Option<String>,

    /// Provider to use (when `--model` has no `provider:` prefix).
    #[arg(long)]
    provider: Option<String>,

    /// List the models the configured providers serve and exit.
    #[arg(short = 'l', long)]
    models: bool,

    /// Path to a providers.json file.
    #[arg(long)]
    providers: Option<PathBuf>,

    /// Path to a pinchy.toml config file.
    #[arg(short, long)]
    config: Option<PathBuf>,

    /// Pre-approve tool calls the approval policy would ask about, for
    /// scripted use. Nothing is asked and nothing is refused.
    #[arg(long)]
    yes: bool,

    /// Company directory for team commands (default: the config dir).
    #[arg(long, global = true)]
    company: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Hire an agent: `pinchy hire eng --title Engineer --model ollama:qwen2.5-coder:7b`.
    Hire {
        /// Agent id, e.g. `eng`.
        id: String,
        #[arg(long)]
        title: String,
        /// Persona / system prompt.
        #[arg(long, default_value = "You are a careful, pragmatic engineer.")]
        persona: String,
        /// `provider:model` the agent uses.
        #[arg(long)]
        model: String,
        /// Tools it may use: all, only a,b,c, except a,b,c.
        #[arg(long, default_value = "all")]
        tools: String,
        /// Who it reports to (agent id).
        #[arg(long)]
        reports_to: Option<String>,
        /// Monthly token budget.
        #[arg(long)]
        budget: Option<u64>,
    },
    /// Approve a pending hire.
    Approve { id: String },
    /// Reject a pending hire.
    Reject { id: String },
    /// Pause an agent.
    Pause { id: String },
    /// Resume a paused agent.
    Resume { id: String },
    /// Terminate an agent.
    Fire { id: String },
    /// Change who an agent reports to.
    SetManager { id: String, manager: Option<String> },
    /// List agents.
    Agents,
    /// Show the org chart.
    Org,
    /// Create, assign, comment on or list tasks.
    #[command(name = "task")]
    Task {
        #[command(subcommand)]
        action: TaskAction,
    },
    /// Run due work: the next admitted task, or a specific one.
    Run {
        /// Task id to run (default: the next admitted task).
        task: Option<String>,
        /// Run every admitted task until the board is quiet.
        #[arg(long)]
        all: bool,
    },
    /// Show the board: what's happening, what needs you.
    Board,
    /// Show the audit log (most recent last).
    Log {
        #[arg(long, default_value = "50")]
        lines: usize,
    },
}

#[derive(Subcommand, Debug)]
enum TaskAction {
    /// Create a task.
    New {
        title: String,
        #[arg(long)]
        brief: String,
        #[arg(long)]
        assignee: Option<String>,
    },
    /// Assign a task to an agent.
    Assign {
        id: String,
        assignee: Option<String>,
    },
    /// Comment on a task.
    Comment { id: String, body: String },
    /// List tasks.
    List,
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
    let providers = Providers::load(cli.providers.as_deref())?;
    let backends = build_backends(&providers)?;

    if let Some(command) = &cli.command {
        return run_company_command(command, &cli, &backends).await;
    }

    let mut captured = CapturedModels::load();
    if cli.models {
        return list_models(&providers, &mut captured).await;
    }

    let config = Config::load(cli.config.as_deref())?;
    let default_provider = cli
        .provider
        .clone()
        .unwrap_or_else(|| providers.names().first().cloned().unwrap_or_default());
    let selector = cli.model.clone().unwrap_or_else(|| config.model.clone());
    let reference = ModelRef::parse(&selector, &default_provider, &providers.names())?;
    let provider_config = providers.get(&reference.provider)?;
    if provider_config.missing_api_key() {
        bail!(
            "provider `{}` needs an API key: set the {} environment variable",
            reference.provider,
            provider_config
                .api_key_env
                .as_deref()
                .unwrap_or("(key variable)")
        );
    }

    match cli.print {
        Some(prompt) => run_once(&config, &backends, &reference, prompt, cli.yes).await,
        None => pinchy::tui::run(config, backends, reference, cli.yes).await,
    }
}

/// One client per configured provider.
fn build_backends(providers: &Providers) -> Result<Backends> {
    let mut backends = Backends::empty();
    for name in providers.names() {
        let config = providers.get(&name)?;
        backends.add(&name, &config)?;
    }
    Ok(backends)
}

/// Query each provider for its models and remember what we saw.
async fn list_models(providers: &Providers, captured: &mut CapturedModels) -> Result<()> {
    for name in providers.names() {
        let config = providers.get(&name)?;
        let discovered = if config.models.is_empty() {
            discover_models(&config).await.unwrap_or_default()
        } else {
            config.models.clone()
        };
        if !discovered.is_empty() {
            captured.capture(&name, &discovered);
        }
        println!("{name}:");
        for model in &discovered {
            println!("  {model}");
        }
    }
    captured.save();
    Ok(())
}

/// Non-interactive mode: stream to stdout, log tool use to stderr.
/// A tool the approval policy requires is refused unless `--yes` was
/// passed — never run silently.
async fn run_once(
    config: &Config,
    backends: &Backends,
    reference: &ModelRef,
    prompt: String,
    yes: bool,
) -> Result<()> {
    let tools = registry_for_config(config);
    let mut agent = Agent::new(
        backends.clone(),
        &reference.provider,
        &reference.model,
        tools,
        config.system_prompt.clone(),
        config.max_iterations,
    )
    .with_approvals(approvals_for(config, yes));
    let answer = agent.run(prompt, print_event).await?;
    let _ = std::io::stdout().flush();
    if answer.is_empty() {
        eprintln!("model returned an empty answer");
    }
    Ok(())
}

/// Print run events as they happen (shared by --print and company runs).
fn print_event(event: AgentEvent) {
    match event {
        AgentEvent::Token(text) => print!("{text}"),
        AgentEvent::ToolCall { name, args } => eprintln!("[tool] {name} {args}"),
        AgentEvent::ApprovalRequested { name, args } => {
            eprintln!("[approval] {name} {}", compact(&args))
        }
        AgentEvent::ApprovalGranted { name, by } => {
            eprintln!("[approval] {name} approved by {by}")
        }
        AgentEvent::ApprovalDenied { name, by } => {
            eprintln!("[approval] {name} refused by {by}; it did not run")
        }
        AgentEvent::ToolResult { name, ok, preview } => {
            eprintln!(
                "[tool] {name} [{}] {preview}",
                if ok { "ok" } else { "error" }
            );
        }
        AgentEvent::Done { usage, .. } => {
            println!();
            eprintln!(
                "[usage] {} prompt + {} completion tokens",
                usage.prompt_tokens, usage.completion_tokens
            );
        }
        AgentEvent::Failed(error) => eprintln!("[error] {error}"),
    }
}

/// Registry for a fresh single-agent session.
fn registry_for_config(config: &Config) -> pinchy::tools::ToolRegistry {
    pinchy::tools::ToolRegistry::from_config(config)
}

/// The approval policy from config, plus who answers it: `--yes` when
/// the flag is set, otherwise nobody — and a refusal for anything the
/// policy gates.
fn approvals_for(config: &Config, yes: bool) -> Approvals {
    let policy = ApprovalPolicy::from_config(&config.approvals);
    if yes {
        Approvals::pre_approved(policy)
    } else {
        Approvals::unattended(policy)
    }
}

/// One-line JSON, for the `[approval]` lines in print mode.
fn compact(value: &serde_json::Value) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| value.to_string())
}

/// Every company subcommand, dispatched.
async fn run_company_command(command: &Command, cli: &Cli, backends: &Backends) -> Result<()> {
    let config = Config::load(cli.config.as_deref())?;
    let shared = open_company(cli, backends).await?;

    match command {
        Command::Board => {
            let guard = shared.lock().await;
            print!("{}", board::render(&guard));
        }
        Command::Agents => {
            let guard = shared.lock().await;
            for agent in &guard.doc.agents {
                println!(
                    "{:<16} {:<14} {:<24} {}",
                    agent.id,
                    agent.state.label(),
                    agent.target,
                    runner::readiness(&guard, &agent.id)
                );
            }
        }
        Command::Org => {
            let guard = shared.lock().await;
            print!("{}", board::org_chart(&guard));
        }
        Command::Hire {
            id,
            title,
            persona,
            model,
            tools,
            reports_to,
            budget,
        } => {
            let mut guard = shared.lock().await;
            ops::hire(
                &mut guard,
                TeamAgent {
                    id: id.clone(),
                    title: title.clone(),
                    persona: persona.clone(),
                    target: model.clone(),
                    tools: parse_tool_policy(tools)?,
                    reports_to: reports_to.clone(),
                    budget_tokens: *budget,
                    spend_tokens: 0,
                    state: AgentState::PendingApproval,
                    hired_at: String::new(),
                },
            )?;
            if guard.doc.auto_approve {
                println!("hired {id} (ready — auto-approve is on)");
            } else {
                println!("hired {id} — pending approval: `pinchy approve {id}`");
            }
        }
        Command::Approve { id } => {
            {
                let mut guard = shared.lock().await;
                ops::approve_hire(&mut guard, id)?;
            }
            println!("{id} is ready");
        }
        Command::Reject { id } => {
            {
                let mut guard = shared.lock().await;
                ops::reject_hire(&mut guard, id)?;
            }
            println!("{id} rejected");
        }
        Command::Pause { id } => {
            {
                let mut guard = shared.lock().await;
                ops::pause(&mut guard, id)?;
            }
            println!("{id} paused");
        }
        Command::Resume { id } => {
            {
                let mut guard = shared.lock().await;
                ops::resume(&mut guard, id)?;
            }
            println!("{id} resumed");
        }
        Command::Fire { id } => {
            {
                let mut guard = shared.lock().await;
                ops::terminate(&mut guard, id)?;
            }
            println!("{id} terminated");
        }
        Command::SetManager { id, manager } => {
            let mut guard = shared.lock().await;
            ops::set_manager(&mut guard, id, manager.as_deref())?;
            println!(
                "{id} now reports to {}",
                manager.as_deref().unwrap_or("nobody")
            );
        }
        Command::Task { action } => {
            let mut guard = shared.lock().await;
            match action {
                TaskAction::New {
                    title,
                    brief,
                    assignee,
                } => {
                    let id = ops::create_task(&mut guard, title, brief, assignee.as_deref())?;
                    println!("created {id}");
                }
                TaskAction::Assign { id, assignee } => {
                    ops::assign(&mut guard, id, assignee.as_deref())?;
                    println!("assigned {id}");
                }
                TaskAction::Comment { id, body } => {
                    ops::comment(&mut guard, id, "board", body)?;
                    println!("commented on {id}");
                }
                TaskAction::List => {
                    for task in &guard.doc.tasks {
                        println!(
                            "{:<6} {:<11} {:<12} {}",
                            task.id,
                            task.state.label(),
                            task.assignee.clone().unwrap_or_else(|| "unassigned".into()),
                            task.title
                        );
                    }
                }
            }
        }
        Command::Run { task, all } => {
            // Company runs are unattended: the same policy, answered by
            // `--yes` or refused and audited.
            let approvals = approvals_for(&config, cli.yes);
            let mut ran = 0;
            loop {
                let outcome = if let Some(task_id) = task {
                    Some(run_a_task(&shared, backends, task_id, &approvals).await?)
                } else {
                    runner::dispatch_next(&shared, backends, &mut print_event, &approvals).await?
                };
                match outcome {
                    Some(record) => {
                        ran += 1;
                        report_run(&record);
                        if task.is_some() || !all {
                            break;
                        }
                    }
                    None => {
                        if ran == 0 {
                            println!("nothing to run");
                        }
                        break;
                    }
                }
            }
        }
        Command::Log { lines } => {
            let guard = shared.lock().await;
            let path = guard.dir.join("events.jsonl");
            let text = std::fs::read_to_string(&path).unwrap_or_default();
            let events: Vec<&str> = text.lines().collect();
            for line in events.iter().rev().take(*lines).rev() {
                println!("{line}");
            }
        }
    }
    Ok(())
}

/// Run one specific task, reporting its outcome.
async fn run_a_task(
    shared: &SharedCompany,
    backends: &Backends,
    task_id: &str,
    approvals: &Approvals,
) -> Result<RunRecord> {
    let record = runner::run_task(shared, task_id, backends, &mut print_event, approvals).await;
    match record {
        Ok(record) => {
            report_run(&record);
            Ok(record)
        }
        Err(err) => {
            eprintln!("[error] {err:#}");
            // The failed run is still recorded on the task; surface it.
            let guard = shared.lock().await;
            guard
                .find_task(task_id)
                .and_then(|task| task.runs.last().cloned())
                .context("no run recorded")
        }
    }
}

/// One-line outcome of a finished run.
fn report_run(record: &RunRecord) {
    let tokens = record.prompt_tokens + record.completion_tokens;
    let detail = if record.ok {
        record.summary.clone()
    } else {
        record.error.clone().unwrap_or_default()
    };
    println!(
        "{}: {} by {} ({} tokens) — {}",
        if record.ok { "done" } else { "failed" },
        record.run_id,
        record.agent,
        tokens,
        detail
    );
}

/// Open (or create) the shared company handle.
async fn open_company(cli: &Cli, backends: &Backends) -> Result<SharedCompany> {
    let dir = match &cli.company {
        Some(dir) => dir.clone(),
        None => pinchy::company::Company::default_dir("default")?,
    };
    let company = pinchy::company::Company::open(&dir, backends.clone())?;
    Ok(Arc::new(tokio::sync::Mutex::new(company)))
}

/// `all`, `only a,b` or `except a,b` → a [`ToolPolicy`].
fn parse_tool_policy(raw: &str) -> Result<ToolPolicy> {
    let raw = raw.trim();
    if raw.eq_ignore_ascii_case("all") {
        return Ok(ToolPolicy::All);
    }
    let (policy, list) = match raw.split_once(' ') {
        Some((kind, list)) if kind.eq_ignore_ascii_case("only") => ("only", list),
        Some((kind, list)) if kind.eq_ignore_ascii_case("except") => ("except", list),
        _ => bail!("tools must be `all`, `only a,b` or `except a,b`"),
    };
    let tools: Vec<String> = list
        .split(',')
        .map(|tool| tool.trim().to_string())
        .filter(|tool| !tool.is_empty())
        .collect();
    anyhow::ensure!(!tools.is_empty(), "tool list is empty");
    Ok(if policy == "only" {
        ToolPolicy::Only(tools)
    } else {
        ToolPolicy::Except(tools)
    })
}
