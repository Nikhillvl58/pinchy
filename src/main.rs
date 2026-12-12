//! pinchy's command line entry point.
//!
//! The modes:
//!
//! - interactive (default): the streaming TUI
//! - `--print "prompt"`: one shot, plain text on stdout
//! - company commands (`hire`, `task`, `run`, `board`, …): run a team of
//!   agents, paperclip-style, from the same binary
//! - `mcp` and `nanolize`: tools from MCP servers, and a turn against
//!   the nanolize server on one repository
//!
//! Conversations are saved as JSONL after every turn, so
//! `--continue` and `--resume <id>` pick a conversation back up.

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use pinchy::agent::{Agent, AgentEvent};
use pinchy::approvals::{ApprovalPolicy, Approvals};
use pinchy::company::board;
use pinchy::company::ops;
use pinchy::company::runner::{self, SharedCompany};
use pinchy::company::{Agent as TeamAgent, AgentState, RunRecord, ToolPolicy};
use pinchy::config::Config;
use pinchy::config::McpServerConfig;
use pinchy::llm::{discover_models, Backends};
use pinchy::mcp::McpClient;
use pinchy::providers::{CapturedModels, ModelRef, Providers};
use pinchy::session::{Session, SessionLog, SessionStore};
use pinchy::tools::ToolRegistry;
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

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

    /// Resume the most recent saved session (see `pinchy sessions`).
    #[arg(long = "continue", conflicts_with = "resume")]
    continue_: bool,

    /// Resume a saved session by id.
    #[arg(long)]
    resume: Option<String>,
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
    /// MCP: list the configured servers and the tools they serve.
    #[command(name = "mcp")]
    Mcp {
        #[command(subcommand)]
        action: McpAction,
    },
    /// Run a turn against the nanolize MCP server on one repository.
    Nanolize {
        /// Repository to work on.
        repo: PathBuf,
        /// JSON file describing the nanolize server (e.g. examples/nanolize-mcp.json).
        #[arg(long)]
        server: Option<PathBuf>,
    },
    /// List saved sessions: id, when, model, turns.
    Sessions,
}

#[derive(Subcommand, Debug)]
enum McpAction {
    /// Show each configured server, its transport, and its tools.
    List,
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
        if matches!(command, Command::Sessions) {
            return list_sessions();
        }
        return match command {
            Command::Mcp { action } => run_mcp_command(action, &cli).await,
            Command::Nanolize { repo, server } => {
                run_nanolize(repo, server.as_deref(), &cli, &providers, &backends).await
            }
            other => run_company_command(other, &cli, &backends).await,
        };
    }

    let mut captured = CapturedModels::load();
    if cli.models {
        return list_models(&providers, &mut captured).await;
    }

    let config = Config::load(cli.config.as_deref())?;
    let store = SessionStore::open_default()?;
    let resumed = open_resumed(&cli, &store)?;
    let default_provider = cli
        .provider
        .clone()
        .unwrap_or_else(|| providers.names().first().cloned().unwrap_or_default());
    // A resumed session remembers its own model unless one was named.
    let selector = cli
        .model
        .clone()
        .or_else(|| resumed.as_ref().map(|session| session.model.clone()))
        .unwrap_or_else(|| config.model.clone());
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

    let log = Arc::new(Mutex::new(match resumed {
        Some(session) => SessionLog::resumed(session, store, config.max_history_turns),
        None => SessionLog::new(store, config.max_history_turns),
    }));
    match cli.print {
        Some(prompt) => run_once(&config, &backends, &reference, prompt, log, cli.yes).await,
        None => pinchy::tui::run(config, backends, reference, log, cli.yes).await,
    }
}

/// `pinchy sessions`: what is saved, newest first.
fn list_sessions() -> Result<()> {
    let store = SessionStore::open_default()?;
    let summaries = store.summaries();
    if summaries.is_empty() {
        println!("no saved sessions — every finished turn is saved; see README");
        return Ok(());
    }
    let titles = format!("{:<26} {:<24} {:>5}  {}", "id", "started", "turns", "model");
    println!("{titles}");
    for summary in &summaries {
        println!(
            "{:<26} {:<24} {:>5}  {}",
            summary.id, summary.started_at, summary.turns, summary.model
        );
    }
    let total: usize = summaries.iter().map(|summary| summary.turns).sum();
    println!(
        "{} session(s), {} turn(s) · `pinchy --continue` resumes the newest, `pinchy --resume <id>` an older one",
        summaries.len(),
        total
    );
    Ok(())
}

/// Which session `--continue` / `--resume <id>` is asking for.
fn open_resumed(cli: &Cli, store: &SessionStore) -> Result<Option<Session>> {
    if !cli.continue_ && cli.resume.is_none() {
        return Ok(None);
    }
    let id = match &cli.resume {
        Some(id) => id.clone(),
        None => store
            .latest_id()?
            .context("no saved session to continue — `pinchy sessions` lists what is saved")?,
    };
    let session = store.load(&id)?;
    eprintln!(
        "resuming session {} ({} turn(s), {})",
        session.id,
        session.turns.len(),
        session.model
    );
    Ok(Some(session))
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

/// Resolve the model a run targets, exactly as the interactive path
/// does: `--model`, then the config, against the configured providers.
fn resolve_model(cli: &Cli, providers: &Providers, config: &Config) -> Result<ModelRef> {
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
    Ok(reference)
}

/// Non-interactive mode: stream to stdout, log tool use to stderr.
/// A tool the approval policy requires is refused unless `--yes` was
/// passed — never run silently.
async fn run_once(
    config: &Config,
    backends: &Backends,
    reference: &ModelRef,
    prompt: String,
    log: Arc<Mutex<SessionLog>>,
    yes: bool,
) -> Result<()> {
    let tools = ToolRegistry::from_config_with_mcp(config).await;
    // A resumed conversation is replayed into the agent; a fresh one
    // starts from the system prompt.
    let conversation = log.lock().unwrap().conversation();
    let mut agent = if conversation.is_empty() {
        Agent::new(
            backends.clone(),
            &reference.provider,
            &reference.model,
            tools,
            config.system_prompt.clone(),
            config.max_iterations,
        )
    } else {
        Agent::with_conversation(
            backends.clone(),
            &reference.provider,
            &reference.model,
            tools,
            conversation,
            config.max_iterations,
        )
    }
    .with_approvals(approvals_for(config, yes));
    let before = agent.messages().len();
    let outcome = agent.run(prompt.clone(), print_event).await;
    if let Err(error) = log.lock().unwrap().record_turn(
        before,
        agent.messages(),
        &prompt,
        agent.usage(),
        outcome.is_err(),
        &agent.target(),
    ) {
        eprintln!("[error] saving the session: {error}");
    }
    let _ = std::io::stdout().flush();
    let answer = outcome?;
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

/// `pinchy mcp list`: every configured server and the tools it serves.
async fn run_mcp_command(action: &McpAction, cli: &Cli) -> Result<()> {
    match action {
        McpAction::List => {
            let config = Config::load(cli.config.as_deref())?;
            let servers = &config.mcp.servers;
            if servers.is_empty() {
                println!("no MCP servers configured — add [[mcp.servers]] to pinchy.toml");
                return Ok(());
            }
            for server in servers {
                println!("{} ({})", server.name, pinchy::mcp::transport_label(server));
                match McpClient::connect(server).await {
                    Ok(client) => match client.list_tools().await {
                        Ok(tools) if tools.is_empty() => println!("  no tools"),
                        Ok(tools) => {
                            println!("  {} tool(s):", tools.len());
                            for tool in &tools {
                                println!(
                                    "    mcp__{}__{} — {}",
                                    server.name, tool.name, tool.description
                                );
                            }
                        }
                        Err(error) => println!("  tools/list failed: {error:#}"),
                    },
                    Err(error) => println!("  connection failed: {error:#}"),
                }
            }
            Ok(())
        }
    }
}

/// `pinchy nanolize <repo>`: connect the nanolize MCP server and run
/// one model turn against a repository.
async fn run_nanolize(
    repo: &std::path::Path,
    server_path: Option<&std::path::Path>,
    cli: &Cli,
    providers: &Providers,
    backends: &Backends,
) -> Result<()> {
    let config = Config::load(cli.config.as_deref())?;
    let repo = repo
        .canonicalize()
        .with_context(|| format!("repository {} does not exist", repo.display()))?;
    let server = resolve_nanolize_server(&config, server_path)?;
    println!(
        "nanolize: server `{}` ({})",
        server.name,
        pinchy::mcp::transport_label(&server)
    );
    // Built-ins give the model eyes on the repo; the nanolize tools
    // are the point of the command.
    let mut tools = ToolRegistry::from_config(&config);
    let connected = pinchy::mcp::register_server(&mut tools, &server).await?;
    println!("nanolize: {connected} tool(s) from the server");

    let reference = resolve_model(cli, providers, &config)?;
    let mut agent = Agent::new(
        backends.clone(),
        &reference.provider,
        &reference.model,
        tools,
        config.system_prompt.clone(),
        config.max_iterations,
    );
    let answer = agent.run(nanolize_prompt(&repo), print_event).await?;
    let _ = std::io::stdout().flush();
    if answer.is_empty() {
        eprintln!("model returned an empty answer");
    }
    Ok(())
}

/// Where the nanolize MCP server comes from, in order:
/// 1. the JSON file passed to `--server` (e.g. examples/nanolize-mcp.json)
/// 2. a server named `nanolize` in pinchy.toml
/// 3. `nanolize serve` on PATH
fn resolve_nanolize_server(
    config: &Config,
    explicit: Option<&std::path::Path>,
) -> Result<McpServerConfig> {
    if let Some(path) = explicit {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let server: McpServerConfig =
            serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        server
            .validate()
            .with_context(|| format!("{} does not describe a usable MCP server", path.display()))?;
        return Ok(server);
    }
    if let Some(server) = config
        .mcp
        .servers
        .iter()
        .find(|server| server.name == "nanolize")
    {
        return Ok(server.clone());
    }
    Ok(McpServerConfig {
        name: "nanolize".to_string(),
        command: Some("nanolize".to_string()),
        args: vec!["serve".to_string()],
        url: None,
    })
}

/// The nanolize prompt: same shape every run, with the repository path
/// the user gave.
fn nanolize_prompt(repo: &std::path::Path) -> String {
    format!(
        "Analyze the repository at {path} using your tools — the nanolize tools are the ones named mcp__nanolize__*, and you pass this exact path to whichever of them needs a repository. Read files before changing them, keep edits minimal, and work through the whole repository. Then write a concise report: what you found, what you changed (or would change, listing the concrete edits), and what is risky about them.",
        path = repo.display()
    )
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
        // Dispatched in main before the company command opens; reaching
        // them here would mean a routing bug.
        Command::Mcp { .. } | Command::Nanolize { .. } => {
            bail!("mcp and nanolize do not open the company")
        }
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
        Command::Sessions => {}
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
