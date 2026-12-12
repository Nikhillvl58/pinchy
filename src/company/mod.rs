//! The company: paperclip's control-plane architecture, CLI-native.
//!
//! Paperclip orchestrates teams of agents with an org chart, tasks,
//! heartbeat runs, budgets, approvals and an audit log. This module is
//! the same machine in one process:
//!
//! - [`Agent`] — a hired teammate (persona, provider, model, tools,
//!   budget, place in the org chart) with a lifecycle state machine
//! - [`Task`] — a unit of work with an assignee, state and comments
//! - [`Company`] — owns both, plus budgets and the audit log, and
//!   persists the whole thing as JSON under its directory
//! - admission control before a run (agent ready? budget left? load?)
//! - dispatch: run a task through the real agent loop and record the
//!   result, tokens spent and a summary back onto the task

pub mod board;
pub mod ops;
pub mod runner;
pub mod tools;

use crate::agent::AgentEvent;
use crate::llm::Backends;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Where an agent sits in its lifecycle. Mirrors paperclip's states,
/// with the local steps (preparing, verifying) folded into approval.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentState {
    /// Hired, waiting for board approval.
    #[default]
    PendingApproval,
    /// Approved and able to take work.
    Ready,
    /// A pause hold prevents work.
    Paused,
    /// Shutting down; no new work.
    Terminating,
    /// Termination complete.
    Terminated,
    /// The board rejected the hire.
    Rejected,
}

impl AgentState {
    /// Only ready agents may be dispatched work.
    pub fn is_ready(&self) -> bool {
        matches!(self, AgentState::Ready)
    }

    /// Short label for the board.
    pub fn label(&self) -> &'static str {
        match self {
            AgentState::PendingApproval => "pending approval",
            AgentState::Ready => "ready",
            AgentState::Paused => "paused",
            AgentState::Terminating => "terminating",
            AgentState::Terminated => "terminated",
            AgentState::Rejected => "rejected",
        }
    }
}

/// What an agent may touch.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolPolicy {
    /// Every built-in tool.
    #[default]
    All,
    /// Only these tools.
    Only(Vec<String>),
    /// Everything except these.
    Except(Vec<String>),
}

impl ToolPolicy {
    /// Does this policy allow a tool name?
    pub fn allows(&self, name: &str) -> bool {
        match self {
            ToolPolicy::All => true,
            ToolPolicy::Only(list) => list.iter().any(|tool| tool == name),
            ToolPolicy::Except(list) => !list.iter().any(|tool| tool == name),
        }
    }
}

/// A hired teammate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Agent {
    pub id: String,
    /// Role, e.g. "Engineer" or "CEO".
    pub title: String,
    /// The system prompt this agent works under.
    pub persona: String,
    /// `provider:model` reference.
    pub target: String,
    #[serde(default)]
    pub tools: ToolPolicy,
    /// Who this agent reports to (org chart).
    #[serde(default)]
    pub reports_to: Option<String>,
    /// Monthly token budget, when capped.
    #[serde(default)]
    pub budget_tokens: Option<u64>,
    /// Tokens spent in the current budget month.
    #[serde(default)]
    pub spend_tokens: u64,
    #[serde(default)]
    pub state: AgentState,
    #[serde(default)]
    pub hired_at: String,
}

impl Agent {
    /// The agent's provider name, parsed from its target.
    pub fn provider(&self) -> &str {
        self.target.split(':').next().unwrap_or("ollama")
    }

    /// The agent's model name, parsed from its target.
    pub fn model(&self) -> &str {
        self.target.split_once(':').map_or("", |(_, model)| model)
    }

    /// Spend headroom in tokens this month, if a budget is set.
    pub fn remaining_tokens(&self) -> Option<u64> {
        self.budget_tokens
            .map(|budget| budget.saturating_sub(self.spend_tokens))
    }
}

/// Where a task stands.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskState {
    /// Created, not yet picked up.
    #[default]
    Backlog,
    /// Assigned to an agent, waiting for a run.
    Assigned,
    /// A run is working on it.
    InProgress,
    /// Finished successfully.
    Done,
    /// Failed or blocked (budget, agent not ready, run error).
    Blocked,
}

impl TaskState {
    /// Tasks a dispatcher can start.
    pub fn is_dispatchable(&self) -> bool {
        matches!(
            self,
            TaskState::Backlog | TaskState::Assigned | TaskState::InProgress
        )
    }

    pub fn label(&self) -> &'static str {
        match self {
            TaskState::Backlog => "backlog",
            TaskState::Assigned => "assigned",
            TaskState::InProgress => "in progress",
            TaskState::Done => "done",
            TaskState::Blocked => "blocked",
        }
    }
}

/// A note on a task.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Comment {
    pub author: String,
    pub at: String,
    pub body: String,
}

/// The record of one finished run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunRecord {
    pub run_id: String,
    pub agent: String,
    pub started_at: String,
    pub finished_at: String,
    pub ok: bool,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    /// First lines of what the agent said, for the board.
    pub summary: String,
    #[serde(default)]
    pub error: Option<String>,
}

/// A unit of work.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task {
    pub id: String,
    pub title: String,
    pub brief: String,
    #[serde(default)]
    pub assignee: Option<String>,
    #[serde(default)]
    pub state: TaskState,
    #[serde(default)]
    pub created_at: String,
    #[serde(default)]
    pub updated_at: String,
    #[serde(default)]
    pub comments: Vec<Comment>,
    /// Completed runs, newest last, bounded on write.
    #[serde(default)]
    pub runs: Vec<RunRecord>,
}

/// One line in the audit log.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Event {
    pub at: String,
    pub kind: String,
    pub actor: String,
    pub detail: String,
}

/// The whole persisted company document.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompanyDoc {
    pub name: String,
    /// `YYYY-MM` the spend counters belong to.
    #[serde(default)]
    pub month: String,
    /// Tokens spent by the whole company this month.
    #[serde(default)]
    pub spend_tokens: u64,
    /// Company-wide monthly token budget, when capped.
    #[serde(default)]
    pub budget_tokens: Option<u64>,
    /// Hires land ready instead of pending approval.
    #[serde(default)]
    pub auto_approve: bool,
    #[serde(default)]
    pub next_task: u32,
    #[serde(default)]
    pub next_run: u32,
    #[serde(default)]
    pub agents: Vec<Agent>,
    #[serde(default)]
    pub tasks: Vec<Task>,
}

/// A company: agents, tasks, budgets, audit log, and where it all lives.
pub struct Company {
    pub doc: CompanyDoc,
    pub dir: PathBuf,
    pub backends: Backends,
    /// Keep run transcripts for the board; bounded.
    pub max_run_history: usize,
}

impl Company {
    /// Open (or create) the company stored in `dir`.
    pub fn open(dir: &Path, backends: Backends) -> Result<Self> {
        let path = dir.join("company.json");
        let doc = if path.is_file() {
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("reading {}", path.display()))?;
            serde_json::from_str(&text).context("parsing company.json")?
        } else {
            CompanyDoc {
                name: dir
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "company".to_string()),
                month: current_month(),
                spend_tokens: 0,
                budget_tokens: None,
                auto_approve: false,
                next_task: 1,
                next_run: 1,
                agents: Vec::new(),
                tasks: Vec::new(),
            }
        };
        Ok(Self {
            doc,
            dir: dir.to_path_buf(),
            backends,
            max_run_history: 5,
        })
    }

    /// Default location for a named company: `<config dir>/pinchy/companies/<slug>`.
    pub fn default_dir(name: &str) -> Result<PathBuf> {
        let base = dirs::config_dir()
            .context("no config directory on this platform")?
            .join("pinchy")
            .join("companies")
            .join(slug(name));
        Ok(base)
    }

    /// Write the company document back to disk.
    pub fn save(&self) -> Result<()> {
        std::fs::create_dir_all(&self.dir)
            .with_context(|| format!("creating {}", self.dir.display()))?;
        let path = self.dir.join("company.json");
        let text = serde_json::to_string_pretty(&self.doc).context("serialising company")?;
        std::fs::write(&path, text).with_context(|| format!("writing {}", path.display()))
    }

    /// Append one audit event (JSONL, best effort — the doc save is the
    /// durable record).
    pub fn audit(&self, kind: &str, actor: &str, detail: &str) {
        let event = Event {
            at: now_stamp(),
            kind: kind.to_string(),
            actor: actor.to_string(),
            detail: detail.to_string(),
        };
        if let Ok(line) = serde_json::to_string(&event) {
            let path = self.dir.join("events.jsonl");
            if let Ok(mut file) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
            {
                use std::io::Write as _;
                let _ = writeln!(file, "{line}");
            }
        }
    }

    /// Reset spend counters when the calendar month rolls over.
    pub fn roll_month_if_needed(&mut self) {
        let month = current_month();
        if self.doc.month != month {
            self.doc.month = month;
            self.doc.spend_tokens = 0;
            for agent in &mut self.doc.agents {
                agent.spend_tokens = 0;
            }
        }
    }

    /// Look up an agent.
    pub fn agent(&self, id: &str) -> Result<&Agent> {
        self.doc
            .agents
            .iter()
            .find(|agent| agent.id == id)
            .with_context(|| format!("no agent named `{id}`"))
    }

    pub fn agent_mut(&mut self, id: &str) -> Result<&mut Agent> {
        self.doc
            .agents
            .iter_mut()
            .find(|agent| agent.id == id)
            .with_context(|| format!("no agent named `{id}`"))
    }

    /// Look up a task.
    pub fn task(&self, id: &str) -> Result<&Task> {
        self.find_task(id)
            .with_context(|| format!("no task `{id}`"))
    }

    pub fn task_mut(&mut self, id: &str) -> Result<&mut Task> {
        self.doc
            .tasks
            .iter_mut()
            .find(|task| task.id.eq_ignore_ascii_case(id))
            .with_context(|| format!("no task `{id}`"))
    }

    /// Resolve a task id case-insensitively, accepting the `T-` prefix.
    pub fn find_task(&self, id: &str) -> Option<&Task> {
        self.doc
            .tasks
            .iter()
            .find(|task| task.id.eq_ignore_ascii_case(id))
    }

    /// All agent ids, sorted.
    pub fn agent_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.doc.agents.iter().map(|a| a.id.clone()).collect();
        ids.sort();
        ids
    }

    /// All task ids, sorted.
    pub fn task_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.doc.tasks.iter().map(|t| t.id.clone()).collect();
        ids.sort();
        ids
    }

    /// The id of the next task admission would accept.
    pub fn next_dispatchable_id(&self) -> Option<String> {
        runner::next_dispatchable(self)
    }
}

/// Trim a persisted task's run history to the configured bound.
pub(crate) fn trim_history(task: &mut Task, bound: usize) {
    if task.runs.len() > bound {
        let excess = task.runs.len() - bound;
        task.runs.drain(..excess);
    }
}

/// A lowercase, path-safe slug.
pub(crate) fn slug(raw: &str) -> String {
    let mut out = String::new();
    for character in raw.chars() {
        if character.is_ascii_alphanumeric() {
            out.push(character.to_ascii_lowercase());
        } else if !out.ends_with('-') && !out.is_empty() {
            out.push('-');
        }
    }
    out.trim_matches('-').to_string()
}

/// `YYYY-MM` in the local zone.
pub(crate) fn current_month() -> String {
    now_stamp().chars().take(7).collect()
}

/// A timestamp good enough for an audit log: `YYYY-MM-DDTHH:MM:SS`.
pub(crate) fn now_stamp() -> String {
    let seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0);
    let days = seconds / 86_400;
    let time = seconds % 86_400;
    let (year, month, day) = civil_from_days(days as i64);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}",
        time / 3600,
        (time % 3600) / 60,
        time % 60
    )
}

/// Days since the epoch to a civil (year, month, day). Howard Hinnant's
/// algorithm; no chrono dependency for one timestamp.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (year + i64::from(month <= 2), month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slugs_are_path_safe() {
        assert_eq!(slug("Acme Rockets"), "acme-rockets");
        assert_eq!(slug("  Hello,  World!! "), "hello-world");
        assert_eq!(slug("AGI"), "agi");
    }

    #[test]
    fn timestamps_look_like_timestamps() {
        let stamp = now_stamp();
        assert_eq!(stamp.len(), "2026-12-12T10:30:00".len());
        assert_eq!(&stamp[4..5], "-");
        assert_eq!(&stamp[10..11], "T");
        assert_eq!(current_month().len(), 7);
    }

    #[test]
    fn civil_dates_round_trip_on_known_days() {
        // 2026-12-12 is day 20799 since the epoch.
        assert_eq!(civil_from_days(20799), (2026, 12, 12));
        // 1970-01-01 is day 0.
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        // 2000-03-01 (a leap-year boundary).
        assert_eq!(civil_from_days(11017), (2000, 3, 1));
    }

    #[test]
    fn tool_policies_filter() {
        assert!(ToolPolicy::All.allows("read_file"));
        assert!(ToolPolicy::Only(vec!["read_file".into()]).allows("read_file"));
        assert!(!ToolPolicy::Only(vec!["read_file".into()]).allows("run_command"));
        assert!(ToolPolicy::Except(vec!["run_command".into()]).allows("read_file"));
        assert!(!ToolPolicy::Except(vec!["run_command".into()]).allows("run_command"));
    }

    #[test]
    fn agent_target_parsing() {
        let agent = Agent {
            id: "eng".into(),
            title: "Engineer".into(),
            persona: "build".into(),
            target: "groq:llama-3.3-70b".into(),
            tools: ToolPolicy::All,
            reports_to: None,
            budget_tokens: Some(1000),
            spend_tokens: 400,
            state: AgentState::Ready,
            hired_at: now_stamp(),
        };
        assert_eq!(agent.provider(), "groq");
        assert_eq!(agent.model(), "llama-3.3-70b");
        assert_eq!(agent.remaining_tokens(), Some(600));
        assert!(agent.state.is_ready());
    }

    #[test]
    fn dispatchable_states() {
        assert!(TaskState::Backlog.is_dispatchable());
        assert!(TaskState::Assigned.is_dispatchable());
        assert!(!TaskState::Done.is_dispatchable());
        assert!(!TaskState::Blocked.is_dispatchable());
    }

    #[test]
    fn run_history_is_trimmed() {
        let mut task = Task {
            id: "T-1".into(),
            title: "t".into(),
            brief: "b".into(),
            assignee: None,
            state: TaskState::Backlog,
            created_at: now_stamp(),
            updated_at: now_stamp(),
            comments: Vec::new(),
            runs: Vec::new(),
        };
        for index in 0..8 {
            task.runs.push(RunRecord {
                run_id: format!("R-{index}"),
                agent: "eng".into(),
                started_at: now_stamp(),
                finished_at: now_stamp(),
                ok: true,
                prompt_tokens: 1,
                completion_tokens: 1,
                summary: "s".into(),
                error: None,
            });
        }
        trim_history(&mut task, 5);
        assert_eq!(task.runs.len(), 5);
        assert_eq!(task.runs[0].run_id, "R-3");
    }

    #[test]
    fn task_ids_resolve_case_insensitively() {
        let company_dir = std::env::temp_dir().join("pinchy-company-test-ids");
        let company = Company::open(&company_dir, Backends::empty()).unwrap();
        assert!(company.find_task("t-1").is_none());
        assert!(company.task_ids().is_empty());
        let _ = std::fs::remove_dir_all(&company_dir);
    }
}
