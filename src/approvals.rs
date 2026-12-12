//! Per-tool approvals: which tools may run unattended, and who says yes
//! when one may not.
//!
//! pinchy's tools are real capabilities — they write files and run
//! commands with your permissions. The approval layer puts a person (or
//! an explicit `--yes`) between the model and anything with a side
//! effect:
//!
//! ```toml
//! [approvals]
//! auto = ["read_file", "list_dir", "fetch_url"]
//! require = ["write_file", "run_command"]
//! ```
//!
//! Three rules hold, everywhere:
//!
//! 1. **A tool that needs a yes never runs silently.** When approval is
//!    required and nobody can be asked, the call is refused and the
//!    refusal goes back to the model as the tool's error, so the answer
//!    you read says what did not happen.
//! 2. **`require` beats `auto`.** A name in both lists needs a yes.
//! 3. **Unknown names need a yes.** A tool from an MCP server, or one a
//!    future pinchy adds, is not on the auto list until you put it
//!    there. A trailing `*` matches by prefix, so `mcp_*` covers every
//!    MCP tool at once.

use crate::config::ApprovalsConfig;
use async_trait::async_trait;
use serde_json::Value;
use std::collections::HashSet;
use std::sync::Arc;
use tokio::sync::Mutex;

/// Tools that may run with nobody watching, out of the box. The
/// company-coordination tools are here too: they are pinchy's own
/// bookkeeping, and each one already lands in the audit log.
pub const AUTO_APPROVED: &[&str] = &[
    "read_file",
    "list_dir",
    "fetch_url",
    "list_tasks",
    "create_task",
    "comment_task",
    "finish_task",
    "check_budget",
];

/// Tools that always need a yes, out of the box: the two that change
/// your machine. Anything not named in either list lands here too.
pub const REQUIRES_APPROVAL: &[&str] = &["write_file", "run_command"];

/// What the policy says about one tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// May run without asking.
    Auto,
    /// Needs a yes first.
    Require,
}

/// The `auto`/`require` lists from config, resolved per tool name.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ApprovalPolicy {
    auto: Vec<String>,
    require: Vec<String>,
}

impl ApprovalPolicy {
    /// Build a policy from two explicit lists.
    pub fn new(auto: Vec<String>, require: Vec<String>) -> Self {
        Self { auto, require }
    }

    /// Everything runs unattended: no approval is ever requested. For
    /// embedders that gate tools themselves.
    pub fn allow_all() -> Self {
        Self {
            auto: vec!["*".to_string()],
            require: Vec::new(),
        }
    }

    /// The policy a config block describes.
    pub fn from_config(config: &ApprovalsConfig) -> Self {
        Self::new(config.auto.clone(), config.require.clone())
    }

    /// The tools that may run unattended.
    pub fn auto(&self) -> &[String] {
        &self.auto
    }

    /// The tools that need a yes.
    pub fn require(&self) -> &[String] {
        &self.require
    }

    /// Decide one tool name.
    pub fn decide(&self, tool: &str) -> Decision {
        // `require` wins: a mistake in the config must not open a door.
        if matches(&self.require, tool) {
            Decision::Require
        } else if matches(&self.auto, tool) {
            Decision::Auto
        } else {
            Decision::Require
        }
    }

    /// Does this tool need a yes before it runs?
    pub fn requires(&self, tool: &str) -> bool {
        self.decide(tool) == Decision::Require
    }
}

impl From<&ApprovalsConfig> for ApprovalPolicy {
    fn from(config: &ApprovalsConfig) -> Self {
        Self::from_config(config)
    }
}

/// One list entry matches a tool name exactly, or by a trailing `*`
/// prefix pattern — `mcp_*` covers every MCP tool without naming them.
fn matches(entries: &[String], tool: &str) -> bool {
    entries.iter().any(|entry| {
        entry == tool || (entry.ends_with('*') && tool.starts_with(entry.trim_end_matches('*')))
    })
}

/// One tool call waiting for a decision.
#[derive(Debug, Clone, PartialEq)]
pub struct ApprovalRequest {
    /// The tool the model asked for.
    pub tool: String,
    /// Its arguments, as the model sent them.
    pub arguments: Value,
}

impl ApprovalRequest {
    pub fn new(tool: impl Into<String>, arguments: Value) -> Self {
        Self {
            tool: tool.into(),
            arguments,
        }
    }

    /// The arguments as JSON a person can read.
    pub fn pretty(&self) -> String {
        serde_json::to_string_pretty(&self.arguments).unwrap_or_else(|_| self.arguments.to_string())
    }

    /// The arguments on one line, for a status bar or the audit log.
    pub fn compact(&self) -> String {
        serde_json::to_string(&self.arguments).unwrap_or_else(|_| self.arguments.to_string())
    }
}

/// What an [`Approver`] said.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Answer {
    /// Approved. The string is who or what approved it, for the log.
    Approved(String),
    /// Refused, with who or what refused it.
    Denied(String),
    /// Nobody could be asked: unattended, and no `--yes`.
    Unavailable,
}

impl Answer {
    /// May the tool run?
    pub fn allowed(&self) -> bool {
        matches!(self, Answer::Approved(_))
    }
}

/// What the person at the keyboard chose, from the TUI prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Choice {
    /// Yes, this once.
    Once,
    /// Yes, and stop asking about this tool for the rest of the session.
    Always,
    /// No.
    Never,
}

/// Something that can say yes to a tool call.
#[async_trait]
pub trait Approver: Send + Sync {
    /// Ask about one call. [`Answer::Unavailable`] means nobody is
    /// there to ask; the caller then refuses rather than running
    /// unattended.
    async fn ask(&self, request: &ApprovalRequest) -> Answer;
}

/// Approve everything: approvals are not in play. Pair it with
/// [`ApprovalPolicy::allow_all`] (as [`Approvals::unrestricted`] does)
/// and the agent reports no approval events at all, so a transcript
/// stays quiet.
pub struct Unrestricted;

#[async_trait]
impl Approver for Unrestricted {
    async fn ask(&self, _request: &ApprovalRequest) -> Answer {
        Answer::Approved("no approval policy".to_string())
    }
}

/// Approve everything because a human passed `--yes` on the command
/// line. Scripted runs land here; the audit log still records the
/// approval, so the trail says it was not a person at a prompt.
pub struct PreApproved;

#[async_trait]
impl Approver for PreApproved {
    async fn ask(&self, _request: &ApprovalRequest) -> Answer {
        Answer::Approved("--yes".to_string())
    }
}

/// Nobody can be asked: every tool that needs a yes is refused.
/// `--print` without `--yes`, and unattended company runs, use this.
pub struct Unattended;

#[async_trait]
impl Approver for Unattended {
    async fn ask(&self, _request: &ApprovalRequest) -> Answer {
        Answer::Unavailable
    }
}

/// Both ends of a live approval conversation: the agent's end asks, the
/// TUI's end answers with a key press.
pub struct ApprovalLink {
    /// Handed to the agent loop (usually as an [`Arc`]).
    pub asker: Interactive,
    /// Kept by the UI loop that draws the prompt.
    pub answerer: Answerer,
}

impl Default for ApprovalLink {
    fn default() -> Self {
        Self::new()
    }
}

impl ApprovalLink {
    /// A fresh pair of ends. Give the agent the asker (as an [`Arc`])
    /// and keep the answerer in the loop that draws the prompt.
    pub fn new() -> Self {
        let (requests, request_rx) = tokio::sync::mpsc::unbounded_channel();
        let (answer_tx, answers) = tokio::sync::mpsc::unbounded_channel();
        Self {
            asker: Interactive {
                requests,
                answers: Mutex::new(answers),
                session: Mutex::new(HashSet::new()),
            },
            answerer: Answerer {
                requests: Mutex::new(request_rx),
                answers: answer_tx,
            },
        }
    }
}

/// The agent's end: ask, then wait for the key press.
pub struct Interactive {
    requests: tokio::sync::mpsc::UnboundedSender<ApprovalRequest>,
    answers: Mutex<tokio::sync::mpsc::UnboundedReceiver<Choice>>,
    /// Tools already approved "always" this session.
    session: Mutex<HashSet<String>>,
}

#[async_trait]
impl Approver for Interactive {
    async fn ask(&self, request: &ApprovalRequest) -> Answer {
        {
            let session = self.session.lock().await;
            if session.contains(&request.tool) {
                return Answer::Approved("you, earlier this session".to_string());
            }
        }
        if self.requests.send(request.clone()).is_err() {
            return Answer::Denied("the UI went away".to_string());
        }
        let Some(choice) = self.answers.lock().await.recv().await else {
            return Answer::Denied("the UI went away".to_string());
        };
        match choice {
            Choice::Once => Answer::Approved("you".to_string()),
            Choice::Always => {
                self.session.lock().await.insert(request.tool.clone());
                Answer::Approved("you, always this session".to_string())
            }
            Choice::Never => Answer::Denied("you".to_string()),
        }
    }
}

/// The UI's end: receive the prompt, send the key press back.
pub struct Answerer {
    requests: Mutex<tokio::sync::mpsc::UnboundedReceiver<ApprovalRequest>>,
    answers: tokio::sync::mpsc::UnboundedSender<Choice>,
}

impl Answerer {
    /// The tool call waiting for an answer, if the agent asked one.
    pub async fn pending(&self) -> Option<ApprovalRequest> {
        self.requests.lock().await.recv().await
    }

    /// Answer the pending request. Returns false when the agent is gone.
    pub fn respond(&self, choice: Choice) -> bool {
        self.answers.send(choice).is_ok()
    }
}

/// The policy plus whoever answers it. One of these belongs to every
/// agent; the company runner and the TUI build theirs from the same
/// config block.
#[derive(Clone)]
pub struct Approvals {
    policy: ApprovalPolicy,
    approver: Arc<dyn Approver>,
}

impl Approvals {
    /// A policy with approvals switched off.
    pub fn unrestricted() -> Self {
        Self::with_policy(ApprovalPolicy::allow_all())
    }

    /// A policy pre-approved by `--yes`.
    pub fn pre_approved(policy: ApprovalPolicy) -> Self {
        Self::with_approver(policy, Arc::new(PreApproved))
    }

    /// A policy with nobody to ask: required tools are refused.
    pub fn unattended(policy: ApprovalPolicy) -> Self {
        Self::with_approver(policy, Arc::new(Unattended))
    }

    /// A policy answered by a live TUI prompt.
    pub fn interactive(policy: ApprovalPolicy, approver: Arc<dyn Approver>) -> Self {
        Self::with_approver(policy, approver)
    }

    /// A policy that runs everything, because the embedder says so.
    pub fn with_policy(policy: ApprovalPolicy) -> Self {
        Self::with_approver(policy, Arc::new(Unrestricted))
    }

    pub fn with_approver(policy: ApprovalPolicy, approver: Arc<dyn Approver>) -> Self {
        Self { policy, approver }
    }

    /// The policy this pair enforces.
    pub fn policy(&self) -> &ApprovalPolicy {
        &self.policy
    }

    /// Does this tool need a yes before it runs?
    pub fn requires(&self, tool: &str) -> bool {
        self.policy.requires(tool)
    }

    /// Ask about one call.
    pub async fn ask(&self, request: &ApprovalRequest) -> Answer {
        self.approver.ask(request).await
    }
}

impl std::fmt::Debug for Approvals {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Approvals")
            .field("policy", &self.policy)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn config(auto: &[&str], require: &[&str]) -> ApprovalsConfig {
        ApprovalsConfig {
            auto: auto.iter().map(|name| name.to_string()).collect(),
            require: require.iter().map(|name| name.to_string()).collect(),
        }
    }

    #[test]
    fn defaults_follow_the_roadmap() {
        let policy = ApprovalPolicy::from_config(&ApprovalsConfig::default());
        for tool in AUTO_APPROVED {
            assert_eq!(policy.decide(tool), Decision::Auto, "{tool} should be auto");
        }
        for tool in REQUIRES_APPROVAL {
            assert_eq!(
                policy.decide(tool),
                Decision::Require,
                "{tool} should need approval"
            );
        }
    }

    #[test]
    fn unknown_tools_need_a_yes() {
        // An MCP tool, and one a future pinchy adds: both unlisted.
        let policy = ApprovalPolicy::from_config(&ApprovalsConfig::default());
        assert!(policy.requires("mcp_github_create_issue"));
        assert!(policy.requires("some_new_tool"));
        assert!(!policy.requires("read_file"));
    }

    #[test]
    fn an_explicit_auto_entry_replaces_the_default() {
        let policy = ApprovalPolicy::from_config(&config(&["read_file", "run_command"], &[]));
        assert_eq!(policy.decide("run_command"), Decision::Auto);
        // Not listed any more, so it falls back to "needs a yes".
        assert_eq!(policy.decide("list_dir"), Decision::Require);
    }

    #[test]
    fn require_beats_auto() {
        let policy = ApprovalPolicy::from_config(&config(&["write_file"], &["write_file"]));
        assert_eq!(policy.decide("write_file"), Decision::Require);
    }

    #[test]
    fn a_trailing_star_matches_by_prefix() {
        let policy = ApprovalPolicy::from_config(&config(&["mcp_*"], &[]));
        assert_eq!(policy.decide("mcp_github_create_issue"), Decision::Auto);
        assert_eq!(policy.decide("mcp_anything"), Decision::Auto);
        // A pattern reaches only what it covers.
        assert_eq!(policy.decide("write_file"), Decision::Require);
        assert_eq!(policy.decide("read_file"), Decision::Require);

        // A prefix is a prefix: any separator, as long as it matches.
        let slashed = ApprovalPolicy::from_config(&config(&["mcp:*"], &[]));
        assert_eq!(slashed.decide("mcp:github"), Decision::Auto);
        assert_eq!(slashed.decide("mcp_github"), Decision::Require);
    }

    #[test]
    fn a_lone_star_covers_everything() {
        let policy = ApprovalPolicy::from_config(&config(&["*"], &[]));
        assert!(!policy.requires("write_file"));
        assert!(!policy.requires("mcp_anything"));
        assert_eq!(
            ApprovalPolicy::allow_all().decide("run_command"),
            Decision::Auto
        );
    }

    #[test]
    fn policy_lists_are_readable() {
        let policy = ApprovalPolicy::from_config(&ApprovalsConfig::default());
        let auto: Vec<&str> = policy.auto().iter().map(String::as_str).collect();
        let require: Vec<&str> = policy.require().iter().map(String::as_str).collect();
        assert_eq!(auto, AUTO_APPROVED);
        assert_eq!(require, REQUIRES_APPROVAL);
    }

    #[test]
    fn requests_print_both_ways() {
        let request = ApprovalRequest::new("write_file", json!({"path": "a.txt", "content": "hi"}));
        assert_eq!(request.compact(), "{\"content\":\"hi\",\"path\":\"a.txt\"}");
        assert!(request.pretty().contains("\n"), "pretty form is multi-line");
    }

    #[tokio::test]
    async fn unattended_refuses_and_pre_approved_allows() {
        let request = ApprovalRequest::new("write_file", json!({"path": "a.txt"}));
        let policy = || ApprovalPolicy::from_config(&ApprovalsConfig::default());

        let unattended = Approvals::unattended(policy());
        assert_eq!(unattended.ask(&request).await, Answer::Unavailable);
        assert!(!unattended.ask(&request).await.allowed());

        let pre_approved = Approvals::pre_approved(policy());
        let answer = pre_approved.ask(&request).await;
        assert!(answer.allowed());
        assert_eq!(answer, Answer::Approved("--yes".to_string()));

        let open = Approvals::unrestricted();
        assert!(!open.requires("write_file"));
    }

    #[tokio::test]
    async fn a_session_yes_stops_asking() {
        let link = ApprovalLink::new();
        let approvals = Approvals::interactive(
            ApprovalPolicy::from_config(&ApprovalsConfig::default()),
            Arc::new(link.asker),
        );
        let request = ApprovalRequest::new("write_file", json!({"path": "a.txt"}));

        let answerer = link.answerer;
        let pending = tokio::spawn(async move {
            let seen = answerer.pending().await.expect("a request arrives");
            answerer.respond(Choice::Always);
            seen
        });
        let first = approvals.ask(&request).await;
        assert_eq!(
            first,
            Answer::Approved("you, always this session".to_string())
        );
        assert_eq!(pending.await.unwrap(), request);

        // Second time: no prompt, already approved for the session.
        assert_eq!(
            approvals.ask(&request).await,
            Answer::Approved("you, earlier this session".to_string())
        );
    }

    #[tokio::test]
    async fn the_prompt_denies_too() {
        let link = ApprovalLink::new();
        let approvals = Approvals::interactive(
            ApprovalPolicy::from_config(&ApprovalsConfig::default()),
            Arc::new(link.asker),
        );
        let answerer = link.answerer;
        let asker = tokio::spawn(async move {
            approvals
                .ask(&ApprovalRequest::new(
                    "run_command",
                    json!({"command": "ls"}),
                ))
                .await
        });
        let seen = answerer.pending().await.expect("a request arrives");
        assert_eq!(seen.tool, "run_command");
        assert!(answerer.respond(Choice::Never));
        assert_eq!(asker.await.unwrap(), Answer::Denied("you".to_string()));
    }

    #[tokio::test]
    async fn a_prompt_with_no_ui_is_unavailable() {
        let link = ApprovalLink::new();
        let approvals = Approvals::interactive(
            ApprovalPolicy::from_config(&ApprovalsConfig::default()),
            Arc::new(link.asker),
        );
        drop(link.answerer);
        let answer = approvals
            .ask(&ApprovalRequest::new("write_file", json!({})))
            .await;
        assert_eq!(answer, Answer::Denied("the UI went away".to_string()));
    }

    #[tokio::test]
    async fn the_gate_is_the_policy_not_the_prompt() {
        let link = ApprovalLink::new();
        let approvals = Approvals::interactive(
            ApprovalPolicy::from_config(&ApprovalsConfig::default()),
            Arc::new(link.asker),
        );
        // With nobody to answer, an auto tool must still be fine: the
        // agent only asks when the policy says so.
        drop(link.answerer);
        assert!(!approvals.requires("read_file"));
        assert!(!approvals.requires("fetch_url"));
        assert!(approvals.requires("write_file"));
        assert!(approvals.requires("run_command"));
    }
}
