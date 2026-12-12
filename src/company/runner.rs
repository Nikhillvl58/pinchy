//! Admission control and dispatch: paperclip's scheduler, in-process.
//!
//! A run is admitted only when the assignee is ready, the task can move,
//! and both the agent's and the company's monthly token budgets have
//! headroom. Admitted work runs through the real agent loop, then its
//! outcome, tokens and a summary are folded back onto the task.
//!
//! The company sits behind a mutex so the agent-facing tools in
//! [`super::tools`] can read and write the same live state mid-run.

use super::ops;
use super::{now_stamp, AgentEvent, Company, RunRecord, Task, TaskState};
use crate::agent::Agent;
use crate::llm::Backends;
use crate::tools::ToolRegistry;
use anyhow::{Context, Result};
use std::sync::Arc;
use tokio::sync::Mutex;

/// A shared company handle.
pub type SharedCompany = Arc<Mutex<Company>>;

/// Why a run was refused, for the board.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Denial {
    NoAssignee,
    AgentNotReady(String),
    TaskNotDispatchable(String),
    AgentBudget,
    CompanyBudget,
}

impl std::fmt::Display for Denial {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Denial::NoAssignee => write!(formatter, "task has no assignee"),
            Denial::AgentNotReady(state) => write!(formatter, "agent is `{state}`"),
            Denial::TaskNotDispatchable(state) => write!(formatter, "task is `{state}`"),
            Denial::AgentBudget => write!(formatter, "agent is over its monthly budget"),
            Denial::CompanyBudget => write!(formatter, "company is over its monthly budget"),
        }
    }
}

/// Check whether a task may be dispatched right now.
pub fn admission(company: &Company, task: &Task) -> Result<(), Denial> {
    let Some(assignee) = task.assignee.as_deref() else {
        return Err(Denial::NoAssignee);
    };
    let agent = company
        .doc
        .agents
        .iter()
        .find(|agent| agent.id == assignee)
        .ok_or_else(|| Denial::AgentNotReady("missing".to_string()))?;
    if !agent.state.is_ready() {
        return Err(Denial::AgentNotReady(agent.state.label().to_string()));
    }
    if !task.state.is_dispatchable() {
        return Err(Denial::TaskNotDispatchable(task.state.label().to_string()));
    }
    if agent.remaining_tokens() == Some(0) {
        return Err(Denial::AgentBudget);
    }
    if let Some(budget) = company.doc.budget_tokens {
        if company.doc.spend_tokens >= budget {
            return Err(Denial::CompanyBudget);
        }
    }
    Ok(())
}

/// Pick the next dispatchable task: oldest first, skipping anything
/// admission refuses.
pub fn next_dispatchable(company: &Company) -> Option<String> {
    let mut candidates: Vec<&Task> = company
        .doc
        .tasks
        .iter()
        .filter(|task| admission(company, task).is_ok())
        .collect();
    candidates.sort_by(|a, b| a.created_at.cmp(&b.created_at));
    candidates.first().map(|task| task.id.clone())
}

/// The prompt an agent works from for one task: the brief, then every
/// comment in order, then the standing instruction.
pub fn task_prompt(company: &Company, task: &Task) -> String {
    let mut prompt = format!("# {}\n\n{}", task.title, task.brief);
    if !task.comments.is_empty() {
        prompt.push_str("\n\n## Comments\n");
        for comment in &task.comments {
            prompt.push_str(&format!(
                "- {} ({}): {}\n",
                comment.author, comment.at, comment.body
            ));
        }
    }
    prompt.push_str(
        "\n\nWork the task with the tools you have. Finish with a short plain-text \
         summary of what you did and what remains.",
    );
    let _ = company;
    prompt
}

/// Run one task through its assigned agent, recording the outcome.
/// This is the heartbeat; [`dispatch_next`] picks the task for you.
pub async fn run_task(
    company: &SharedCompany,
    task_id: &str,
    backends: &Backends,
    on_event: &mut (dyn FnMut(AgentEvent) + Send),
) -> Result<RunRecord> {
    {
        let mut guard = company.lock().await;
        guard.roll_month_if_needed();
        let task = guard.task(task_id)?;
        admission(&guard, task)
            .map_err(|denial| anyhow::anyhow!("run refused: {denial}"))
            .with_context(|| format!("dispatching {task_id}"))?;
    }

    // Snapshot what the loop needs, then release the lock: the agent's
    // own tools re-lock the company while it works.
    let (agent_id, provider, model, persona, prompt, policy, budget) = {
        let mut guard = company.lock().await;
        let assignee = {
            let task = guard.task_mut(task_id)?;
            task.state = TaskState::InProgress;
            task.updated_at = now_stamp();
            task.assignee
                .clone()
                .context("admission guarantees an assignee")?
        };
        let agent = guard.agent(&assignee)?.clone();
        let prompt = {
            let task = guard.task(task_id)?;
            task_prompt(&guard, task)
        };
        (
            assignee,
            agent.provider().to_string(),
            agent.model().to_string(),
            agent.persona,
            prompt,
            agent.tools,
            agent.budget_tokens,
        )
    };

    let run_id = {
        let mut guard = company.lock().await;
        let id = format!("R-{}", guard.doc.next_run);
        guard.doc.next_run += 1;
        id
    };
    let started_at = now_stamp();
    {
        let guard = company.lock().await;
        guard.audit(
            "run_dispatched",
            &agent_id,
            &format!("{run_id} started on {task_id}"),
        );
    }

    let mut registry = ToolRegistry::company_tools(Arc::clone(company), &agent_id, budget);
    for tool in ToolRegistry::builtins_for(&policy) {
        registry.register(tool);
    }
    let mut agent = Agent::new(
        backends.clone(),
        &provider,
        &model,
        registry,
        persona,
        12, // enough round trips for real work
    );

    let outcome = agent.run(prompt, &mut *on_event).await;
    let finished_at = now_stamp();
    let usage = agent.usage();
    let tokens = u64::from(usage.total());

    let (ok, summary, error) = match &outcome {
        Ok(answer) => (true, summarize(answer), None),
        Err(err) => (false, String::new(), Some(err.to_string())),
    };

    let record = RunRecord {
        run_id: run_id.clone(),
        agent: agent_id.clone(),
        started_at,
        finished_at,
        ok,
        prompt_tokens: usage.prompt_tokens,
        completion_tokens: usage.completion_tokens,
        summary,
        error,
    };

    {
        let mut guard = company.lock().await;
        ops::charge_agent(&mut guard, &agent_id, tokens)?;
        ops::record_run(&mut guard, task_id, record.clone(), tokens)?;
        let kind = if ok { "run_finished" } else { "run_failed" };
        let detail = if ok {
            format!("{run_id} done on {task_id} ({tokens} tokens)")
        } else {
            format!(
                "{run_id} failed on {task_id}: {}",
                record.error.clone().unwrap_or_default()
            )
        };
        guard.audit(kind, &agent_id, &detail);
        guard.save()?;
    }

    on_event(AgentEvent::Done {
        content: record.summary.clone(),
        usage,
    });

    match outcome {
        Ok(_) => Ok(record),
        Err(err) => Err(err),
    }
}

/// Dispatch the next due task, if any.
pub async fn dispatch_next(
    company: &SharedCompany,
    backends: &Backends,
    on_event: &mut (dyn FnMut(AgentEvent) + Send),
) -> Result<Option<RunRecord>> {
    let task_id = { company.lock().await.next_dispatchable_id() };
    let Some(task_id) = task_id else {
        return Ok(None);
    };
    run_task(company, &task_id, backends, on_event)
        .await
        .map(Some)
}

/// First lines of an answer, for the run record.
fn summarize(answer: &str) -> String {
    let collapsed = answer.split_whitespace().collect::<Vec<_>>().join(" ");
    let boundary = collapsed
        .char_indices()
        .map(|(index, _)| index)
        .take_while(|index| *index <= 280)
        .last()
        .unwrap_or(0);
    if collapsed.len() > boundary {
        format!("{}…", &collapsed[..boundary])
    } else {
        collapsed
    }
}

/// Whether an agent may work at all right now (for the board's "why not").
pub fn readiness(company: &Company, agent_id: &str) -> String {
    match company.agent(agent_id) {
        Ok(agent) => {
            if agent.state != super::AgentState::Ready {
                format!("`{}`", agent.state.label())
            } else if let Some(remaining) = agent.remaining_tokens() {
                if remaining == 0 {
                    "over budget".to_string()
                } else {
                    format!("ready, {remaining} tokens left")
                }
            } else {
                "ready".to_string()
            }
        }
        Err(err) => err.to_string(),
    }
}
