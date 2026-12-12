//! Company operations: hiring and lifecycle transitions, task management,
//! org changes. Everything here is synchronous; [`super::runner`] holds
//! the async model-dispatch paths.

use super::{now_stamp, Agent, AgentState, Comment, Company, RunRecord, Task, TaskState};
use anyhow::{bail, Context, Result};

/// Hire a new agent. Lands in `PendingApproval` unless the company
/// auto-approves.
pub fn hire(company: &mut Company, agent: Agent) -> Result<String> {
    if company.agent(&agent.id).is_ok() {
        bail!("agent `{}` already exists", agent.id);
    }
    if let Some(manager) = &agent.reports_to {
        company
            .agent(manager)
            .with_context(|| format!("manager `{manager}` is not an agent"))?;
    }
    let mut agent = agent;
    if company.doc.auto_approve {
        agent.state = AgentState::Ready;
    } else {
        agent.state = AgentState::PendingApproval;
    }
    if agent.hired_at.is_empty() {
        agent.hired_at = now_stamp();
    }
    let id = agent.id.clone();
    company.doc.agents.push(agent);
    let kind = if company.doc.auto_approve {
        "hired"
    } else {
        "hire_requested"
    };
    company.audit(kind, &id, &format!("hired as `{id}`"));
    company.save()?;
    Ok(id)
}

/// The board approves a pending hire.
pub fn approve_hire(company: &mut Company, id: &str) -> Result<()> {
    let agent = company.agent_mut(id)?;
    match agent.state {
        AgentState::PendingApproval => {
            agent.state = AgentState::Ready;
        }
        other => bail!("agent `{id}` is `{}`, not pending approval", other.label()),
    }
    let id = id.to_string();
    company.audit("hire_approved", &id, "board approved the hire");
    company.save()
}

/// The board rejects a pending hire.
pub fn reject_hire(company: &mut Company, id: &str) -> Result<()> {
    let agent = company.agent_mut(id)?;
    match agent.state {
        AgentState::PendingApproval => {
            agent.state = AgentState::Rejected;
        }
        other => bail!("agent `{id}` is `{}`, not pending approval", other.label()),
    }
    let id = id.to_string();
    company.audit("hire_rejected", &id, "board rejected the hire");
    company.save()
}

/// Pause a ready agent.
pub fn pause(company: &mut Company, id: &str) -> Result<()> {
    let agent = company.agent_mut(id)?;
    match agent.state {
        AgentState::Ready => agent.state = AgentState::Paused,
        other => bail!("agent `{id}` is `{}`, not running", other.label()),
    }
    let id = id.to_string();
    company.audit("paused", &id, "paused by the board");
    company.save()
}

/// Resume a paused agent.
pub fn resume(company: &mut Company, id: &str) -> Result<()> {
    let agent = company.agent_mut(id)?;
    match agent.state {
        AgentState::Paused => agent.state = AgentState::Ready,
        other => bail!("agent `{id}` is `{}`, not paused", other.label()),
    }
    let id = id.to_string();
    company.audit("resumed", &id, "resumed by the board");
    company.save()
}

/// Terminate an agent: no new work, removed from the roster.
pub fn terminate(company: &mut Company, id: &str) -> Result<()> {
    {
        let agent = company.agent_mut(id)?;
        if agent.state == AgentState::Terminated {
            bail!("agent `{id}` is already terminated");
        }
        agent.state = AgentState::Terminated;
    }
    company.doc.agents.retain(|agent| agent.id != id);
    company.audit("terminated", id, "terminated and removed");
    company.save()
}

/// Change who an agent reports to (org chart).
pub fn set_manager(company: &mut Company, id: &str, manager: Option<&str>) -> Result<()> {
    if id == manager.unwrap_or("") {
        bail!("an agent cannot report to itself");
    }
    if let Some(manager) = manager {
        company
            .agent(manager)
            .with_context(|| format!("manager `{manager}` is not an agent"))?;
    }
    let agent = company.agent_mut(id)?;
    agent.reports_to = manager.map(str::to_string);
    let detail = manager.map_or("reports to nobody".to_string(), |m| {
        format!("reports to {m}")
    });
    company.audit("org_changed", id, &detail);
    company.save()
}

/// Create a task, optionally assigning it.
pub fn create_task(
    company: &mut Company,
    title: &str,
    brief: &str,
    assignee: Option<&str>,
) -> Result<String> {
    let id = format!("T-{}", company.doc.next_task);
    company.doc.next_task += 1;
    let state = if assignee.is_some() {
        TaskState::Assigned
    } else {
        TaskState::Backlog
    };
    if let Some(assignee) = assignee {
        let agent = company.agent(assignee)?;
        if !agent.state.is_ready() {
            bail!(
                "agent `{assignee}` is `{}`; bring it ready first",
                agent.state.label()
            );
        }
    }
    let now = now_stamp();
    company.doc.tasks.push(Task {
        id: id.clone(),
        title: title.to_string(),
        brief: brief.to_string(),
        assignee: assignee.map(str::to_string),
        state,
        created_at: now.clone(),
        updated_at: now,
        comments: Vec::new(),
        runs: Vec::new(),
    });
    let detail = assignee.map_or("unassigned".to_string(), |a| format!("assigned to {a}"));
    company.audit(
        "task_created",
        "board",
        &format!("{id} ({detail}): {title}"),
    );
    company.save()?;
    Ok(id)
}

/// Assign (or unassign) a task.
pub fn assign(company: &mut Company, task_id: &str, assignee: Option<&str>) -> Result<()> {
    if let Some(assignee) = assignee {
        let agent = company.agent(assignee)?;
        if !agent.state.is_ready() {
            bail!(
                "agent `{assignee}` is `{}`; bring it ready first",
                agent.state.label()
            );
        }
    }
    let task = company.task_mut(task_id)?;
    task.assignee = assignee.map(str::to_string);
    if task.state == TaskState::Backlog && assignee.is_some() {
        task.state = TaskState::Assigned;
    }
    task.updated_at = now_stamp();
    let id = task.id.clone();
    let detail = assignee.map_or("unassigned".to_string(), |a| format!("assigned to {a}"));
    company.audit("task_assigned", "board", &format!("{id} {detail}"));
    company.save()
}

/// Comment on a task. Comments ride along into the next run's brief.
pub fn comment(company: &mut Company, task_id: &str, author: &str, body: &str) -> Result<()> {
    let task = company.task_mut(task_id)?;
    task.comments.push(Comment {
        author: author.to_string(),
        at: now_stamp(),
        body: body.to_string(),
    });
    task.updated_at = now_stamp();
    let id = task.id.clone();
    company.audit("task_commented", author, &format!("{id}: {body}"));
    company.save()
}

/// Attach a finished run record to a task and fold its state.
pub(crate) fn record_run(
    company: &mut Company,
    task_id: &str,
    record: RunRecord,
    tokens: u64,
) -> Result<()> {
    let bound = company.max_run_history;
    let task = company.task_mut(task_id)?;
    task.runs.push(record);
    task.state = if task.runs.last().is_some_and(|run| run.ok) {
        TaskState::Done
    } else {
        TaskState::Blocked
    };
    task.updated_at = now_stamp();
    super::trim_history(task, bound);
    company.roll_month_if_needed();
    company.doc.spend_tokens += tokens;
    Ok(())
}

/// Charge an agent's monthly spend (batched per run).
pub(crate) fn charge_agent(company: &mut Company, agent_id: &str, tokens: u64) -> Result<()> {
    company.roll_month_if_needed();
    let agent = company.agent_mut(agent_id)?;
    agent.spend_tokens += tokens;
    Ok(())
}
