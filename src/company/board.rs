//! The board: one glance at what's happening, what needs you, and what
//! you can do about it — paperclip's dashboard, rendered as plain text so
//! it works in a terminal, in CI, and piped to a file alike.

use super::{Agent, AgentState, Company, Task, TaskState};

/// Render the whole board.
pub fn render(company: &Company) -> String {
    let mut out = String::new();
    out.push_str(&format!("# {} — company board\n\n", company.doc.name));

    out.push_str(&spend_line(company));

    let pending: Vec<&Agent> = company
        .doc
        .agents
        .iter()
        .filter(|agent| agent.state == AgentState::PendingApproval)
        .collect();
    if !pending.is_empty() {
        out.push_str("\n## Needs your decision\n");
        for agent in pending {
            out.push_str(&format!(
                "  approve hire: {} ({}) — `pinchy approve {id}`\n",
                agent.title,
                agent.target,
                id = agent.id
            ));
        }
    }

    out.push_str("\n## Agents\n");
    if company.doc.agents.is_empty() {
        out.push_str("  (none — `pinchy hire` to add one)\n");
    }
    for agent in &company.doc.agents {
        out.push_str(&format!(
            "  {:<16} {:<14} {:<24} {}\n",
            agent.id,
            agent.state.label(),
            agent.target,
            spend_note(agent)
        ));
    }

    out.push_str("\n## Org chart\n");
    out.push_str(&org_chart(company));

    out.push_str("\n## Tasks\n");
    if company.doc.tasks.is_empty() {
        out.push_str("  (none — `pinchy task new` to add one)\n");
    }
    for task in &company.doc.tasks {
        out.push_str(&task_line(task));
    }

    out
}

/// Company-level budget position.
fn spend_line(company: &Company) -> String {
    match company.doc.budget_tokens {
        Some(budget) => format!(
            "budget: {} / {} tokens this month ({} left)\n",
            company.doc.spend_tokens,
            budget,
            budget.saturating_sub(company.doc.spend_tokens)
        ),
        None => format!(
            "spend: {} tokens this month (no company cap)\n",
            company.doc.spend_tokens
        ),
    }
}

/// Per-agent spend/budget note.
fn spend_note(agent: &Agent) -> String {
    match (agent.budget_tokens, agent.remaining_tokens()) {
        (Some(budget), Some(remaining)) => {
            format!("spend {}, {remaining}/{} left", agent.spend_tokens, budget)
        }
        _ => format!("spend {}", agent.spend_tokens),
    }
}

/// One task line: id, state, assignee, title, and the last run's verdict.
fn task_line(task: &Task) -> String {
    let assignee = task.assignee.clone().unwrap_or_else(|| "unassigned".into());
    let verdict = match task.runs.last() {
        Some(run) => {
            let mark = if run.ok { "ok" } else { "failed" };
            let note = run
                .error
                .clone()
                .filter(|error| !error.is_empty())
                .unwrap_or_else(|| run.summary.clone());
            format!("  last run {mark}: {}", clip(&note, 60))
        }
        None => String::new(),
    };
    format!(
        "  {:<6} {:<11} {:<12} {}{}\n",
        task.id,
        task.state.label(),
        assignee,
        clip(&task.title, 48),
        verdict
    )
}

/// The reporting tree. Agents with no manager hang off the root; cycles
/// (shouldn't happen — `set_manager` guards them) would loop, so depth is
/// capped.
pub fn org_chart(company: &Company) -> String {
    let roots: Vec<&Agent> = company
        .doc
        .agents
        .iter()
        .filter(|agent| {
            agent
                .reports_to
                .as_deref()
                .is_none_or(|manager| !company.doc.agents.iter().any(|other| other.id == manager))
        })
        .collect();
    if roots.is_empty() {
        return "  (no agents)\n".to_string();
    }
    let mut out = String::new();
    for root in roots {
        render_node(company, root, 0, &mut out, &mut Vec::new());
    }
    out
}

fn render_node(
    company: &Company,
    agent: &Agent,
    depth: usize,
    out: &mut String,
    seen: &mut Vec<String>,
) {
    if depth > 8 || seen.contains(&agent.id) {
        return;
    }
    seen.push(agent.id.clone());
    let indent = "  ".repeat(depth + 1);
    out.push_str(&format!(
        "{indent}{} ({}) — {}\n",
        agent.id,
        agent.title,
        agent.state.label()
    ));
    for report in company
        .doc
        .agents
        .iter()
        .filter(|other| other.reports_to.as_deref() == Some(agent.id.as_str()))
    {
        render_node(company, report, depth + 1, out, seen);
    }
}

/// Clip to `limit` characters on a char boundary, with an ellipsis.
fn clip(text: &str, limit: usize) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= limit {
        return collapsed;
    }
    let clipped: String = collapsed.chars().take(limit.saturating_sub(1)).collect();
    format!("{clipped}…")
}

/// The waiting-on-you list: pending approvals and blocked tasks.
pub fn needs_attention(company: &Company) -> Vec<String> {
    let mut items = Vec::new();
    for agent in &company.doc.agents {
        if agent.state == AgentState::PendingApproval {
            items.push(format!(
                "hire {} ({}) is waiting for approval",
                agent.id, agent.title
            ));
        }
    }
    for task in &company.doc.tasks {
        if task.state == TaskState::Blocked {
            items.push(format!("task {} ({}) is blocked", task.id, task.title));
        }
    }
    items
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::company::{now_stamp, ToolPolicy};
    use crate::llm::Backends;

    fn company() -> Company {
        static COUNTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let unique = COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("pinchy-board-test-{unique}"));
        let _ = std::fs::remove_dir_all(&dir);
        Company::open(&dir, Backends::empty()).unwrap()
    }

    fn agent(id: &str, title: &str, reports_to: Option<&str>) -> Agent {
        Agent {
            id: id.into(),
            title: title.into(),
            persona: "p".into(),
            target: "ollama:test".into(),
            tools: ToolPolicy::All,
            reports_to: reports_to.map(str::to_string),
            budget_tokens: None,
            spend_tokens: 0,
            state: AgentState::Ready,
            hired_at: now_stamp(),
        }
    }

    #[test]
    fn board_lists_agents_tasks_and_pending_approvals() {
        let mut company = company();
        let mut pending = agent("cto", "CTO", None);
        pending.state = AgentState::PendingApproval;
        company.doc.agents.push(pending);
        company
            .doc
            .agents
            .push(agent("eng", "Engineer", Some("cto")));
        company.doc.tasks.push(Task {
            id: "T-1".into(),
            title: "write the thing".into(),
            brief: "b".into(),
            assignee: Some("eng".into()),
            state: TaskState::InProgress,
            created_at: now_stamp(),
            updated_at: now_stamp(),
            comments: Vec::new(),
            runs: Vec::new(),
        });
        let rendered = render(&company);
        assert!(rendered.contains("Needs your decision"), "{rendered}");
        assert!(rendered.contains("approve hire: CTO"), "{rendered}");
        assert!(rendered.contains("T-1"), "{rendered}");
        // The org chart shows the reporting line.
        assert!(rendered.contains("cto (CTO)"), "{rendered}");
        assert!(rendered.contains("eng (Engineer)"), "{rendered}");
    }

    #[test]
    fn empty_company_renders_help() {
        let rendered = render(&company());
        assert!(rendered.contains("(none — `pinchy hire`"), "{rendered}");
    }

    #[test]
    fn attention_list_picks_out_pending_and_blocked() {
        let mut company = company();
        let mut agent = agent("eng", "Engineer", None);
        agent.state = AgentState::PendingApproval;
        company.doc.agents.push(agent);
        company.doc.tasks.push(Task {
            id: "T-2".into(),
            title: "blocked thing".into(),
            brief: "b".into(),
            assignee: Some("eng".into()),
            state: TaskState::Blocked,
            created_at: now_stamp(),
            updated_at: now_stamp(),
            comments: Vec::new(),
            runs: Vec::new(),
        });
        let items = needs_attention(&company);
        assert_eq!(items.len(), 2, "{items:?}");
    }

    #[test]
    fn clip_respects_char_boundaries() {
        let clipped = clip("héllo wörld this is a long title", 10);
        assert!(clipped.ends_with('…'));
        assert!(clipped.chars().count() <= 10);
    }
}
