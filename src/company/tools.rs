//! Tools that let agents coordinate: paperclip's agents can list, create,
//! comment on and finish tasks. These operate on the live company state
//! through the shared mutex, so work decomposed by one agent is visible
//! to the board and to every other agent immediately.

use super::runner::SharedCompany;
use crate::tools::Tool;
use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::borrow::Cow;

/// The company tools one agent may use. Every tool is scoped to
/// `agent_id`: an agent sees the whole board but may only mutate its own
/// tasks and ones it creates.
pub struct CompanyTools;

impl CompanyTools {
    /// The tools this agent may call, as registry-ready boxes.
    pub fn registry(
        company: SharedCompany,
        agent_id: &str,
        budget_tokens: Option<u64>,
    ) -> Vec<Box<dyn Tool>> {
        vec![
            Box::new(ListTasksTool {
                company: company.clone(),
                agent_id: agent_id.to_string(),
            }),
            Box::new(CreateTaskTool {
                company: company.clone(),
                agent_id: agent_id.to_string(),
            }),
            Box::new(CommentTaskTool {
                company: company.clone(),
                agent_id: agent_id.to_string(),
            }),
            Box::new(FinishTaskTool {
                company,
                agent_id: agent_id.to_string(),
            }),
            Box::new(CheckBudgetTool {
                agent_id: agent_id.to_string(),
                budget_tokens,
            }),
        ]
    }
}

/// List tasks: the agent's own first, then the rest of the board.
pub struct ListTasksTool {
    company: SharedCompany,
    agent_id: String,
}

#[async_trait]
impl Tool for ListTasksTool {
    fn name(&self) -> Cow<'_, str> {
        Cow::Borrowed("list_tasks")
    }

    fn description(&self) -> Cow<'_, str> {
        Cow::Borrowed(
            "List the company's tasks (id, state, assignee, title). Your own tasks come first.",
        )
    }

    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {}})
    }

    async fn call(&self, _arguments: Value) -> Result<String> {
        let company = self.company.lock().await;
        let mut mine = Vec::new();
        let mut others = Vec::new();
        for task in &company.doc.tasks {
            let line = format!(
                "{} [{}] {} — {}",
                task.id,
                task.state.label(),
                task.assignee.clone().unwrap_or_else(|| "unassigned".into()),
                task.title
            );
            if task.assignee.as_deref() == Some(self.agent_id.as_str()) {
                mine.push(line);
            } else {
                others.push(line);
            }
        }
        mine.sort();
        others.sort();
        let mut lines = mine;
        lines.extend(others);
        if lines.is_empty() {
            return Ok("no tasks yet".to_string());
        }
        Ok(lines.join("\n"))
    }
}

/// Create a task, optionally for a teammate. Paperclip agents decompose
/// work this way instead of trying to do everything alone.
pub struct CreateTaskTool {
    company: SharedCompany,
    agent_id: String,
}

#[async_trait]
impl Tool for CreateTaskTool {
    fn name(&self) -> Cow<'_, str> {
        Cow::Borrowed("create_task")
    }

    fn description(&self) -> Cow<'_, str> {
        Cow::Borrowed("Create a task for yourself or a teammate. Returns the new task id.")
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "brief": {"type": "string"},
                "assignee": {
                    "type": "string",
                    "description": "Agent id to assign to; defaults to you."
                }
            },
            "required": ["title", "brief"]
        })
    }

    async fn call(&self, arguments: Value) -> Result<String> {
        let title = arguments
            .get("title")
            .and_then(Value::as_str)
            .context("missing string argument `title`")?;
        let brief = arguments
            .get("brief")
            .and_then(Value::as_str)
            .context("missing string argument `brief`")?;
        let assignee = match arguments.get("assignee").and_then(Value::as_str) {
            Some(agent) if !agent.is_empty() => agent,
            _ => &self.agent_id,
        };
        let mut company = self.company.lock().await;
        let id = super::ops::create_task(&mut company, title, brief, Some(assignee))?;
        company.audit("task_created", &self.agent_id, &format!("{id}: {title}"));
        let _ = company.save();
        Ok(format!("created {id}"))
    }
}

/// Comment on a task. Comments ride along into the assignee's next run.
pub struct CommentTaskTool {
    company: SharedCompany,
    agent_id: String,
}

#[async_trait]
impl Tool for CommentTaskTool {
    fn name(&self) -> Cow<'_, str> {
        Cow::Borrowed("comment_task")
    }

    fn description(&self) -> Cow<'_, str> {
        Cow::Borrowed("Add a comment to a task. Your next run on it sees every comment.")
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Task id, e.g. T-1"},
                "body": {"type": "string"}
            },
            "required": ["task", "body"]
        })
    }

    async fn call(&self, arguments: Value) -> Result<String> {
        let task = arguments
            .get("task")
            .and_then(Value::as_str)
            .context("missing string argument `task`")?;
        let body = arguments
            .get("body")
            .and_then(Value::as_str)
            .context("missing string argument `body`")?;
        let mut company = self.company.lock().await;
        super::ops::comment(&mut company, task, &self.agent_id, body)?;
        Ok(format!("commented on {task}"))
    }
}

/// Mark a task done with a closing note. Used when the agent's work is
/// complete but a human should see the wrap-up.
pub struct FinishTaskTool {
    company: SharedCompany,
    agent_id: String,
}

#[async_trait]
impl Tool for FinishTaskTool {
    fn name(&self) -> Cow<'_, str> {
        Cow::Borrowed("finish_task")
    }

    fn description(&self) -> Cow<'_, str> {
        Cow::Borrowed("Mark one of your tasks done and leave a closing summary.")
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Task id, e.g. T-1"},
                "summary": {"type": "string"}
            },
            "required": ["task", "summary"]
        })
    }

    async fn call(&self, arguments: Value) -> Result<String> {
        let task = arguments
            .get("task")
            .and_then(Value::as_str)
            .context("missing string argument `task`")?;
        let summary = arguments
            .get("summary")
            .and_then(Value::as_str)
            .context("missing string argument `summary`")?;
        let mut company = self.company.lock().await;
        let task_ref = company.task(task)?;
        if task_ref.assignee.as_deref() != Some(self.agent_id.as_str()) {
            anyhow::bail!("task {task} is not assigned to you");
        }
        let id = task_ref.id.clone();
        super::ops::comment(&mut company, &id, &self.agent_id, summary)?;
        let task = company.task_mut(&id)?;
        task.state = super::TaskState::Done;
        task.updated_at = super::now_stamp();
        company.audit("task_finished", &self.agent_id, &format!("{id}: {summary}"));
        company.save()?;
        Ok(format!("finished {id}"))
    }
}

/// This agent's budget position, so it can decide whether to delegate.
pub struct CheckBudgetTool {
    agent_id: String,
    budget_tokens: Option<u64>,
}

#[async_trait]
impl Tool for CheckBudgetTool {
    fn name(&self) -> Cow<'_, str> {
        Cow::Borrowed("check_budget")
    }

    fn description(&self) -> Cow<'_, str> {
        Cow::Borrowed("Your monthly token budget and how much is left, so you can plan delegation.")
    }

    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {}})
    }

    async fn call(&self, _arguments: Value) -> Result<String> {
        match self.budget_tokens {
            Some(budget) => Ok(format!(
                "agent `{}` has a {budget} token monthly budget",
                self.agent_id
            )),
            None => Ok(format!("agent `{}` has no budget cap", self.agent_id)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::Backends;
    use std::sync::Arc;
    use tokio::sync::Mutex;

    async fn company_with_agent() -> SharedCompany {
        static COUNTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let unique = COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("pinchy-company-tools-test-{unique}"));
        let _ = std::fs::remove_dir_all(&dir);
        let company = super::super::Company::open(&dir, Backends::empty()).unwrap();
        let shared = Arc::new(Mutex::new(company));
        {
            let mut guard = shared.lock().await;
            guard.doc.auto_approve = true;
            super::super::ops::hire(
                &mut guard,
                super::super::Agent {
                    id: "eng".into(),
                    title: "Engineer".into(),
                    persona: "build".into(),
                    target: "ollama:test".into(),
                    tools: Default::default(),
                    reports_to: None,
                    budget_tokens: None,
                    spend_tokens: 0,
                    state: super::super::AgentState::Ready,
                    hired_at: super::super::now_stamp(),
                },
            )
            .unwrap();
        }
        shared
    }

    #[tokio::test]
    async fn create_then_list_tasks() {
        let shared = company_with_agent().await;
        let create = CreateTaskTool {
            company: Arc::clone(&shared),
            agent_id: "eng".into(),
        };
        let created = create
            .call(json!({"title": "write docs", "brief": "document the CLI"}))
            .await
            .unwrap();
        assert!(created.contains("T-1"), "{created}");

        let list = ListTasksTool {
            company: Arc::clone(&shared),
            agent_id: "eng".into(),
        };
        let listed = list.call(json!({})).await.unwrap();
        assert!(listed.contains("T-1"), "{listed}");
        assert!(listed.contains("write docs"), "{listed}");
    }

    #[tokio::test]
    async fn finish_moves_a_task_to_done() {
        let shared = company_with_agent().await;
        {
            let mut guard = shared.lock().await;
            super::super::ops::create_task(&mut guard, "ship it", "do the thing", Some("eng"))
                .unwrap();
        }
        let finish = FinishTaskTool {
            company: Arc::clone(&shared),
            agent_id: "eng".into(),
        };
        finish
            .call(json!({"task": "T-1", "summary": "shipped"}))
            .await
            .unwrap();
        let guard = shared.lock().await;
        assert_eq!(
            guard.task("T-1").unwrap().state,
            super::super::TaskState::Done
        );
    }

    #[tokio::test]
    async fn another_agents_task_cannot_be_finished() {
        let shared = company_with_agent().await;
        {
            let mut guard = shared.lock().await;
            super::super::ops::create_task(&mut guard, "not yours", "…", Some("eng")).unwrap();
        }
        let finish = FinishTaskTool {
            company: Arc::clone(&shared),
            agent_id: "ceo".into(),
        };
        let error = finish
            .call(json!({"task": "T-1", "summary": "nope"}))
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("not assigned to you"), "{error}");
    }
}
