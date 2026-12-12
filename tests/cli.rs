//! End-to-end-ish tests over the public library surface: the tools a
//! model would call, and the config they run under.

use pinchy::agent::Agent;
use pinchy::approvals::{ApprovalPolicy, Approvals};
use pinchy::config::{ApprovalsConfig, Config};
use pinchy::llm::testing::{answer, tool_call, ScriptedClient};
use pinchy::llm::Backends;
use pinchy::tools::ToolRegistry;
use serde_json::json;

fn registry() -> ToolRegistry {
    ToolRegistry::from_config(&Config::default())
}

#[test]
fn default_registry_has_the_documented_tools() {
    assert_eq!(
        registry().names(),
        ["fetch_url", "list_dir", "read_file", "write_file"].map(String::from),
        "shell stays out of the default registry"
    );
}

#[test]
fn schemas_are_well_formed_for_the_model() {
    for schema in registry().schemas() {
        assert_eq!(schema["type"], json!("function"));
        let function = &schema["function"];
        for field in ["name", "description", "parameters"] {
            assert!(function.get(field).is_some(), "schema missing {field}");
        }
        assert_eq!(function["parameters"]["type"], json!("object"));
    }
}

#[tokio::test]
async fn execute_reads_a_real_file() {
    let dir = std::env::temp_dir().join("pinchy-cli-test");
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("note.txt");
    std::fs::write(&file, "integration works").unwrap();

    let output = registry()
        .execute("read_file", json!({"path": file.to_string_lossy()}))
        .await
        .unwrap();
    assert_eq!(output, "integration works");

    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn execute_writes_and_lists() {
    let dir = std::env::temp_dir().join("pinchy-cli-test-write");
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("hello.txt");

    registry()
        .execute(
            "write_file",
            json!({"path": file.to_string_lossy(), "content": "made by a test"}),
        )
        .await
        .unwrap();
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "made by a test");

    let listing = registry()
        .execute("list_dir", json!({"path": dir.to_string_lossy()}))
        .await
        .unwrap();
    assert_eq!(listing, "hello.txt");

    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn unknown_tool_fails_loudly() {
    let error = registry()
        .execute("rm_rf_everything", json!({}))
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("not available"), "{error}");
}

#[tokio::test]
async fn bad_arguments_fail_loudly() {
    let error = registry()
        .execute("read_file", json!({"file": "Cargo.toml"}))
        .await
        .unwrap_err();
    // `{:#}` prints the whole anyhow chain, causes included.
    let message = format!("{error:#}");
    assert!(message.contains("path"), "{message}");
}

#[tokio::test]
async fn parent_dirs_collapse_instead_of_escaping() {
    // `..` is normalized lexically: the resolved path is absolute, never
    // contains `..`, and stays under the process working directory for
    // reasonable inputs. (Path containment is roadmap; see README.)
    let dir = std::env::temp_dir().join("pinchy-cli-test-parents");
    std::fs::create_dir_all(&dir).unwrap();
    let nested = dir.join("a/b/c");
    std::fs::create_dir_all(&nested).unwrap();
    std::fs::write(dir.join("target.txt"), "found me").unwrap();

    let output = registry()
        .execute(
            "read_file",
            json!({"path": nested.join("../../../target.txt").to_string_lossy()}),
        )
        .await
        .unwrap();
    assert_eq!(output, "found me");

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn the_approvals_block_decides_per_tool() {
    let config = Config::from_toml(
        r#"
        [approvals]
        auto = ["read_file", "mcp_*"]
        require = ["write_file"]
        "#,
    )
    .unwrap();
    let policy = ApprovalPolicy::from_config(&config.approvals);

    assert!(!policy.requires("read_file"));
    // A pattern covers every tool with that prefix: MCP tools included.
    assert!(!policy.requires("mcp_github_create_issue"));
    assert!(policy.requires("write_file"));
    // Anything in neither list needs a yes — that is what keeps a tool
    // pinchy does not know yet, or one from an MCP server, gated.
    assert!(policy.requires("run_command"));
    assert!(policy.requires("some_future_tool"));
}

#[tokio::test]
async fn a_required_tool_is_refused_when_nobody_can_ask() {
    let dir = std::env::temp_dir().join("pinchy-cli-approvals-refused");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let target = dir.join("note.txt");

    let mut backends = Backends::empty();
    backends
        .insert(
            "test",
            ScriptedClient::new(vec![
                tool_call(
                    "write_file",
                    json!({"path": target.to_string_lossy(), "content": "must not appear"}),
                ),
                answer("I could not write the file."),
            ])
            .shared(),
        )
        .unwrap();

    let mut agent = Agent::new(backends, "test", "test-model", registry(), "be careful", 4)
        .with_approvals(Approvals::unattended(ApprovalPolicy::from_config(
            &ApprovalsConfig::default(),
        )));

    let reply = agent.run("write a note", |_| {}).await.unwrap();
    assert_eq!(reply, "I could not write the file.");
    assert!(!target.exists(), "a refused tool must not have run");

    // The refusal is what the model sees, so the conversation records it
    // instead of pretending the tool succeeded.
    let tool_message = agent
        .messages()
        .iter()
        .find(|message| message.tool_name.as_deref() == Some("write_file"))
        .expect("the tool call is answered");
    assert!(
        tool_message.content.contains("needs approval"),
        "{}",
        tool_message.content
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn pre_approval_runs_the_same_tool() {
    let dir = std::env::temp_dir().join("pinchy-cli-approvals-yes");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let target = dir.join("note.txt");

    let mut backends = Backends::empty();
    backends
        .insert(
            "test",
            ScriptedClient::new(vec![
                tool_call(
                    "write_file",
                    json!({"path": target.to_string_lossy(), "content": "written with --yes"}),
                ),
                answer("written"),
            ])
            .shared(),
        )
        .unwrap();

    let mut agent = Agent::new(backends, "test", "test-model", registry(), "be careful", 4)
        .with_approvals(Approvals::pre_approved(ApprovalPolicy::from_config(
            &ApprovalsConfig::default(),
        )));

    agent.run("write a note", |_| {}).await.unwrap();
    assert_eq!(
        std::fs::read_to_string(&target).unwrap(),
        "written with --yes"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
