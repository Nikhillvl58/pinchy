//! End-to-end-ish tests over the public library surface: the tools a
//! model would call, and the config they run under.

use pinchy::config::Config;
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
