//! Filesystem tools: read, write, list.

use super::{path_arg, Tool};
use anyhow::{Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::borrow::Cow;
use std::path::Path;

/// How much of a file to hand back to the model.
const MAX_READ_BYTES: usize = 12_000;

/// Read a UTF-8 text file, truncated with a note when it is large.
pub struct ReadFileTool;

#[async_trait]
impl Tool for ReadFileTool {
    fn name(&self) -> Cow<'_, str> {
        Cow::Borrowed("read_file")
    }

    fn description(&self) -> Cow<'_, str> {
        Cow::Borrowed("Read a text file from the working directory. Large files are truncated.")
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file, relative to the working directory."
                }
            },
            "required": ["path"]
        })
    }

    async fn call(&self, arguments: Value) -> Result<String> {
        let path = path_arg(&arguments, "path")?;
        let bytes = tokio::fs::read(&path)
            .await
            .with_context(|| format!("reading {}", path.display()))?;
        let mut text = String::from_utf8_lossy(&bytes).into_owned();
        if text.len() > MAX_READ_BYTES {
            text.truncate(MAX_READ_BYTES);
            text.push_str("\n… [truncated]");
        }
        Ok(text)
    }
}

/// Write (or create) a text file, making parent directories as needed.
pub struct WriteFileTool;

#[async_trait]
impl Tool for WriteFileTool {
    fn name(&self) -> Cow<'_, str> {
        Cow::Borrowed("write_file")
    }

    fn description(&self) -> Cow<'_, str> {
        Cow::Borrowed("Write a text file, creating parent directories. Overwrites existing files.")
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file, relative to the working directory."
                },
                "content": {
                    "type": "string",
                    "description": "Full new contents of the file."
                }
            },
            "required": ["path", "content"]
        })
    }

    async fn call(&self, arguments: Value) -> Result<String> {
        let path = path_arg(&arguments, "path")?;
        let content = arguments
            .get("content")
            .and_then(Value::as_str)
            .context("missing string argument `content`")?
            .to_string();
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .with_context(|| format!("creating directory {}", parent.display()))?;
        }
        // One-shot write: create, write and close in one call, so the
        // bytes are on disk before we report success.
        tokio::fs::write(&path, content.as_bytes())
            .await
            .with_context(|| format!("writing {}", path.display()))?;
        Ok(format!(
            "wrote {} bytes to {}",
            content.len(),
            path.display()
        ))
    }
}

/// List a directory's entries, marking directories with a trailing slash.
pub struct ListDirTool;

#[async_trait]
impl Tool for ListDirTool {
    fn name(&self) -> Cow<'_, str> {
        Cow::Borrowed("list_dir")
    }

    fn description(&self) -> Cow<'_, str> {
        Cow::Borrowed("List the entries of a directory. Use read_file to see file contents.")
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Directory to list, relative to the working directory. Defaults to the root of it.",
                    "default": "."
                }
            },
            "required": []
        })
    }

    async fn call(&self, arguments: Value) -> Result<String> {
        let raw = arguments
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or(".")
            .to_string();
        let path = Path::new(&raw);
        let mut entries = tokio::fs::read_dir(path)
            .await
            .with_context(|| format!("listing {}", path.display()))?;
        let mut lines = Vec::new();
        while let Some(entry) = entries
            .next_entry()
            .await
            .with_context(|| format!("listing {}", path.display()))?
        {
            let name = entry.file_name().to_string_lossy().into_owned();
            let is_dir = entry
                .file_type()
                .await
                .map(|kind| kind.is_dir())
                .unwrap_or(false);
            lines.push(if is_dir { format!("{name}/") } else { name });
        }
        lines.sort_unstable();
        if lines.is_empty() {
            return Ok("(empty directory)".to_string());
        }
        Ok(lines.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicU32, Ordering};

    static COUNTER: AtomicU32 = AtomicU32::new(0);

    /// A fresh scratch directory per test (parallel tests share the cwd).
    fn scratch_dir(name: &str) -> std::path::PathBuf {
        let unique = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("pinchy-test-{name}-{unique}"));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn write_then_read_round_trip() {
        let dir = scratch_dir("roundtrip");
        let file = dir.join("pinchy-roundtrip.txt");
        let path = file.to_string_lossy().into_owned();

        let written = WriteFileTool
            .call(json!({"path": path, "content": "hello pinchy"}))
            .await
            .unwrap();
        assert!(written.contains("12 bytes"), "{written}");

        let read = ReadFileTool.call(json!({"path": path})).await.unwrap();
        assert_eq!(read, "hello pinchy");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn write_creates_parent_directories() {
        let dir = scratch_dir("parents");
        let path = dir.join("nested/deep/file.txt");
        WriteFileTool
            .call(json!({"path": path.to_string_lossy(), "content": "x"}))
            .await
            .unwrap();
        assert!(path.is_file());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn read_missing_file_is_an_error() {
        let dir = scratch_dir("missing");
        let error = ReadFileTool
            .call(json!({"path": dir.join("nope.txt").to_string_lossy()}))
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("reading"), "{error}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn list_dir_marks_directories() {
        let dir = scratch_dir("listdir");
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("a.txt"), "a").unwrap();
        let listing = ListDirTool
            .call(json!({"path": dir.to_string_lossy()}))
            .await
            .unwrap();
        assert_eq!(listing, "a.txt\nsub/");
        std::fs::remove_dir_all(&dir).ok();
    }
}
