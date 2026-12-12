//! MCP (Model Context Protocol) client: tools from external servers.
//!
//! Two transports, one session layer:
//!
//! - **stdio** — spawn the server process and speak newline-delimited
//!   JSON-RPC 2.0 over its stdin/stdout
//! - **HTTP** — POST JSON-RPC 2.0 to a streamable-HTTP endpoint
//!
//! Servers are configured in `pinchy.toml` under `[[mcp.servers]]`
//! (name + command/args, or name + url). After the `initialize`
//! handshake, each server's `tools/list` becomes one pinchy tool named
//! `mcp__<server>__<tool>`, routed back through `tools/call`:
//!
//! ```toml
//! [[mcp.servers]]
//! name = "nanolize"
//! command = "nanolize"
//! args = ["serve"]
//! ```
//!
//! ```console
//! $ pinchy mcp list        # every server and the tools it serves
//! $ pinchy nanolize ./repo # run a turn against the nanolize server
//! ```

use crate::config::{McpConfig, McpServerConfig};
use crate::tools::{Tool, ToolRegistry};
use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Weak};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader, BufWriter};
use tokio::process::{Child, Command};
use tokio::sync::{oneshot, Mutex};

/// The MCP protocol revision pinchy speaks.
const PROTOCOL_VERSION: &str = "2025-06-18";
/// Client name/version reported in the `initialize` handshake.
const CLIENT_NAME: &str = "pinchy";
const CLIENT_VERSION: &str = env!("CARGO_PKG_VERSION");
/// A tool result longer than this is truncated before it reaches the
/// model, matching the built-in tools.
const MAX_RESULT_CHARS: usize = 12_000;

/// One JSON-RPC connection. Implementations own the framing and id
/// allocation; the session layer above them stays transport-agnostic.
#[async_trait]
pub trait McpConn: Send + Sync {
    /// Send one request envelope and resolve with the peer's response
    /// object, or an error when the peer answers with a JSON-RPC error.
    async fn request(&self, envelope: Value) -> Result<Value>;
}

/// A JSON-RPC request envelope without its id (the connection
/// allocates those).
fn envelope(method: &str, params: Value) -> Value {
    json!({"jsonrpc": "2.0", "method": method, "params": params})
}

/// Pull the `result` out of a JSON-RPC response, or the error as a
/// failure. A missing `result` is an empty object, not an error.
fn response_result(response: &Value) -> Result<Value> {
    if let Some(error) = response.get("error") {
        let code = error.get("code").and_then(Value::as_i64).unwrap_or(0);
        let message = error
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("unknown JSON-RPC error");
        bail!("server returned JSON-RPC error {code}: {message}");
    }
    Ok(response.get("result").cloned().unwrap_or(Value::Null))
}

/// Newline-delimited JSON-RPC 2.0 over any async byte stream: stdio
/// pipes in production, in-memory duplex streams in tests.
pub struct LineConn {
    writer: Mutex<BufWriter<Box<dyn AsyncWrite + Unpin + Send>>>,
    pending: Mutex<HashMap<i64, oneshot::Sender<Value>>>,
    next_id: AtomicI64,
}

impl LineConn {
    /// Wrap separate read and write byte streams (stdio pipes).
    pub fn new<R, W>(reader: R, writer: W) -> Arc<Self>
    where
        R: AsyncRead + Unpin + Send + 'static,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        Self::build(Box::new(reader), Box::new(writer))
    }

    /// Wrap one read/write byte stream (an in-memory duplex, say).
    pub fn from_dual(stream: impl AsyncRead + AsyncWrite + Unpin + Send + 'static) -> Arc<Self> {
        let (read, write) = tokio::io::split(stream);
        Self::build(Box::new(read), Box::new(write))
    }

    fn build(
        reader: Box<dyn AsyncRead + Unpin + Send>,
        writer: Box<dyn AsyncWrite + Unpin + Send>,
    ) -> Arc<Self> {
        let conn = Arc::new(Self {
            writer: Mutex::new(BufWriter::new(writer)),
            pending: Mutex::new(HashMap::new()),
            next_id: AtomicI64::new(1),
        });
        tokio::spawn(Self::read_loop(Arc::downgrade(&conn), reader));
        conn
    }

    /// One JSON object per line in; wake the waiter for that id.
    async fn read_loop(weak: Weak<Self>, mut read: Box<dyn AsyncRead + Unpin + Send>) {
        let mut lines = BufReader::new(&mut read).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Some(conn) = weak.upgrade() else { break };
            match serde_json::from_str::<Value>(trimmed) {
                Ok(message) => {
                    if let Some(id) = message.get("id").and_then(Value::as_i64) {
                        let waiter = conn.pending.lock().await.remove(&id);
                        if let Some(waiter) = waiter {
                            let _ = waiter.send(message);
                        }
                    }
                }
                Err(error) => {
                    tracing::debug!("ignoring non-JSON line from MCP server ({error}): {trimmed}");
                }
            }
        }
        // The stream ended: no answer can ever arrive again.
        if let Some(conn) = weak.upgrade() {
            let mut pending = conn.pending.lock().await;
            for (_, waiter) in pending.drain() {
                let _ = waiter.send(json!({
                    "error": {"code": -32000, "message": "MCP server closed the connection"}
                }));
            }
        }
    }
}

#[async_trait]
impl McpConn for LineConn {
    async fn request(&self, mut envelope: Value) -> Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        envelope["id"] = json!(id);
        let (waiter, answer) = oneshot::channel();
        self.pending.lock().await.insert(id, waiter);
        let line = serde_json::to_string(&envelope).context("encoding MCP request")?;
        let mut writer = self.writer.lock().await;
        // Write and flush under the lock so concurrent callers never
        // interleave two requests on one line.
        writer
            .write_all(line.as_bytes())
            .await
            .context("writing MCP request")?;
        writer
            .write_all(b"\n")
            .await
            .context("writing MCP request")?;
        writer.flush().await.context("flushing MCP request")?;
        drop(writer);
        let response = answer
            .await
            .context("MCP server closed the connection before answering")?;
        response_result(&response)
    }
}

/// A stdio MCP connection: the spawned server plus its pipe framing.
pub struct StdioConn {
    child: Mutex<Child>,
    lines: Arc<LineConn>,
}

impl StdioConn {
    /// Spawn `command args` with piped stdio and speak the line
    /// protocol on the pipes. The child is killed when this is dropped.
    pub fn spawn(command: &str, args: &[String]) -> Result<Arc<Self>> {
        let mut process = Command::new(command)
            .args(args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("starting MCP server `{command}`"))?;
        let stdout = process
            .stdout
            .take()
            .context("MCP server has no stdout pipe")?;
        let stdin = process
            .stdin
            .take()
            .context("MCP server has no stdin pipe")?;
        if let Some(stderr) = process.stderr.take() {
            // Drain stderr so a chatty server never blocks on a full pipe.
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    tracing::debug!("MCP server stderr: {line}");
                }
            });
        }
        Ok(Arc::new(Self {
            child: Mutex::new(process),
            lines: LineConn::new(stdout, stdin),
        }))
    }
}

#[async_trait]
impl McpConn for StdioConn {
    async fn request(&self, envelope: Value) -> Result<Value> {
        let outcome = self.lines.request(envelope).await;
        if let Err(error) = outcome {
            // A dead server is the usual cause: report its exit status,
            // which is far more useful than "connection closed".
            if let Ok(Some(status)) = self.child.lock().await.try_wait() {
                return Err(error.context(format!("MCP server process exited: {status}")));
            }
            return Err(error);
        }
        outcome
    }
}

/// JSON-RPC over a streamable-HTTP endpoint: one POST per request.
pub struct HttpConn {
    url: String,
    http: reqwest::Client,
    next_id: AtomicI64,
}

impl HttpConn {
    pub fn new(url: &str) -> Self {
        Self {
            url: url.to_string(),
            http: reqwest::Client::new(),
            next_id: AtomicI64::new(1),
        }
    }
}

#[async_trait]
impl McpConn for HttpConn {
    async fn request(&self, mut envelope: Value) -> Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        envelope["id"] = json!(id);
        let response = self
            .http
            .post(&self.url)
            .header("content-type", "application/json")
            .header("accept", "application/json, text/event-stream")
            .json(&envelope)
            .send()
            .await
            .with_context(|| format!("POSTing to MCP server {}", self.url))?;
        let status = response.status();
        anyhow::ensure!(
            status.is_success(),
            "MCP server {} answered {}",
            self.url,
            status
        );
        let content_type = response
            .headers()
            .get("content-type")
            .map(|value| value.to_str().unwrap_or_default().to_string())
            .unwrap_or_default();
        let body = response
            .text()
            .await
            .with_context(|| format!("reading reply from MCP server {}", self.url))?;
        let message = parse_http_response(&body, &content_type, id)?;
        response_result(&message)
    }
}

/// The JSON-RPC message from a streamable-HTTP reply: either a JSON
/// document or an SSE stream whose `data:` frames carry it.
pub fn parse_http_response(body: &str, content_type: &str, id: i64) -> Result<Value> {
    if content_type.contains("text/event-stream") {
        parse_sse_response(body, id)
    } else {
        let message: Value =
            serde_json::from_str(body).context("parsing MCP HTTP response body")?;
        if message.get("id").and_then(Value::as_i64) != Some(id) {
            bail!("HTTP reply is not the response to request {id}");
        }
        Ok(message)
    }
}

/// Find the SSE frame whose JSON-RPC id matches the request.
pub fn parse_sse_response(body: &str, id: i64) -> Result<Value> {
    let mut data = String::new();
    for line in body.lines() {
        if let Some(payload) = line.strip_prefix("data:") {
            if !data.is_empty() {
                data.push('\n');
            }
            data.push_str(payload.trim_start());
            continue;
        }
        if line.is_empty() {
            // A blank line ends the frame.
            if let Some(message) = take_sse_frame(&mut data, id)? {
                return Ok(message);
            }
        }
    }
    take_sse_frame(&mut data, id)?.context("no SSE frame answered the request")
}

/// Consume one buffered SSE frame: the message when its id matches,
/// `None` for any other frame (or no frame at all).
fn take_sse_frame(data: &mut String, id: i64) -> Result<Option<Value>> {
    if data.trim().is_empty() {
        data.clear();
        return Ok(None);
    }
    let message = serde_json::from_str::<Value>(data).context("parsing MCP SSE frame")?;
    data.clear();
    Ok(match message.get("id").and_then(Value::as_i64) {
        Some(frame_id) if frame_id == id => Some(message),
        _ => None,
    })
}

/// One tool as a server advertises it in `tools/list`.
#[derive(Debug, Clone)]
pub struct McpToolDef {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

/// Parse one `tools/list` entry; a missing name is a server bug.
fn parse_tool_def(entry: &Value) -> Result<McpToolDef> {
    let name = entry
        .get("name")
        .and_then(Value::as_str)
        .context("MCP tools/list entry without a name")?
        .to_string();
    let description = entry
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let input_schema = entry
        .get("inputSchema")
        .cloned()
        .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
    Ok(McpToolDef {
        name,
        description,
        input_schema,
    })
}

/// `mcp__<server>__<tool>`, with anything a model's function-name
/// grammar dislikes folded to underscores.
pub fn tool_name(server: &str, tool: &str) -> String {
    format!("mcp__{}__{}", sanitize(server), sanitize(tool))
}

fn sanitize(part: &str) -> String {
    part.chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || character == '_' {
                character
            } else {
                '_'
            }
        })
        .collect()
}

/// A live MCP session: one handshake, then tools/list and tools/call.
pub struct McpClient {
    server: String,
    conn: Arc<dyn McpConn>,
}

impl McpClient {
    /// Connect the way the server's config says and run the initialize
    /// handshake. Fails for a server that cannot start or refuses.
    pub async fn connect(config: &McpServerConfig) -> Result<Self> {
        let conn: Arc<dyn McpConn> = match (&config.command, &config.url) {
            (Some(command), _) => StdioConn::spawn(command, &config.args)?,
            (None, Some(url)) => Arc::new(HttpConn::new(url)),
            (None, None) => bail!("server `{}` has no transport", config.name),
        };
        let client = Self {
            server: config.name.clone(),
            conn,
        };
        client.initialize().await?;
        Ok(client)
    }

    /// Wrap an already-built connection (tests, embedders) and run the
    /// handshake on it.
    pub async fn from_conn(server: impl Into<String>, conn: Arc<dyn McpConn>) -> Result<Self> {
        let client = Self {
            server: server.into(),
            conn,
        };
        client.initialize().await?;
        Ok(client)
    }

    /// `initialize`: capabilities and the protocol revision to speak.
    async fn initialize(&self) -> Result<()> {
        let result = self
            .request(
                "initialize",
                json!({
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": CLIENT_NAME, "version": CLIENT_VERSION},
                }),
            )
            .await?;
        anyhow::ensure!(
            result.get("protocolVersion").is_some(),
            "MCP server `{}` answered initialize without a protocolVersion",
            self.server
        );
        Ok(())
    }

    /// The server's tools, as advertised by `tools/list`.
    pub async fn list_tools(&self) -> Result<Vec<McpToolDef>> {
        let result = self.request("tools/list", json!({})).await?;
        let entries = result
            .get("tools")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut tools = Vec::with_capacity(entries.len());
        for entry in &entries {
            tools.push(parse_tool_def(entry)?);
        }
        Ok(tools)
    }

    /// Call a remote tool and hand back its text output.
    pub async fn call_tool(&self, name: &str, arguments: Value) -> Result<String> {
        let result = self
            .request("tools/call", json!({"name": name, "arguments": arguments}))
            .await?;
        let text = tool_result_text(&result)?;
        if text.chars().count() > MAX_RESULT_CHARS {
            let clipped: String = text.chars().take(MAX_RESULT_CHARS).collect();
            return Ok(format!("{clipped}\n… [truncated]"));
        }
        Ok(text)
    }

    /// One request/response round trip on this session's connection.
    async fn request(&self, method: &str, params: Value) -> Result<Value> {
        self.conn
            .request(envelope(method, params))
            .await
            .with_context(|| format!("MCP server `{}` failed {}", self.server, method))
    }
}

/// `tools/call` results are content blocks (usually text); stitch the
/// text ones together, and surface `isError` as a failure.
fn tool_result_text(result: &Value) -> Result<String> {
    let content = result
        .get("content")
        .and_then(Value::as_array)
        .context("MCP tools/call result without a content array")?;
    let mut text = String::new();
    for block in content {
        if block.get("type").and_then(Value::as_str) == Some("text") {
            if let Some(chunk) = block.get("text").and_then(Value::as_str) {
                if !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(chunk);
            }
        }
    }
    if result.get("isError").and_then(Value::as_bool) == Some(true) {
        let detail = if text.is_empty() {
            "no detail given".to_string()
        } else {
            text
        };
        bail!("MCP tool returned an error: {detail}");
    }
    Ok(text)
}

/// A remote MCP tool, exposed to the model as `mcp__<server>__<tool>`.
pub struct McpTool {
    name: String,
    description: String,
    parameters: Value,
    remote: String,
    client: Arc<McpClient>,
}

impl McpTool {
    /// Adapt one advertised tool to pinchy's Tool trait.
    pub fn new(server: &str, def: McpToolDef, client: Arc<McpClient>) -> Self {
        let remote = def.name;
        Self {
            name: tool_name(server, &remote),
            description: format!("[MCP server `{server}`] {}", def.description),
            parameters: def.input_schema,
            remote,
            client,
        }
    }
}

#[async_trait]
impl Tool for McpTool {
    fn name(&self) -> Cow<'_, str> {
        Cow::Owned(self.name.clone())
    }

    fn description(&self) -> Cow<'_, str> {
        Cow::Owned(self.description.clone())
    }

    fn parameters(&self) -> Value {
        self.parameters.clone()
    }

    async fn call(&self, arguments: Value) -> Result<String> {
        self.client.call_tool(&self.remote, arguments).await
    }
}

/// Connect one server and register its tools on a registry. Returns
/// how many tools were added.
pub async fn register_server(
    registry: &mut ToolRegistry,
    config: &McpServerConfig,
) -> Result<usize> {
    config.validate()?;
    let client = Arc::new(McpClient::connect(config).await?);
    let tools = client.list_tools().await?;
    let count = tools.len();
    for def in tools {
        registry.register(Box::new(McpTool::new(
            &config.name,
            def,
            Arc::clone(&client),
        )));
    }
    Ok(count)
}

/// Connect every configured server and register its tools. A server
/// that fails to start is reported on stderr and skipped: one typo
/// should not take the agent down. Returns the names of the servers
/// that could not contribute their tools.
pub async fn register_servers(registry: &mut ToolRegistry, mcp: &McpConfig) -> Vec<String> {
    let mut failed = Vec::new();
    for server in &mcp.servers {
        match register_server(registry, server).await {
            Ok(count) => {
                tracing::debug!("MCP server `{}` registered {count} tools", server.name)
            }
            Err(error) => {
                eprintln!(
                    "warning: MCP server `{}` could not contribute its tools: {error:#}",
                    server.name
                );
                failed.push(server.name.clone());
            }
        }
    }
    failed
}

/// A one-line summary of where a server is reachable, for listings.
pub fn transport_label(config: &McpServerConfig) -> String {
    match (&config.command, &config.url) {
        (Some(command), _) => {
            if config.args.is_empty() {
                format!("stdio: `{command}`")
            } else {
                format!("stdio: `{command} {}`", config.args.join(" "))
            }
        }
        (None, Some(url)) => format!("http: {url}"),
        (None, None) => "not configured".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use serde_json::json;
    use tokio::io::duplex;

    /// A scripted in-process MCP server: newline-delimited JSON-RPC on
    /// the far end of a duplex pair, answering the methods pinchy uses.
    async fn fake_server_loop(stream: tokio::io::DuplexStream) {
        let (read, mut write) = tokio::io::split(stream);
        let mut lines = BufReader::new(read).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let request: Value = match serde_json::from_str(&line) {
                Ok(value) => value,
                Err(_) => continue,
            };
            let method = request.get("method").and_then(Value::as_str).unwrap_or("");
            let id = request
                .get("id")
                .and_then(Value::as_i64)
                .unwrap_or_default();
            let result = match method {
                "initialize" => json!({
                    "protocolVersion": PROTOCOL_VERSION,
                    "serverInfo": {"name": "fake", "version": "0.0.0"},
                    "capabilities": {},
                }),
                "tools/list" => json!({"tools": [
                    {
                        "name": "echo",
                        "description": "Echo the text back.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"text": {"type": "string"}},
                            "required": ["text"],
                        },
                    },
                    {
                        "name": "greet",
                        "description": "Greet someone.",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                ]}),
                "tools/call" => {
                    let name = request
                        .pointer("/params/name")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let argument = request
                        .pointer("/params/arguments/text")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    match name {
                        "echo" => {
                            json!({"content": [{"type": "text", "text": format!("echo: {argument}")}], "isError": false})
                        }
                        "boom" => {
                            json!({"content": [{"type": "text", "text": "kaboom"}], "isError": true})
                        }
                        "embed" => json!({
                            "content": [
                                {"type": "text", "text": "first block"},
                                {"type": "image", "data": "…"},
                                {"type": "text", "text": "third block"},
                            ],
                            "isError": false,
                        }),
                        _ => json!({"content": [{"type": "text", "text": "unknown tool"}]}),
                    }
                }
                // JSON-RPC error, for the failure path.
                // JSON-RPC error, for the failure path: wrapped into
                // the response envelope as `error` below.
                "explode" => json!({"code": -32601, "message": "method not found"}),
                _ => json!({}),
            };
            // A response envelope never carries `method`/`params`.
            let response = if method == "explode" {
                json!({"jsonrpc": "2.0", "id": id, "error": result})
            } else {
                json!({"jsonrpc": "2.0", "id": id, "result": result})
            };
            let line = serde_json::to_string(&response).expect("response is serializable");
            if write.write_all(line.as_bytes()).await.is_err() {
                break;
            }
            if write.write_all(b"\n").await.is_err() || write.flush().await.is_err() {
                break;
            }
        }
    }

    fn spawn_fake_server(stream: tokio::io::DuplexStream) {
        tokio::spawn(fake_server_loop(stream));
    }

    /// A connected client speaking to the fake in-process server.
    async fn fake_client() -> McpClient {
        let (client_half, server_half) = duplex(64 * 1024);
        spawn_fake_server(server_half);
        McpClient::from_conn("fake", LineConn::from_dual(client_half))
            .await
            .expect("handshake with the fake server")
    }

    #[tokio::test]
    async fn handshake_lists_and_calls_tools() {
        let client = Arc::new(fake_client().await);
        let tools = client.list_tools().await.unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].name, "echo");
        assert_eq!(tools[0].description, "Echo the text back.");
        assert_eq!(tools[0].input_schema["type"], json!("object"));

        let output = client
            .call_tool("echo", json!({"text": "hello"}))
            .await
            .unwrap();
        assert_eq!(output, "echo: hello");
    }

    #[tokio::test]
    async fn tool_results_concatenate_text_blocks() {
        let client = fake_client().await;
        let output = client.call_tool("embed", json!({})).await.unwrap();
        assert_eq!(output, "first block\nthird block");
    }

    #[tokio::test]
    async fn tool_errors_are_failures_not_text() {
        let client = fake_client().await;
        let error = client.call_tool("boom", json!({})).await.unwrap_err();
        assert!(error.to_string().contains("kaboom"), "{error}");
    }

    #[tokio::test]
    async fn jsonrpc_errors_are_failures() {
        let client = fake_client().await;
        let error = client.request("explode", json!({})).await.unwrap_err();
        assert!(
            format!("{error:#}").contains("method not found"),
            "{error:#}"
        );
    }

    #[tokio::test]
    async fn responses_are_matched_by_id_even_out_of_order() {
        let (client_half, server_half) = duplex(64 * 1024);
        tokio::spawn(async move {
            let (read, mut write) = tokio::io::split(server_half);
            let mut lines = BufReader::new(read).lines();
            let mut ids = Vec::new();
            while ids.len() < 2 {
                let Ok(Some(line)) = lines.next_line().await else {
                    return;
                };
                if let Some(id) = serde_json::from_str::<Value>(&line)
                    .ok()
                    .and_then(|message| message.get("id").cloned())
                    .and_then(|id| id.as_i64())
                {
                    ids.push(id);
                }
            }
            // Answer in reverse order: matching must be by id, not wire order.
            for id in ids.iter().rev() {
                let response = serde_json::to_string(
                    &json!({"jsonrpc": "2.0", "id": id, "result": {"seen": id}}),
                )
                .unwrap();
                write.write_all(response.as_bytes()).await.unwrap();
                write.write_all(b"\n").await.unwrap();
                write.flush().await.unwrap();
            }
        });

        let conn = LineConn::from_dual(client_half);
        let first = tokio::spawn({
            let conn = Arc::clone(&conn);
            async move { conn.request(envelope("first", json!({}))).await }
        });
        let second = tokio::spawn({
            let conn = Arc::clone(&conn);
            async move { conn.request(envelope("second", json!({}))).await }
        });
        let a = first.await.unwrap().unwrap();
        let b = second.await.unwrap().unwrap();
        let mut seen = vec![a["seen"].as_i64().unwrap(), b["seen"].as_i64().unwrap()];
        seen.sort_unstable();
        assert_eq!(seen, vec![1, 2], "each waiter got its own id's response");
    }

    #[tokio::test]
    async fn server_tools_merge_into_the_registry() {
        let client = Arc::new(fake_client().await);
        let mut registry = ToolRegistry::default();
        for def in client.list_tools().await.unwrap() {
            registry.register(Box::new(McpTool::new("fake", def, Arc::clone(&client))));
        }
        assert_eq!(
            registry.names(),
            vec![
                "mcp__fake__echo".to_string(),
                "mcp__fake__greet".to_string()
            ]
        );
        let schemas = registry.schemas();
        assert_eq!(schemas.len(), 2);
        let echo = schemas
            .iter()
            .find(|schema| schema["function"]["name"] == json!("mcp__fake__echo"))
            .expect("echo schema");
        assert_eq!(echo["function"]["parameters"]["type"], json!("object"));
        assert!(echo["function"]["description"]
            .as_str()
            .unwrap()
            .contains("fake"));

        let output = registry
            .execute("mcp__fake__echo", json!({"text": "via the registry"}))
            .await
            .unwrap();
        assert_eq!(output, "echo: via the registry");
    }

    #[test]
    fn tool_names_are_model_safe() {
        assert_eq!(
            tool_name("nanolize", "shrink_repo"),
            "mcp__nanolize__shrink_repo"
        );
        assert_eq!(
            tool_name("my server", "do.thing-now"),
            "mcp__my_server__do_thing_now"
        );
    }

    #[test]
    fn parses_json_http_responses() {
        let body = r#"{"jsonrpc":"2.0","id":7,"result":{"tools":[]}}"#;
        let message = parse_http_response(body, "application/json", 7).unwrap();
        assert_eq!(message["result"], json!({"tools": []}));
        let wrong = parse_http_response(body, "application/json", 8).unwrap_err();
        assert!(
            format!("{wrong:#}").contains("id 7") || format!("{wrong:#}").contains("request 8"),
            "{wrong:#}"
        );
        let broken = parse_http_response("not json", "application/json", 7)
            .unwrap_err()
            .to_string();
        assert!(broken.contains("parsing MCP HTTP"), "{broken}");
    }

    #[test]
    fn parses_sse_http_responses() {
        let body = ": keep-alive comment\ndata: {\"jsonrpc\":\"2.0\",\"id\":7,\"result\":{\"ok\":true}}\n\ndata: {\"jsonrpc\":\"2.0\",\"id\":8,\"result\":{\"ok\":false}}\n\n";
        let message = parse_http_response(body, "text/event-stream", 7).unwrap();
        assert_eq!(message["result"], json!({"ok": true}));
        let body_single = "data: {\"jsonrpc\":\"2.0\",\"id\":7,\"result\":{\"n\":1}}\n\n";
        assert!(parse_sse_response(body_single, 7).is_ok());
        assert!(
            parse_sse_response(body_single, 9).is_err(),
            "no frame for that id"
        );
        let broken = "data: not-json\n\n";
        assert!(parse_sse_response(broken, 1).is_err());
    }

    #[test]
    fn http_transport_labels_read_clearly() {
        let stdio = McpServerConfig {
            name: "nanolize".into(),
            command: Some("nanolize".into()),
            args: vec!["serve".into()],
            url: None,
        };
        assert_eq!(transport_label(&stdio), "stdio: `nanolize serve`");
        let http = McpServerConfig {
            name: "remote".into(),
            command: None,
            args: Vec::new(),
            url: Some("https://mcp.example.com/mcp".into()),
        };
        assert_eq!(transport_label(&http), "http: https://mcp.example.com/mcp");
        let bare = McpServerConfig {
            name: "bare".into(),
            command: Some("server".into()),
            args: Vec::new(),
            url: None,
        };
        assert_eq!(transport_label(&bare), "stdio: `server`");
    }

    #[test]
    fn mcp_config_default_has_no_servers() {
        let config = Config::default();
        assert!(config.mcp.servers.is_empty());
    }
}
