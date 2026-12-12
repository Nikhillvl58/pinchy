//! Headless end-to-end tests for session persistence and resume.
//!
//! A scripted fake Ollama server drives the real `pinchy` binary, so what
//! is covered here is the whole path: `--print` saving a turn,
//! `--continue` and `--resume <id>` replaying it, and `pinchy sessions`
//! listing what is on disk. No network beyond loopback, no model.

use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

/// What the fake server answers one request with.
enum Reply {
    /// Assistant text, streamed as Ollama NDJSON.
    Text(String),
    /// An HTTP error, so the client fails the way a dead model does.
    Status(u16),
}

/// One scripted fake Ollama server: replies with NDJSON like the real
/// one, and remembers every request body it was sent.
struct FakeOllama {
    base_url: String,
    seen: Arc<Mutex<Vec<Value>>>,
}

impl FakeOllama {
    fn start(reply: impl Fn(&Value) -> Reply + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind a loopback port");
        let port = listener.local_addr().expect("the port we bound").port();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let recorder = Arc::clone(&seen);
        // One thread per connection: the client may pool or reopen.
        let reply = Arc::new(reply);
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { break };
                let recorder = Arc::clone(&recorder);
                let reply = Arc::clone(&reply);
                thread::spawn(move || serve(stream, recorder, reply));
            }
        });
        Self {
            base_url: format!("http://127.0.0.1:{port}"),
            seen,
        }
    }

    /// Every request body, in the order it arrived.
    fn requests(&self) -> Vec<Value> {
        self.seen.lock().unwrap().clone()
    }
}

/// Answer requests on one connection until the client hangs up.
fn serve(
    mut stream: std::net::TcpStream,
    seen: Arc<Mutex<Vec<Value>>>,
    reply: Arc<dyn Fn(&Value) -> Reply + Send + Sync>,
) {
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .expect("a read timeout keeps a wedged test from hanging");
    let mut pending: Vec<u8> = Vec::new();
    while let Some(body) = read_request(&mut stream, &mut pending) {
        let request: Value = match serde_json::from_slice(&body) {
            Ok(request) => request,
            Err(error) => {
                eprintln!("fake server got a body it could not parse: {error}");
                return;
            }
        };
        seen.lock().unwrap().push(request.clone());
        let answer = reply(&request);
        let response = match answer {
            // Two NDJSON lines, exactly the shape the Ollama client reads.
            Reply::Text(ref text) => {
                let payload = format!(
                    "{}\n{}\n",
                    json!({"message": {"role": "assistant", "content": text}, "done": false}),
                    json!({"message": {"role": "assistant", "content": ""}, "done": true,
                           "prompt_eval_count": 7, "eval_count": 9})
                );
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{payload}",
                    payload.len()
                )
            }
            Reply::Status(code) => {
                let payload =
                    json!({"error": "the fake model has nothing more to say"}).to_string();
                format!(
                    "HTTP/1.1 {code}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                )
            }
        };
        if stream.write_all(response.as_bytes()).is_err() {
            return;
        }
        if matches!(answer, Reply::Status(_)) {
            return;
        }
    }
}

/// Read one HTTP request body, leaving any pipelined bytes in `pending`.
fn read_request(stream: &mut std::net::TcpStream, pending: &mut Vec<u8>) -> Option<Vec<u8>> {
    loop {
        if let Some(end) = find(pending, b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&pending[..end]).to_string();
            let length: usize = head
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    if name.trim().eq_ignore_ascii_case("content-length") {
                        value.trim().parse().ok()
                    } else {
                        None
                    }
                })
                .unwrap_or(0);
            let mut body = pending[end + 4..].to_vec();
            while body.len() < length {
                let mut chunk = [0u8; 8192];
                let read = stream.read(&mut chunk).ok()?;
                if read == 0 {
                    return None;
                }
                body.extend_from_slice(&chunk[..read]);
            }
            let rest = pending[end + 4 + length..].to_vec();
            *pending = rest;
            return Some(body[..length].to_vec());
        }
        let mut chunk = [0u8; 8192];
        let read = stream.read(&mut chunk).ok()?;
        if read == 0 {
            return None;
        }
        pending.extend_from_slice(&chunk[..read]);
    }
}

/// First offset of `needle` inside `haystack`.
fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// A reply that reports what the server was shown, so the test can assert
/// the conversation really was replayed.
fn reporting_reply(calls: Arc<AtomicUsize>) -> impl Fn(&Value) -> Reply {
    move |request: &Value| {
        let call = calls.fetch_add(1, Ordering::SeqCst) + 1;
        let messages = request["messages"].as_array().cloned().unwrap_or_default();
        let users: Vec<&str> = messages
            .iter()
            .filter(|message| message["role"] == json!("user"))
            .filter_map(|message| message["content"].as_str())
            .collect();
        let answers: Vec<&str> = messages
            .iter()
            .filter(|message| message["role"] == json!("assistant"))
            .filter_map(|message| message["content"].as_str())
            .filter(|content| !content.is_empty())
            .collect();
        Reply::Text(format!(
            "call {call}: {} user message(s) {:?}, {} earlier answer(s) {:?}",
            users.len(),
            users,
            answers.len(),
            answers
        ))
    }
}

/// Scratch directory that cleans up after itself.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pinchy-resume-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create the scratch directory");
    dir
}

fn write_providers(dir: &Path, base_url: &str) -> PathBuf {
    let path = dir.join("providers.json");
    std::fs::write(
        &path,
        json!({"providers": {"fake": {"kind": "ollama", "base_url": base_url}}}).to_string(),
    )
    .expect("write providers.json");
    path
}

/// Run the built binary against the fake server, with its own session dir.
fn run_pinchy(scratch: &Path, providers: &Path, args: &[&str]) -> (bool, String, String) {
    let sessions = scratch.join("sessions");
    let mut command = Command::new(env!("CARGO_BIN_EXE_pinchy"));
    command
        .current_dir(scratch)
        .env("PINCHY_SESSION_DIR", &sessions)
        .arg("--providers")
        .arg(providers)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let child = command.spawn().expect("spawn pinchy");
    // A wedged model call must not wedge the test suite.
    let pid = child.id();
    let (settled, finished) = std::sync::mpsc::channel::<()>();
    let watchdog = thread::spawn(move || {
        if finished.recv_timeout(Duration::from_secs(60)).is_err() {
            hard_kill(pid);
        }
    });
    let output = child.wait_with_output();
    let _ = settled.send(());
    let _ = watchdog.join();
    match output {
        Ok(output) => (
            output.status.success(),
            String::from_utf8_lossy(&output.stdout).to_string(),
            String::from_utf8_lossy(&output.stderr).to_string(),
        ),
        Err(error) => (false, String::new(), error.to_string()),
    }
}

fn hard_kill(pid: u32) {
    #[cfg(windows)]
    let _ = Command::new("taskkill")
        .args(["/F", "/PID", &pid.to_string()])
        .output();
    #[cfg(not(windows))]
    let _ = Command::new("kill").args(["-9", &pid.to_string()]).output();
}

fn session_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("read the session directory")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "jsonl"))
        .collect();
    files.sort();
    files
}

#[test]
fn print_mode_saves_a_turn_and_resume_replays_it() {
    let scratch = scratch("replay");
    let calls = Arc::new(AtomicUsize::new(0));
    let server = FakeOllama::start(reporting_reply(Arc::clone(&calls)));
    let providers = write_providers(&scratch, &server.base_url);
    let sessions = scratch.join("sessions");

    // 1. A first turn is saved.
    let (ok, stdout, stderr) = run_pinchy(
        &scratch,
        &providers,
        &["--model", "fake:test", "--print", "first prompt"],
    );
    assert!(ok, "first run failed: {stderr}");
    assert!(
        stdout.contains("1 user message(s) [\"first prompt\"]"),
        "the model's answer should echo what it saw: {stdout}"
    );

    let files = session_files(&sessions);
    assert_eq!(files.len(), 1, "exactly one session file: {files:?}");
    let text = std::fs::read_to_string(&files[0]).unwrap();
    assert!(
        text.starts_with("{\"type\":\"header\""),
        "header first: {text}"
    );
    assert!(text.contains("\"type\":\"turn\""), "then the turn: {text}");
    assert!(
        text.contains("first prompt"),
        "the prompt is stored: {text}"
    );
    assert!(
        text.contains("\"prompt_tokens\":7"),
        "usage is stored: {text}"
    );

    // 2. --continue restores that conversation for the next turn.
    let (ok, stdout, stderr) = run_pinchy(
        &scratch,
        &providers,
        &["--continue", "--print", "second prompt"],
    );
    assert!(ok, "continue failed: {stderr}");
    assert!(
        stdout.contains("2 user message(s) [\"first prompt\", \"second prompt\"]"),
        "the restored conversation reached the model: {stdout}"
    );
    assert!(
        stdout.contains("1 earlier answer(s)"),
        "the first answer is part of the history: {stdout}"
    );
    assert!(
        stderr.contains("resuming session"),
        "resume says what it resumed: {stderr}"
    );
    assert_eq!(session_files(&sessions).len(), 1, "no extra session file");

    // 3. `pinchy sessions` lists id, when, model and turns.
    let (ok, stdout, stderr) = run_pinchy(&scratch, &providers, &["sessions"]);
    assert!(ok, "sessions failed: {stderr}");
    assert!(stdout.starts_with("id"), "a header row: {stdout}");
    let row = stdout.lines().nth(1).expect("one session row");
    let columns: Vec<&str> = row.split_whitespace().collect();
    assert_eq!(columns.len(), 4, "id, when, turns, model: {row}");
    assert_eq!(columns[2], "2", "two turns are saved: {row}");
    assert_eq!(columns[3], "fake:test", "the model is listed: {row}");
    assert!(stdout.contains("1 session(s), 2 turn(s)"), "{stdout}");
    let id = columns[0];

    // 4. --resume <id> picks that same session up again.
    let (ok, stdout, stderr) = run_pinchy(
        &scratch,
        &providers,
        &["--resume", id, "--print", "third prompt"],
    );
    assert!(ok, "resume failed: {stderr}");
    assert!(
        stdout.contains("3 user message(s)"),
        "all three prompts are in the conversation: {stdout}"
    );
    assert!(
        stdout.contains("2 earlier answer(s)"),
        "both earlier answers came back: {stdout}"
    );

    // 5. The server saw the whole thing, in order.
    let requests = server.requests();
    assert_eq!(requests.len(), 3, "one model call per turn");
    let last = requests.last().unwrap();
    let messages = last["messages"].as_array().unwrap();
    let speakers: Vec<&str> = messages
        .iter()
        .map(|message| message["role"].as_str().unwrap_or("?"))
        .collect();
    assert_eq!(
        speakers,
        vec!["system", "user", "assistant", "user", "assistant", "user"],
        "the replayed conversation: {messages:?}"
    );
    assert_eq!(messages[1]["content"], json!("first prompt"));
    assert_eq!(messages[3]["content"], json!("second prompt"));
    assert_eq!(messages[5]["content"], json!("third prompt"));
    assert_eq!(messages[0]["role"], json!("system"));

    // 6. The saved file grew by one turn and kept the cap's shape.
    let text = std::fs::read_to_string(&files[0]).unwrap();
    assert_eq!(text.lines().count(), 4, "header plus three turns: {text}");
    assert!(text.contains("\"failed\":false"), "{text}");

    let _ = std::fs::remove_dir_all(&scratch);
}

#[test]
fn a_failed_turn_is_saved_so_work_is_not_lost() {
    let scratch = scratch("failed");
    let calls = Arc::new(AtomicUsize::new(0));
    let served = Arc::clone(&calls);
    // One good answer, the model falls over, then it is back.
    let server = FakeOllama::start(move |_| match served.fetch_add(1, Ordering::SeqCst) {
        0 => Reply::Text("only one reply is scripted".to_string()),
        1 => Reply::Status(500),
        _ => Reply::Text("recovered".to_string()),
    });
    let providers = write_providers(&scratch, &server.base_url);
    let sessions = scratch.join("sessions");

    let (ok, stdout, stderr) = run_pinchy(
        &scratch,
        &providers,
        &["--model", "fake:test", "--print", "first prompt"],
    );
    assert!(ok, "the scripted turn runs: {stderr}");
    assert!(stdout.contains("only one reply"), "{stdout}");

    // The fake server has nothing more to say, so the next turn fails —
    // and must still be persisted.
    let (ok, _stdout, stderr) = run_pinchy(
        &scratch,
        &providers,
        &["--continue", "--print", "second prompt"],
    );
    assert!(!ok, "a dead model call is an error: {stderr}");
    assert!(
        stderr.contains("returned an error") || stderr.contains("POST "),
        "the model error is reported: {stderr}"
    );

    let files = session_files(&sessions);
    assert_eq!(files.len(), 1);
    let text = std::fs::read_to_string(&files[0]).unwrap();
    assert!(
        text.contains("\"failed\":true"),
        "the failed turn is marked and kept: {text}"
    );

    // And resuming after a failure still works: the partial turn is
    // replayed without breaking the model's request shape.
    let (ok, stdout, stderr) = run_pinchy(
        &scratch,
        &providers,
        &[
            "--resume",
            files[0].file_stem().unwrap().to_string_lossy().as_ref(),
            "--print",
            "third prompt",
        ],
    );
    assert!(ok, "resume after a failure: {stderr}");
    assert!(stdout.contains("recovered"), "{stdout}");

    // What the server saw proves the partial turn was replayed intact.
    let requests = server.requests();
    assert_eq!(requests.len(), 3, "one model call per run");
    let user_counts: Vec<usize> = requests
        .iter()
        .map(|request| {
            request["messages"]
                .as_array()
                .map(|messages| {
                    messages
                        .iter()
                        .filter(|message| message["role"] == json!("user"))
                        .count()
                })
                .unwrap_or(0)
        })
        .collect();
    assert_eq!(
        user_counts,
        vec![1, 2, 3],
        "each turn carried every earlier prompt: {requests:?}"
    );

    let _ = std::fs::remove_dir_all(&scratch);
}

#[test]
fn continue_without_a_session_says_so() {
    let scratch = scratch("empty");
    let server = FakeOllama::start(|_| Reply::Text("unused".to_string()));
    let providers = write_providers(&scratch, &server.base_url);

    let (ok, _stdout, stderr) = run_pinchy(&scratch, &providers, &["--continue", "--print", "hi"]);
    assert!(!ok, "there is nothing to continue");
    assert!(
        stderr.contains("no saved session to continue"),
        "a clear message, not a panic: {stderr}"
    );

    let (ok, _stdout, stderr) = run_pinchy(
        &scratch,
        &providers,
        &["--resume", "20261212-000000-00000", "--print", "hi"],
    );
    assert!(!ok, "an unknown id is an error");
    assert!(stderr.contains("no saved session"), "{stderr}");

    let (ok, stdout, stderr) = run_pinchy(&scratch, &providers, &["sessions"]);
    assert!(ok, "listing an empty store works: {stderr}");
    assert!(stdout.contains("no saved sessions"), "{stdout}");

    // A path out of the session directory must never be honoured.
    let (ok, _stdout, stderr) = run_pinchy(
        &scratch,
        &providers,
        &["--resume", "../../etc/passwd", "--print", "hi"],
    );
    assert!(!ok);
    assert!(
        stderr.contains("characters a file name cannot hold"),
        "unsafe ids are refused: {stderr}"
    );

    let _ = std::fs::remove_dir_all(&scratch);
}

#[test]
fn a_new_model_wins_over_the_one_the_session_remembered() {
    let scratch = scratch("switch");
    let server = FakeOllama::start(|_| Reply::Text("answer".to_string()));
    let providers = write_providers(&scratch, &server.base_url);

    let (ok, _stdout, stderr) = run_pinchy(
        &scratch,
        &providers,
        &["--model", "fake:test", "--print", "first prompt"],
    );
    assert!(ok, "{stderr}");

    let (ok, stdout, stderr) = run_pinchy(
        &scratch,
        &providers,
        &[
            "--model",
            "fake:other",
            "--continue",
            "--print",
            "second prompt",
        ],
    );
    assert!(ok, "{stderr}");
    assert!(stdout.contains("answer"), "{stdout}");

    let files = session_files(&scratch.join("sessions"));
    let text = std::fs::read_to_string(&files[0]).unwrap();
    assert!(
        text.contains("\"model\":\"fake:other\""),
        "the header records the model actually used: {text}"
    );

    let _ = std::fs::remove_dir_all(&scratch);
}
