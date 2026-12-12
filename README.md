<p align="center">
  <img src="assets/logo.svg" width="120" alt="pinchy">
</p>

<h1 align="center">pinchy</h1>

<p align="center">
  A small, fast AI coding agent that lives in your terminal.<br>
  Local models via <a href="https://ollama.com">Ollama</a> · streaming TUI · real tool use.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/rust-1.75%2B-orange?logo=rust" alt="Rust">
  <img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue" alt="License">
  <img src="https://img.shields.io/badge/tests-cargo%20test-brightgreen" alt="Tests">
</p>

---

## Why

Most coding agents are Electron apps, or a Node CLI that shells out to a
model. `pinchy` is one static binary: a tool-use loop, a streaming
terminal UI, and a handful of real capabilities (`read_file`,
`write_file`, `list_dir`, `fetch_url`, opt-in `run_command`). It uses
whatever model your local Ollama already serves, so nothing leaves your
machine.

## Demo

```console
$ pinchy --print "read Cargo.toml and tell me the crate name, one line"
[tool] read_file {"path":"Cargo.toml"}
[tool] read_file [ok] [package]\nname = "pinchy"...
The crate is named pinchy.
```

Interactive:

```console
$ pinchy
# type a request, Enter to send, Esc to leave; PgUp/PgDn scrolls
```

## Quickstart

1. Install [Ollama](https://ollama.com) and pull a tool-capable model:

   ```console
   $ ollama pull qwen2.5-coder:7b
   ```

2. Build and run:

   ```console
   $ cargo run --release
   ```

That's it — the defaults (`http://localhost:11434`, `qwen2.5-coder:7b`)
apply when no config file exists. Other tested models: `llama3.1:8b`,
`qwen3:8b`, `mistral:7b`.

## Configuration

Optional `pinchy.toml` (looked up in `.` then your config dir, or pass
`--config`):

```toml
model = "qwen2.5-coder:7b"
endpoint = "http://localhost:11434"
max_iterations = 12
system_prompt = "You are pinchy, a coding agent."

[tools]
filesystem = true
web = true
shell = false   # opt-in: can run arbitrary commands
```

## How it works

```
        ┌────────────────────────────┐
        │           TUI              │  ratatui + crossterm, streams tokens
        └───────────┬────────────────┘
                    │ AgentEvent (mpsc)
        ┌───────────▼────────────────┐
        │        agent loop          │  messages + tool schemas in,
        │                            │  tool results back, until the
        │                            │  model answers without calls
        └───────────┬────────────────┘
                    │
        ┌───────────▼────────────────┐
        │    OllamaClient (NDJSON)   │  POST /api/chat, stream: true
        └───────────┬────────────────┘
                    │
        ┌───────────▼────────────────┐
        │        ToolRegistry        │  read_file · write_file · list_dir
        └────────────────────────────┘  fetch_url · run_command (opt-in)
```

Module map (`src/`):

| path | role |
| --- | --- |
| `agent/` | the tool-use loop and the `AgentEvent` stream |
| `llm/ollama.rs` | Ollama streaming client, NDJSON reassembly |
| `tools/` | the `Tool` trait, JSON schemas, built-ins |
| `tui/` | interactive UI (transcript, input, status) |
| `config.rs` | TOML config with validation |

Adding a tool means implementing one trait with four methods and
registering it — the schema you return is what the model sees.

## Design notes

- **Tools are the interface.** The model only ever sees plain JSON
  schemas; the loop just feeds results back. No prompt soup.
- **Streaming everywhere.** Tokens flow from the socket to the screen
  without buffering a full response.
- **The loop has a leash.** `max_iterations` bounds model↔tool round
  trips per turn, so a confused model cannot spin forever.
- **Shell is off by default** and clearly labelled when on.
- **File tools are yours too.** They resolve paths against your working
  directory and run with your permissions — same reach as you in a
  terminal. Path containment beyond that is on the roadmap.

## Roadmap

- [ ] MCP client (tools from external servers)
- [ ] Conversation persistence and resume
- [ ] Per-tool approval prompts before first use
- [ ] Session costs (tokens in/out) in the status bar

## Development

```console
$ cargo test            # unit + integration tests
$ cargo clippy --all-targets -- -D warnings
$ cargo fmt --all -- --check
```

## License

MIT OR Apache-2.0