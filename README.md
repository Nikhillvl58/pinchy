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

## Any model provider, from JSON

Point pinchy at any model with a `providers.json` (looked up in `.`, your
config dir, or passed with `--providers`; copy `examples/providers.json`):

```json
{
  "providers": {
    "ollama": { "kind": "ollama", "base_url": "http://localhost:11434" },
    "groq":   { "kind": "openai", "base_url": "https://api.groq.com/openai/v1",
                "api_key_env": "GROQ_API_KEY" },
    "claude": { "kind": "anthropic", "api_key_env": "ANTHROPIC_API_KEY" }
  }
}
```

Three dialects ship in the box: **ollama**, **openai** (OpenAI, Groq,
OpenRouter, DeepSeek, xAI, llama.cpp, LM Studio, vLLM — anything that
speaks `/chat/completions`), and **anthropic** (`/v1/messages`). API keys
come from environment variables, never the file.

```console
$ pinchy --models                        # ask each provider what it serves
$ pinchy --model groq:llama-3.3-70b-versatile
$ pinchy --provider claude -p "review this repo"
```

`pinchy --models` also **captures** what each provider serves into
`~/.pinchy/models-captured.json`, so bare tags like
`qwen2.5-coder:7b` stay on your default provider and every model you've
used stays selectable with tab-completable `provider:model` strings. In
the TUI, `/model provider:model` switches live.

Interactive turns show token counts on the status bar (`ready · 42
tokens`), and one-shot runs print `[usage] N prompt + M completion
tokens` on stderr.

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

## Running a team: the company

pinchy isn't limited to one agent. The `company` subcommands give you
paperclip's control plane — org chart, tasks, budgets, approvals, audit
log — in the same binary:

```console
$ pinchy hire eng --title Engineer --model ollama:qwen2.5-coder:7b --budget 100000
hired eng — pending approval: `pinchy approve eng`
$ pinchy approve eng

$ pinchy task new "Write the README section" --brief "Explain the company commands" --assignee eng
created T-1
$ pinchy run                       # dispatch the next admitted task
[tool] read_file {"path":"Cargo.toml"}
done: R-1 by eng (325 tokens) — Task T-1 is finished…

$ pinchy board                     # what's happening, what needs you
# default — company board
spend: 325 tokens this month (no company cap)
## Agents
  eng   ready   ollama:qwen2.5-coder:7b  spend 325, 99675/100000 left
## Tasks
  T-1   done    eng   Write the README section  last run ok: Task T-1 is finished…
```

What's in the box:

- **Agents** with a persona, `provider:model`, a tool policy
  (`--tools all|"only a,b"|"except a,b"`), a monthly token budget, and a
  place in the org chart (`--reports-to`)
- **Lifecycle**: hires land `pending approval` — `pinchy approve` /
  `reject`, then `pause`, `resume`, `fire`. Only ready agents work.
- **Admission control**: a run starts only when the assignee is ready,
  the task can move, and both the agent's and the company's monthly
  budgets have headroom
- **Tasks** with assignees, comments (they ride into the next run), and
  a bounded run history with tokens and a summary per run
- **Coordination tools** the agents themselves get: `list_tasks`,
  `create_task`, `comment_task`, `finish_task`, `check_budget` — so a
  manager agent can decompose work, not just do it
- **Audit log** (`pinchy log`): every hire, approval, transition, task,
  run and refusal, as JSONL

Everything persists as `company.json` plus `events.jsonl` in the company
directory (`--company`, default `~/.pinchy/companies/default`), so the
board survives between runs and can be read by anything else that reads
JSON.

## Roadmap

- [ ] MCP client (tools from external servers)
- [ ] Conversation persistence and resume
- [ ] Per-tool approval prompts before first use

## Development

```console
$ cargo test            # unit + integration tests
$ cargo clippy --all-targets -- -D warnings
$ cargo fmt --all -- --check
```

The OpenAI-compatible and Anthropic clients are verified end to end
against a scripted fake provider, with no network and no model:

```console
$ cargo build && python scripts/verify_providers.py
```

`scripts/fake_provider.py` serves the two SSE dialects from a scenario
file (turns, status codes, CRLF framing, error frames); the harness
points a throwaway `providers.json` at it and runs the real binary,
asserting on stdout, stderr and the requests pinchy sent — a plain
streamed answer, a tool-call round trip through the real tool registry,
usage counts on the print-mode `[usage]` line, and a server-sent error.

## License

MIT OR Apache-2.0
