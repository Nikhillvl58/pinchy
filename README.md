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
OpenRouter, DeepSeek, xAI, **NVIDIA NIM** — `integrate.api.nvidia.com/v1`
— llama.cpp, LM Studio, vLLM: anything that speaks `/chat/completions`),
and **anthropic** (`/v1/messages`). API keys come from environment
variables, never the file.

NVIDIA NIM works out of the box, including its quirks: it rejects
`stream_options` with a 400 (pinchy retries once without it, so the
answer still arrives; usage counts just don't), it answers errors as
`{"detail": "..."}` instead of OpenAI's shape (that message reaches
you), and its tool calls stream as JSON-string fragments (reassembled
like OpenAI's). `scripts/verify_providers.py` covers all three against a
faithful fake server.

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

## Sessions: keep the thread

Every finished turn is saved, so you can close the terminal and pick the
conversation back up — in the TUI or with `--print`.

```console
$ pinchy --print "read Cargo.toml and tell me the crate name"
[tool] read_file {"path":"Cargo.toml"}
The crate is named pinchy.

$ pinchy --continue --print "and which edition?"
resuming session 20261212-195230-48291 (1 turn(s), fake:test)
[tool] read_file {"path":"Cargo.toml"}
[paste]
```

- **`pinchy sessions`** lists what is saved: id, when it started, turn
  count and the model, newest first.
- **`pinchy --continue`** resumes the most recent session.
- **`pinchy --resume <id>`** resumes an older one by its id.
- In the TUI, a resumed session comes back as a scrollable transcript,
  and the status bar shows the session id. `Ctrl+L` clears the screen
  without touching what is on disk.

Sessions live in `<config dir>/pinchy/sessions/<id>.jsonl` (on Linux,
`~/.config/pinchy/sessions/`); `PINCHY_SESSION_DIR` moves that folder.
Nothing is written until a turn finishes, so opening pinchy and leaving
saves nothing. Each file is one JSON object per line:

```jsonl
{"type":"header","id":"20261212-195230-48291","started_at":"2026-12-12T19:52:30.412","model":"fake:test","system_prompt":"You are pinchy…"}
{"type":"turn","at":"2026-12-12T19:53:04.118","prompt":"read Cargo.toml","usage":{"prompt_tokens":41,"completion_tokens":17},"failed":false,"messages":[{"role":"user","content":"read Cargo.toml"},{"role":"assistant","tool_calls":[{"function":{"name":"read_file","arguments":{"path":"Cargo.toml"}}}]},{"role":"tool","tool_name":"read_file","tool_call_id":"call_read_file","content":"[package]\nname = \"pinchy\"…"},{"role":"assistant","content":"The crate is named pinchy."}]}
```

The header carries the id, the start time and the system prompt; each
turn carries the prompt, the messages that turn produced (assistant
tool calls and tool results included), the tokens it used, and whether
it ended in an answer. `failed` turns are kept on purpose: the model's
reply to a turn that died is still context. Write it out with anything
that reads JSONL.

History is bounded — a session keeps the newest
`max_history_turns` turns (50 by default) and drops the oldest, so a
conversation that runs for weeks does not grow forever. A turn that
stopped between a tool call and its result is trimmed on replay, since
providers reject that shape.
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
max_history_turns = 50   # turns a saved session keeps, oldest dropped first
system_prompt = "You are pinchy, a coding agent."

[tools]
filesystem = true
web = true
shell = false   # opt-in: can run arbitrary commands

[approvals]
auto = ["read_file", "list_dir", "fetch_url", "list_tasks", "create_task",
       "comment_task", "finish_task", "check_budget"]
require = ["write_file", "run_command"]
```

## MCP: tools from external servers

pinchy speaks [MCP](https://modelcontextprotocol.io): tools that live
outside the binary, in their own server. Configure servers in
`pinchy.toml` (or see [examples/nanolize-mcp.json](examples/nanolize-mcp.json))
and every session gets their tools — named `mcp__<server>__<tool>` —
alongside the built-ins:

```toml
[[mcp.servers]]
name = "nanolize"
command = "nanolize"       # spawned as a subprocess; JSON-RPC over stdio
args = ["serve"]

[[mcp.servers]]
name = "remote"
url = "https://mcp.example.com/mcp"   # JSON-RPC over streamable HTTP POST
```

Two transports: **stdio** (`command` + `args`, newline-delimited
JSON-RPC 2.0) and **streamable HTTP** (`url`, one POST per request).
Each server gets the `initialize` handshake, then its `tools/list`
becomes tools the model can call; arguments and results flow back
through `tools/call`. Tool output is capped like the built-ins', and a
server's `isError` results come back as failures, not text.

```console
$ pinchy mcp list        # every configured server, its transport, its tools
fakemcp (stdio: `python fake_mcp_server.py`)
  1 tool(s):
    mcp__fakemcp__repo_size — Count the repository's files and lines.
```

A server that cannot start never takes the agent down: its entry is
reported on stderr (and as `connection failed` in `mcp list`) and the
turn continues with the tools that did connect. Spawned servers live as
long as the session.

### nanolize

With the nanolize MCP server installed (`nanolize serve` on your PATH,
or described in a JSON file like
[examples/nanolize-mcp.json](examples/nanolize-mcp.json)):

```console
$ pinchy mcp list                       # confirm nanolize's tools are visible
$ pinchy nanolize ./repo                # run a turn against the server on ./repo
$ pinchy nanolize ./repo --server my-plugin.json
```

`nanolize` locates the server in this order: the JSON file passed to
`--server` (same shape as a `[[mcp.servers]]` entry, which is how you
point it at a plugin launcher on any path), a server named `nanolize`
in your `pinchy.toml`, then plain `nanolize serve` on your PATH. The
turn gets the built-in tools plus every `mcp__nanolize__*` tool and
ends with a report: what it found, what it changed (or would change,
listing concrete edits), and what is risky.
## Approvals: who says yes

pinchy's tools are real capabilities — they write files and run commands
with your permissions. The approval layer puts you (or an explicit
`--yes`) between the model and anything with a side effect.

A tool in `require` stops the turn and asks: in the TUI the prompt
replaces the input box and shows the tool and its arguments — `[y]`
once, `[a]` always for this session, `[n]` no, `Esc` no. `read_file`,
`list_dir` and `fetch_url` run unattended out of the box, together with
pinchy's own company tools, which already land in the audit log.

Three rules hold everywhere:

- **A tool that needs a yes never runs silently.** With nobody to ask
  (`--print` without `--yes`, or `pinchy run`) the call is refused and
  the refusal is what the model sees, so the answer says what did not
  happen.
- **`require` beats `auto`**, so a slip in the config cannot open a
  door.
- **Unknown names need a yes.** That is what keeps tools from an MCP
  server gated until you list them; a trailing `*` matches by prefix
  (`mcp_*` covers every MCP tool).

The lists replace the defaults wholesale, so name every tool you want
unattended. Under a company, every approval and refusal is written to
the audit log (`pinchy log`) as `tool_approved` / `tool_refused`, with
who approved it — you, `--yes`, or the session.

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
| `approvals.rs` | the auto/require policy, the prompt, `--yes`, refusal |
| `llm/` | Ollama / OpenAI / Anthropic clients, plus a scripted test model |
| `tools/` | the `Tool` trait, JSON schemas, built-ins |
| `session/` | conversations saved as JSONL, listed and resumed |
| `tui/` | interactive UI (transcript, input, status) |
| `tui/` | interactive UI (transcript, input, status, approval prompt) |
| `config.rs` | TOML config with validation |
| `mcp.rs` | the MCP client: stdio + streamable-HTTP transports, and the `mcp` / `nanolize` commands |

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
- **A tool that needs a yes never runs silently.** Unattended and
  gated is a refusal, never a quiet run.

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
  run, tool approval and tool refusal, as JSONL

Everything persists as `company.json` plus `events.jsonl` in the company
directory (`--company`, default `~/.pinchy/companies/default`), so the
board survives between runs and can be read by anything else that reads
JSON.

## Roadmap

Shipped since v0.1:

- [x] MCP client — stdio and streamable HTTP servers, `mcp__server__tool` tools, `pinchy mcp list`, `pinchy nanolize <repo>`
- [x] Any provider through `providers.json` (Ollama, OpenAI-compatible, Anthropic) with model capture
- [x] Conversation persistence and resume (`--continue`, `--resume`, `sessions`)
- [x] Per-tool approval prompts before first use
- [x] Session token counts on the status bar

Still open:

- [ ] MCP `resources/` and `prompts/` support
- [ ] Company runs use the session store
- [ ] `sessions --json`, session deletion and cross-session search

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
