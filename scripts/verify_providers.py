#!/usr/bin/env python3
"""End-to-end verification of pinchy's OpenAI and Anthropic clients.

For every case it starts `fake_provider.py` on a spare port, points a
throwaway `providers.json` + `pinchy.toml` at it, runs the real
`pinchy --print` binary against it, and asserts on stdout, stderr and
the requests the fake server received. Nothing here needs a network
connection or a model.

    python scripts/verify_providers.py [--bin path/to/pinchy]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import shutil as _shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
FAKE = os.path.join(HERE, "fake_provider.py")
MARKER = "PINCHY_PROVIDER_VERIFY_MARKER"
DEFAULT_PROMPT = "read notes.txt and tell me what is in it"
KEY = "sk-fake-provider-test"

# --- OpenAI-compatible SSE turns -----------------------------------------


def openai_text(*pieces: str, prompt: int = 123, completion: int = 45) -> list[str]:
    chunks = [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]},
    ]
    for piece in pieces:
        chunks.append({"choices": [{"index": 0, "delta": {"content": piece}}]})
    chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    chunks.append({"choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": completion}})
    return ["data: " + json.dumps(chunk) + "\n\n" for chunk in chunks] + ["data: [DONE]\n\n"]


def openai_tool_call(call_path: str, prompt: int = 40, completion: int = 11) -> list[str]:
    turns: list[str] = []
    turns.append(
        "data: "
        + json.dumps(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_openai_1",
                                    "type": "function",
                                    "function": {"name": "read_file", "arguments": ""},
                                }
                            ],
                        },
                    }
                ]
            }
        )
        + "\n\n"
    )
    for fragment in [f'{{"path":', f' "{call_path}"' + "}"]:
        turns.append(
            "data: "
            + json.dumps(
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"tool_calls": [{"index": 0, "function": {"arguments": fragment}}]},
                        }
                    ]
                }
            )
            + "\n\n"
        )
    turns.append(
        "data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}) + "\n\n"
    )
    turns.append(
        "data: "
        + json.dumps({"choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": completion}})
        + "\n\n"
    )
    return turns + ["data: [DONE]\n\n"]


def openai_error() -> list[str]:
    return [
        "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": "half an ans"}}]}) + "\n\n",
        "data: "
        + json.dumps({"error": {"message": "context length exceeded", "type": "invalid_request_error"}})
        + "\n\n",
    ]


def nim_rejects_stream_options() -> dict:
    """How NVIDIA NIM answers `stream_options`: a 400 with a `detail`."""
    return {
        "status": 400,
        "body": json.dumps(
            {"detail": "stream_options is not supported with this model"}
        ),
    }


def nim_tool_call() -> list[str]:
    """A NIM tool call: string argument fragments, `tool_calls`, no usage."""
    turns: list[str] = []
    turns.append(
        "data: "
        + json.dumps(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "chatcmpl-nim-1",
                                    "type": "function",
                                    "function": {"name": "read_file", "arguments": ""},
                                }
                            ],
                        },
                    }
                ]
            }
        )
        + "\n\n"
    )
    for fragment in ['{"path":', ' "notes.txt"}']:
        turns.append(
            "data: "
            + json.dumps(
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"tool_calls": [{"index": 0, "function": {"arguments": fragment}}]},
                        }
                    ]
                }
            )
            + "\n\n"
        )
    turns.append(
        "data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}) + "\n\n"
    )
    return turns + ["data: [DONE]\n\n"]


def nim_error() -> dict:
    """A NIM-shaped 404: the message lives in `detail`, not `error.message`."""
    return {
        "status": 404,
        "body": json.dumps({"detail": "Model nvidia/nope not found"}),
    }


# --- Anthropic SSE turns -------------------------------------------------


def anthropic_text(*pieces: str, prompt: int = 61, completion: int = 19) -> list[str]:
    frames = [
        ("message_start", {"type": "message_start", "message": {"id": "msg_1", "usage": {"input_tokens": prompt, "output_tokens": 1}}}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
    ]
    for piece in pieces:
        frames.append(
            ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": piece}})
        )
    frames.append(("content_block_stop", {"type": "content_block_stop", "index": 0}))
    frames.append(
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": completion}})
    )
    frames.append(("message_stop", {"type": "message_stop"}))
    return [f"event: {name}\ndata: " + json.dumps(payload) + "\n\n" for name, payload in frames]


def anthropic_tool_call(call_path: str, prompt: int = 52, completion: int = 14) -> list[str]:
    frames = [
        ("message_start", {"type": "message_start", "message": {"id": "msg_1", "usage": {"input_tokens": prompt, "output_tokens": 1}}}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_01", "name": "read_file", "input": {}}}),
    ]
    for fragment in ['{"path":', f' "{call_path}"' + "}"]:
        frames.append(
            ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": fragment}})
        )
    frames.append(("content_block_stop", {"type": "content_block_stop", "index": 0}))
    frames.append(
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": completion}})
    )
    frames.append(("message_stop", {"type": "message_stop"}))
    return [f"event: {name}\ndata: " + json.dumps(payload) + "\n\n" for name, payload in frames]


def anthropic_error() -> list[str]:
    return [
        "event: message_start\ndata: "
        + json.dumps({"type": "message_start", "message": {"usage": {"input_tokens": 9, "output_tokens": 1}}})
        + "\n\n",
        "event: content_block_delta\ndata: "
        + json.dumps({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "half an ans"}})
        + "\n\n",
        "event: error\ndata: "
        + json.dumps({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})
        + "\n\n",
    ]


def reframe(chunks: list[str], separator: str) -> list[str]:
    """Re-frame SSE chunks with a different line terminator (CRLF, or bare CR)."""
    joined = "".join(chunks)
    frames = joined.split("\n\n")
    out = []
    for frame in frames:
        if not frame:
            continue
        out.append(frame + separator)
    return out


def split_frames(chunks: list[str], pieces: int = 3) -> list[str]:
    """Cut every SSE frame into several TCP segments, mid-JSON."""
    out: list[str] = []
    for chunk in chunks:
        size = max(1, len(chunk) // pieces)
        for start in range(0, len(chunk), size):
            out.append(chunk[start : start + size])
    return out


def truncate_last_blank_line(chunks: list[str]) -> list[str]:
    """Drop the terminator after the last real frame, before `[DONE]`."""
    return ["".join(chunks[:-1]).rstrip("\n")]


def openai_parallel_tool_calls() -> list[str]:
    frames = [
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {"index": 0, "id": "call_a", "type": "function", "function": {"name": "read_file", "arguments": ""}},
                            {"index": 1, "id": "call_b", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}},
                        ],
                    },
                }
            ]
        },
        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"path": "notes.txt"}'}}]}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"prompt_tokens": 70, "completion_tokens": 20}},
    ]
    return ["data: " + json.dumps(frame) + "\n\n" for frame in frames] + ["data: [DONE]\n\n"]


def openai_object_arguments() -> list[str]:
    """A server that sends tool arguments as a whole object, not fragments."""
    frames = [
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_obj",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": {"path": "notes.txt"}},
                            }
                        ],
                    },
                }
            ]
        },
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
    ]
    return ["data: " + json.dumps(frame) + "\n\n" for frame in frames] + ["data: [DONE]\n\n"]


def anthropic_parallel_tool_calls() -> list[str]:
    frames = [
        ("message_start", {"type": "message_start", "message": {"usage": {"input_tokens": 70, "output_tokens": 1}}}),
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_a", "name": "read_file", "input": {}}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"path": "notes.txt"}'}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "toolu_b", "name": "list_dir", "input": {}}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{}"}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 1}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 20}}),
        ("message_stop", {"type": "message_stop"}),
    ]
    return [f"event: {name}\ndata: " + json.dumps(payload) + "\n\n" for name, payload in frames]


def anthropic_object_arguments() -> list[str]:
    """Anthropic's `input` object on content_block_start, with no deltas."""
    frames = [
        ("message_start", {"type": "message_start", "message": {"usage": {"input_tokens": 30, "output_tokens": 1}}}),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "toolu_obj", "name": "read_file", "input": {"path": "notes.txt"}},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 12}}),
        ("message_stop", {"type": "message_stop"}),
    ]
    return [f"event: {name}\ndata: " + json.dumps(payload) + "\n\n" for name, payload in frames]


# --- harness --------------------------------------------------------------


class Case:
    def __init__(self, name: str, dialect: str, turns: list[dict], checks: dict, models: list[str] | None = None) -> None:
        self.name = name
        self.dialect = dialect
        self.turns = turns
        self.checks = checks
        self.models = models or []


def start_server(dialect: str, turns: list[dict], log: str, workdir: str, models: list[str] | None = None) -> tuple[subprocess.Popen, str]:
    scenario = os.path.join(workdir, "scenario.json")
    with open(scenario, "w", encoding="utf-8") as handle:
        json.dump({"dialect": dialect, "turns": turns, "models": models or []}, handle)
    process = subprocess.Popen(
        [sys.executable, FAKE, "--script", scenario, "--log", log],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    line = process.stdout.readline()
    port = json.loads(line)["port"]
    deadline = time.time() + 10
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                if response.status == 200:
                    break
        except Exception:  # noqa: BLE001
            time.sleep(0.05)
    else:
        raise RuntimeError("fake provider never became healthy")
    return process, f"http://127.0.0.1:{port}"


def run_pinchy(
    binary: str,
    workdir: str,
    base_url: str,
    kind: str,
    prompt: str = DEFAULT_PROMPT,
    provider_models: list[str] | None = None,
) -> subprocess.CompletedProcess:
    with open(os.path.join(workdir, "providers.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "providers": {
                    "fake": {
                        "kind": kind,
                        "base_url": base_url,
                        "api_key_env": "PINCHY_FAKE_KEY",
                        # An explicit list turns discovery off, so discovery
                        # cases pass an empty one.
                        "models": ["fake-model"] if provider_models is None else provider_models,
                    }
                }
            },
            handle,
        )
    with open(os.path.join(workdir, "pinchy.toml"), "w", encoding="utf-8") as handle:
        handle.write(
            "model = \"fake:fake-model\"\n"
            "max_iterations = 4\n"
            "\n[tools]\n"
            "filesystem = true\n"
            "web = false\n"
            "shell = false\n"
        )
    with open(os.path.join(workdir, "notes.txt"), "w", encoding="utf-8") as handle:
        handle.write(f"{MARKER}\n")
    environment = dict(os.environ, PINCHY_FAKE_KEY=KEY)
    arguments = [binary]
    arguments += ["--print", prompt] if prompt is not None else ["--models"]
    arguments += [
        "--providers",
        os.path.join(workdir, "providers.json"),
        "--config",
        os.path.join(workdir, "pinchy.toml"),
    ]
    return subprocess.run(
        arguments,
        cwd=workdir,
        capture_output=True,
        text=True,
        timeout=120,
        env=environment,
    )


def check(cond: bool, label: str, detail: str = "") -> bool:
    if cond:
        print(f"    ok   {label}")
        return True
    print(f"    FAIL {label}{(': ' + detail) if detail else ''}")
    return False


def run_case(binary: str, case: Case, workdir: str) -> tuple[bool, str]:
    log = os.path.join(workdir, "requests.jsonl")
    server, base_url = start_server(case.dialect, case.turns, log, workdir, case.models)
    try:
        result = run_pinchy(
            binary,
            workdir,
            base_url,
            case.dialect,
            case.checks.get("prompt", DEFAULT_PROMPT),
            case.checks.get("provider_models"),
        )
    finally:
        server.terminate()
        server.wait(timeout=10)
    requests = []
    if os.path.exists(log):
        with open(log, encoding="utf-8") as handle:
            requests = [json.loads(line) for line in handle if line.strip()]

    out = result.stdout or ""
    err = result.stderr or ""
    print(f"  [{case.name}] exit={result.returncode}")
    ok = True
    checks = case.checks
    for label, needle in checks.get("stdout_has", []):
        ok &= check(needle in out, label, f"stdout was {out!r}")
    for label, needle in checks.get("stderr_has", []):
        ok &= check(needle in err, label, f"stderr was {err!r}")
    if "exit" in checks:
        ok &= check(result.returncode == checks["exit"], f"exit code {checks['exit']}")
    for label, needle in checks.get("stdout_lacks", []):
        ok &= check(needle not in out, label)
    for needle in checks.get("stdout_has_exactly", []):
        ok &= check(needle in out.split(), f"stdout mentions {needle}", repr(out))
    if "stdout_lines" in checks:
        ok &= check(
            [line.strip() for line in out.splitlines() if line.strip()] == checks["stdout_lines"],
            "exact stdout",
            repr(out),
        )
    ok &= check_fn(checks, requests, kind=case.dialect)
    return ok, ""


def check_fn(checks: dict, requests: list[dict], kind: str) -> bool:
    """Structural checks on what pinchy actually sent."""
    ok = True
    want = checks.get("requests") or []
    if "requests" not in checks:
        return ok
    ok &= check(len(requests) == len(want), f"{len(want)} request(s) sent", f"got {len(requests)}")
    for index, expect in enumerate(want):
        if index >= len(requests):
            break
        body = requests[index]["body"]
        if not isinstance(body, dict):
            ok &= check(False, f"request {index} body is JSON")
            continue
        label = f"request {index}"
        if "tools" in expect:
            if kind == "anthropic":
                names = [tool.get("name") for tool in body.get("tools", [])]
            else:
                names = [tool.get("function", {}).get("name") for tool in body.get("tools", [])]
            ok &= check(names == expect["tools"], f"{label} tool schemas", f"got {names}")
        if expect.get("tool_result"):
            ok &= check(
                any(message.get("role") == "tool" for message in body.get("messages", [])),
                f"{label} carries the tool result",
                json.dumps(body.get("messages"))[:400],
            )
        if expect.get("tool_use_result"):
            blocks = [
                block
                for message in body.get("messages", [])
                for block in (message.get("content") or [] if isinstance(message.get("content"), list) else [])
            ]
            ok &= check(
                any(block.get("type") == "tool_result" for block in blocks),
                f"{label} carries a tool_result block",
                json.dumps(body.get("messages"))[:400],
            )
        if expect.get("marker_in_tool_result"):
            blob = json.dumps(body)
            ok &= check(MARKER in blob, f"{label} tool result carries the file contents")
        if expect.get("call_id"):
            ok &= check(
                expect["call_id"] in json.dumps(body), f"{label} carries call id {expect['call_id']}"
            )
        if expect.get("stream"):
            ok &= check(body.get("stream") is True, f"{label} streams")
        if expect.get("include_usage"):
            ok &= check(
                body.get("stream_options", {}).get("include_usage") is True,
                f"{label} asks for usage",
                json.dumps(body.get("stream_options")),
            )
        if expect.get("no_stream_options"):
            ok &= check(
                "stream_options" not in body,
                f"{label} drops stream_options",
            )
        if expect.get("system_top_level") is not None:
            ok &= check(
                body.get("system") == expect["system_top_level"],
                f"{label} system prompt is top-level",
                repr(body.get("system"))[:200],
            )
        if expect.get("tools_anthropic"):
            ok &= check(
                all("input_schema" in tool for tool in body.get("tools", [])),
                f"{label} tools use the Anthropic shape",
                json.dumps(body.get("tools"))[:300],
            )
        if expect.get("two_results"):
            if kind == "openai":
                results = [message for message in body.get("messages", []) if message.get("role") == "tool"]
            else:
                results = [
                    block
                    for message in body.get("messages", [])
                    for block in (message.get("content") or [] if isinstance(message.get("content"), list) else [])
                    if block.get("type") == "tool_result"
                ]
            ok &= check(len(results) == 2, f"{label} carries both tool results", f"got {len(results)}")
        if expect.get("no_system_message"):
            ok &= check(
                all(message.get("role") != "system" for message in body.get("messages", [])),
                f"{label} sends no system message",
            )
    header_checks = checks.get("headers", [])
    for index, want in header_checks:
        if index >= len(requests):
            ok &= check(False, f"request {index} has headers")
            continue
        headers = {key.lower(): value for key, value in requests[index]["headers"].items()}
        for name, value in want.items():
            actual = headers.get(name.lower(), "")
            ok &= check(value in actual, f"request {index} header {name}", f"got {actual!r}")
    return ok


def build_cases(dialect: str) -> list[Case]:
    """The four requested scenarios, plus CRLF framing and an HTTP error."""
    if dialect == "openai":
        text = openai_text("Hello ", "from the fake server.")
        tool = openai_tool_call("notes.txt")
        error = openai_error()
        usage = openai_text("Token counters work.", prompt=123, completion=45)
        kind = "openai"
    else:
        text = anthropic_text("Hello ", "from the fake server.")
        tool = anthropic_tool_call("notes.txt")
        error = anthropic_error()
        usage = anthropic_text("Token counters work.", prompt=123, completion=45)
        kind = "anthropic"

    cases: list[Case] = []
    if kind == "openai":
        # NVIDIA NIM speaks the same dialect, with quirks of its own.
        cases += [
            Case(
                f"{dialect}/13-nim-stream-options-rejected",
                kind,
                [nim_rejects_stream_options(), {"chunks": text, "delay_ms": 5}],
                {
                    "stdout_has": [("the retry still answers", "Hello from the fake server.")],
                    "exit": 0,
                    "requests": [
                        {"include_usage": True, "note": "the first attempt asks for usage"},
                        {"no_stream_options": True, "note": "the retry drops stream_options"},
                    ],
                },
            ),
            Case(
                f"{dialect}/14-nim-detail-error",
                kind,
                [nim_error()],
                {
                    "stderr_has": [("the NIM message reaches the user", "Model nvidia/nope not found")],
                    "exit": 1,
                },
            ),
            Case(
                f"{dialect}/15-nim-tool-call-fragments",
                kind,
                [
                    {"chunks": nim_tool_call(), "delay_ms": 5},
                    {"chunks": text, "delay_ms": 5},
                ],
                {
                    "stdout_has": [("final answer after the tool", "Hello from the fake server.")],
                    "stderr_has": [
                        ("tool call is reported", "[tool] read_file"),
                        ("tool result is reported", "[tool] read_file [ok]"),
                    ],
                    "exit": 0,
                    "requests": [
                        {"tools": ["read_file", "write_file", "list_dir"]},
                        {"marker_in_tool_result": True},
                    ],
                },
            ),
        ]

    cases += [
        Case(
            f"{dialect}/1-plain-stream",
            kind,
            [{"chunks": text, "delay_ms": 5}],
            {
                "stdout_has": [("streamed tokens reach stdout", "Hello from the fake server.")],
                "exit": 0,
                "requests": [
                    {
                        "tools": ["read_file", "write_file", "list_dir"],
                        "stream": True,
                        "include_usage": kind == "openai",
                        "no_system_message": kind != "openai",
                    }
                ],
            },
        ),
        Case(
            f"{dialect}/2-tool-round-trip",
            kind,
            [{"chunks": tool}, {"chunks": text, "delay_ms": 5}],
            {
                "stdout_has": [("final answer after the tool", "Hello from the fake server.")],
                "stderr_has": [
                    ("tool call is reported", "[tool] read_file"),
                    ("tool result is reported", "[tool] read_file [ok]"),
                    (
                        "accumulated usage is reported",
                        "[usage] " + ("163 prompt + 56 completion" if dialect == "openai" else "113 prompt + 33 completion"),
                    ),
                ],
                "exit": 0,
                "requests": [
                    {"tools": ["read_file", "write_file", "list_dir"]},
                    {
                        "tool_result": kind == "openai",
                        "tool_use_result": kind == "anthropic",
                        "marker_in_tool_result": True,
                        "call_id": "call_openai_1" if dialect == "openai" else "toolu_01",
                    },
                ],
            },
        ),
        Case(
            f"{dialect}/3-usage-counts",
            kind,
            [{"chunks": usage}],
            {
                "stdout_has": [("answer text", "Token counters work.")],
                "stderr_has": [("print-mode usage line", "[usage] 123 prompt + 45 completion tokens")],
                "exit": 0,
            },
        ),
        Case(
            f"{dialect}/4-server-sent-error",
            kind,
            [{"chunks": error}],
            {
                "exit": 1,
                "stderr_has": [
                    ("the failure is reported", "context length exceeded" if dialect == "openai" else "Overloaded"),
                ],
            },
        ),
        Case(
            f"{dialect}/5-crlf-framing",
            kind,
            [{"chunks": reframe(text, "\r\n\r\n")}],
            {
                "stdout_has": [("CRLF-framed SSE still parses", "Hello from the fake server.")],
                "exit": 0,
            },
        ),
        Case(
            f"{dialect}/6-http-error",
            kind,
            [
                {
                    "status": 429,
                    "body": json.dumps({"error": {"message": "rate limited, slow down"}}),
                }
            ],
            {
                "exit": 1,
                "stderr_has": [
                    ("HTTP status is surfaced", "429"),
                    ("and the provider's own message", "rate limited, slow down"),
                ],
            },
        ),
        Case(
            f"{dialect}/7-frames-split-across-segments",
            kind,
            [{"chunks": split_frames(text), "delay_ms": 2}],
            {
                "stdout_has": [("frames reassemble across TCP segments", "Hello from the fake server.")],
                "exit": 0,
            },
        ),
        Case(
            f"{dialect}/8-no-trailing-blank-line",
            kind,
            [{"chunks": truncate_last_blank_line(text)}],
            {
                "stdout_has": [("the final frame is not dropped", "Hello from the fake server.")],
                # The last frame carries the usage counts.
                "stderr_has": [
                    (
                        "and its usage counts survive",
                        "[usage] 123 prompt + 45 completion tokens"
                        if dialect == "openai"
                        else "[usage] 61 prompt + 19 completion tokens",
                    )
                ],
                "exit": 0,
            },
        ),
        Case(
            f"{dialect}/9-parallel-tool-calls",
            kind,
            [
                {
                    "chunks": openai_parallel_tool_calls()
                    if dialect == "openai"
                    else anthropic_parallel_tool_calls()
                },
                {"chunks": openai_text("Did both.") if dialect == "openai" else anthropic_text("Did both.")}
            ],
            {
                "stdout_has": [("final answer after two tools", "Did both.")],
                "stderr_has": [
                    ("first tool ran", "[tool] read_file [ok]"),
                    ("second tool ran", "[tool] list_dir [ok]"),
                ],
                "exit": 0,
                "requests": [
                    {},
                    {
                        "tool_result": kind == "openai",
                        "tool_use_result": kind == "anthropic",
                        "two_results": True,
                    },
                ],
            },
        ),
        Case(
            f"{dialect}/10-object-arguments",
            kind,
            [
                {
                    "chunks": openai_object_arguments()
                    if dialect == "openai"
                    else anthropic_object_arguments()
                },
                {"chunks": openai_text("Got it.") if dialect == "openai" else anthropic_text("Got it.")}
            ],
            {
                "stdout_has": [("final answer", "Got it.")],
                "stderr_has": [("tool ran with object arguments", "[tool] read_file [ok]")],
                "exit": 0,
            },
        ),
        Case(
            f"{dialect}/11-empty-stream",
            kind,
            [{"chunks": []}],
            {
                "exit": 1,
                "stderr_has": [("an empty stream is a failure, not a silent blank", "stream")],
            },
        ),
        Case(
            f"{dialect}/12-model-discovery",
            kind,
            [],
            {
                "prompt": None,  # `pinchy --models`
                "provider_models": [],  # let discovery run, not the explicit list
                "exit": 0,
                "stdout_has": (
                    [("the models endpoint is read", "fake-model-a"), ("and the others", "fake-model-b")]
                    if dialect == "openai"
                    else []
                ),
                "stdout_has_exactly": (["fake:"] if dialect == "anthropic" else []),
            },
            models=["fake-model-a", "fake-model-b"],
        ),
    ]
    return cases


def captured_models_file() -> str | None:
    """Where `pinchy --models` records what it saw (best-effort, Windows)."""
    roaming = os.environ.get("APPDATA")
    if not roaming:
        return None
    return os.path.join(roaming, "pinchy", "models-captured.json")


def main() -> int:
    # `pinchy --models` captures what it discovers in the user's config
    # directory; leave no trace of the run behind.
    captured = captured_models_file()
    had_captured = captured is not None and os.path.exists(captured)
    try:
        return _main()
    finally:
        if captured and not had_captured:
            _shutil.rmtree(os.path.dirname(captured), ignore_errors=True)


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_bin = os.path.join(REPO, "target", "debug", "pinchy")
    if not os.path.exists(default_bin) and os.path.exists(default_bin + ".exe"):
        default_bin += ".exe"
    parser.add_argument("--bin", default=default_bin)
    parser.add_argument("--dialect", default=None, choices=["openai", "anthropic"])
    args = parser.parse_args()
    binary = os.path.abspath(args.bin)
    if not os.path.exists(binary):
        print(f"no binary at {binary}; run cargo build first", file=sys.stderr)
        return 2

    failures: list[str] = []
    dialects = [args.dialect] if args.dialect else ["openai", "anthropic"]
    for dialect in dialects:
        print(f"== {dialect} ==")
        for case in build_cases(dialect):
            safe = case.name.replace("/", "-")
            workdir = tempfile.mkdtemp(prefix=f"pinchy-verify-{safe}-")
            try:
                ok, _ = run_case(binary, case, workdir)
            except Exception as exc:  # noqa: BLE001
                print(f"  [{case.name}] raised {exc!r}")
                ok = False
            finally:
                shutil.rmtree(workdir, ignore_errors=True)
            if not ok:
                failures.append(case.name)
    print()
    if failures:
        print(f"FAILED: {len(failures)} case(s): {', '.join(failures)}")
        return 1
    print("all provider verification cases passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())