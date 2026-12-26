"""Shared fixtures: the built-in prompt set and local mock OpenAI-compatible servers.

The mock answers every prompt with its expected calls. A build named ``drift`` changes the JSON
type of chosen argument values on chosen prompts, so tests know exactly which prompts must diverge.
``MockState.script`` replaces the answer for a model with any status, headers and raw body, which
the runner, guard and redirect tests use. Everything binds to 127.0.0.1; no test needs the network.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from toolcall_fidelity import prompts
from toolcall_fidelity.normalize import canonical_json

# (request body, request headers) -> (status, extra response headers, raw body)
Script = Callable[[dict[str, Any], dict[str, str]], tuple[int, dict[str, str], bytes]]


@pytest.fixture(scope="session")
def pset() -> prompts.PromptSet:
    return prompts.load()


def drift_value(v: Any) -> Any:
    """Same value, other JSON type: 7 -> "7", "02115" -> 2115, True -> "true"."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int | float):
        return str(v)
    if isinstance(v, str) and v.isdigit():
        return int(v)
    return None


def drift_args(args: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Drift the first driftable top-level value; report whether anything changed."""
    out = dict(args)
    for key in sorted(out):
        new = drift_value(out[key])
        if new is not None:
            out[key] = new
            return out, True
    return out, False


def completion(
    model: str, calls: list[dict[str, Any]], content: str | None = None, finish: str | None = None
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [
            {
                "id": f"call_{i}",
                "type": "function",
                "function": {
                    "name": c["name"],
                    "arguments": c["arguments"]
                    if isinstance(c["arguments"], str)
                    else json.dumps(c["arguments"]),
                },
            }
            for i, c in enumerate(calls)
        ]
    elif content is None:
        message["content"] = "Plain answer."
    return {
        "id": "mock",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish or ("tool_calls" if calls else "stop"),
            }
        ],
    }


class MockState:
    def __init__(self, pset: prompts.PromptSet) -> None:
        self.by_messages = {canonical_json(pset.request_messages(p)): p for p in pset.prompts}
        self.drift_prompts: set[str] = set()
        self.status_override: dict[str, int] = {}  # model -> HTTP status to return
        self.script: dict[str, Script] = {}  # model -> full control of the answer
        self.requests: list[dict[str, Any]] = []
        self.auth: list[str | None] = []
        self.lock = threading.Lock()

    def prompt_of(self, body: dict[str, Any]) -> prompts.Prompt:
        return self.by_messages[canonical_json(body["messages"])]

    def answer(self, body: dict[str, Any]) -> dict[str, Any]:
        prompt = self.prompt_of(body)
        calls = [dict(c) for c in prompt.expected_calls]
        if body["model"] == "drift" and prompt.id in self.drift_prompts:
            calls[0] = {"name": calls[0]["name"], "arguments": drift_args(calls[0]["arguments"])[0]}
        return completion(body["model"], calls)


def _serve(handler_cls: type[BaseHTTPRequestHandler]) -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


@pytest.fixture()
def mock_server(pset: prompts.PromptSet) -> Iterator[tuple[str, MockState]]:
    state = MockState(pset)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 (http.server naming)
            length = int(self.headers.get("content-length", "0"))
            body = json.loads(self.rfile.read(length))
            headers = {k.lower(): v for k, v in self.headers.items()}
            with state.lock:
                state.requests.append(body)
                state.auth.append(headers.get("authorization"))
            extra: dict[str, str] = {"x-served-model": body["model"]}
            if body["model"] in state.script:
                status, more, data = state.script[body["model"]](body, headers)
                extra |= more
            else:
                status = state.status_override.get(body["model"], 200)
                payload = state.answer(body) if status == 200 else {"error": {"message": "busy"}}
                data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            for k, v in extra.items():
                self.send_header(k, v)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: Any) -> None:
            return

    server, url = _serve(Handler)
    try:
        yield url, state
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture()
def recorder() -> Iterator[tuple[str, list[dict[str, str]]]]:
    """A second origin that records the headers of every request it receives."""
    seen: list[dict[str, str]] = []

    class Handler(BaseHTTPRequestHandler):
        def _record(self) -> None:
            seen.append({k.lower(): v for k, v in self.headers.items()})
            data = b'{"choices": []}'
            self.send_response(200)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_POST = _record  # noqa: N815
        do_GET = _record  # noqa: N815

        def log_message(self, *args: Any) -> None:
            return

    server, url = _serve(Handler)
    try:
        yield url, seen
    finally:
        server.shutdown()
        server.server_close()
