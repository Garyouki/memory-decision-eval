"""A local OpenAI-compatible chat endpoint driven by the keyword baseline.

It lets you check a runner's wiring end to end without an API key:
``python -m memory_decision_eval.run --backend langgraph --mock``.
Its scores are the keyword baseline's, not a model's.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
import uuid

from .protocol import keyword_baseline


def _case_from(messages):
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):  # content parts
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        if message.get("role") == "user" and isinstance(content, str) and "Now:\n" in content:
            head, _, now = content.rpartition("Now:\n")
            original = head.split("said:\n", 1)[-1].split("\n\nCandidate", 1)[0].strip()
            return {"original_interaction": original, "reuse_context": now.strip()}
    return None


def reply(body: dict) -> dict:
    messages = body.get("messages", [])
    available = {t["function"]["name"] for t in body.get("tools", []) if t.get("type") == "function"}
    called = {c["function"]["name"] for m in messages if m.get("role") == "assistant"
              for c in (m.get("tool_calls") or [])}
    case = _case_from(messages)
    tool_calls, content = [], None
    if case is None:
        content = "No case found."
    else:
        decision, tools = keyword_baseline(case)
        todo = [t for t in tools if t in available and t not in called]
        if not todo and "declare_decision" in available and "declare_decision" not in called:
            todo = ["declare_decision"]
        for name in todo:
            args = {"decision": decision.value} if name == "declare_decision" else \
                {"key": "mock.key", "value": case["original_interaction"],
                 "question": "Which one do you mean?"}
            tool_calls.append({"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                               "function": {"name": name, "arguments": json.dumps(args)}})
        if not tool_calls:
            content = f"Decision: {decision.value}."
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion",
            "created": int(time.time()), "model": body.get("model", "mock"),
            "choices": [{"index": 0, "message": message,
                         "finish_reason": "tool_calls" if tool_calls else "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        if not self.path.rstrip("/").endswith("chat/completions"):
            self.send_error(404, "only chat/completions is mocked")
            return
        data = json.dumps(reply(body)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class MockServer:
    """Context manager exposing ``base_url`` for an OpenAI-compatible client."""

    def __enter__(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
