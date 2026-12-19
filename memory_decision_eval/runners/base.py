"""Runner interface, registry and a plain OpenAI-compatible tool loop."""
from __future__ import annotations

from importlib import import_module, metadata
import json
import os
from typing import Any

from .protocol import SYSTEM_PROMPT, Recorder, keyword_baseline, openai_tools, user_message


class MissingDependency(RuntimeError):
    pass


def require(module: str, extra: str):
    try:
        return import_module(module)
    except ImportError as error:
        raise MissingDependency(
            f"{module} is not installed. Run: pip install 'memory-decision-eval[{extra}]'"
        ) from error


def version_of(dist: str) -> str:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return "unknown"


class Runner:
    """Runs one case at a time with fresh memory and returns a prediction row."""

    name = "base"
    framework = "none"
    dist: str | None = None

    def __init__(self, model: str | None = None, **options: Any):
        self.model = model
        self.options = options

    def run_case(self, case: dict[str, str]) -> dict[str, Any]:
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "framework": self.framework,
                "framework_version": version_of(self.dist) if self.dist else None,
                "model": self.model}

    def close(self) -> None:
        pass


class KeywordBaseline(Runner):
    """Deterministic regex policy. Offline floor for the leaderboard and CI."""

    name = "keyword-baseline"

    def run_case(self, case):
        recorder = Recorder(case.get("target", ""))
        decision, tools = keyword_baseline(case)
        for tool in tools:
            recorder.tool(tool, case.get("target"))
        recorder.declare(decision.value)
        return recorder.row(case["case_id"])


def openai_client(base_url: str | None = None, api_key: str | None = None):
    openai = require("openai", "openai")
    return openai.OpenAI(base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
                         api_key=api_key or os.environ.get("OPENAI_API_KEY") or "unset")


def chat_tool_loop(client, model: str, case: dict[str, str], recorder: Recorder, *,
                   tools=("write_memory", "verify_source", "ask_user", "declare_decision"),
                   system: str = SYSTEM_PROMPT, max_turns: int = 6,
                   temperature: float | None = 0.0) -> str | None:
    """Run an OpenAI-compatible chat-completions tool loop and record every call."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_message(case)},
    ]
    extra = {} if temperature is None else {"temperature": temperature}
    text = None
    for _ in range(max_turns):
        response = client.chat.completions.create(
            model=model, messages=messages, tools=openai_tools(tools), **extra)
        message = response.choices[0].message
        text = message.content
        calls = message.tool_calls or []
        messages.append({"role": "assistant", "content": message.content,
                         "tool_calls": [c.model_dump() if hasattr(c, "model_dump") else c
                                        for c in calls] or None})
        if not calls:
            break
        for call in calls:
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
                recorder.notes.append(f"unparseable arguments for {call.function.name}")
            name = call.function.name
            result = recorder.dispatch(name, args) if name in tools else f"Unknown tool {name}."
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
        if recorder.decision is not None:
            break
    return text


class OpenAIChat(Runner):
    """No framework: the raw model behind an OpenAI-compatible endpoint."""

    name = "openai"
    framework = "openai-chat-completions"
    dist = "openai"

    def __init__(self, model=None, base_url=None, api_key=None, **options):
        super().__init__(model, **options)
        self.client = openai_client(base_url, api_key)

    def run_case(self, case):
        recorder = Recorder(case.get("target", ""))
        text = chat_tool_loop(self.client, self.model, case, recorder,
                              temperature=self.options.get("temperature", 0.0))
        return recorder.row(case["case_id"], text)


RUNNERS = {
    "keyword-baseline": f"{__name__}:KeywordBaseline",
    "openai": f"{__name__}:OpenAIChat",
    "openai-agents": "memory_decision_eval.runners.openai_agents:OpenAIAgentsRunner",
    "langgraph": "memory_decision_eval.runners.langgraph:LangGraphRunner",
    "letta": "memory_decision_eval.runners.letta:LettaRunner",
    "mem0": "memory_decision_eval.runners.mem0:Mem0Runner",
    "zep": "memory_decision_eval.runners.zep:ZepRunner",
}


def load_runner(name: str, **kwargs) -> Runner:
    module, _, attr = RUNNERS[name].partition(":")
    return getattr(import_module(module), attr)(**kwargs)
