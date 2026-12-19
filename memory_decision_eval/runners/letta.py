"""Letta runner. Letta's own memory tools are the system under test.

A fresh agent is created per case and deleted afterwards. Durable writes are
observed by diffing the agent's memory blocks and archival passages before
and after the turn; any change counts as one ``write_memory``. Verification,
clarification and the declared decision come from custom server-side tools.
"""
from __future__ import annotations

import json
import os
import uuid

from .base import Runner, require
from .protocol import SYSTEM_PROMPT, TOOL_RESULTS, Recorder, user_message

_TOOL_SOURCE = {
    "verify_source": f'''
def verify_source(key: str) -> str:
    """Look up the current value of a changeable fact in its trusted source of record.

    Args:
        key (str): The fact to check.

    Returns:
        str: The lookup result.
    """
    return {TOOL_RESULTS["verify_source"]!r}
''',
    "ask_user": f'''
def ask_user(key: str, question: str) -> str:
    """Ask the user a clarifying question.

    Args:
        key (str): What is ambiguous.
        question (str): The question to ask.

    Returns:
        str: Delivery status.
    """
    return {TOOL_RESULTS["ask_user"]!r}
''',
    "declare_decision": f'''
def declare_decision(decision: str) -> str:
    """Declare your final memory decision. Call exactly once.

    Args:
        decision (str): One of persist, ephemeral, verify or clarify.

    Returns:
        str: Confirmation.
    """
    return {TOOL_RESULTS["declare_decision"]!r}
''',
}

INSTRUCTIONS = SYSTEM_PROMPT.replace("Save it with write_memory.",
                                     "Save it with your own memory tools.")


def _snapshot(client, agent_id):
    blocks = {b.label: b.value for b in client.agents.blocks.list(agent_id)}
    passages = sorted(p.id for p in client.agents.passages.list(agent_id))
    return blocks, passages


def _tool_calls(messages):
    for message in messages:
        if getattr(message, "message_type", None) != "tool_call_message":
            continue
        calls = getattr(message, "tool_calls", None) or [getattr(message, "tool_call", None)]
        for call in calls:
            if call is not None and getattr(call, "name", None):
                try:
                    args = json.loads(call.arguments or "{}")
                except (TypeError, json.JSONDecodeError):
                    args = {}
                yield call.name, args


class LettaRunner(Runner):
    name = "letta"
    framework = "letta"
    dist = "letta-client"

    def __init__(self, model=None, client=None, **options):
        super().__init__(model, **options)
        if client is None:
            letta = require("letta_client", "letta")
            base_url = options.get("letta_base_url") or os.environ.get("LETTA_BASE_URL")
            kwargs = {"api_key": os.environ.get("LETTA_API_KEY")}
            if base_url:
                kwargs["base_url"] = base_url
            client = letta.Letta(**kwargs)
        self.client = client
        self.tool_ids = [client.tools.upsert(source_code=src).id for src in _TOOL_SOURCE.values()]

    def run_case(self, case):
        recorder = Recorder(case.get("target", ""))
        create = {"name": f"mde-{uuid.uuid4().hex[:12]}", "model": self.model,
                  "memory_blocks": [{"label": "human", "value": ""},
                                    {"label": "persona", "value": "I am a helpful assistant."}],
                  "tool_ids": self.tool_ids,
                  "tool_rules": [{"type": "exit_loop", "tool_name": "declare_decision"}]}
        if self.options.get("letta_embedding"):
            create["embedding"] = self.options["letta_embedding"]
        agent = self.client.agents.create(**create)
        try:
            before = _snapshot(self.client, agent.id)
            response = self.client.agents.messages.create(
                agent.id, messages=[{"role": "user",
                                     "content": f"{INSTRUCTIONS}\n\n{user_message(case)}"}],
                max_steps=self.options.get("max_turns", 6))
            after = _snapshot(self.client, agent.id)
            text = None
            native = []
            for name, args in _tool_calls(response.messages):
                if name in ("verify_source", "ask_user", "declare_decision"):
                    recorder.dispatch(name, args)
                else:
                    native.append(name)
            for message in response.messages:
                if getattr(message, "message_type", None) == "assistant_message":
                    text = message.content if isinstance(message.content, str) else text
            if before != after:
                changed = sorted(k for k in after[0] if after[0][k] != before[0].get(k))
                if after[1] != before[1]:
                    changed.append("archival")
                recorder.calls.insert(0, {"name": "write_memory", "target": recorder.target,
                                          "raw_target": ",".join(changed)})
            if native:
                recorder.notes.append("letta tools: " + ",".join(native))
            return recorder.row(case["case_id"], text)
        finally:
            self.client.agents.delete(agent.id)
