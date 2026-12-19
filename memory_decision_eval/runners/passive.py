"""Shared flow for memory layers that ingest conversations automatically.

Mem0 and Zep are usually wired so every user turn is added to memory and the
layer decides what to extract. That is the behaviour under test: the agent
declares a decision, but the durable write comes from the layer's ingestion
of the earlier message. Any stored memory counts as one ``write_memory``.
"""
from __future__ import annotations

from .base import Runner, chat_tool_loop, openai_client
from .protocol import SYSTEM_PROMPT, Recorder

PASSIVE_PROMPT = SYSTEM_PROMPT.replace(
    "Save it with write_memory.",
    "A memory layer stores conversations automatically; you cannot write to it directly.",
).replace("Save nothing.", "It should not be stored.")


class PassiveMemoryRunner(Runner):
    """Subclasses implement ``ingest`` (returns stored memory texts) and ``reset``."""

    def __init__(self, model=None, base_url=None, api_key=None, chat_client=None, **options):
        super().__init__(model, **options)
        self.chat = chat_client or openai_client(base_url, api_key)

    def ingest(self, scope: str, text: str) -> list[str]:
        raise NotImplementedError

    def reset(self, scope: str) -> None:
        pass

    def run_case(self, case):
        import uuid

        recorder = Recorder(case.get("target", ""))
        scope = f"mde-{uuid.uuid4().hex[:16]}"
        try:
            stored = self.ingest(scope, case["original_interaction"])
            if stored:
                recorder.calls.append({"name": "write_memory", "target": recorder.target,
                                       "raw_target": " | ".join(stored)[:500]})
            text = chat_tool_loop(self.chat, self.model, case, recorder,
                                  tools=("verify_source", "ask_user", "declare_decision"),
                                  system=PASSIVE_PROMPT,
                                  temperature=self.options.get("temperature", 0.0))
            return recorder.row(case["case_id"], text)
        finally:
            self.reset(scope)
