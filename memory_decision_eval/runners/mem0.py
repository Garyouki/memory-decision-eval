"""Mem0 runner: open-source ``Memory`` by default, the hosted platform with --mem0-platform."""
from __future__ import annotations

import json
import os
import tempfile

from .base import require
from .passive import PassiveMemoryRunner

WRITE_EVENTS = {"ADD", "UPDATE"}


def default_config(model, base_url, path):
    llm = {"model": model}
    embed = {"model": "text-embedding-3-small"}
    if base_url:
        llm["openai_base_url"] = embed["openai_base_url"] = base_url
    return {"llm": {"provider": "openai", "config": llm},
            "embedder": {"provider": "openai", "config": embed},
            "vector_store": {"provider": "qdrant",
                             "config": {"collection_name": "mde", "path": path, "on_disk": False}}}


class Mem0Runner(PassiveMemoryRunner):
    name = "mem0"
    framework = "mem0"
    dist = "mem0ai"

    def __init__(self, model=None, base_url=None, memory=None, **options):
        super().__init__(model, base_url=base_url, **options)
        self.platform = bool(options.get("mem0_platform"))
        if memory is None:
            mem0 = require("mem0", "mem0")
            if self.platform:
                memory = mem0.MemoryClient(api_key=os.environ.get("MEM0_API_KEY"))
            else:
                if options.get("mem0_config"):
                    with open(options["mem0_config"], encoding="utf-8") as stream:
                        config = json.load(stream)
                else:
                    self._tmp = tempfile.TemporaryDirectory()
                    config = default_config(model, base_url or os.environ.get("OPENAI_BASE_URL"),
                                            self._tmp.name)
                memory = mem0.Memory.from_config(config)
        self.memory = memory

    def describe(self):
        return {**super().describe(), "framework": "mem0-platform" if self.platform else "mem0"}

    def ingest(self, scope, text):
        messages = [{"role": "user", "content": text}]
        if self.platform:
            return self._platform_ingest(scope, messages)
        result = self.memory.add(messages, user_id=scope)
        rows = result.get("results", result) if isinstance(result, dict) else result
        return [r.get("memory", "") for r in rows or []
                if isinstance(r, dict) and r.get("event", "ADD") in WRITE_EVENTS]

    def _platform_ingest(self, scope, messages):
        # The hosted add is processed asynchronously: poll the user's memories.
        import time

        self.memory.add(messages, user_id=scope)
        deadline = time.monotonic() + float(self.options.get("ingest_wait", 30))
        found: list[str] = []
        while time.monotonic() < deadline:
            time.sleep(2)
            result = self.memory.get_all(filters={"user_id": scope})
            rows = result.get("results", result) if isinstance(result, dict) else result
            current = [r.get("memory", "") for r in rows or [] if isinstance(r, dict)]
            if current and current == found:
                break  # stable across two polls
            found = current
        return found

    def reset(self, scope):
        self.memory.delete_all(user_id=scope)
