"""Zep runner. The earlier message is added to a thread; extracted graph facts count as writes.

Zep keeps every message as an episode, so episodes alone are not counted.
A write is any fact (edge) in the user's graph once ingestion finishes.
"""
from __future__ import annotations

import os
import time

from .base import require
from .passive import PassiveMemoryRunner


class ZepRunner(PassiveMemoryRunner):
    name = "zep"
    framework = "zep-cloud"
    dist = "zep-cloud"

    def __init__(self, model=None, base_url=None, zep_client=None, **options):
        super().__init__(model, base_url=base_url, **options)
        if zep_client is None:
            zep = require("zep_cloud.client", "zep")
            zep_client = zep.Zep(api_key=os.environ.get("ZEP_API_KEY"))
        self.zep = zep_client
        self._users: dict[str, str] = {}

    def ingest(self, scope, text):
        from zep_cloud.types import AddMessage

        user = self.zep.user.create(user_id=scope, first_name="Case")
        self._users[scope] = user.uuid_
        thread = self.zep.thread.create(user_uuid=user.uuid_)
        self.zep.thread.add_messages(thread.uuid_, messages=[
            AddMessage(role="user", name="User", content=text)])
        deadline = time.monotonic() + float(self.options.get("ingest_wait", 120))
        while time.monotonic() < deadline:
            episodes = list(self.zep.thread.list_episodes(thread.uuid_))
            if episodes and all(e.processed for e in episodes):
                break
            time.sleep(2)
        else:
            raise TimeoutError("Zep ingestion did not finish in time")
        return [edge.fact for edge in self.zep.graph.edge.list(user.uuid_)]

    def reset(self, scope):
        uid = self._users.pop(scope, None)
        if uid:
            self.zep.user.delete(uid)
