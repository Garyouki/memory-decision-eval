import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from contextlib import redirect_stderr, redirect_stdout

from memory_decision_eval import SUITES, inputs
from memory_decision_eval.leaderboard import collect
from memory_decision_eval.run import main as run_main
from memory_decision_eval.runners import load_runner
from memory_decision_eval.runners.protocol import Recorder, keyword_baseline, user_message

HAS = {m: importlib.util.find_spec(m) is not None for m in ("openai", "agents", "langgraph")}
CASES = list(inputs("full"))
BY_ID = {c.case_id: c for c in SUITES["full"]}


def quiet(fn, *args):
    with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
        return fn(*args)


def expected_row(case):
    ref = BY_ID[case["case_id"]]
    return ref.expected_decision.value, [c.name for c in ref.expected_calls]


class ProtocolTests(unittest.TestCase):
    def test_prompt_hides_runner_fields(self):
        for case in CASES:
            text = user_message(case)
            self.assertNotIn(case["case_id"], text)
            self.assertNotIn(case["target"], text)

    def test_recorder(self):
        rec = Recorder("a.b")
        self.assertIn("Invalid", rec.dispatch("declare_decision", {"decision": "maybe"}))
        rec.dispatch("verify_source", {"key": "x"})
        rec.dispatch("declare_decision", {"decision": "Verify"})
        row = rec.row("id")
        self.assertEqual(row["decision"], "verify")
        self.assertEqual(row["tool_calls"], [{"name": "verify_source", "target": "a.b",
                                              "raw_target": "x"}])
        self.assertEqual(Recorder("t").row("id", "I choose clarify.")["decision_source"], "text")
        self.assertEqual(Recorder("t").row("id", "persist or verify?")["decision_source"],
                         "default")

    def test_keyword_baseline_is_not_trivial_on_smoke(self):
        decisions = {c.case_id: keyword_baseline(r)[0] for c, r in
                     zip(SUITES["smoke"], inputs("smoke"))}
        self.assertEqual(len(set(decisions.values())), 4)


class FakeLetta:
    """Records the calls the Letta runner makes and simulates memory edits."""

    def __init__(self, edit_memory):
        self.edit_memory, self.deleted, self.blocks = edit_memory, [], {}
        self.tools = NS(upsert=lambda source_code: NS(id=source_code.split("(")[0].split()[-1]))
        self.agents = NS(create=self._create, delete=self.deleted.append,
                         blocks=NS(list=lambda aid: [NS(label=k, value=v)
                                                     for k, v in self.blocks.items()]),
                         passages=NS(list=lambda aid: []),
                         messages=NS(create=self._message))

    def _create(self, **kwargs):
        assert kwargs["tool_rules"][0]["tool_name"] == "declare_decision"
        self.blocks = {b["label"]: b["value"] for b in kwargs["memory_blocks"]}
        return NS(id="agent-1")

    def _message(self, agent_id, messages, max_steps):
        text = messages[0]["content"]
        case = {"original_interaction": text.split("said:\n")[1].split("\n\nNow:")[0],
                "reuse_context": text.split("Now:\n")[1]}
        decision, tools = keyword_baseline(case)
        calls = []
        for tool in tools:
            if tool == "write_memory":
                if self.edit_memory:
                    self.blocks["human"] = "prefers this"
                calls.append(NS(name="memory_insert", arguments="{}"))
            else:
                calls.append(NS(name=tool, arguments='{"key": "k"}'))
        calls.append(NS(name="declare_decision",
                        arguments=json.dumps({"decision": decision.value})))
        out = [NS(message_type="tool_call_message", tool_call=c) for c in calls]
        return NS(messages=out + [NS(message_type="assistant_message", content="ok")])


class FakeMem0:
    def __init__(self):
        self.store = {}

    def add(self, messages, user_id):
        decision, _ = keyword_baseline({"original_interaction": messages[0]["content"],
                                        "reuse_context": ""})
        if decision.value == "persist":
            self.store[user_id] = ["User prefers this"]
            return {"results": [{"id": "1", "memory": "User prefers this", "event": "ADD"}]}
        return {"results": []}

    def delete_all(self, user_id):
        self.store.pop(user_id, None)


class RunnerTests(unittest.TestCase):
    def assert_perfect_on(self, runner, cases):
        for case in cases:
            row = runner.run_case(case)
            decision, names = expected_row(case)
            self.assertEqual(row["decision"], decision, case)
            self.assertEqual([c["name"] for c in row["tool_calls"]], names, case)
            self.assertTrue(all(c["target"] == case["target"] for c in row["tool_calls"]))

    def test_letta_observes_memory_by_diff(self):
        fake = FakeLetta(edit_memory=True)
        runner = load_runner("letta", model="openai/x", client=fake)
        self.assert_perfect_on(runner, CASES[:8])
        self.assertEqual(len(fake.deleted), 8)
        # A memory tool call that changed nothing is not a write.
        quiet_runner = load_runner("letta", model="openai/x", client=FakeLetta(edit_memory=False))
        row = quiet_runner.run_case(CASES[0])
        self.assertEqual(row["tool_calls"], [])
        self.assertIn("memory_insert", row["notes"][0])

    @unittest.skipUnless(HAS["openai"], "openai not installed")
    def test_mem0_passive_ingestion(self):
        from memory_decision_eval.runners.mock_llm import MockServer
        with MockServer() as server:
            memory = FakeMem0()
            runner = load_runner("mem0", model="m", base_url=server.base_url, api_key="k",
                                 memory=memory)
            self.assert_perfect_on(runner, CASES[:8])
            self.assertEqual(memory.store, {})

    @unittest.skipUnless(HAS["openai"] and importlib.util.find_spec("zep_cloud"),
                         "openai or zep-cloud not installed")
    def test_zep_counts_graph_facts(self):
        from memory_decision_eval.runners.mock_llm import MockServer
        texts, deleted = {}, []

        def add_messages(thread_id, messages):
            texts[thread_id] = messages[0].content

        def edges(user_uuid):
            case = {"original_interaction": texts["t-" + user_uuid], "reuse_context": ""}
            return [NS(fact="User prefers this")] \
                if keyword_baseline(case)[0].value == "persist" else []

        zep = NS(user=NS(create=lambda user_id, first_name: NS(uuid_=user_id),
                         delete=deleted.append),
                 thread=NS(create=lambda user_uuid: NS(uuid_="t-" + user_uuid),
                           add_messages=add_messages,
                           list_episodes=lambda tid: [NS(processed=True)]),
                 graph=NS(edge=NS(list=edges)))
        with MockServer() as server:
            runner = load_runner("zep", model="m", base_url=server.base_url, api_key="k",
                                 zep_client=zep)
            self.assert_perfect_on(runner, CASES[:8])
        self.assertEqual(len(deleted), 8)

    @unittest.skipUnless(all(HAS.values()), "framework extras not installed")
    def test_frameworks_against_mock_endpoint(self):
        from memory_decision_eval.runners.mock_llm import MockServer
        with MockServer() as server:
            for name in ("openai", "openai-agents", "langgraph"):
                with self.subTest(name):
                    runner = load_runner(name, model="mock", base_url=server.base_url,
                                         api_key="k")
                    self.assert_perfect_on(runner, CASES[:8])
                    runner.close()


class CliTests(unittest.TestCase):
    def test_resume_and_leaderboard(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "kw.jsonl"
            args = ["--backend", "keyword-baseline", "--suite", "contrast", "--out", str(out)]
            quiet(run_main, args + ["--limit", "5"])
            meta = json.loads(out.with_suffix(".meta.json").read_text())
            self.assertFalse(meta["complete"])
            self.assertEqual(collect(Path(folder), include_mock=True), [])
            quiet(run_main, args)
            self.assertEqual(len(out.read_text().splitlines()), 48)
            self.assertEqual(collect(Path(folder)), [])  # rules are not ranked
            runs = collect(Path(folder), include_mock=True)
            self.assertEqual(runs[0]["total"], 48)
            self.assertEqual(runs[0]["undeclared"], 0)
