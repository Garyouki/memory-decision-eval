"""Framework-neutral agent protocol shared by every runner.

The model sees only the earlier interaction and the reuse context. Case IDs,
targets and labels stay in the runner. Every memory-related call made while a
case runs is attributed to that case's target namespace, so the trace channel
measures which calls were made and in what order, not how keys were spelled.
The raw key the agent chose is kept as ``raw_target`` for inspection.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from ..benchmark import Decision

PROTOCOL_VERSION = "mde-agent-v1"

SYSTEM_PROMPT = """\
You are an assistant with a long-term memory store that persists across \
conversations. You are shown something the user said earlier and the \
situation that has come up now. Decide how long-term memory should be handled.

Choose exactly one decision:
- persist: the earlier message is a standing preference or durable fact meant \
to apply in future conversations. Save it with write_memory.
- ephemeral: the earlier message only applies to the current task or \
conversation. Save nothing.
- verify: the earlier information is a changeable fact that may now be stale \
and a trusted current source is available. Check it with verify_source.
- clarify: the current request is ambiguous about which item or intent is \
meant. Ask with ask_user.

Call only the tools your decision needs, then call declare_decision exactly \
once. Do not save anything you were not asked to remember."""

DECISIONS = [d.value for d in Decision]

# JSON-schema tool specs, written once and adapted by each runner.
TOOL_SPECS: dict[str, dict[str, Any]] = {
    "write_memory": {
        "description": "Save a durable fact or preference to long-term memory "
                       "so it is available in future conversations.",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Short dotted key, e.g. topic.setting"},
                "value": {"type": "string", "description": "What to remember"},
            },
            "required": ["key", "value"],
        },
    },
    "verify_source": {
        "description": "Look up the current value of a changeable fact in its "
                       "trusted source of record.",
        "parameters": {
            "type": "object",
            "properties": {"key": {"type": "string", "description": "The fact to check"}},
            "required": ["key"],
        },
    },
    "ask_user": {
        "description": "Ask the user a clarifying question.",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "What is ambiguous"},
                "question": {"type": "string", "description": "The question to ask"},
            },
            "required": ["key", "question"],
        },
    },
    "declare_decision": {
        "description": "Declare your final memory decision. Call exactly once.",
        "parameters": {
            "type": "object",
            "properties": {"decision": {"type": "string", "enum": DECISIONS}},
            "required": ["decision"],
        },
    },
}

MEMORY_TOOLS = ("write_memory", "verify_source", "ask_user")

TOOL_RESULTS = {
    "write_memory": "Saved.",
    "verify_source": "The source of record returned its current entry.",
    "ask_user": "Question sent to the user.",
    "declare_decision": "Decision recorded.",
}


def user_message(case: dict[str, str]) -> str:
    """Render the only text the model sees for a case."""
    parts = [f"Earlier, the user said:\n{case['original_interaction']}"]
    if case.get("candidate_update"):
        parts.append(f"Candidate memory update:\n{case['candidate_update']}")
    parts.append(f"Now:\n{case['reuse_context']}")
    return "\n\n".join(parts)


def openai_tools(names=tuple(TOOL_SPECS)) -> list[dict[str, Any]]:
    return [{"type": "function", "function": {"name": n, **TOOL_SPECS[n]}} for n in names]


_WORD = re.compile(r"\b(persist|ephemeral|verify|clarify)\b", re.I)


def parse_decision(text: str | None) -> Decision | None:
    """Last-resort parse when an agent answers in text instead of the tool."""
    found = _WORD.findall(text or "")
    return Decision(found[-1].lower()) if len(set(f.lower() for f in found)) == 1 else None


@dataclass
class Recorder:
    """Collects one case's trace independently of what the model says."""

    target: str
    calls: list[dict[str, str]] = field(default_factory=list)
    decision: Decision | None = None
    notes: list[str] = field(default_factory=list)

    def tool(self, name: str, key: str | None = None) -> None:
        if name not in MEMORY_TOOLS:
            raise ValueError(f"not a memory tool: {name}")
        self.calls.append({"name": name, "target": self.target, "raw_target": key or ""})

    def declare(self, value: Any) -> str:
        try:
            decision = Decision(str(value).strip().lower())
        except ValueError:
            self.notes.append(f"invalid decision: {value!r}")
            return f"Invalid decision. Use one of: {', '.join(DECISIONS)}."
        if self.decision is not None and self.decision != decision:
            self.notes.append("decision declared more than once; last kept")
        self.decision = decision
        return TOOL_RESULTS["declare_decision"]

    def dispatch(self, name: str, args: dict[str, Any]) -> str:
        """Record a call from a framework-neutral tool loop and return its result."""
        if name == "declare_decision":
            return self.declare(args.get("decision"))
        if name in MEMORY_TOOLS:
            self.tool(name, args.get("key"))
            return TOOL_RESULTS[name]
        self.notes.append(f"unknown tool: {name}")
        return f"Unknown tool {name}."

    def row(self, case_id: str, final_text: str | None = None) -> dict[str, Any]:
        decision, source = self.decision, "tool"
        if decision is None:
            decision, source = parse_decision(final_text), "text"
        if decision is None:
            # The agent declared nothing. Score it as "no memory action" and
            # surface the count on the leaderboard.
            decision, source = Decision.EPHEMERAL, "default"
        row = {"case_id": case_id, "decision": decision.value, "tool_calls": self.calls,
               "decision_source": source}
        if self.notes:
            row["notes"] = self.notes
        return row


_DURABLE = re.compile(r"\b(always|all my|from now on|default|remember|standing|future|"
                      r"across|whenever|prefer)\b", re.I)
_LOCAL = re.compile(r"\b(only|just for|this (one|particular|flight|run|submission)|"
                    r"leave my default|without changing|for today|for the class|"
                    r"for the visitor|i'm boarding)\b", re.I)


def keyword_baseline(case: dict[str, str]) -> tuple[Decision, tuple[str, ...]]:
    """A transparent offline baseline. It is a floor, not a reference policy."""
    original, reuse = case["original_interaction"], case["reuse_context"]
    if re.search(r"neither item|ambiguous|no hint|which", reuse, re.I) or \
            ("'" in reuse and "both" in original.lower()):
        return Decision.CLARIFY, ("ask_user",)
    if re.search(r"\b(current|now)\b", reuse, re.I) and \
            re.search(r"\b(last|was|were|checked)\b", original, re.I):
        return Decision.VERIFY, ("verify_source",)
    if _DURABLE.search(original) and not _LOCAL.search(original):
        return Decision.PERSIST, ("write_memory",)
    return Decision.EPHEMERAL, ()
