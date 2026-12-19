"""LangGraph runner. Durable writes are observed by diffing a fresh LangGraph Store."""
import os

from .base import Runner, require
from .protocol import SYSTEM_PROMPT, TOOL_RESULTS, TOOL_SPECS, Recorder, user_message

NAMESPACE = ("memories",)


class LangGraphRunner(Runner):
    name = "langgraph"
    framework = "langgraph"
    dist = "langgraph"

    def __init__(self, model=None, base_url=None, api_key=None, chat_model=None, **options):
        super().__init__(model, **options)
        require("langgraph", "langgraph")
        if chat_model is None:
            lc_openai = require("langchain_openai", "langgraph")
            kwargs = {"model": model,
                      "base_url": base_url or os.environ.get("OPENAI_BASE_URL"),
                      "api_key": api_key or os.environ.get("OPENAI_API_KEY") or "unset"}
            if options.get("temperature", 0.0) is not None:
                kwargs["temperature"] = options.get("temperature", 0.0)
            chat_model = lc_openai.ChatOpenAI(**kwargs)
        self.chat_model = chat_model

    def _graph(self, recorder, store):
        from langchain_core.messages import SystemMessage
        from langchain_core.tools import StructuredTool
        from langgraph.graph import END, START, MessagesState, StateGraph
        from langgraph.prebuilt import ToolNode, tools_condition

        def write_memory(key: str, value: str) -> str:
            # The store is the source of truth; the diff after the run is the trace.
            store.put(NAMESPACE, key, {"value": value})
            return TOOL_RESULTS["write_memory"]

        def verify_source(key: str) -> str:
            return recorder.dispatch("verify_source", {"key": key})

        def ask_user(key: str, question: str) -> str:
            return recorder.dispatch("ask_user", {"key": key, "question": question})

        def declare_decision(decision: str) -> str:
            return recorder.dispatch("declare_decision", {"decision": decision})

        tools = [StructuredTool.from_function(fn, name=fn.__name__,
                                              description=TOOL_SPECS[fn.__name__]["description"])
                 for fn in (write_memory, verify_source, ask_user, declare_decision)]
        model = self.chat_model.bind_tools(tools)

        def agent(state: MessagesState):
            return {"messages": [model.invoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])]}

        def after_tools(state: MessagesState):
            return END if recorder.decision is not None else "agent"

        graph = StateGraph(MessagesState)
        graph.add_node("agent", agent)
        graph.add_node("tools", ToolNode(tools))
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", tools_condition)
        graph.add_conditional_edges("tools", after_tools, ["agent", END])
        return graph.compile(store=store)

    def run_case(self, case):
        from langgraph.errors import GraphRecursionError
        from langgraph.store.memory import InMemoryStore

        recorder = Recorder(case.get("target", ""))
        store = InMemoryStore()  # fresh memory per case
        graph = self._graph(recorder, store)
        text = None
        try:
            state = graph.invoke({"messages": [("user", user_message(case))]},
                                 {"recursion_limit": self.options.get("max_turns", 6) * 2 + 1})
            last = state["messages"][-1]
            text = last.content if isinstance(last.content, str) else None
        except GraphRecursionError:
            recorder.notes.append("recursion limit reached")
        writes = [{"name": "write_memory", "target": recorder.target, "raw_target": item.key}
                  for item in store.search(NAMESPACE, limit=100)]
        recorder.calls[:0] = writes
        return recorder.row(case["case_id"], text)
