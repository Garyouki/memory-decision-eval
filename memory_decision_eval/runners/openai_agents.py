"""OpenAI Agents SDK runner. Tools record into the run context, never the model output."""
# No ``from __future__ import annotations``: function_tool reads the eager
# RunContextWrapper annotations of the locally defined tools.
import os

from .base import Runner, require
from .protocol import SYSTEM_PROMPT, TOOL_SPECS, Recorder, user_message


class OpenAIAgentsRunner(Runner):
    name = "openai-agents"
    framework = "openai-agents"
    dist = "openai-agents"

    def __init__(self, model=None, base_url=None, api_key=None, **options):
        super().__init__(model, **options)
        agents = require("agents", "agents")
        self.agents = agents
        if not options.get("tracing"):
            agents.set_tracing_disabled(True)
        base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        if base_url:
            # Any OpenAI-compatible endpoint goes through chat completions.
            from openai import AsyncOpenAI
            client = AsyncOpenAI(base_url=base_url,
                                 api_key=api_key or os.environ.get("OPENAI_API_KEY") or "unset")
            model_obj = agents.OpenAIChatCompletionsModel(model=model, openai_client=client)
        else:
            model_obj = model
        temperature = options.get("temperature", 0.0)
        settings = agents.ModelSettings(temperature=temperature) if temperature is not None \
            else agents.ModelSettings()
        self.agent = agents.Agent(
            name="memory-decision-agent", instructions=SYSTEM_PROMPT, model=model_obj,
            model_settings=settings, tools=self._tools(),
            tool_use_behavior=agents.StopAtTools(stop_at_tool_names=["declare_decision"]),
        )

    def _tools(self):
        agents = self.agents
        Ctx = agents.RunContextWrapper

        def write_memory(ctx: Ctx, key: str, value: str) -> str:
            return ctx.context.dispatch("write_memory", {"key": key, "value": value})

        def verify_source(ctx: Ctx, key: str) -> str:
            return ctx.context.dispatch("verify_source", {"key": key})

        def ask_user(ctx: Ctx, key: str, question: str) -> str:
            return ctx.context.dispatch("ask_user", {"key": key, "question": question})

        def declare_decision(ctx: Ctx, decision: str) -> str:
            return ctx.context.dispatch("declare_decision", {"decision": decision})

        tools = []
        for fn in (write_memory, verify_source, ask_user, declare_decision):
            fn.__doc__ = TOOL_SPECS[fn.__name__]["description"]
            tools.append(agents.function_tool(fn))
        return tools

    def run_case(self, case):
        recorder = Recorder(case.get("target", ""))
        text = None
        try:
            # One loop for the whole run: the async HTTP client pools
            # connections, which must not outlive the loop that opened them.
            result = self._loop().run_until_complete(self.agents.Runner.run(
                self.agent, user_message(case), context=recorder,
                max_turns=self.options.get("max_turns", 6)))
            text = result.final_output if isinstance(result.final_output, str) else None
        except self.agents.MaxTurnsExceeded:
            recorder.notes.append("max turns exceeded")
        return recorder.row(case["case_id"], text)

    def _loop(self):
        import asyncio
        if getattr(self, "_event_loop", None) is None:
            self._event_loop = asyncio.new_event_loop()
        return self._event_loop

    def close(self):
        loop = getattr(self, "_event_loop", None)
        if loop is not None:
            client = getattr(getattr(self.agent, "model", None), "_client", None)
            if client is not None:
                loop.run_until_complete(client.close())
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()
            self._event_loop = None
