"""Run a real agent framework or memory layer over a suite and write predictions.

Output is resumable JSONL that ``memory_decision_eval --predictions`` scores,
plus a ``.meta.json`` sidecar the leaderboard reads.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

from . import __version__
from .runners import PROTOCOL_VERSION, RUNNERS, MissingDependency, load_runner
from .suites import SUITES, inputs

MOCKABLE = {"openai", "openai-agents", "langgraph"}


def _cases(args):
    if args.mcb:
        from .mcb import select
        cases, _ = select(args.mcb, args.split)
        return [dict(case_id=uid, original_interaction=row["acquire_context"],
                     candidate_update=row["candidate_update"],
                     reuse_context=row["reuse_context"], target="") for uid, row in cases.items()]
    return list(inputs(args.suite))


def _done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as stream:
        return {json.loads(line)["case_id"] for line in stream if line.strip()}


def _temperature(value: str):
    return None if value.lower() == "none" else float(value)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="memory_decision_eval.run", description=__doc__)
    parser.add_argument("--backend", choices=sorted(RUNNERS), required=True)
    parser.add_argument("--model", help="Model name or handle for the backend")
    parser.add_argument("--suite", choices=SUITES, default="full")
    parser.add_argument("--mcb", type=Path, help="Audited MCB JSONL instead of a suite")
    parser.add_argument("--split", choices=["dev", "test", "contrast"])
    parser.add_argument("--out", type=Path, required=True, help="Predictions JSONL (appended)")
    parser.add_argument("--base-url", help="OpenAI-compatible endpoint (default OPENAI_BASE_URL)")
    parser.add_argument("--temperature", type=_temperature, default=0.0,
                        help="Sampling temperature, or 'none' for models that reject it")
    parser.add_argument("--limit", type=int, help="Run at most this many new cases")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--mock", action="store_true",
                        help="Use a local keyword-baseline endpoint (wiring check, no API key)")
    parser.add_argument("--label", help="Display name on the leaderboard")
    parser.add_argument("--letta-base-url")
    parser.add_argument("--letta-embedding", help="Embedding handle for self-hosted Letta")
    parser.add_argument("--mem0-platform", action="store_true", help="Use hosted Mem0")
    parser.add_argument("--mem0-config", help="JSON config for open-source Mem0")
    parser.add_argument("--ingest-wait", type=float, help="Seconds to wait for async ingestion")
    args = parser.parse_args(argv)
    if args.mcb and not args.split:
        parser.error("--mcb needs --split")
    if args.mock and args.backend not in MOCKABLE:
        parser.error(f"--mock supports: {', '.join(sorted(MOCKABLE))}")

    options = {k: v for k, v in dict(
        temperature=args.temperature, letta_base_url=args.letta_base_url,
        letta_embedding=args.letta_embedding, mem0_platform=args.mem0_platform,
        mem0_config=args.mem0_config, ingest_wait=args.ingest_wait).items() if v is not None}

    with ExitStack() as stack:
        base_url, api_key, model = args.base_url, None, args.model
        if args.mock:
            from .runners.mock_llm import MockServer
            base_url = stack.enter_context(MockServer()).base_url
            api_key, model = "mock", model or "mock-keyword-baseline"
        if args.backend != "keyword-baseline" and not model:
            parser.error("--model is required for this backend")
        try:
            kwargs = dict(model=model, **options)
            if args.backend in MOCKABLE | {"mem0", "zep"}:
                kwargs.update(base_url=base_url, api_key=api_key)
            runner = load_runner(args.backend, **kwargs)
        except MissingDependency as error:
            parser.error(str(error))
        stack.callback(runner.close)

        cases = _cases(args)
        done = _done(args.out)
        todo = [c for c in cases if c["case_id"] not in done][: args.limit]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        meta_path = args.out.with_suffix(".meta.json")
        meta = {"package_version": __version__, "protocol": PROTOCOL_VERSION,
                **runner.describe(), "suite": None if args.mcb else args.suite,
                "mcb_split": args.split if args.mcb else None,
                # The keyword rules were written with the templates in view, so
                # like the mock they are a wiring check, not a ranked system.
                "mock": args.mock or args.backend == "keyword-baseline",
                "temperature": args.temperature,
                "label": args.label or f"{runner.name} / {model or 'rules'}"
                + (" (mock)" if args.mock else ""),
                "started": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        if done and meta_path.exists():  # resuming: keep the original start time
            meta["started"] = json.loads(meta_path.read_text(encoding="utf-8")).get(
                "started", meta["started"])
        failures = 0
        with args.out.open("a", encoding="utf-8") as out:
            for number, case in enumerate(todo, 1):
                for attempt in range(args.retries + 1):
                    try:
                        started = time.monotonic()
                        row = runner.run_case(case)
                        row["seconds"] = round(time.monotonic() - started, 2)
                        break
                    except Exception as error:  # noqa: BLE001 - report and retry any SDK error
                        print(f"[{number}/{len(todo)}] attempt {attempt + 1} failed: "
                              f"{type(error).__name__}: {error}", file=sys.stderr)
                        time.sleep(2 ** attempt)
                else:
                    failures += 1
                    continue
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(f"[{number}/{len(todo)}] {row['decision']:9} "
                      f"{[c['name'] for c in row['tool_calls']]}", file=sys.stderr)
        complete = len(_done(args.out)) == len(cases)
        meta.update(finished=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    cases=len(cases), complete=complete)
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({'complete' if complete else 'incomplete: rerun to resume'}"
          f"{f', {failures} failed' if failures else ''})", file=sys.stderr)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
