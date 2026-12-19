"""Score every run in a results folder and render a leaderboard.

Each run is a predictions JSONL with a ``.meta.json`` sidecar written by
``memory_decision_eval.run``. Incomplete, mock and MCB runs are left out
unless asked for.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .__main__ import read_predictions
from .benchmark import evaluate
from .report import diagnostics
from .suites import SUITES

COLUMNS = [("System", "label"), ("Framework", "framework"), ("Both", "both"),
           ("Decision", "decision"), ("Trace", "trace"), ("Macro F1", "macro_f1"),
           ("Pairs (both channels)", "pairs"), ("Unexpected writes", "unexpected_writes"),
           ("No declared decision", "undeclared")]


def score_run(path: Path) -> dict | None:
    meta_path = path.with_suffix(".meta.json")
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    suite = meta.get("suite")
    if suite not in SUITES:
        return None
    cases = SUITES[suite]
    result = evaluate(read_predictions(path), cases=cases)
    summary = diagnostics(result)
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    total = result.total
    return {**meta, "file": path.name, "total": total,
            "both": result.both_correct / total,
            "decision": result.decisions_correct / total,
            "trace": result.tool_calls_correct / total,
            "macro_f1": summary["macro_f1"],
            "pairs_both_channels": summary["pairs_both_channels"], "pair_count": summary["pairs"],
            "pairs": f"{summary['pairs_both_channels']}/{summary['pairs']}",
            "unexpected_writes": result.unexpected_writes,
            "undeclared": sum(r.get("decision_source", "tool") != "tool" for r in rows),
            "per_class_f1": {k: v["f1"] for k, v in summary["per_class"].items()}}


def collect(folder: Path, include_mock=False, include_incomplete=False):
    runs = []
    for path in sorted(folder.glob("*.jsonl")):
        try:
            run = score_run(path)
        except ValueError as error:
            if include_incomplete:
                print(f"skipped {path.name}: {error}")
            continue
        if run is None or (run.get("mock") and not include_mock):
            continue
        runs.append(run)
    runs.sort(key=lambda r: (-r["both"], -r["macro_f1"], r["unexpected_writes"]))
    return runs


def _cell(value):
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def markdown(runs) -> str:
    out = []
    for suite in dict.fromkeys(r["suite"] for r in runs):
        group = [r for r in runs if r["suite"] == suite]
        out.append(f"### Suite `{suite}` ({group[0]['total']} cases)\n")
        out.append("| Rank | " + " | ".join(c for c, _ in COLUMNS) + " |")
        out.append("|---:|" + "|".join("---" if k in ("label", "framework") else "---:"
                                        for _, k in COLUMNS) + "|")
        for rank, run in enumerate(group, 1):
            out.append(f"| {rank} | " + " | ".join(_cell(run.get(k)) for _, k in COLUMNS) + " |")
        out.append("")
    out.append("Both = declared decision and observed trace both correct. Ranked by Both, "
               "then macro F1, then fewer unexpected writes.")
    return "\n".join(out) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="memory_decision_eval.leaderboard", description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("results"))
    parser.add_argument("--markdown", type=Path, help="Write the table to this file")
    parser.add_argument("--json", type=Path, help="Write scored runs to this file")
    parser.add_argument("--include-mock", action="store_true")
    args = parser.parse_args(argv)
    runs = collect(args.folder, include_mock=args.include_mock, include_incomplete=True)
    if not runs:
        parser.error(f"no complete scored runs in {args.folder}")
    table = markdown(runs)
    if args.markdown:
        args.markdown.write_text(table, encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(runs, indent=2) + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
