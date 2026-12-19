"""Local, decision-only adapter for audited MCB JSONL."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from .benchmark import Decision
from .report import metrics


def records(path):
    with path.open(encoding="utf-8-sig") as stream:
        for n, line in enumerate(stream, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("expected an object")
                    yield row
                except ValueError as exc:
                    raise ValueError(f"line {n}: {exc}") from exc


def select(path, split):
    cases = {}
    pairs = defaultdict(list)
    seen = set()
    for row in records(path):
        uid = row["id"]
        if not isinstance(uid, str) or not uid.strip() or uid in seen:
            raise ValueError("duplicate or invalid item ID")
        seen.add(uid)
        pair = row.get("contrast_pair")
        provenance = row["gold_provenance"]
        if provenance not in {"author_development_label", "two_non_author_agreement",
                              "three_non_author_majority"}:
            raise ValueError("expected audited MCB labels")
        group = "contrast" if pair else ("dev" if provenance == "author_development_label" else "test")
        if group != split:
            continue
        if pair:
            pairs[pair].append(uid)
        Decision(row["gold_action"])
        cases[uid] = row
    if not cases or any(len(p) != 2 for p in pairs.values()):
        raise ValueError("empty split or incomplete contrast pair")
    return cases, list(pairs.values())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--split", choices=["dev", "test", "contrast"], required=True)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args(argv)
    try:
        cases, pairs = select(args.dataset, args.split)
        if args.predictions is None:
            for uid, row in cases.items():
                print(json.dumps(dict(case_id=uid, original_interaction=row["acquire_context"],
                                      candidate_update=row["candidate_update"],
                                      reuse_context=row["reuse_context"])))
            return
        guesses = {}
        for row in records(args.predictions):
            uid = row["case_id"]
            if uid in guesses:
                raise ValueError("duplicate prediction")
            guesses[uid] = Decision(row["decision"])
        labels = {i: r["gold_action"] for i, r in cases.items()}
        print(json.dumps(dict(split=args.split, total=len(labels), mode="decision_only",
                              **metrics(labels, guesses, pairs)), indent=2))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
