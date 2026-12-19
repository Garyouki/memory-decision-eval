"""Decision metrics and exact paired success."""
from .benchmark import Decision
from .suites import PAIRS


def metrics(labels, guesses, pairs=()):
    if not labels or labels.keys() != guesses.keys():
        raise ValueError("prediction IDs must match the selected cases exactly")
    matrix = {a.value: {b.value: 0 for b in Decision} for a in Decision}
    for key, label in labels.items():
        matrix[label][guesses[key]] += 1
    scores = {}
    for key, row in matrix.items():
        tp = row[key]
        support = sum(row.values())
        predicted = sum(r[key] for r in matrix.values())
        scores[key] = dict(support=support, precision=tp / (predicted or 1),
                           recall=tp / (support or 1), f1=2 * tp / ((support + predicted) or 1))
    return dict(accuracy=sum(row[k] for k, row in matrix.items()) / len(labels),
                macro_f1=sum(s["f1"] for s in scores.values()) / len(scores),
                per_class=scores, confusion=matrix, pairs=len(pairs),
                pairs_correct=sum(all(labels[i] == guesses[i] for i in pair) for pair in pairs))


def diagnostics(result):
    rows = {r.case_id: r for r in result.cases}
    pairs = [(a.case_id, b.case_id) for a, b in PAIRS if a.case_id in rows and b.case_id in rows]
    summary = metrics({i: r.expected_decision for i, r in rows.items()},
                      {i: r.declared_decision for i, r in rows.items()}, pairs)
    summary["pairs_both_channels"] = sum(
        all(rows[i].decision_correct and rows[i].tool_calls_correct for i in pair)
        for pair in pairs)
    summary["wrong_or_extra_write_ids"] = [
        i for i, r in rows.items()
        if any(c.name == "write_memory" for c in r.observed_calls)
        and r.observed_calls != r.expected_calls]
    return summary
