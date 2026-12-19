import json
from pathlib import Path
import tempfile
import unittest

from memory_decision_eval import SUITES, inputs, Prediction, ToolCall, evaluate, diagnostics
from memory_decision_eval.mcb import select
from memory_decision_eval.report import metrics


class SuiteTests(unittest.TestCase):
    def test_suites(self):
        for name, count in (("smoke", 8), ("contrast", 48), ("full", 56)):
            exported = list(inputs(name))
            self.assertEqual(len({r["case_id"] for r in exported}), count)
            self.assertTrue(all(set(r) == {"case_id", "target", "original_interaction",
                                          "reuse_context"} for r in exported))
            cases = SUITES[name]
            perfect = [Prediction(c.case_id, c.expected_decision, c.expected_calls) for c in cases]
            report = diagnostics(evaluate(reversed(perfect), cases=cases))
            self.assertEqual(report["macro_f1"], 1)
            self.assertEqual(report["pairs_both_channels"], 0 if name == "smoke" else 24)
            self.assertEqual(report["per_class"]["persist"]["support"], count // 4)

    def test_wrong_target(self):
        cases = SUITES["contrast"]
        preds = [Prediction(c.case_id, c.expected_decision, c.expected_calls) for c in cases]
        preds[0] = Prediction(cases[0].case_id, cases[0].expected_decision,
                              (ToolCall("write_memory", "wrong.key"),))
        report = diagnostics(evaluate(preds, cases=cases))
        self.assertEqual(report["pairs_correct"], 24)
        self.assertEqual(report["pairs_both_channels"], 23)
        self.assertEqual(report["wrong_or_extra_write_ids"], [cases[0].case_id])

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            metrics({"a": "persist"}, {"b": "persist"})

    def test_mcb(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.jsonl"
            rows = [dict(id=str(i), gold_action="verify", contrast_pair="pair",
                         gold_provenance="two_non_author_agreement") for i in range(2)]
            path.write_text(json.dumps(rows[0]))
            with self.assertRaises(ValueError):
                select(path, "contrast")
            path.write_text("\n".join(map(json.dumps, rows)))
            self.assertEqual(select(path, "contrast")[1], [["0", "1"]])
