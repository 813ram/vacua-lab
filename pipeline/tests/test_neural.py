"""Cohort-matched neural baseline, training isolation and saved-model replay."""

import json
import math
import random
import statistics
import unittest

from ds_search.analysis import surrogate
from ds_search.neural import neural_baseline, predict_network


def fixture():
    rows = []
    rng = random.Random(420)
    for g in range(15):
        for _ in range(16):
            x = rng.uniform(-1.5, 1.5)
            rows.append(
                {
                    "family": f"g{g}",
                    "source": "fixture",
                    "tier": "flux",
                    "observables": {
                        "x": x,
                        "w0_abs": x * x,
                        "k_flux_sector": x * x,
                        "proxy_id": x * x,
                        "n_flux": 2.0,
                    },
                }
            )
    return rows


class NeuralBaselineTests(unittest.TestCase):
    def test_nonlinearity_comparators_and_replay(self):
        rows = fixture()
        fields = ["x", "n_flux"]
        report = neural_baseline(rows, "w0_abs", fields + ["w0_abs", "k_flux_sector", "proxy_id"])
        ridge = surrogate(rows, "w0_abs", fields)
        self.assertEqual(set(report["excluded"]), {"w0_abs", "k_flux_sector", "proxy_id"})
        self.assertEqual(report["training_rows"], ridge["training_rows"])
        self.assertEqual(report["heldout_rows"], ridge["heldout_rows"])
        self.assertEqual(report["mae_by_model"]["ridge"], ridge["group_mean_mae"])
        self.assertEqual(report["mae_by_model"]["median"], ridge["group_mean_baseline_mae"])
        self.assertLess(report["mae_by_model"]["neural"], 0.5 * report["mae_by_model"]["ridge"])
        model = json.loads(json.dumps(report["model"], allow_nan=False))
        for group_result in report["heldout"]:
            test = [r for r in rows if r["family"] == group_result["group"]]
            errors = [abs(predict_network(model, r) - r["observables"]["w0_abs"]) for r in test]
            self.assertEqual(statistics.mean(errors), group_result["neural_mae"])
            self.assertNotIn(group_result["group"], report["training_groups"])
        self.assertIsNone(predict_network(model, {"x": 0}))
        self.assertIsNone(predict_network(model, {"x": math.nan, "n_flux": 2}))

    def test_heldout_changes_cannot_affect_normalization_or_training(self):
        rows = fixture()
        a = neural_baseline(rows, "w0_abs", ["x"])
        test = {r["group"] for r in a["heldout"]}
        for row in rows:
            if row["family"] in test:
                row["observables"].update(x=123, w0_abs=123)
        b = neural_baseline(rows, "w0_abs", ["x"])
        self.assertEqual(a["model"], b["model"])
        self.assertNotEqual(a["mae_by_model"]["neural"], b["mae_by_model"]["neural"])

    def test_unknowns_and_mixed_provenance(self):
        rows = fixture()
        for r in rows:
            if r["family"] in ("g0", "g1", "g2"):
                r["observables"]["g_s"] = 0.1
        result = neural_baseline(rows, "g_s", ["x", "g_s"])
        self.assertEqual(result["status"], "insufficient_data")
        self.assertEqual(result["groups"], 3)
        self.assertEqual(result["complete"], 48)
        rows[0]["source"] = "unrelated model"
        with self.assertRaises(ValueError):
            neural_baseline(rows, "w0_abs", ["x"])

    def test_constant_tree_level_target(self):
        rows = fixture()
        for row in rows:
            row["observables"]["v_tree"] = 0.0
        report = neural_baseline(rows, "v_tree", ["x"])
        self.assertEqual(report["fit"]["epochs"], 0)
        self.assertTrue(report["model"]["constant_training_target"])
        self.assertEqual(report["mae_by_model"], {"neural": 0.0, "ridge": 0.0, "median": 0.0})
