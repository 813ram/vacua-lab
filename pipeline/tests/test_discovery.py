"""Regression cases for cohort integrity, withheld families and rule replay."""

import json
import math
import random
import unittest

from ds_search.discovery import discover, score_rule


def sample():
    rng = random.Random(63)
    rows = []
    for family in range(36):
        for index in range(12):
            x, z = rng.gauss(0, 1), rng.gauss(0, 1)
            w = rng.uniform(0.01, 1)
            h11, h21 = rng.randrange(1, 50), rng.randrange(1, 50)
            y = int(x * z >= 0)
            rows.append(
                {
                    "id": f"{family}-{index}",
                    "tier": "calibration",
                    "source": "generator",
                    "family": str(family),
                    "observables": {
                        "x": x,
                        "z": z,
                        "w0_abs": w,
                        "w_proxy": -math.log(w),
                        "encoded": 3 - 2 * y,
                        "endpoint": y,
                        "h11": h11,
                        "h21": h21,
                        "euler": 2 * (h11 - h21),
                    },
                }
            )
    return rows


class DiscoveryTests(unittest.TestCase):
    def test_recovers_nonadditive_relation_and_replays_exactly(self):
        rows = sample()
        report = discover(
            rows,
            "endpoint",
            ["x", "z", "encoded", "w_proxy", "endpoint", "euler", "h11", "h21"],
            baseline=["w0_abs"],
        )
        self.assertEqual(report["status"], "evaluated")
        self.assertEqual(report["rule"]["conditions"][0]["op"], "product")
        self.assertTrue(report["supports_gain_over_requested_baseline"])
        self.assertEqual(set(report["dominant_variables"]), {"x", "z"})
        self.assertGreater(report["heldout"]["balanced_accuracy"], 0.95)
        self.assertLess(report["heldout"]["paired_group_randomization_p"], 0.05)
        for name in ("encoded", "w_proxy", "euler", "endpoint"):
            self.assertIn(name, report["excluded_features"])
        test = set(report["split"]["heldout_groups"])
        self.assertFalse(test.intersection(report["split"]["train_groups"]))
        rule = json.loads(json.dumps(report["rule"], allow_nan=False))
        false_positives = sum(
            score_rule(rule, row) and not row["observables"]["endpoint"]
            for row in rows
            if row["family"] in test
        )
        self.assertEqual(
            false_positives, report["heldout"]["paired_confusion_counts"]["false_positive"]
        )
        self.assertIsNone(score_rule(rule, {"x": 0.2}))
        self.assertIsNone(score_rule(rule, {"x": float("nan"), "z": 1}))

    def test_test_outcomes_cannot_change_selected_rule(self):
        rows = sample()
        report = discover(rows, "endpoint", ["x", "z"], baseline=["w0_abs"])
        test = set(report["split"]["heldout_groups"])
        for row in rows:
            if row["family"] in test:
                row["observables"]["endpoint"] ^= 1
        rerun = discover(rows, "endpoint", ["x", "z"], baseline=["w0_abs"])
        self.assertEqual(rerun["rule"], report["rule"])
        self.assertEqual(rerun["baseline_rule"], report["baseline_rule"])
        self.assertLess(rerun["heldout"]["balanced_accuracy"], 0.1)
        self.assertFalse(rerun["supports_gain_over_requested_baseline"])

    def test_rejects_mixed_evidence_missing_labels_and_partial_baseline(self):
        rows = sample()
        del rows[0]["observables"]["endpoint"]
        rows[0]["source"] = "other catalog"
        report = discover(rows, "endpoint", ["x", "z"])
        self.assertEqual(report["status"], "evaluated")
        self.assertEqual(report["counts"]["unlabeled"], 1)
        self.assertFalse(report["baseline"]["full_coverage"])
        self.assertFalse(report["supports_gain_over_requested_baseline"])
        rows[1]["source"] = "other catalog"
        mixed = discover(rows, "endpoint", ["x", "z"])
        self.assertIsNone(mixed["rule"])
        self.assertIn("mixed provenance", " ".join(mixed["reasons"]))

    def test_one_class_duplicate_id_and_too_few_geometries(self):
        rows = [
            {"id": "same", "geometry_id": str(i % 2), "x": i, "known_candidate": 1} for i in range(50)
        ]
        report = discover(rows, "known_candidate", ["x"])
        self.assertIsNone(report["rule"])
        self.assertEqual(report["counts"]["negatives"], 0)
        self.assertEqual(len(report["reasons"]), 3)

    def test_out_of_domain_ratio_and_paired_coverage(self):
        ratio = {"conditions": [{"fields": ["a", "b"], "op": "ratio", "cmp": ">=", "cut": 1}]}
        self.assertIsNone(score_rule(ratio, {"a": 1, "b": 0}))
        self.assertIsNone(score_rule(ratio, {"a": 1e308, "b": 1e-308}))
        rows = sample()
        keys = ["x", "z"]
        result = discover(rows, "endpoint", keys)
        test = set(result["split"]["heldout_groups"])
        for row in rows:
            if row["family"] in test:
                row["observables"].pop("x")
        unavailable = discover(rows, "endpoint", keys)
        self.assertEqual(unavailable["status"], "insufficient_data")
        self.assertEqual(unavailable["heldout"]["paired_rows"], 0)

    def test_local_agent_predicates_share_the_rule_evaluator(self):
        plus = {"fields": ["a", "b"], "op": "sum", "cmp": "<=", "cut": 5}
        minus = {"fields": ["a", "b"], "op": "difference", "cmp": ">=", "cut": -3}
        rule = {"conditions": [plus, minus]}
        self.assertTrue(score_rule(rule, {"observables": {"a": 1, "b": 4}}))
        self.assertFalse(score_rule(rule, {"a": 4, "b": 2}))
        self.assertIsNone(score_rule(rule, {"a": 1e308, "b": 1e308}))
        self.assertIsNone(score_rule(rule, {"a": 4}))
        with self.assertRaises(ValueError):
            score_rule({"conditions": [dict(plus, cmp="==")]}, {"a": 1, "b": 4})

    def test_bounded_window_on_sum_of_commensurate_inputs(self):
        rng = random.Random(20)
        rows = []
        for i in range(30):
            for _ in range(18):
                a, b = rng.uniform(-1, 1), rng.uniform(-1, 1)
                rows.append(
                    {"geometry_id": str(i), "a": a, "b": b, "endpoint": int(-0.45 <= a + b <= 0.45)}
                )
        report = discover(rows, "endpoint", ["a", "b"], baseline=[], additive_groups=[["a", "b"]])
        self.assertEqual([c["op"] for c in report["rule"]["conditions"]], ["sum", "sum"])
        self.assertGreater(report["heldout"]["balanced_accuracy"], 0.88)
        self.assertFalse(report["supports_gain_over_requested_baseline"])

    def test_invalid_continuous_target_requires_explicit_binary_endpoint(self):
        report = discover([{"geometry_id": "g", "energy": -2.5}], "energy", ["size"])
        self.assertEqual(report["counts"]["invalid_label"], 1)
        self.assertEqual(report["status"], "insufficient_data")
