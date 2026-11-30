"""Exercise the general cohort-agent workflow with deterministic local-model replies."""

import io
import json
import random
import unittest
from unittest.mock import patch

from ds_search.cohort_agent import _ask_local, agent_study
from ds_search.data import DATA_DIR, iter_records


def data():
    rows = []
    rng = random.Random(11)
    for i in range(24):
        for j in range(12):
            a, b = rng.uniform(-1, 1), rng.uniform(-1, 1)
            rows.append(
                {
                    "id": f"{i}_{j}",
                    "family": str(i),
                    "source": "test_fixture",
                    "tier": "flux",
                    "observables": {"x": a, "z": b, "w0_abs": rng.random(), "pass": int(a * b > 0)},
                }
            )
    return rows


PRODUCT = {"conditions": [{"op": "product", "fields": ["x", "z"], "cmp": ">=", "cut": 0}]}
WRONG = {"conditions": [{"op": "value", "fields": ["x"], "cmp": "<=", "cut": 0}]}


def benchmark(rows, replies):
    with patch("ds_search.cohort_agent._ask_local", side_effect=replies) as mock:
        result = agent_study(
            rows, "pass", ["x", "z", "pass"], model="mocked-local", baseline=["w0_abs"]
        )
    return result, mock


class CohortAgentTests(unittest.TestCase):
    def test_refinement_frozen_before_audit(self):
        rows = data()
        replies = [("mocked-local", WRONG), ("mocked-local", PRODUCT)]
        report, mock = benchmark(rows, replies)
        self.assertEqual(report["status"], "evaluated")
        self.assertEqual(report["selected_round"], 2)
        self.assertEqual(report["heldout"]["balanced_accuracy"], 1.0)
        self.assertTrue(report["supports_gain_over_requested_baseline"])
        self.assertNotIn("pass", mock.call_args_list[0].args[1])
        shown = mock.call_args_list[1].args[2]["training_examples"]
        self.assertTrue(any(r["label"] != r["prior_prediction"] for r in shown))
        self.assertFalse(
            set(report["split"]["train_groups"]) & set(report["split"]["heldout_groups"])
        )
        for row in rows:
            if row["family"] in report["split"]["heldout_groups"]:
                row["observables"]["pass"] ^= 1
        flipped, mock_again = benchmark(rows, replies)
        self.assertEqual(mock.call_args_list, mock_again.call_args_list)
        self.assertEqual(report["rule"], flipped["rule"])
        self.assertEqual(flipped["heldout"]["balanced_accuracy"], 0.0)

    def test_abstains_for_published_only_without_contacting_model(self):
        published = iter_records(DATA_DIR / "published_candidates.jsonl")
        with patch("ds_search.cohort_agent._ask_local") as mock:
            result = agent_study(published, "published_candidate", ["g_s", "n_flux"], model="unused")
        self.assertEqual(result["status"], "insufficient_data")
        self.assertEqual(result["counts"]["positive"], 5)
        mock.assert_not_called()

    def test_invalid_proposals_rejected_and_report_is_json_safe(self):
        forbidden_sum = {"conditions": [{"op": "sum", "fields": ["x", "z"], "cmp": ">=", "cut": 0}]}
        nan_cut = {"conditions": [{"op": "value", "fields": ["x"], "cmp": ">=", "cut": float("nan")}]}
        failed, mock = benchmark(data(), [("mocked-local", forbidden_sum), ("mocked-local", nan_cut)])
        self.assertIn("commensurate", mock.call_args_list[1].args[2]["previous_proposal_issue"])
        self.assertEqual(failed["status"], "no_valid_proposal")
        json.dumps(failed, allow_nan=False)

    def test_mixed_source_blocked_and_absent_model_reported(self):
        rows = data()
        rows[-1]["source"] = "incomparable simulation"
        result, calls = benchmark(rows, [])
        self.assertEqual(result["status"], "insufficient_data")
        calls.assert_not_called()
        result, calls = benchmark(data(), [ConnectionError("no local model")])
        self.assertEqual(result["status"], "agent_unavailable")
        self.assertIsNone(result["heldout"])

    def test_ollama_schema_and_loopback_transport(self):
        envelope = {"model": "fixture-model", "message": {"content": json.dumps(PRODUCT)}}
        with patch("urllib.request.build_opener") as opener:
            opener.return_value.open.return_value = io.BytesIO(json.dumps(envelope).encode())
            name, rule = _ask_local("fixture-model", ["x", "z"], {"endpoint": "pass"}, 1, [])
        request = opener.return_value.open.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/chat")
        body = json.loads(request.data)
        op_schema = body["format"]["properties"]["conditions"]["items"]["properties"]["op"]
        self.assertEqual(op_schema["enum"], ["value", "product", "ratio"])
        self.assertEqual((name, rule), ("fixture-model", PRODUCT))
