"""Regression checks for tier transfer, distinct-profile validation and order promotion."""
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ds_search import catalog, experiment
from ds_search.agent import validate_rule
from ds_search.analysis import rank_relations, surrogate
from ds_search.inverse import run_inverse
from ds_search.study import ROOT, read


class WorkflowTests(unittest.TestCase):
    def test_simplex_and_dual_groups(self):
        rows = list(itertools.islice(catalog.records(tier="geometry"), 4))
        self.assertEqual(rows[0]["ks_mirror_group"], rows[1]["ks_mirror_group"])
        self.assertEqual(rows[2]["ks_mirror_group"], rows[3]["ks_mirror_group"])
        r = rows[2]
        self.assertEqual(r["observables"]["simplex_max_weight"], 1)
        self.assertEqual(r["observables"]["simplex_lattice_index"], 1)
        vertices = r["payload"]["vertices"]
        self.assertEqual(
            catalog.simplex_features(vertices),
            catalog.simplex_features([[y, -x, z, t] for x, y, z, t in reversed(vertices)]),
        )

    def test_missing_measurements_and_attached_assay(self):
        query = read("queries/correction_followup.json")
        r = {
            "id": "unit",
            "source": "ks4d",
            "tier": "geometry",
            "family": "unit",
            "observables": {"h11": 1},
        }
        report = catalog.project([r], query)
        self.assertEqual(report["counts"], {"needs_measurement": 1})
        self.assertEqual(report["missing_for_followup"], {"well_bound_at_power_4p5": 1})
        params = {"w0_abs": 1e-4, "np_prefactor": 1, "np_exponent": 0.1, "uplift_d": 3e-9}
        r["payload"] = {
            "one_modulus_eft": {"geometry_id": "unit", "source": "test inputs", "parameters": params}
        }
        query["conditions"][2]["cut"] = 0.001
        self.assertEqual(catalog.project([r], query)["counts"], {"ready": 1})
        r["payload"]["one_modulus_eft"]["geometry_id"] = "wrong phase"
        with self.assertRaisesRegex(ValueError, "matching geometry_id"):
            catalog.project([r], query)

    def test_atomic_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, dest = Path(tmp) / "bad.palp", Path(tmp) / "rows.jsonl"
            source.write_text("4 5  M:6 5 N:126 5 H:101,1 [200]\n")
            dest.write_text("previous version")
            with self.assertRaises(ValueError):
                catalog.convert(source, dest)
            self.assertEqual(dest.read_text(), "previous version")

    def test_analysis_abstains_and_rejects_mixed_data(self):
        rows = [{"family": "a", "x": 1, "y": 2, "source": "one"}]
        self.assertEqual(surrogate(rows, "y", ["x"])["status"], "insufficient_data")
        self.assertEqual(rank_relations(rows, ["x", "y"])["status"], "insufficient_data")
        with self.assertRaisesRegex(ValueError, "source"):
            surrogate(rows + [{"family": "b", "x": 2, "y": 3, "source": "two"}], "y", ["x"])
        with self.assertRaises(ValueError):
            validate_rule(
                {"conditions": [{"op": "value", "fields": ["target"], "cmp": ">=", "cut": 0}]}, ["x"]
            )

    def test_sealed_audit_has_no_equivalent_training_or_feedback_profile(self):
        observed = []
        original = experiment.check_eft

        def watched(p):
            result = original(p)
            observed.append(result)
            return result

        with patch.object(experiment, "check_eft", side_effect=watched):
            report = experiment.run_experiment(read("models/eft.json"))
        train = observed[: report["development_checks"]]
        audit = observed[len(train) : len(train) + report["audit_checks"]]
        self.assertFalse({r["shape_block"] for r in train} & {r["shape_block"] for r in audit})
        keys = [
            tuple(
                r[k]
                for k in (
                    "shape_block",
                    "uplift_ratio",
                    "correction_ratio",
                    "uplift_power",
                    "correction_power",
                )
            )
            for r in train + audit
        ]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(report["continuous_challenge"]["rule"]["rows"], 120)

    def test_flux_to_certificate_uses_frozen_inputs_and_real_geometry(self):
        spec = read("models/inverse_quintic.json")
        spec.update(rounds=1, batch=3)
        report = run_inverse(spec)
        cases = report["rounds"][0]["checked"]
        self.assertEqual(len(set(r["id"] for r in cases)), len(cases))
        good = next(r for r in cases if r["checked_joint_pass"])
        self.assertEqual(good["frozen_D"], good["orders"]["params"]["D"])
        self.assertEqual(good["orders"]["chi"], 200)
        self.assertEqual(good["orders"]["params"]["kappa"], report["kappa_ray"])
        self.assertLessEqual(good["branch_distance_in_tolerance_units"], 1)
        self.assertTrue(good["period_order_4"]["joint_endpoint_preserved"])
        self.assertEqual(good["period_order_4"]["radial_orders"]["params"]["D"], good["frozen_D"])
        self.assertIsNone(good["checked_flux"]["tadpole_closes"])


if __name__ == "__main__":
    unittest.main()
