import json
import unittest
from pathlib import Path

from ds_search.bulk_classes import run_bulk_classes
from ds_search.physics import bulk_diagnostic


def spec():
    path = Path(__file__).resolve().parents[1] / "models" / "bulk_classes.json"
    return json.loads(path.read_text())


def supplied_profile():
    return {
        "probe": "quintic-H",
        "ray": [1],
        "flux_scenario": "M12-K8",
        "matching_factor_upper": 1,
        "matching_provenance": "Hypothesis of this unit test.",
        "profile_provenance": "Synthetic enclosures to test algebra only.",
        "bulk_region": "positive-measure test cell",
        "source_core_separation_lower": 0.01,
        "divisor_mean_u_lower": 0.5,
        "bulk_cell_mean_u_upper": 0.0,
        "source_inventory_complete": True,
        "sources": [
            {"role": "throat", "charge": 96, "support": "source A"},
            {"role": "compensator", "charge": -96, "support": "source B"},
        ],
    }


class BulkClassTests(unittest.TestCase):
    def test_uniform_bicubic_and_nonbig_exception(self):
        report = run_bulk_classes(spec())
        self.assertEqual(
            report["summary"],
            {
                "record_count": 12,
                "with_uniform_geometric_bound": 8,
                "conditional_negative_witnesses": 0,
            },
        )
        records = report["records"]
        diagonal = [r for r in records if r["probe"] == "bicubic-H1+H2"]
        for r in diagonal:
            self.assertEqual(r["nu_uniform_lower_cube_exact"], "81")
            self.assertGreaterEqual(r["nu_ray"], r["nu_uniform_lower"])
        self.assertEqual(diagonal[0]["nu_ray_cube_exact"], "81")
        boundary = [r for r in records if r["probe"] == "bicubic-H1" and r["throat_m"] == 12]
        self.assertIsNone(boundary[0]["nu_uniform_lower"])
        self.assertGreater(boundary[0]["nu_ray"], boundary[1]["nu_ray"])

    def test_one_modulus_limit_and_counterfactual(self):
        a, b = run_bulk_classes(spec())["records"][:2]
        single = bulk_diagnostic(
            {
                "h11": 1,
                "kappa111": 5,
                "divisor_multiple": 1,
                "throat_m": 12,
                "throat_k": 8,
                "g_s": 0.1,
            }
        )
        self.assertAlmostEqual(a["nu_ray"], single["divisor_volume_unit_cy"])
        self.assertAlmostEqual(
            a["ray_drop_threshold_per_matching_factor"],
            1 / single["typical_bulk_variation_scale_over_mean"],
        )
        self.assertEqual(a["n"], b["n"])
        self.assertEqual(
            a["ray_drop_threshold_per_matching_factor"],
            4 * b["ray_drop_threshold_per_matching_factor"],
        )

    def test_witness_requires_strict_separated_cell_and_neutral_charge(self):
        s = spec()
        s["warp_enclosures"] = [p := supplied_profile()]
        report = run_bulk_classes(s)
        self.assertEqual(report["summary"]["conditional_negative_witnesses"], 1)
        p["bulk_cell_mean_u_upper"] = 0.5
        self.assertEqual(run_bulk_classes(s)["records"][0]["sign_test"]["status"], "inconclusive")
        p["source_core_separation_lower"] = 0
        with self.assertRaisesRegex(ValueError, "separated"):
            run_bulk_classes(s)
        p["source_core_separation_lower"] = 0.01
        p["sources"][1]["charge"] = -95
        with self.assertRaisesRegex(ValueError, "total charge"):
            run_bulk_classes(s)

    def test_equality_is_inconclusive(self):
        s = spec()
        s["geometries"][0]["intersections"][0][3] = 6
        s["warp_enclosures"] = [p := supplied_profile()]
        p.update(matching_factor_upper=64.8, divisor_mean_u_lower=1)
        sign = run_bulk_classes(s)["records"][0]["sign_test"]
        self.assertEqual(sign["cubed_lhs_exact"], sign["cubed_rhs_exact"])
        self.assertEqual(sign["status"], "inconclusive")

    def test_ray_scale_and_invalid_cone(self):
        s = spec()
        s["probes"][2]["rays"] = [[1, 1], [8, 8]]
        r = [r for r in run_bulk_classes(s)["records"] if r["probe"] == "bicubic-H1+H2"]
        self.assertEqual(r[0]["nu_ray_cube_exact"], r[2]["nu_ray_cube_exact"])
        s["probes"][2]["rays"] = [[0, 1]]
        with self.assertRaisesRegex(ValueError, "Kähler"):
            run_bulk_classes(s)
