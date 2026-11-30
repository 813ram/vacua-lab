"""Checks tied to published equations and common failure modes."""
import copy
import json
import math
from pathlib import Path
import unittest

from ds_search.data import DATA_DIR, iter_ks
from ds_search.physics import bulk_diagnostic, check_eft, check_flux, eft_proposals, run_model
from ds_search.tree import tree_point
from ds_search.quintic import check_geometry, check_quintic, compare_period_order, periods


MODELS = Path(__file__).resolve().parents[1] / "models"


class PhysicsTests(unittest.TestCase):
    def test_kst_diagonal_branch_and_tadpole(self):
        # KST eqs. 8.7, 8.11 for a=-d and Im(S)=Im(U).
        kw = {"rr_a": 2, "rr_b0": 8, "ns_c0": 2, "ns_minus_d": 2}
        row = check_flux(kw)
        self.assertAlmostEqual(row["u_im"], math.sqrt(2))
        self.assertAlmostEqual(row["s_im"], row["u_im"])
        self.assertEqual(row["n_flux_cover"], 28)
        self.assertEqual(row["n_d3_required"], 2)
        self.assertEqual(row["flux_sector_pass"], 1)
        self.assertLess(row["fterm_relative_residual"], 1e-13)
        self.assertIsNone(row["reduced_ds"])
        self.assertEqual(check_flux({**kw, "rr_a": 6})["flux_sector_pass"], 0)
        self.assertFalse(check_flux({**kw, "rr_a": 1})["even_flux"])
        with self.assertRaises(ValueError):
            check_flux({**kw, "rr_a": 2.4})

    def test_kklt_reference_and_reoptimization(self):
        spec = json.loads((MODELS / "kklt_reference.json").read_text())
        ads, ds = run_model(spec)["records"]
        self.assertEqual(ads["reduced_ds"], 0)
        self.assertEqual(ds["reduced_ds"], 1)
        self.assertAlmostEqual(ds["tau_min"], 114.8941861, places=5)
        self.assertAlmostEqual(ds["tau_barrier"], 139.2815726, places=5)
        x, a, w, D = ds["tau_min"], 0.1, -1e-4, 3e-9
        exp = math.exp(-a * x)
        # Verify expansion against the original supergravity formula before cancellation.
        W = w + exp
        Dt = -a * exp - 3 * W / (2 * x)
        direct = (4 * x * x * Dt**2 / 3 - 3 * W**2) / (2 * x) ** 3 + D / x**3
        self.assertAlmostEqual(ds["v_min"] / direct, 1, places=11)
        self.assertGreater(ds["m2_axion"], 0)
        self.assertGreater(ds["m2_radial"], 0)
        delta = ds["correction_bound"]["extra_abs_correction_ratio_strictly_below"]
        self.assertGreater(delta, 0)
        proposal = list(eft_proposals(spec))[1]
        for coefficient in (-0.99 * delta, 0.99 * delta):
            shifted = check_eft({**proposal, "correction_ratio": coefficient})
            self.assertEqual(shifted["reduced_ds"], 1)
            self.assertNotEqual(shifted["tau_min"], ds["tau_min"])
        self.assertEqual(check_eft({**proposal, "uplift_d": 2e-7})["reduced_ds"], 0)
        with self.assertRaises(ValueError):
            check_eft({**proposal, "uplift_ratio": 0})
        with self.assertRaises(ValueError):
            check_eft({**proposal, "w0_abs": 1.1})

    def test_identifiers_follow_physical_inputs(self):
        pars = {"w0_abs": 1e-4, "np_prefactor": 1, "np_exponent": 0.1, "uplift_ratio": 1.25}
        row = check_eft(pars)
        self.assertEqual(
            row["record_id"],
            check_eft({**pars, "np_prefactor": 1.0, "correction_ratio": 0})["record_id"],
        )
        self.assertNotEqual(row["record_id"], check_eft({**pars, "uplift_ratio": 1.4})["record_id"])

    def test_quintic_kahler_geometry_and_charges(self):
        spec = json.loads((MODELS / "quintic_tree.json").read_text())
        one, two = run_model(spec)["records"]
        self.assertAlmostEqual(one["volume_einstein"], 5 * 2**3 / 6)
        self.assertEqual(one["basis_divisor_volumes"], [10])
        self.assertEqual(two["volume_einstein"] / one["volume_einstein"], 8)
        self.assertTrue(one["d7_tadpole"]["closes"])
        self.assertTrue(one["d3_tadpole"]["closes_against_supplied_budget"])
        self.assertAlmostEqual(one["action_probes"][0]["real_action"], 20 * math.pi)
        self.assertIsNone(one["action_probes"][1]["nonperturbative_term_established"])
        bad = {**spec["branes"], "d7_stacks": [], "n_anti_d3": 1}
        row = tree_point(spec["geometry"], {"t": [2], "g_s": 0.1, "k_cs": 1}, bad)
        self.assertFalse(row["d7_tadpole"]["closes"])
        self.assertFalse(row["d3_tadpole"]["closes_against_supplied_budget"])
        self.assertAlmostEqual(row["k_tree"], 1 - math.log(20) - 2 * math.log(20 / 3))

    def test_mixed_intersection_multiplicity_and_incomplete_cone(self):
        g = {
            "geometry_id": "test",
            "source": "fixture",
            "basis": ["a", "b"],
            "intersections": [[2, 1, 1, 3]],
            "mori_generators": [[1, 0]],
        }
        row = tree_point(g, {"t": [2, 3]})
        self.assertEqual(row["volume_einstein"], 18)
        self.assertEqual(row["basis_divisor_volumes"], [18, 6])
        self.assertIsNone(row["inside_kahler_cone"])
        self.assertFalse(tree_point(g, {"t": [-1, 2]})["inside_kahler_cone"])
        with self.assertRaises(ValueError):
            tree_point({**g, "intersections": [[1, 1, 2, 3], [2, 1, 1, 3]]}, {"t": [2, 3]})

    def test_bulk_e3_scaling(self):
        pars = dict(h11=1, kappa111=1, divisor_multiple=1, throat_m=15, throat_k=8, g_s=0.1)
        base = bulk_diagnostic(pars)
        changed = bulk_diagnostic({**pars, "kappa111": 8, "throat_m": 30})
        ratio = "typical_bulk_variation_scale_over_mean"
        self.assertAlmostEqual(changed[ratio] / base[ratio], 8)
        self.assertEqual(base["singular_bulk"], "undetermined_without_warp_profile")
        with self.assertRaises(ValueError):
            bulk_diagnostic({**pars, "h11": 2})

    def test_quintic_yukawa_instanton_sign(self):
        # -F''' = 5 + 2875 q + O(q^2), Candelas et al., eqs. 5.11 and 5.13.
        y = 1.8
        q = math.exp(-2 * math.pi * y)
        eps = 1e-4
        shift = (periods(1j * y + eps, 1)[1][3] - periods(1j * y - eps, 1)[1][3]) / (2 * eps)
        self.assertAlmostEqual((-shift.real - 5) / q, 2875, places=3)

    def test_degree_four_period_branch(self):
        y = 1.1
        rate = 8 * math.pi
        d4 = 2875 + 8 * 609250 + 64 * 242467530000
        delta = periods(y * 1j, 4)[1][3] - periods(y * 1j, 3)[1][3]
        self.assertAlmostEqual(delta.imag / (d4 * math.exp(-rate * y) / rate), 1, places=9)
        geom = next(g for g in iter_ks(DATA_DIR / "v05.gz") if g["id"] == "ks4d:v05:3")
        flux = dict(f_e0=-18, f_e1=11, f_m0=0, f_m1=-2, h_e0=1, h_e1=4, h_m0=-2, h_m1=0)
        ref = check_quintic(flux, geom)["solutions"][0]
        out = compare_period_order(flux, geom, ref)
        self.assertEqual(out["status"], "matched")
        self.assertEqual(out["solution"]["period_order"], 4)
        self.assertEqual(len(out["continuation"]), 5)
        self.assertLess(out["solution"]["fterm_relative_residual"], 4e-14)
        other = check_quintic(flux, geom, order=4)["solutions"][0]
        self.assertAlmostEqual(other["w0_abs"], out["solution"]["w0_abs"], places=8)
        bad = compare_period_order(flux, geom, {**ref, "s_imag": ref["s_imag"] * 0.9})
        self.assertEqual(bad["status"], "unresolved")
        self.assertIsNone(bad["solution"])
        with self.assertRaises(ValueError):
            check_quintic(flux, geom, order=5)

    def test_quintic_family_identity_and_independent_residual(self):
        geom = next(row for row in iter_ks(DATA_DIR / "v05.gz") if row["id"] == "ks4d:v05:3")
        self.assertEqual(check_geometry(geom), "ks4d:v05:3")
        wrong = copy.deepcopy(geom)
        wrong["payload"]["vertices"][0][0] += 1
        with self.assertRaises(ValueError):
            check_geometry(wrong)
        p = dict(f_e0=-18, f_e1=11, f_m0=0, f_m1=-2, h_e0=1, h_e1=4, h_m0=-2, h_m1=0)
        record = check_quintic(p, geom)
        self.assertEqual(record["n_flux_cover"], 44)
        self.assertIsNone(record["tadpole_closes"])
        (sol,) = record["solutions"]
        z = complex(sol["z_real"], sol["z_imag"])
        s = complex(sol["s_real"], sol["s_imag"])

        def potential_and_period_norm(t):
            X0, X1, F0, F1 = periods(t)[0]
            norm = (
                1j
                * (
                    X0.conjugate() * F0
                    + X1.conjugate() * F1
                    - X0 * F0.conjugate()
                    - X1 * F1.conjugate()
                )
            ).real
            pf = -18 + 11 * X1 + 2 * F1
            ph = 1 + 4 * X1 + 2 * F0
            return pf - s * ph, -math.log(norm)

        eps = 1e-5
        left, right = potential_and_period_norm(z - eps), potential_and_period_norm(z + eps)
        low, high = potential_and_period_norm(z - 1j * eps), potential_and_period_norm(z + 1j * eps)
        dw = (right[0] - left[0]) / (2 * eps)
        dk = ((right[1] - left[1]) - 1j * (high[1] - low[1])) / (4 * eps)
        w = potential_and_period_norm(z)[0]
        self.assertLess(abs(dw + dk * w), 1e-7)
        self.assertAlmostEqual(abs(w), sol["w0_abs"], places=9)
        self.assertLess(sol["fterm_relative_residual"], 1e-10)
        self.assertLess(sol["degree2_relative_residual_at_degree3_root"], 1e-7)


if __name__ == "__main__":
    unittest.main()
