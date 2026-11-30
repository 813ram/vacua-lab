"""Analytic normalization, independent first-order check and persistence certificates."""

import json
import math
from pathlib import Path
import unittest

from ds_search.corrections import (
    _evaluate,
    _float_terms,
    _parameters,
    _series,
    check_orders,
    run_corrections,
)


class CorrectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "models" / "correction_orders.json"
        cls.spec = json.loads(path.read_text())
        cls.p = cls.spec["points"][0]

    def test_linear_shift_from_unexpanded_supergravity(self):
        p = _parameters(self.p)
        base, delta, hstar, _, norm = _series(p)
        tau, phase = 110.0, -1
        a, w, A = p["a"], p["w0_abs"], p["A"]
        vol = norm.mid_float() * tau**1.5
        h = hstar.mid_float() / tau**1.5
        b = phase * A * math.exp(-a * tau)
        W = -w + b

        def unexpanded(scale):
            s = 1 + scale * h
            d = 1 - scale * h / 2
            kt = -3 / (2 * tau * s)
            metric = 3 * d / (4 * tau * tau * s * s)
            dw = -a * b + kt * W
            return (
                p["g_s"] * math.exp(p["k_cs"]) * (dw * dw / metric - 3 * W * W) / (2 * (s * vol) ** 2)
                + p["D"] / tau**3
            )

        v0 = _evaluate(_float_terms(base, a, phase), a, tau)[0]
        v1 = _evaluate(_float_terms(delta, a, phase), a, tau)[0]
        step = 0.07
        measured = (
            unexpanded(-2 * step)
            - 8 * unexpanded(-step)
            + 8 * unexpanded(step)
            - unexpanded(2 * step)
        ) / (12 * step)
        self.assertAlmostEqual(v0 / unexpanded(0), 1, places=12)
        self.assertAlmostEqual(v1 / measured, 1, places=8)
        # BBHL no-scale breaking has coefficient 3*xi_hat*|W0|^2/4, times the S/CS normalization.
        row = check_orders(self.p)
        expected = 0.75 * row["xi_hat"] * w * w * math.exp(p["k_cs"]) * p["g_s"] / 2
        self.assertAlmostEqual(
            expected / row["constant_w_correction_coefficient_per_inverse_volume_cubed"], 1, places=13
        )

    def test_distinct_orders_and_conditional_interval(self):
        p = self.p
        report = run_corrections(self.spec)
        self.assertEqual(report["summary"]["tree_wells"], 1)
        self.assertEqual(report["summary"]["bbhl_wells"], 2)
        self.assertEqual(report["records"][0]["chi"], -200)
        row = report["records"][0]
        self.assertNotEqual(row["tree"]["wells"][0]["tau"], row["bbhl"]["wells"][0]["tau"])
        well = row["bbhl"]["wells"][0]
        cert = well["persistence"]
        self.assertEqual(cert["remainder_result"], "unknown_remainder")
        self.assertEqual(cert["status"], "positive_margins")
        limits = {k: float(v) for k, v in cert["strict_uniform_limits"].items()}
        small = {k: 0.9 * v for k, v in limits.items()}
        result = check_orders(p, remainder=small)["bbhl"]["wells"][0]["persistence"]
        self.assertEqual(result["remainder_result"], "within_sufficient_bounds")
        small["abs_delta_v"] *= 2
        self.assertEqual(
            check_orders(p, remainder=small)["bbhl"]["wells"][0]["persistence"]["remainder_result"],
            "exceeds_sufficient_bounds",
        )
        # Independent sampling sanity-checks the interval lower bounds and the two slope endpoints.
        base, delta, _, _, _ = _series(_parameters(p))
        f = _float_terms(base + delta, p["a"], well["cosine_phase"])
        lo, hi = map(float, cert["tau_interval"])
        for i in range(101):
            t = lo + (hi - lo) * i / 100
            v, g, h, a = _evaluate(f, p["a"], t)
            self.assertGreater(v, limits["abs_delta_v"])
            self.assertGreater(h, limits["abs_delta_tau_curvature"])
            self.assertGreater(a, limits["abs_delta_theta_curvature"])
            if i in (0, 100):
                self.assertGreaterEqual(abs(g) * (1 + 1e-10), limits["abs_delta_tau_slope"])

    def test_zero_euler_and_ray_normalization(self):
        row = check_orders({**self.p, "h21": 1})
        self.assertEqual(row["xi_hat"], 0)
        self.assertEqual(row["tree"]["wells"][0]["tau"], row["bbhl"]["wells"][0]["tau"])
        base = {**self.p, "h11": 101, "h21": 1, "restriction": "fixed_kahler_ray"}
        derived = dict(base, uplift_ratio=1.05, k_cs_s=math.log(base["g_s"] / 2))
        del derived["D"], derived["k_cs"]
        first = check_orders(derived)
        self.assertLess(first["xi_hat"], 0)
        second = check_orders({**base, "D": first["params"]["D"]})
        self.assertAlmostEqual(
            first["tree"]["wells"][0]["energy"] / second["tree"]["wells"][0]["energy"], 1, places=12
        )
        with self.assertRaises(ValueError):
            check_orders({**base, "restriction": "one_modulus"})
        with self.assertRaises(ValueError):
            check_orders({**self.p, "k_cs_s": 0})

    def test_coupling_and_intersection_scaling(self):
        p = self.p
        _, _, h1, xi1, f1 = _series(_parameters(p))
        _, _, h2, xi2, f2 = _series(_parameters({**p, "g_s": 4 * p["g_s"], "kappa": 4 * p["kappa"]}))
        self.assertAlmostEqual(xi1.mid_float() / xi2.mid_float(), 8)
        self.assertAlmostEqual(f1.mid_float() / f2.mid_float(), 2)
        self.assertAlmostEqual(h1.mid_float() / h2.mid_float(), 4)


if __name__ == "__main__":
    unittest.main()
