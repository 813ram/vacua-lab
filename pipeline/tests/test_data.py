from fractions import Fraction
from itertools import permutations
import hashlib
import json
import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from ds_search.data import (
    DATA_DIR,
    bundled_records,
    iter_ks,
    iter_mapped_csv,
    iter_records,
    validate_record,
)


class DataTest(unittest.TestCase):
    def test_release_and_identities(self):
        manifest = json.loads((DATA_DIR / "manifest.json").read_text())
        for name, expected in manifest["local_sha256"].items():
            self.assertEqual(hashlib.sha256((DATA_DIR / name).read_bytes()).hexdigest(), expected)
        records = list(bundled_records())
        self.assertEqual(len(set(r["id"] for r in records)), 2846)
        self.assertEqual(
            Counter(r["tier"] for r in records), {"geometry": 1561, "flux": 1280, "candidate": 5}
        )
        flux_groups = Counter()
        for r in records:
            o, p = r["observables"], r["payload"]
            if r["tier"] == "candidate":
                self.assertEqual(o["n_flux"], -sum(m * k for m, k in zip(p["m_flux"], p["k_flux"])))
                self.assertEqual(sum(k * n for k, n in zip(p["k_flux"], p["p_numerators"])), 0)
            elif r["tier"] == "flux":
                flux_groups[r["family"]] += 1
                n = o["h21"] + 1
                f = p["flux_vector"]
                charge = sum(f[i] * f[i + 3 * n] - f[i + n] * f[i + 2 * n] for i in range(n))
                self.assertEqual(charge, o["n_flux"])
                w = (
                    math.sqrt(2 / math.pi)
                    * math.exp(o["k_flux_sector"] / 2)
                    * abs(complex(*p["w_flux"]))
                )
                self.assertTrue(math.isclose(w, o["w0_abs"], rel_tol=1e-12))
                self.assertEqual("g_s" in o, o["h21"] == 2)
        self.assertEqual(len(flux_groups), 20)
        self.assertEqual(set(flux_groups.values()), {64})

    def test_published_phase_tensors(self):
        for row in iter_records(DATA_DIR / "published_candidates.jsonl"):
            o, p = row["observables"], row["payload"]
            t = p["kahler_ds"]
            volume = math.fsum(
                len(set(permutations((i, j, k)))) * kappa * t[i] * t[j] * t[k] / 6
                for i, j, k, kappa in p["triple_intersections_ds"]
            )
            self.assertTrue(math.isclose(volume, o["classical_volume_einstein_ds"], rel_tol=1e-12))
            if row["id"] == "mmns2024:ex1":
                self.assertAlmostEqual(volume * o["g_s"] ** 1.5, 614.834, places=3)
            original_curve = p["conifold_curve_before_transform"]
            curve = [sum(x * y for x, y in zip(a, original_curve)) for a in p["basis_transformation"]]
            self.assertEqual(curve, [1] + [0] * (len(curve) - 1))
            self.assertEqual(sum(x * y for x, y in zip(curve, p["m_flux"])), o["throat_m"])
            result = [0] * len(p["k_flux"])
            for i, j, k, kappa in p["mirror_triple_intersections_pfv"]:
                for a, b, c in set(permutations((i, j, k))):
                    result[a] += kappa * p["m_flux"][b] * p["p_numerators"][c]
            delta = [Fraction(v, p["p_denominator"]) - k for v, k in zip(result, p["k_flux"])]
            if row["id"] == "mmns2024:ex4":
                self.assertEqual(result, [-104, -48, 0, 48, -48])
                self.assertEqual(p["p_denominator"], 48)
                self.assertEqual(p["k_prime_rational"], [17, 5])
                self.assertEqual(delta[0], Fraction(17, 6))
            self.assertTrue(all(v == 0 for v in delta[1:]))
            self.assertEqual(delta[0], Fraction(*p["k_prime_from_mirror"]))
            self.assertEqual(
                delta[0] == Fraction(*p["k_prime_rational"]), row["id"] != "mmns2024:ex4"
            )

    def test_mirror_quintic_ray(self):
        ray = json.loads((DATA_DIR / "mirror_quintic_ray.json").read_text())
        t = ray["ray"]
        self.assertEqual((len(t), math.gcd(*t)), (101, 1))
        pairings = [sum(t[i] * v for i, v in h) for h in ray["toric_mori_generators_sparse"]]
        self.assertEqual((min(pairings), max(pairings)), (2, 1058))
        cubic = sum(
            len(set(permutations((i, j, k)))) * t[i] * t[j] * t[k] * v
            for i, j, k, v in ray["triple_intersections"]
        )
        self.assertEqual(cubic, ray["kappa_ray"])
        self.assertEqual(cubic, 153349175)
        self.assertEqual(len(ray["maximal_simplices"]), 520)
        self.assertTrue(all(len(s) == 5 and 0 in s for s in ray["maximal_simplices"]))

    def test_ks_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "incomplete.txt"
            p.write_text("4 5 M:6 5 N:26 5 H:21,1 [40]\n1 0 0 1 -2\n")
            with self.assertRaisesRegex(ValueError, "truncated"):
                list(iter_ks(p))

    def test_mapping_preserves_unknowns_and_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "rows.csv"
            f.write_text('u,d,v,flux\na,b,,"[1,-2]"\n')
            opts = dict(
                family_column="d",
                id_column="u",
                source="s",
                tier="flux",
                observables={"w0_abs": "v"},
                payload_json={"flux_vector": "flux"},
            )
            (row,) = iter_mapped_csv(f, opts)
            self.assertEqual(row["payload"]["flux_vector"], [1, -2])
            self.assertEqual(row["observables"], {})
            f.write_text('u,d,v,flux\na,b,nan,"[1,-2]"\n')
            with self.assertRaisesRegex(ValueError, "finite"):
                list(iter_mapped_csv(f, opts))

    def test_nonfinite_json_and_wrong_euler(self):
        row = dict(id="x", family="y", source="z", tier="flux", observables={})
        with self.assertRaises(ValueError):
            validate_record({**row, "observables": {"euler": 0, "h11": 2, "h21": 1}})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_text(json.dumps({**row, "payload": {"a": float("inf")}}) + "\n")
            with self.assertRaisesRegex(ValueError, "rows.jsonl:1"):
                list(iter_records(path))


if __name__ == "__main__":
    unittest.main()
