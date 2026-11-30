import copy
import math
import unittest
from fractions import Fraction

from ds_search.data import DATA_DIR, iter_records
from ds_search.mmns import check_pfv


class MMNSVerifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = list(iter_records(DATA_DIR / "published_candidates.jsonl"))

    def test_reconstructs_all_five_directions_without_archived_answers(self):
        for example in self.examples:
            with self.subTest(example=example["id"]):
                candidate = copy.deepcopy(example)
                p = candidate["payload"]
                numerator, den = p.pop("p_numerators"), p.pop("p_denominator")
                tabulated_k = p.pop("k_prime_rational")
                derived_k = p.pop("k_prime_from_mirror")
                record = check_pfv(candidate)
                self.assertEqual(record["status"], "passes_algebraic_checks")
                self.assertEqual(record["p_numerators"], numerator)
                self.assertEqual(record["p_denominator"], den)
                self.assertEqual(record["k_prime"], derived_k)
                self.assertEqual(tabulated_k == derived_k, example["id"] != "mmns2024:ex4")
                self.assertTrue(record["positive_throat_product"])
                self.assertNotEqual(record["bulk_determinant"], 0)
                self.assertTrue(all(n % 2 == 0 for n in record["bulk_a_m"]))

    def test_charge_preserving_move_keeps_the_counterexample(self):
        row = self.examples[0]
        m, original = row["payload"]["m_flux"], row["payload"]["k_flux"]
        k = original.copy()
        step = math.gcd(*m[:2])
        k[0] += m[1] // step
        k[1] -= m[0] // step
        result = check_pfv(row, k)
        self.assertTrue(result["checks"]["charge_closes"])
        self.assertIn("k_dot_p_zero", result["failed_checks"])
        self.assertEqual(Fraction(*result["k_dot_p"]), Fraction(3232, 165))
        self.assertEqual(result["k_flux"], k)
        self.assertNotIn("matches_archived_p", result)

    def test_archived_mirror_curves_reject_otherwise_flat_move(self):
        result = check_pfv(self.examples[3], [-5, 1, -1, 1, -1])
        self.assertTrue(result["checks"]["charge_closes"])
        self.assertEqual(result["k_dot_p"], [0, 1])
        self.assertEqual(result["k_prime"], [1, 6])
        self.assertEqual(result["failed_checks"], ["positive_on_archived_nonconifold_curves"])
        witness = result["minimum_archived_curve_pairing"]
        self.assertEqual(witness["value"], [-1, 8])
        self.assertEqual(witness["charge"], [0, 2, 2, 0, 0])

    def test_changed_charge_is_rejected_even_when_bulk_checks_pass(self):
        candidate = self.examples[-1]
        k = candidate["payload"]["k_flux"].copy()
        k[0] += 1
        result = check_pfv(candidate, k)
        self.assertEqual(result["failed_checks"], ["charge_closes"])
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(Fraction(*result["k_prime"]), Fraction(29, 10) - 1)

    def test_singular_matrix_never_produces_a_unique_p(self):
        candidate = copy.deepcopy(self.examples[-1])
        candidate["payload"]["mirror_triple_intersections_pfv"] = []
        result = check_pfv(candidate)
        self.assertIn("bulk_matrix_invertible", result["failed_checks"])
        self.assertNotIn("p_numerators", result)

    def test_cross_source_or_missing_geometry_is_unresolved(self):
        self.assertEqual(check_pfv({"source": "ks4d"})["status"], "insufficient_data")
        candidate = copy.deepcopy(self.examples[-1])
        del candidate["payload"]["mirror_triple_intersections_pfv"]
        self.assertIn("mirror_triple_intersections_pfv", check_pfv(candidate)["missing"])
        with self.assertRaisesRegex(ValueError, "integer entries"):
            check_pfv(self.examples[-1], [0, 1, 1, 0, 0.5])


if __name__ == "__main__":
    unittest.main()
