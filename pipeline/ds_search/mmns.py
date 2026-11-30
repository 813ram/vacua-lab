"""Exact reduced flux equations for the conifold PFVs of MMNS, §§3.2 and 4.4."""
from fractions import Fraction
from itertools import permutations
from math import lcm


_UNTESTED = (
    "interior of the specified face of the mirror Kähler cone",
    "complete orientifold flux quantization",
    "instanton-corrected periods, F-terms, stabilized W0 and string coupling",
    "Kähler stabilization, uplift, corrections and ten-dimensional consistency",
)


def _solve(matrix, rhs):
    """Return det(matrix) and the unique rational solution if it exists."""
    size = len(rhs)
    a = [[Fraction(x) for x in row] + [Fraction(y)] for row, y in zip(matrix, rhs)]
    determinant = Fraction(1)
    for j in range(size):
        pivot = next((i for i in range(j, size) if a[i][j]), None)
        if pivot is None:
            return 0, None
        if pivot != j:
            a[j], a[pivot] = a[pivot], a[j]
            determinant *= -1
        diagonal = a[j][j]
        determinant *= diagonal
        a[j] = [v / diagonal for v in a[j]]
        for i in range(size):
            if i != j and a[i][j]:
                factor = a[i][j]
                a[i] = [v - factor * w for v, w in zip(a[i], a[j])]
    return int(determinant), [r[-1] for r in a]


def _integer_vector(values, dimension, name):
    if (
        not isinstance(values, (list, tuple))
        or len(values) != dimension
        or any(type(v) is not int for v in values)
    ):
        raise ValueError(f"{name} requires {dimension} integer entries in the conifold-adapted basis")
    return list(values)


def check_pfv(candidate, k_flux=None):
    """Solve the bulk flux equations at fixed geometry and M for the supplied K.

    A normal result carries signed, exact observables, including counterexamples.
    Fractions use [numerator, denominator]. Missing geometry returns insufficient_data.
    """
    obs, payload = candidate.get("observables", {}), candidate.get("payload", {})
    report = {
        "source_candidate": candidate.get("id"),
        "status": "insufficient_data",
        "checks": {},
        "failed_checks": [],
        "untested": list(_UNTESTED),
    }
    if candidate.get("source") != "mmns2024" and payload.get("pfv_convention") != "mmns_one_antid3":
        return {
            **report,
            "reason": "MMNS single-antibrane charge and adapted-basis conventions required",
        }
    required = ("m_flux", "mirror_triple_intersections_pfv")
    missing = [k for k in required if k not in payload]
    if k_flux is None and "k_flux" not in payload:
        missing.append("k_flux")
    missing += [k for k in ("h11", "h21") if k not in obs]
    if missing:
        return {**report, "missing": missing}
    size = obs["h21"]
    if type(size) is not int or size < 2 or type(obs["h11"]) is not int or obs["h11"] < 0:
        raise ValueError("expected nonnegative integer h11 and integer h21 >= 2")
    if obs.get("d3_count", 0) != 0 or obs.get("anti_d3_count", 1) != 1:
        return {**report, "reason": "the supplied brane counts lie outside the one-antibrane class"}
    m = _integer_vector(payload["m_flux"], size, "M")
    k = _integer_vector(payload["k_flux"] if k_flux is None else k_flux, size, "K")
    expected = obs["h11"] + size + 4
    charge = -sum(x * y for x, y in zip(m, k))
    n = [[0] * size for _ in range(size)]
    tensor = {}
    for item in payload["mirror_triple_intersections_pfv"]:
        if len(item) != 4 or any(type(x) is not int for x in item):
            raise ValueError("expected sparse integral [i,j,k,value] intersections")
        i, j, h, coefficient = item
        if not 0 <= i <= j <= h < size or (i, j, h) in tensor:
            raise ValueError("out-of-range or repeated intersection")
        tensor[i, j, h] = coefficient
        for a, b, c in set(permutations((i, j, h))):
            n[a][b] += coefficient * m[c]
    # q_cf=e_1. The bulk block excludes the conifold row and column;
    # p^1=0, so no first-column term enters the right hand side.
    determinant, bulk_p = _solve([row[1:] for row in n[1:]], k[1:])
    # Eq. (2.53): A_ab has the repeated larger index in sorted κ_ijk.
    a_m = [
        sum(tensor.get((min(a, b), max(a, b), max(a, b)), 0) * m[b] for b in range(size))
        for a in range(1, size)
    ]
    checks = {
        "bulk_matrix_invertible": determinant != 0,
        "charge_closes": charge == expected,
        "bulk_a_m_even": all(x % 2 == 0 for x in a_m),
    }
    report.update(
        {
            "m_flux": m,
            "k_flux": k,
            "flux_charge": charge,
            "required_charge": expected,
            "bulk_determinant": determinant,
            "bulk_a_m": a_m,
            "throat_m": m[0],
            "checks": checks,
        }
    )
    # The release stores a finite list of genus-zero GV curve charges. A
    # nonpositive volume on another listed curve obstructs the chosen facet.
    conifold = [1] + [0] * (size - 1)
    curve_data = payload.get("mirror_gv_pfv", [])
    effective = []
    n_cf = None
    for row in curve_data:
        entry = _integer_vector(row, size + 1, "mirror GV entry")
        curve, gv = entry[:-1], entry[-1]
        if gv == 0:
            continue
        if curve == conifold:
            n_cf = gv
        else:
            effective.append((curve, gv))
    if n_cf is not None and "mirror_c2_pfv" in payload:
        c2 = _integer_vector(payload["mirror_c2_pfv"], size, "mirror c2")
        shifted_pairing = sum(x * y for x, y in zip(c2, m)) + m[0] * n_cf
        checks["shifted_c2_quantization"] = shifted_pairing % 24 == 0
        report["m_dot_shifted_c2"] = shifted_pairing
        report["n_conifold"] = n_cf
    else:
        report["untested"].append("shifted second-Chern-class congruence (3.17)")

    if bulk_p is not None:
        direction = [Fraction(0), *bulk_p]
        denominator = lcm(*(x.denominator for x in direction))
        numerators = [int(x * denominator) for x in direction]
        k_dot_p = sum(x * y for x, y in zip(k, direction))
        k_prime = sum(x * y for x, y in zip(n[0], direction)) - k[0]
        checks["nonzero_flat_direction"] = any(direction)
        checks["k_dot_p_zero"] = k_dot_p == 0
        report.update(
            {
                "p_numerators": numerators,
                "p_denominator": denominator,
                "k_prime": [k_prime.numerator, k_prime.denominator],
                "k_dot_p": [k_dot_p.numerator, k_dot_p.denominator],
                "positive_throat_product": m[0] * k_prime > 0,
            }
        )
        if effective:
            value, curve, gv = min(
                (sum(x * y for x, y in zip(curve, direction)), curve, gv) for curve, gv in effective
            )
            checks["positive_on_archived_nonconifold_curves"] = value > 0
            report["minimum_archived_curve_pairing"] = {
                "value": [value.numerator, value.denominator],
                "charge": curve,
                "gv": gv,
                "nonconifold_curves_examined": len(effective),
            }
        if k == payload.get("k_flux"):
            if "p_numerators" in payload and "p_denominator" in payload:
                archived = [Fraction(x, payload["p_denominator"]) for x in payload["p_numerators"]]
                report["matches_archived_p"] = archived == direction
            if "k_prime_rational" in payload:
                report["matches_published_k_prime"] = (
                    Fraction(*payload["k_prime_rational"]) == k_prime
                )
    report["failed_checks"] = [name for name, passed in checks.items() if not passed]
    report["status"] = "rejected" if report["failed_checks"] else "passes_algebraic_checks"
    return report
