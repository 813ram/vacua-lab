"""Conditional singular-bulk tests for divisor classes and Kähler rays on CY threefolds."""

from __future__ import annotations

import itertools
import math
from fractions import Fraction

from .physics import BULK_SOURCE, _number
from .tree import _vector, tree_point

MODEL = "bulk_classes"
KT_SOURCE = "https://arxiv.org/abs/1410.4878"


def _q(value):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("Expected a finite number.")
    return Fraction(str(value))


def _triple(geometry, a, b, c):
    total = 0
    for i, j, k, value in geometry["intersections"]:
        for x, y, z in set(itertools.permutations((i - 1, j - 1, k - 1))):
            total += value * a[x] * b[y] * c[z]
    return total


def _index(items, field):
    if not isinstance(items, list) or not items:
        raise ValueError(f"Supply a nonempty list of entries with {field}.")
    out = {}
    for x in items:
        name = x.get(field)
        if not isinstance(name, str) or not name.strip() or name in out:
            raise ValueError(f"Expected a unique nonempty {field}.")
        out[name] = x
    return out


def _positive_note(item, key):
    if not isinstance(item.get(key), str) or not item[key].strip():
        raise ValueError(f"Supply {key}.")


def _sign_test(profile, nu3, gs, m, n):
    """Upper-bound the bulk-cell mean; use an exact cubed strict inequality."""
    for key in ("matching_provenance", "profile_provenance", "bulk_region"):
        _positive_note(profile, key)
    if profile.get("source_inventory_complete") is not True:
        raise ValueError("The normalized warp profile needs its full source distribution.")
    inventory = profile.get("sources", [])
    for entry in inventory:
        _positive_note(entry, "support")
    charges = [_q(x["charge"]) for x in inventory]
    throats = [v for x, v in zip(inventory, charges) if x.get("role") == "throat"]
    if sum(charges) != 0 or throats != [n]:
        raise ValueError("Expected one throat with N=MK and zero integrated total charge.")
    if _q(profile["source_core_separation_lower"]) <= 0:
        raise ValueError("The bulk witness region must be separated from local source cores.")
    c_upper = _q(profile["matching_factor_upper"])
    if c_upper <= 0:
        raise ValueError("A positive upper bound on the matching factor is required.")
    gap = _q(profile["divisor_mean_u_lower"]) - _q(profile["bulk_cell_mean_u_upper"])
    lhs = (3 * gs * m * m * gap) ** 3 * nu3
    rhs = (2 * c_upper) ** 3
    implies_negative = gap > 0 and lhs > rhs
    return {
        "status": "negative_somewhere_if_input_bounds_hold" if implies_negative else "inconclusive",
        "bulk_region": profile["bulk_region"],
        "drop_lower": float(gap),
        "inputs": profile,
        "cubed_lhs_exact": str(lhs),
        "cubed_rhs_exact": str(rhs),
        "physical_evidence": "Input enclosures and localization are supplied by the caller.",
    }


def run_bulk_classes(spec):
    """Evaluate phase-specific class bounds and optional localized sign witnesses."""
    if spec.get("model") != MODEL:
        raise ValueError(f"Expected model {MODEL!r}.")
    geoms = _index(spec["geometries"], "geometry_id")
    scenarios = _index(spec["flux_scenarios"], "name")
    probes = _index(spec["probes"], "name")
    profiles = {}
    for p in spec.get("warp_enclosures", []):
        key = (p["probe"], tuple(p["ray"]), p["flux_scenario"])
        if key in profiles:
            raise ValueError("Duplicate warp enclosure for a case.")
        profiles[key] = p
    records = []
    for name, probe in probes.items():
        geom = geoms[probe["geometry_id"]]
        div = _vector(probe["divisor"], len(geom["basis"]), "divisor", integers=True)
        rays = probe.get("rays")
        if not isinstance(rays, list) or not rays or len({tuple(r) for r in rays}) != len(rays):
            raise ValueError("Supply distinct Kähler rays.")
        for ray in rays:
            evaluated = tree_point(geom, {"t": ray})
            inside = evaluated["inside_kahler_cone"]
            if inside is False or (inside is None and not probe.get("kahler_ray_provenance")):
                raise ValueError(
                    "The ray needs positive Mori pairings and evidence of Kähler membership."
                )
            pairings = [
                sum(a * b for a, b in zip(div, curve)) for curve in geom.get("mori_generators", [])
            ]
            nef = bool(probe.get("nef_provenance")) or (
                inside is True and all(v >= 0 for v in pairings)
            )
            if nef and any(v < 0 for v in pairings):
                raise ValueError("Claimed nefness conflicts with supplied effective curve data.")
            t = list(map(_q, ray))
            v = _triple(geom, t, t, t) / 6
            djj = _triple(geom, div, t, t)
            if v <= 0 or djj <= 0:
                raise ValueError("The ray and divisor need positive volumes.")
            nu3 = djj**3 / (8 * v**2)
            d3 = _triple(geom, div, div, div)
            if nef and d3 < 0:
                raise ValueError("Negative divisor cube conflicts with claimed nefness.")
            class3 = Fraction(9 * d3, 2) if nef and d3 > 0 else None
            if class3 is not None and nu3 < class3:
                raise ValueError("Intersection/ray data violate the Khovanskii–Teissier inequality.")
            nu = float(nu3) ** (1 / 3)
            bound = float(class3) ** (1 / 3) if class3 is not None else None
            for flux_name, flux in scenarios.items():
                gs = _q(_number(flux, "g_s", positive=True))
                m = _number(flux, "throat_m", positive=True, integer=True)
                k = _number(flux, "throat_k", positive=True, integer=True)
                n = m * k
                scale = float(2 / (3 * gs * m * m))
                key = name, tuple(ray), flux_name
                profile = profiles.pop(key, None)
                test = (
                    _sign_test(profile, nu3, gs, m, n)
                    if profile is not None
                    else {"status": "undetermined_without_profile_and_matching_enclosures"}
                )
                records.append(
                    {
                        "probe": name,
                        "geometry_id": geom["geometry_id"],
                        "geometry_source": geom["source"],
                        "divisor": div,
                        "ray": ray,
                        "nef": True if nef else None,
                        "divisor_cube": d3,
                        "nu_ray": nu,
                        "nu_ray_cube_exact": str(nu3),
                        "nu_uniform_lower": bound,
                        "nu_uniform_lower_cube_exact": str(class3) if class3 else None,
                        "flux_scenario": flux_name,
                        "g_s": float(gs),
                        "throat_m": m,
                        "throat_k": k,
                        "n": n,
                        "ray_drop_threshold_per_matching_factor": scale / nu,
                        "uniform_sufficient_drop_per_matching_factor": scale / bound
                        if bound
                        else None,
                        "sign_test": test,
                    }
                )
    if profiles:
        raise ValueError(f"Warp enclosure does not match declared cases: {list(profiles)}")
    return {
        "status": "completed",
        "model": MODEL,
        "sources": [BULK_SOURCE, KT_SOURCE],
        "scope": "E3 matching with one dominant KS throat in a fixed projective CY phase. "
        "Geometric thresholds are conditional on an effective wrapped divisor and successful stabilization.",
        "unchecked": [
            "actual instanton contribution",
            "flux realization",
            "matching-factor bounds",
            "localized charge distribution and metric",
            "ten-dimensional completion",
        ],
        "summary": {
            "record_count": len(records),
            "with_uniform_geometric_bound": sum(r["nu_uniform_lower"] is not None for r in records),
            "conditional_negative_witnesses": sum(
                r["sign_test"]["status"] == "negative_somewhere_if_input_bounds_hold" for r in records
            ),
        },
        "records": records,
    }
