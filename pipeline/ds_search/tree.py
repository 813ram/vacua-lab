"""Classical IIB Kähler geometry and brane bookkeeping in a supplied divisor basis."""

from __future__ import annotations

import itertools
import math

from .data import DATA_DIR, iter_ks
from .physics import _id, _number


def _vector(item, length, label, *, integers=False):
    if not isinstance(item, list) or len(item) != length:
        raise ValueError(f"{label} must be a length-{length} vector")
    valid_types = (int,) if integers else (float, int)
    if any(type(v) not in valid_types or not math.isfinite(v) for v in item):
        raise ValueError(f"invalid component in {label}")
    return item


def _dot(u, v):
    return sum(x * y for x, y in zip(u, v))


def _tadpoles(branes, n):
    needed = {"o7_divisors", "d7_stacks"}
    d7 = None
    if needed <= branes.keys():
        residual = [0] * n
        for vec in branes["o7_divisors"]:
            for i, coeff in enumerate(_vector(vec, n, "O7 divisor", integers=True)):
                residual[i] -= 8 * coeff
        for stack in branes["d7_stacks"]:
            multiplicity = _number(stack, "multiplicity", positive=True, integer=True)
            for key in ("divisor", "image"):
                for i, coeff in enumerate(_vector(stack[key], n, f"D7 {key}", integers=True)):
                    residual[i] += multiplicity * coeff
        d7 = {
            "residual_class": residual,
            "closes": all(v == 0 for v in residual)
            if branes.get("d7_inventory_complete") is True
            else None,
        }
    d3 = None
    if {"n_flux_cover", "d3_budget_quotient", "n_d3", "n_anti_d3"} <= branes.keys():
        d3num = _number(branes, "n_d3", integer=True)
        antinum = _number(branes, "n_anti_d3", integer=True)
        if min(d3num, antinum) < 0:
            raise ValueError("mobile brane counts must be nonnegative")
        residual = (
            d3num
            - antinum
            + _number(branes, "n_flux_cover", integer=True) / 2
            - _number(branes, "d3_budget_quotient")
        )
        d3 = {"residual_quotient_charge": residual, "closes_against_supplied_budget": residual == 0}
    return d7, d3


def tree_point(geometry, point, branes=None):
    """Evaluate classical observables in Einstein-frame two-cycle coordinates."""
    basis = geometry.get("basis")
    if not isinstance(basis, list) or not basis or not all(isinstance(x, str) and x for x in basis):
        raise ValueError("supply divisor basis names")
    if len(set(basis)) != len(basis):
        raise ValueError("basis names must be unique")
    n = len(basis)
    t = _vector(point.get("t"), n, "Kähler coordinates")
    tau = [0.0] * n
    seen = set()
    tensor = geometry.get("intersections")
    if not isinstance(tensor, list) or not tensor:
        raise ValueError("supply the sparse intersection tensor")
    for entry in tensor:
        i, j, k, value = _vector(entry, 4, "intersection row", integers=True)
        key = tuple(sorted((i, j, k)))
        if not (1 <= key[0] and key[2] <= n) or key in seen:
            raise ValueError("invalid or repeated symmetric intersection index (1-based)")
        seen.add(key)
        for a, b, c in set(itertools.permutations(key)):
            tau[a - 1] += value * t[b - 1] * t[c - 1] / 2
    volume = _dot(tau, t) / 3
    mori = geometry.get("mori_generators")
    areas = [_dot(t, _vector(row, n, "Mori row", integers=True)) for row in mori] if mori else []
    cone = None
    if areas and min(areas) <= 0:
        cone = False
    elif areas and geometry.get("mori_complete") is True:
        cone = True
    branes = {} if branes is None else branes
    d7, d3 = _tadpoles(branes, n)
    probes = []
    for probe in branes.get("action_probes", []):
        kind = probe["kind"]
        divisor = _vector(probe["divisor"], n, "probe divisor", integers=True)
        if kind not in ("E3", "gaugino"):
            raise ValueError("action probe kind must be E3 or gaugino")
        dual_coxeter = (
            1 if kind == "E3" else _number(probe, "dual_coxeter", integer=True, positive=True)
        )
        divisor_volume = _dot(divisor, tau)
        action = 2 * math.pi * divisor_volume / dual_coxeter
        probes.append(
            {
                "kind": kind,
                "divisor": divisor,
                "divisor_volume": divisor_volume,
                "real_action": action if divisor_volume > 0 and cone is not False else None,
                "nonperturbative_term_established": None,
            }
        )
    kahler = -2 * math.log(volume) if volume > 0 and cone is not False else None
    combined = None
    gs = _number(point, "g_s", positive=True) if "g_s" in point else None
    if gs is not None and "k_cs" in point and kahler is not None:
        combined = kahler - math.log(2 / gs) + _number(point, "k_cs")
    return {
        "model": "classical_kahler",
        "record_id": _id("classical_kahler", [geometry, branes, point]),
        "geometry_id": geometry["geometry_id"],
        "source": geometry["source"],
        "evidence_tier": "computed_tree_geometry",
        "t": t,
        "basis": basis,
        "volume_einstein": volume,
        "basis_divisor_volumes": tau,
        "curve_areas": areas,
        "inside_kahler_cone": cone,
        "k_tree_kahler": kahler,
        "k_tree": combined,
        "g_s": gs,
        "d7_tadpole": d7,
        "d3_tadpole": d3,
        "action_probes": probes,
        "brane_inventory": branes,
        "reduced_ds": None,
    }


def run_tree(spec):
    geom = spec["geometry"]
    if "ks_vertices_m" in geom:
        lookup = next(
            (r for r in iter_ks(DATA_DIR / "v05.gz") if r["id"] == geom["geometry_id"]), None
        )
        if lookup is None or {tuple(v) for v in geom["ks_vertices_m"]} != {
            tuple(v) for v in lookup["payload"]["vertices"]
        }:
            raise ValueError("reference M-lattice vertices do not match the bundled KS entry")
    points = spec.get("points")
    if not isinstance(points, list) or not points:
        raise ValueError("supply a nonempty list of tree-level Kähler points")
    rows = [tree_point(geom, p, spec.get("branes")) for p in points]
    return {
        "status": "completed",
        "model": "classical_kahler",
        "scope": "Einstein-frame volume, divisor and curve volumes, and classical brane charges. "
        "Input intersection tensors, cone data and brane assignments specify the phase.",
        "unchecked": [
            "nonperturbative zero modes and prefactors",
            "worldvolume anomaly cancellation",
            "moduli stabilization",
            "warping and higher corrections",
        ],
        "summary": {"record_count": len(rows)},
        "records": rows,
    }
