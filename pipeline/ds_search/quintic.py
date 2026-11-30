"""Integral-flux proposals on the mirror-quintic period family near large complex structure."""

from __future__ import annotations

import cmath
import math

from .data import DATA_DIR, iter_ks
from .physics import _grid, _id, _number


MODEL = "mirror_quintic_lcs"
GEOMETRY = "ks4d:v05:3"
VERTICES = {(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (-1, -1, -1, -1)}
FIELDS = tuple(
    f"{label}_{component}" for label in ("f", "h") for component in ("e0", "e1", "m0", "m1")
)
PERIOD_SOURCE = "https://arxiv.org/abs/2406.13751"
BASIS_SOURCE = "https://arxiv.org/abs/hep-th/0509109"
FLUX_SOURCE = "https://arxiv.org/abs/1605.03974"
# Fourier coefficients d_n = sum_{k|n} k^3 n_k, including all retained multicovers.
CURVE_COUNT_SOURCE = "https://doi.org/10.1016/0550-3213(91)90292-6"
D_K = (2875, 2875 + 8 * 609250, 2875 + 27 * 317206375, 2875 + 8 * 609250 + 64 * 242467530000)


def check_geometry(record):
    obs, payload = record["observables"], record["payload"]
    if (
        record["tier"] != "geometry"
        or payload.get("lattice") != "M"
        or {tuple(v) for v in payload["vertices"]} != VERTICES
        or (obs["h11"], obs["h21"]) != (101, 1)
    ):
        raise ValueError(
            "period backend expects the mirror-quintic M-lattice simplex in the supplied basis"
        )
    return record["id"]


def periods(z, order=3, *, quartic_weight=1.0):
    """Return (X0,X1,F0,F1) and holomorphic derivatives in the X0=1 gauge."""
    if type(order) is not int or not 0 <= order <= 4:
        raise ValueError("available q-series orders are 0 through 4")
    gamma = -25 * 1.2020569031595943 / (2 * math.pi**3)
    pre = -5 * z**3 / 6 - 11 * z**2 / 4 + 25 * z / 12 + 1j * gamma
    dz = -5 * z**2 / 2 - 11 * z / 2 + 25 / 12
    dz2 = -5 * z - 11 / 2
    for k, coeff in enumerate(D_K[:order], 1):
        rate = 2j * math.pi * k
        term = -1j * coeff / (2 * math.pi * k) ** 3 * cmath.exp(rate * z)
        if k == 4:
            term *= quartic_weight
        pre += term
        dz += rate * term
        dz2 += rate**2 * term
    return (1.0, z, 2 * pre - z * dz, dz), (0.0, 1.0, dz - z * dz2, dz2)


def _contraction(flux, vec):
    e0, e1, m0, m1 = flux
    return e0 * vec[0] + e1 * vec[1] - m0 * vec[2] - m1 * vec[3]


def _section(z, f, h, order=3, *, pivot="dilaton", s_fixed=None, quartic_weight=1.0):
    v, dz = periods(z, order, quartic_weight=quartic_weight)
    volume = (
        1j * sum(v[i].conjugate() * v[i + 2] - v[i] * v[i + 2].conjugate() for i in range(2))
    ).real
    dvolume = 1j * (dz[2] + z.conjugate() * dz[3] - v[3].conjugate())
    if volume <= 0:
        return None
    metric = abs(dvolume / volume) ** 2 - (1j * (dz[3] - dz[3].conjugate())).real / volume
    pf, ph = _contraction(f, v), _contraction(h, v)
    if metric <= 0:
        return None
    if s_fixed is not None:
        s = s_fixed
    elif pivot == "complex_structure":
        # Use D_z W to eliminate S when H·Π nearly vanishes. The complementary
        # dilaton pivot becomes singular near a simultaneous period zero.
        kz = -dvolume / volume
        denom = _contraction(h, dz) + kz * ph
        if abs(denom) < 1e-12:
            return None
        s = (_contraction(f, dz) + kz * pf) / denom
    else:
        if abs(ph) < 1e-12:
            return None
        s = (pf / ph).conjugate()
    if s.imag <= 0:
        return None
    w = pf - s * ph
    dw = _contraction(f, dz) - s * _contraction(h, dz) - dvolume / volume * w
    ds = -ph - w / (s - s.conjugate())
    scale = 1 + sum((abs(f[i]) + abs(s * h[i])) * abs(v[i]) for i in range(4))
    return s, w, dw, ds, scale, volume, metric


def _at(z, f, h, pivot, order, quartic_weight):
    if abs(z.real) > 1.25 or not 1.7 <= z.imag <= 15:
        return None
    part = _section(z, f, h, order, pivot=pivot, quartic_weight=quartic_weight)
    return part[3 if pivot == "complex_structure" else 2] if part else None


def _newton(seed, f, h, pivot, *, order=3, quartic_weight=1.0, tolerance=2e-11):
    z = seed
    for _ in range(50):
        row = _section(z, f, h, order, pivot=pivot, quartic_weight=quartic_weight)
        if row is None:
            break
        s, _, dw, ds, scale, _, _ = row
        residual = ds if pivot == "complex_structure" else dw
        if max(z.imag * abs(dw), s.imag * abs(ds)) < tolerance * scale:
            return z
        eps = 1e-5
        samples = [
            _at(z + shift, f, h, pivot, order, quartic_weight)
            for shift in (eps, -eps, 1j * eps, -1j * eps)
        ]
        if any(v is None for v in samples):
            break
        dx, dy = (samples[0] - samples[1]) / (2 * eps), (samples[2] - samples[3]) / (2 * eps)
        determinant = dx.real * dy.imag - dx.imag * dy.real
        if abs(determinant) <= 1e-12 * max(abs(dx * dy), 1e-25):
            break
        step = (
            complex(
                dy.imag * residual.real - dy.real * residual.imag,
                dx.real * residual.imag - dx.imag * residual.real,
            )
            / determinant
        )
        for _ in range(16):
            trial = z - step
            value = _at(trial, f, h, pivot, order, quartic_weight)
            if value is not None and abs(value) < abs(residual):
                z = trial
                break
            step /= 2
        else:
            break
    return None


def _solution(z, f, h, order, pivot):
    s, w, dw, ds, scale, volume, metric = _section(z, f, h, order, pivot=pivot)
    lower = _section(z, f, h, order - 1, s_fixed=s)
    tested = max(abs(ds) * s.imag, abs(dw) * z.imag) / scale
    sol = {
        "period_order": order,
        "z_real": z.real,
        "z_imag": z.imag,
        "s_real": s.real,
        "s_imag": s.imag,
        "g_s": 1 / s.imag,
        "w0_abs": abs(w),
        "w0_real": w.real,
        "w0_imag": w.imag,
        "k_tree_su": -math.log(2 * s.imag * volume),
        "v_tree_per_exp_k_kahler": (4 * s.imag**2 * abs(ds) ** 2 + abs(dw) ** 2 / metric)
        / (2 * s.imag * volume),
        "fterm_relative_residual": tested,
        "abs_q": math.exp(-2 * math.pi * z.imag),
        f"degree{order-1}_relative_residual_at_degree{order}_root": max(
            abs(lower[2]) * z.imag, abs(lower[3]) * s.imag
        )
        / lower[4]
        if lower
        else None,
    }
    return sol


def check_quintic(proposal, geometry, *, pivot="dilaton", order=3):
    """Eliminate S with one F-term and solve the complementary complex equation."""
    if type(order) is not int or order not in (3, 4):
        raise ValueError("the flux solver supports q-series orders 3 and 4")
    if pivot not in ("dilaton", "complex_structure"):
        raise ValueError("unknown F-term elimination pivot")
    geometry_id = check_geometry(geometry)
    pars = {k: _number(proposal, k, integer=True) for k in FIELDS}
    f, h = tuple(pars[k] for k in FIELDS[:4]), tuple(pars[k] for k in FIELDS[4:])
    charge = f[0] * h[2] + f[1] * h[3] - f[2] * h[0] - f[3] * h[1]
    record = {
        **pars,
        "record_id": _id(MODEL, pars),
        "geometry_id": geometry_id,
        "model": MODEL,
        "evidence_tier": "computed_flux_sector",
        "rr_flux": list(f),
        "ns_flux": list(h),
        "n_flux_cover": charge,
        "tadpole_closes": None,
        "source": PERIOD_SOURCE,
        "period_order": order,
        "solutions": [],
        "reduced_ds": None,
        "singular_bulk": "unassessed",
    }
    if charge <= 0:
        return {**record, "status": "nonpositive_flux_charge"}
    roots = []
    for imag in (2.0, 3.0, 5.0, 9.0):
        for real in (0.0, -0.35, 0.35):
            root = _newton(complex(real, imag), f, h, pivot, order=order)
            if root is not None and all(abs(root - known) > 1e-6 for known in roots):
                roots.append(root)
    for z in sorted(roots, key=lambda v: (v.imag, v.real)):
        sol = _solution(z, f, h, order, pivot)
        record["solutions"].append(sol)
    record["status"] = "local_truncated_flux_solution" if roots else "no_root_from_seeds"
    return record


def compare_period_order(proposal, geom, reference_solution):
    """Track a q³ solution as the q⁴ coefficient is turned on in four equal steps."""
    check_geometry(geom)
    pars = [_number(proposal, k, integer=True) for k in FIELDS]
    f, h = tuple(pars[:4]), tuple(pars[4:])
    z0 = complex(reference_solution["z_real"], reference_solution["z_imag"])
    s0 = complex(reference_solution["s_real"], reference_solution["s_imag"])
    tol = {
        "max_total_abs_dz": 0.01,
        "max_total_ds_over_im_s": 0.01,
        "q3_input_residual": 2.1e-11,
        "tracked_relative_residual": 4e-14,
    }
    report = {
        "status": "unresolved",
        "from_order": 3,
        "to_order": 4,
        "source": CURVE_COUNT_SOURCE,
        "tolerances": tol,
        "continuation": [],
        "solution": None,
        "deltas": {},
    }
    if (
        reference_solution.get("period_order", 3) != 3
        or not math.isfinite(abs(z0))
        or not math.isfinite(abs(s0))
        or abs(z0.real) > 1.25
        or not 1.7 <= z0.imag <= 15
        or s0.imag <= 0
    ):
        return {**report, "reason": "invalid_q3_reference_or_patch"}
    ref = _section(z0, f, h, 3, s_fixed=s0)
    if (
        not ref
        or max(abs(ref[2]) * z0.imag, abs(ref[3]) * s0.imag) > tol["q3_input_residual"] * ref[4]
    ):
        return {**report, "reason": "reference_does_not_solve_q3_equations_for_input_flux"}
    # Prefer the complementary pivot near the forecast common period zero; if its
    # denominator degenerates, the other pivot can describe that same branch.
    z = z0
    q3_solution = None
    for weight in (0.0, 0.25, 0.5, 0.75, 1.0):
        for pivot in ("complex_structure", "dilaton"):
            trial = _newton(
                z,
                f,
                h,
                pivot,
                order=4,
                quartic_weight=weight,
                tolerance=tol["tracked_relative_residual"],
            )
            if trial is None:
                continue
            row = _section(trial, f, h, 4, pivot=pivot, quartic_weight=weight)
            shift_z, shift_s = abs(trial - z0), abs(row[0] - s0) / s0.imag
            if shift_z <= tol["max_total_abs_dz"] and shift_s <= tol["max_total_ds_over_im_s"]:
                break
        else:
            return {
                **report,
                "reason": "continuation_failed_or_displacement_exceeded",
                "failed_weight": weight,
            }
        z = trial
        report["continuation"].append(
            {
                "quartic_weight": weight,
                "z_abs_shift": shift_z,
                "s_relative_shift": shift_s,
                "pivot": pivot,
            }
        )
        if weight == 0:
            q3_solution = _solution(z, f, h, 3, pivot)
    sol = _solution(z, f, h, 4, pivot)
    # Compare refined roots at equal tolerances, and retain the input-to-refined shift.
    diff = {k: sol[k] - q3_solution[k] for k in ("w0_abs", "g_s", "k_tree_su")}
    diff.update(
        z_abs=abs(z - complex(q3_solution["z_real"], q3_solution["z_imag"])),
        s_abs=abs(
            complex(sol["s_real"], sol["s_imag"])
            - complex(q3_solution["s_real"], q3_solution["s_imag"])
        ),
    )
    return {
        **report,
        "status": "matched",
        "solution": sol,
        "refined_reference": q3_solution,
        "deltas": diff,
        "comparison_scope": "Adjacent period truncations with local numerical branch matching.",
    }


def run_quintic(spec, geom=None):
    target = spec.get("geometry_id", geom["id"] if geom is not None else GEOMETRY)
    if geom is None:
        geom = next((r for r in iter_ks(DATA_DIR / "v05.gz") if r["id"] == target), None)
    elif geom["id"] != target:
        raise ValueError("flux specification and catalog geometry IDs differ")
    if geom is None:
        raise ValueError("requested geometry does not occur in the bundled KS shard")
    check_geometry(geom)
    order = spec.get("order", 3)
    records = [check_quintic(p, geom, order=order) for p in _grid(spec, set(FIELDS))]
    return {
        "status": "completed",
        "model": MODEL,
        "geometry_id": target,
        "scope": f"Mirror-quintic large-complex-structure periods through q^{order}, fixed X0=1. "
        "Twelve seeds in one coordinate patch. D_S W and D_z W checked for each root.",
        "unchecked": [
            "higher instantons and period continuation",
            "duality quotient",
            "global orientifold flux lattice and brane/tadpole closure",
            "Kähler moduli, uplift and spectrum",
            "10D warp profile",
        ],
        "sources": [PERIOD_SOURCE, BASIS_SOURCE, FLUX_SOURCE, CURVE_COUNT_SOURCE],
        "summary": {
            "record_count": len(records),
            "local_solutions": sum(len(r["solutions"]) for r in records),
            "assignments_with_solution": sum(bool(r["solutions"]) for r in records),
        },
        "records": records,
    }
