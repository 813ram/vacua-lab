"""Two independent IIB model calculations and a one-modulus bulk diagnostic.

See models/README.md for conventions, derivations, sources and the search domain.
The public functions accept JSON-like dictionaries and return ordinary records.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from fractions import Fraction


FLUX = "kst_isotropic_flux"
EFT = "kklt_one_modulus"
BULK = "one_modulus_bulk"
KST_SOURCE = "https://arxiv.org/abs/hep-th/0201028"
KKLT_SOURCE = "https://arxiv.org/abs/hep-th/0301240"
BULK_SOURCE = "https://arxiv.org/abs/2009.03914"

EFT_FIELDS = {
    "w0_abs",
    "np_prefactor",
    "np_exponent",
    "uplift_ratio",
    "uplift_d",
    "correction_ratio",
    "uplift_power",
    "correction_power",
}
FLUX_FIELDS = {"rr_a", "rr_b0", "ns_c0", "ns_minus_d"}
BULK_FIELDS = {"h11", "kappa111", "divisor_multiple", "throat_m", "throat_k", "g_s"}


def _number(row, name, *, default=None, positive=False, integer=False):
    value = row.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} requires a finite number")
    if integer and not isinstance(value, int):
        raise ValueError(f"{name} requires an integer")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _id(model, values):
    serialized = json.dumps(values, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return f"{model}-{hashlib.sha256(serialized.encode('utf-8')).hexdigest()[:20]}"


def _grid(spec, fields):
    grid = spec.get("grid")
    if not isinstance(grid, dict) or not grid or set(grid) - fields:
        raise ValueError(f"grid must contain model parameters drawn from {sorted(fields)}")
    for name, values in grid.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"grid.{name} must be a nonempty array")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
            raise ValueError(f"grid.{name} expects numeric values")
        if len(set(values)) != len(values):
            raise ValueError(f"grid.{name} contains duplicate parameter values")
    for point in itertools.product(*grid.values()):
        yield dict(zip(grid, point))


def flux_proposals(spec):
    """Enumerate diagonal flux assignments, before their tadpole and F-term checks."""
    for point in _grid(spec, FLUX_FIELDS):
        yield {"record_id": _id(FLUX, point), "geometry_id": "T6/Z2-KST-isotropic", **point}


def check_flux(proposal):
    """Evaluate an even-flux T6/Z2 branch and solve the D3 tadpole for mobile D3s."""
    pars = {k: _number(proposal, k, positive=True, integer=True) for k in sorted(FLUX_FIELDS)}
    a, b, c, d = (pars[k] for k in ("rr_a", "rr_b0", "ns_c0", "ns_minus_d"))
    # KST basis (a^0, a^ii, b_ii, b_0); similarly (c^0, c^ii, d_ii, d_0).
    # Repeated diagonal entries have multiplicity three.
    nflux = b * c + 3 * a * d
    u = (b * d / (a * c)) ** 0.25
    s = a * u / d
    U, S = 1j * u, 1j * s
    rr = -b - 3 * a * U**2
    ns = c * U**3 + 3 * d * U
    W = rr - S * ns
    ds = -ns - W / (S - S.conjugate())
    du = -6 * a * U - S * (3 * c * U**2 + 3 * d) - 3 * W / (U - U.conjugate())
    k_su = -math.log(2 * s) - 3 * math.log(2 * u)
    # The positive no-scale F-potential, per unit exp(K_Kahler).
    v_su = math.exp(k_su) * (4 * s**2 * abs(ds) ** 2 + (4 / 3) * u**2 * abs(du) ** 2)
    scale = abs(rr) + abs(S * ns) + b + 3 * a * u * u
    residual = max(s * abs(ds), u * abs(du)) / scale
    even = all(value % 2 == 0 for value in pars.values())
    mobile = (32 - nflux) / 2
    tadpole = mobile >= 0 and mobile.is_integer()
    return {
        **pars,
        "record_id": _id(FLUX, pars),
        "model": FLUX,
        "geometry_id": "T6/Z2-KST-isotropic",
        "evidence_tier": "computed_flux_sector",
        "source": KST_SOURCE,
        "flux_basis": "KST eq. 3.21; repeated diagonal entries",
        "rr_flux": [0, a, 0, b],
        "ns_flux": [c, 0, -d, 0],
        "n_flux_cover": nflux,
        "n_o3_minus": 64,
        "n_d3_required": int(mobile) if mobile.is_integer() else mobile,
        "u_im": u,
        "s_im": s,
        "g_s": 1 / s,
        "w0_abs": abs(W),
        "w0_real": W.real,
        "w0_imag": W.imag,
        "k_tree_su": k_su,
        "v_tree_per_exp_k_kahler": v_su,
        "fterm_relative_residual": residual,
        "even_flux": even,
        "tadpole_closes": tadpole,
        "flux_sector_pass": int(even and tadpole and residual < 1e-11),
        "reduced_ds": None,
        "singular_bulk": "unassessed",
    }


def bulk_diagnostic(proposal):
    """Gao–Hebecker–Junghans E3-only one-modulus scaling, normalized CY volume one."""
    h11 = _number(proposal, "h11", integer=True, positive=True)
    if h11 != 1:
        raise ValueError("one_modulus_bulk requires h11=1")
    kappa = _number(proposal, "kappa111", integer=True, positive=True)
    multiple = _number(proposal, "divisor_multiple", integer=True, positive=True)
    m = _number(proposal, "throat_m", integer=True, positive=True)
    k = _number(proposal, "throat_k", integer=True, positive=True)
    gs = _number(proposal, "g_s", positive=True)
    pars = {key: proposal[key] for key in BULK_FIELDS}
    div_volume = multiple * kappa * (6 / kappa) ** (2 / 3) / 2
    charge = m * k
    average_h = 2 * charge / (3 * div_volume * m * m)
    return {
        **pars,
        "model": BULK,
        "record_id": _id(BULK, pars),
        "evidence_tier": "conditional_scaling",
        "source": BULK_SOURCE,
        "divisor_volume_unit_cy": div_volume,
        "throat_charge": charge,
        "throat_curvature_parameter_gs_m": gs * m,
        "mean_divisor_warp_estimate": average_h,
        "typical_bulk_variation_scale_over_mean": gs * charge / average_h,
        "singular_bulk": "undetermined_without_warp_profile",
    }


def _bisect(f, lo, hi):
    left = f(lo)
    if left == 0:
        return lo
    right = f(hi)
    if right == 0:
        return hi
    if (left > 0) == (right > 0):
        raise ValueError("root is unbracketed")
    for _ in range(65):
        mid = (lo + hi) / 2
        if mid == lo or mid == hi:
            return mid
        value = f(mid)
        if value == 0:
            return mid
        if (left > 0) == (value > 0):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _eft_inputs(proposal):
    w, A, a = (_number(proposal, k, positive=True) for k in ("w0_abs", "np_prefactor", "np_exponent"))
    if w >= A:
        raise ValueError(
            "the positive-volume SUSY reference branch requires 0 < w0_abs < np_prefactor"
        )
    if ("uplift_ratio" in proposal) == ("uplift_d" in proposal):
        raise ValueError("provide exactly one of uplift_ratio and uplift_d")
    uplift_key = "uplift_d" if "uplift_d" in proposal else "uplift_ratio"
    uplift = _number(proposal, uplift_key)
    if uplift < 0:
        raise ValueError("the uplift coefficient must be nonnegative")
    return {
        "w0_abs": float(w),
        "np_prefactor": float(A),
        "np_exponent": float(a),
        uplift_key: float(uplift),
        "correction_ratio": float(_number(proposal, "correction_ratio", default=0)),
        "uplift_power": float(_number(proposal, "uplift_power", default=3, positive=True)),
        "correction_power": float(_number(proposal, "correction_power", default=4.5, positive=True)),
    }


def _eft_record(pars):
    shape = Fraction(str(pars["w0_abs"])) / Fraction(str(pars["np_prefactor"]))
    return {
        **pars,
        "record_id": _id(EFT, pars),
        "shape_block": str(shape),
        "eft_block": f"A={pars['np_prefactor']!r};a={pars['np_exponent']!r}",
        "geometry_id": None,
        "model": EFT,
        "evidence_tier": "reduced_eft",
        "source": KKLT_SOURCE,
    }


def eft_proposals(spec):
    """Emit input-only records carrying stable identifiers and group membership."""
    for point in _grid(spec, EFT_FIELDS):
        yield _eft_record(_eft_inputs(point))


def _terms(y, x0, uplift, p, correction, q):
    # Terms in units of E=|V_SUSY|, with y=tau/tau_SUSY and u=exp(-x0*(y-1)).
    u = math.exp(-x0 * (y - 1))
    f1 = 3 / x0 * (u / y) ** 2
    f2 = u * u / y
    cross = -(2 + 3 / x0) * u / y**2
    return (
        (f1, 2 * x0, 2),
        (f2, 2 * x0, 1),
        (cross, x0, 2),
        (uplift * y**-p, 0, p),
        (correction * y**-q, 0, q),
    )


def _value(y, terms):
    energy = slope = curvature = 0.0
    for term, decay, power in terms:
        rate = decay + power / y
        energy += term
        slope -= term * rate
        curvature += term * (rate**2 + power / y**2)
    return energy, slope, curvature


def _extra_correction_bound(y, x0, q, evaluate_terms, outer_max):
    """Sufficient symmetric bound on an *additional* coefficient of y**(-q)."""
    radius = min(0.02 / x0, y * 0.02, (outer_max - y) / 4)
    lo, hi = y - radius, y + radius
    left = _value(lo, evaluate_terms(lo))[1]
    right = _value(hi, evaluate_terms(hi))[1]
    bounds = [-left * lo ** (q + 1) / q, right * hi ** (q + 1) / q]
    # Each individual |term| and |term''| decreases with y. Subdivision tightens
    # interval lower estimates for signed sums without extrapolating from samples.
    for i in range(16):
        l, r = lo + (hi - lo) * i / 16, lo + (hi - lo) * (i + 1) / 16
        vmin = hmin = 0.0
        for (tl, decay, power), (tr, _, _) in zip(evaluate_terms(l), evaluate_terms(r)):
            endpoint, t = (r, tr) if tl >= 0 else (l, tl)
            vmin += t
            hmin += t * ((decay + power / endpoint) ** 2 + power / endpoint**2)
        bounds.extend((vmin * l**q, hmin * l ** (q + 2) / (q * (q + 1))))
    return {
        "y_interval": [lo, hi],
        "extra_abs_correction_ratio_strictly_below": max(0, min(bounds)),
        "power": q,
    }


def check_eft(proposal):
    """Find positive local wells of a truncated two-real-field potential, including an outer barrier.

    reduced_ds names a finite-domain numerical assay. Zero records a scan that found
    no qualifying well. A marginal resolved root or arithmetic failure yields null.
    """
    pars = _eft_inputs(proposal)
    result = _eft_record(pars)
    try:
        return _solve_eft(pars, result)
    except (OverflowError, ZeroDivisionError, FloatingPointError) as exc:
        return {
            **result,
            "reduced_ds": None,
            "assay_status": "numerically_unresolved",
            "detail": str(exc),
            "singular_bulk": "unassessed",
        }


def _solve_eft(pars, result):
    a, A, w = (pars[k] for k in ("np_exponent", "np_prefactor", "w0_abs"))
    p, q, correction = (pars[k] for k in ("uplift_power", "correction_power", "correction_ratio"))
    log_ratio = math.log(A) - math.log(w)
    # Equivalent to (1 + 2*x/3) exp(-x) = w/A.
    x0 = _bisect(lambda x: log_ratio + math.log1p(2 * x / 3) - x, 0, 2 * log_ratio + 10)
    tau0 = x0 / a
    energy_scale = a**3 * (w / (1 + 2 * x0 / 3)) ** 2 / (6 * x0)
    if energy_scale <= 0 or not math.isfinite(energy_scale):
        raise FloatingPointError("SUSY energy scale outside representable range")
    uplift = pars.get("uplift_ratio")
    if uplift is None:
        uplift = pars["uplift_d"] / tau0**p / energy_scale

    def terms(y):
        return _terms(y, x0, uplift, p, correction, q)

    def slope(y):
        return -sum(t * (decay + power / y) for t, decay, power in terms(y))

    lo, hi = 0.55, 3.0
    grid = sorted({1.0, *(lo + (hi - lo) * i / 160 for i in range(161))})
    roots = []
    yl, gl = grid[0], slope(grid[0])
    for yr in grid[1:]:
        gr = slope(yr)
        if not math.isfinite(gr) or not math.isfinite(gl):
            raise FloatingPointError("non-finite normalized radial derivative")
        if gl == 0 and yl > lo:
            roots.append(yl)
        if (gl < 0 < gr) or (gr < 0 < gl):
            roots.append(_bisect(slope, yl, yr))
        yl, gl = yr, gr

    stationary = []
    for y in roots:
        local_terms = terms(y)
        v, g, h = _value(y, local_terms)
        mrad = (2 / 3) * y**2 * h * energy_scale
        maxion = -(2 / 3) * (x0 * y) ** 2 * local_terms[2][0] * energy_scale
        stationary.append(
            {
                "y": y,
                "tau": tau0 * y,
                "v_over_abs_ads": v,
                "v": v * energy_scale,
                "radial_curvature_normalized": h,
                "radial_gradient_normalized": g,
                "m2_radial": mrad,
                "m2_axion": maxion,
            }
        )
    result.update(
        {
            "tau_ads": tau0,
            "v_ads": -energy_scale,
            "uplift_ratio": uplift,
            "uplift_d": uplift * energy_scale * tau0**p,
            "correction_coefficient": correction * energy_scale * tau0**q,
            "stationary_points": stationary,
            "reduced_ds": 0,
            "assay_status": "no_qualifying_well_in_window",
            "singular_bulk": "unassessed",
        }
    )
    marginal = False
    for i, point in enumerate(stationary):
        y = point["y"]
        v = point["v_over_abs_ads"]
        h = point["radial_curvature_normalized"]
        scale = sum(abs(t) for t, _, _ in terms(y))
        vtolerance = 1e-10 * scale
        htolerance = 1e-10 * sum(abs(t) * ((k + p0 / y) ** 2 + p0 / y**2) for t, k, p0 in terms(y))
        if abs(h) <= htolerance or (h > 0 and abs(v) <= vtolerance):
            marginal = True
        if h <= htolerance or v <= vtolerance or point["m2_axion"] <= 0:
            continue
        for barrier in stationary[i + 1 :]:
            delta = barrier["v_over_abs_ads"] - v
            if barrier["radial_curvature_normalized"] < 0 and delta > vtolerance:
                bound = _extra_correction_bound(y, x0, q, terms, barrier["y"])
                result.update(
                    {
                        "reduced_ds": 1,
                        "assay_status": "positive_well_with_barrier",
                        "tau_min": point["tau"],
                        "v_min": point["v"],
                        "barrier_height": delta * energy_scale,
                        "tau_barrier": barrier["tau"],
                        "m2_radial": point["m2_radial"],
                        "m2_axion": point["m2_axion"],
                        "correction_bound": bound,
                    }
                )
                return result
    if marginal:
        result.update({"reduced_ds": None, "assay_status": "marginal_stationary_point"})
    return result


def run_model(spec):
    """Evaluate a finite Cartesian model grid. Every proposed point appears in records."""
    model = spec.get("model")
    if model == "bulk_classes":
        from .bulk_classes import run_bulk_classes

        return run_bulk_classes(spec)
    if model == "bbhl_one_modulus":
        from .corrections import run_corrections

        return run_corrections(spec)
    if model == "classical_kahler":
        from .tree import run_tree

        return run_tree(spec)
    if model == "mirror_quintic_lcs":
        from .quintic import run_quintic

        return run_quintic(spec)
    if model == EFT:
        records = [check_eft(p) for p in eft_proposals(spec)]
        counts = {str(k): sum(r["reduced_ds"] == k for r in records) for k in (0, 1, None)}
        scope = (
            "One complex Kähler modulus. Search window 0.55 to 3 times the SUSY radius, "
            "160 radial intervals, analytic derivatives at the stable axion phase. "
            "Bracketing can miss closely spaced roots. Power-law corrections are assumed."
        )
        unchecked = [
            "complex structure and dilaton backreaction",
            "global branes and tadpole",
            "physical correction coefficients",
            "10D warp profile",
            "tunneling lifetime",
        ]
    elif model == FLUX:
        records = [check_flux(p) for p in flux_proposals(spec)]
        counts = {str(k): sum(r["flux_sector_pass"] == k for r in records) for k in (0, 1)}
        scope = (
            "Positive diagonal branch on the T6/Z2 covering torus in KST conventions, "
            "64 ordinary O3-minus planes, no anti-D3s; integers count coordinate assignments."
        )
        unchecked = [
            "duality quotient",
            "full spectrum",
            "Kähler stabilization and uplift",
            "10D warp profile",
        ]
    elif model == BULK:
        records = [bulk_diagnostic(p) for p in _grid(spec, BULK_FIELDS)]
        counts = {"diagnostics": len(records)}
        scope = (
            "h11=1, E3 on n times the positive primitive generator, unwarped CY volume one, "
            "one KS throat and KKLT uplift matching. Bulk variation is a parametric estimate."
        )
        unchecked = ["actual warped metric", "localized source density", "sign of warp factor"]
    else:
        raise ValueError(
            f"unknown model {model!r}; expected one of {EFT}, {FLUX}, {BULK}, mirror_quintic_lcs, classical_kahler"
        )
    return {
        "status": "completed",
        "model": model,
        "scope": scope,
        "unchecked": unchecked,
        "summary": {"record_count": len(records), "counts": counts},
        "records": records,
    }
