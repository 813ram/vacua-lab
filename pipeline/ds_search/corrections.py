"""First-order BBHL correction and interval checks in a one-Kähler-modulus truncation."""

from __future__ import annotations

import math
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from typing import NamedTuple

from .physics import _bisect, _id, _number


MODEL = "bbhl_one_modulus"
SOURCE = "https://arxiv.org/abs/hep-th/0204254"
NORMALIZATION_SOURCE = "https://arxiv.org/abs/hep-th/0502058"
DOWN = Context(prec=48, rounding=ROUND_FLOOR)
UP = Context(prec=48, rounding=ROUND_CEILING)


class Interval:
    """Closed decimal enclosure with directed arithmetic. exp and sqrt get a guard ulp."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        self.lo = Decimal(str(lo))
        self.hi = self.lo if hi is None else Decimal(str(hi))
        if self.hi < self.lo:
            raise ValueError("reversed interval")

    def __add__(self, other):
        b = box(other)
        return Interval(DOWN.add(self.lo, b.lo), UP.add(self.hi, b.hi))

    __radd__ = __add__

    def __neg__(self):
        return Interval(self.hi.copy_negate(), self.lo.copy_negate())

    def __sub__(self, other):
        return self + (-box(other))

    def __rsub__(self, other):
        return box(other) + (-self)

    def __mul__(self, other):
        b = box(other)
        endpoints = [(a, c) for a in (self.lo, self.hi) for c in (b.lo, b.hi)]
        return Interval(
            min(DOWN.multiply(a, c) for a, c in endpoints),
            max(UP.multiply(a, c) for a, c in endpoints),
        )

    __rmul__ = __mul__

    def __truediv__(self, other):
        b = box(other)
        if b.lo <= 0 <= b.hi:
            raise ZeroDivisionError("interval contains zero")
        return self * Interval(DOWN.divide(Decimal(1), b.hi), UP.divide(Decimal(1), b.lo))

    def __rtruediv__(self, other):
        return box(other) / self

    def half_power(self, twice_p):
        if self.lo <= 0:
            raise ValueError("half-power needs a positive interval")
        if twice_p < 0:
            return 1 / self.half_power(-twice_p)
        integer, half = divmod(twice_p, 2)
        result = Interval(DOWN.power(self.lo, integer), UP.power(self.hi, integer))
        if half:
            result = result * self.sqrt()
        return result

    def sqrt(self):
        return Interval(DOWN.next_minus(DOWN.sqrt(self.lo)), UP.next_plus(UP.sqrt(self.hi)))

    def exp(self):
        return Interval(DOWN.next_minus(DOWN.exp(self.lo)), UP.next_plus(UP.exp(self.hi)))

    def mid_float(self):
        return float(DOWN.divide(DOWN.add(self.lo, self.hi), Decimal(2)))


def box(value):
    return value if isinstance(value, Interval) else Interval(value)


PI = Interval("3.14159265358979323846264338327950288", "3.14159265358979323846264338327950289")
ZETA3 = Interval("1.20205690315959428539973816151144999", "1.20205690315959428539973816151145000")


class Term(NamedTuple):
    coefficient: Interval
    decay_multiple: int
    twice_power: int
    cosine: bool = False


def _parameters(params):
    params = dict(params)
    for key, aliases in (
        ("kappa", ("kappa111", "kappa_ray")),
        ("A", ("np_prefactor",)),
        ("a", ("np_exponent",)),
        ("D", ("uplift_d",)),
    ):
        present = [k for k in (key, *aliases) if k in params]
        if len(present) > 1:
            raise ValueError(f"provide a single definition of {key}")
        if present:
            params[key] = params[present[0]]
    out = {
        k: _number(params, k, integer=True, positive=True) for k in ("h11", "kappa", "uplift_power")
    }
    restriction = params.get("restriction", "one_modulus")
    if restriction not in ("one_modulus", "fixed_kahler_ray"):
        raise ValueError("unrecognized Kähler restriction")
    if out["h11"] != 1 and restriction != "fixed_kahler_ray":
        raise ValueError("h11>1 requires explicit restriction='fixed_kahler_ray'")
    out["restriction"] = restriction
    out["h21"] = _number(params, "h21", integer=True)
    if out["h21"] < 0:
        raise ValueError("h21 must be nonnegative")
    out.update({k: _number(params, k, positive=True) for k in ("g_s", "w0_abs", "A", "a")})
    if out["w0_abs"] >= out["A"]:
        raise ValueError("the positive tree SUSY reference requires |W0|<A")
    if ("k_cs" in params) == ("k_cs_s" in params):
        raise ValueError("provide k_cs (CS only) or k_cs_s (includes dilaton) exactly once")
    for key in ("k_cs", "k_cs_s"):
        if key in params:
            out[key] = _number(params, key)
    if ("D" in params) == ("uplift_ratio" in params):
        raise ValueError("provide D (or uplift_d) or uplift_ratio exactly once")
    if "D" in params:
        out["D"] = _number(params, "D")
    else:
        ratio = _number(params, "uplift_ratio")
        out["uplift_ratio_prior"] = ratio
        ref = _reference_tau(out)
        exp_kcs_s = _normalization(out).mid_float()
        volume = math.sqrt(2 / out["kappa"]) * ref**1.5 / 3
        # |W_AdS| = (2 x/3) w/(1+2 x/3), computed without cancellation.
        x = out["a"] * ref
        abs_w_ads = (2 * x / 3) * out["w0_abs"] / (1 + 2 * x / 3)
        eads = 3 * exp_kcs_s * (abs_w_ads / volume) ** 2
        out["D"] = ratio * eads * ref ** out["uplift_power"]
    if out["D"] < 0 or not math.isfinite(out["D"]):
        raise ValueError("the derived absolute uplift must be finite and nonnegative")
    out["next_power"] = _number(params, "next_power", default=5, integer=True, positive=True)
    return out


def _reference_tau(p):
    l = math.log(p["A"]) - math.log(p["w0_abs"])
    return _bisect(lambda t: l + math.log1p(2 * t / 3) - t, 0, 2 * l + 10) / p["a"]


def _normalization(p):
    return box(p["k_cs_s"]).exp() if "k_cs_s" in p else box(p["k_cs"]).exp() * box(p["g_s"]) / 2


def _series(p):
    a, A, w, gs = (box(p[k]) for k in ("a", "A", "w0_abs", "g_s"))
    chi = 2 * (p["h11"] - p["h21"])
    xi_hat = -chi * ZETA3 / (16 * PI * PI * PI * gs * gs.sqrt())
    volume_norm = (box(2) / p["kappa"]).sqrt() / 3
    hstar = xi_hat / (2 * volume_norm)
    norm = _normalization(p) / (volume_norm * volume_norm)
    # Each term is coefficient * exp(-k*a*tau) * tau^(-n/2), optionally times cos(a*theta).
    base = [
        Term(norm * 4 * a * a * A * A / 3, 2, 2),
        Term(norm * 4 * a * A * A, 2, 4),
        Term(-norm * 4 * a * A * w, 1, 4, True),
        Term(box(p["D"]), 0, 2 * p["uplift_power"]),
    ]
    delta = [
        Term(norm * hstar * 2 * a * a * A * A / 3, 2, 5),
        Term(-norm * hstar * 2 * a * A * A, 2, 7),
        Term(norm * hstar * 2 * a * A * w, 1, 7, True),
        Term(norm * hstar * 3 * w * w / 2, 0, 9),
        Term(norm * hstar * 3 * A * A / 2, 2, 9),
        Term(-norm * hstar * 3 * A * w, 1, 9, True),
    ]
    return base, delta, hstar, xi_hat, volume_norm


def _float_terms(terms, a, phase):
    return [(c.mid_float() * (phase if cos else 1), k * a, n / 2, cos) for c, k, n, cos in terms]


def _evaluate(terms, a, tau):
    v = g = h = ax = 0.0
    for coeff, decay, p, cosine in terms:
        term = coeff * math.exp(-decay * tau) * tau**-p
        rate = -decay - p / tau
        v += term
        g += term * rate
        h += term * (rate**2 + p / tau**2)
        if cosine:
            ax -= a * a * term
    return v, g, h, ax


def _enclose(terms, a, phase, left, right):
    t = Interval(left, right)
    v = g = h = ax = box(0)
    for c, k, n, cosine in terms:
        if c.lo == c.hi == 0:
            continue
        power = box(n) / 2
        term = c * ((-k * a) * t).exp() * t.half_power(-n)
        if cosine:
            term = phase * term
            ax = ax - a * a * term
        rate = k * a + power / t
        v = v + term
        g = g - term * rate
        h = h + term * (rate * rate + power / (t * t))
    return v, g, h, ax


def _certificate(terms, params, hstar, minimum, remainders):
    """A conditional persistence bound, for a remainder even around the checked axion phase."""
    a = box(params["a"])
    tau, phase = minimum["tau"], minimum["cosine_phase"]
    width = min(0.08 / params["a"], 0.03 * tau, 0.25 * (minimum["barrier_tau"] - tau))
    # Try progressively smaller boxes around the numerical seed. All accepted inequalities
    # are evaluated on the actual decimal endpoints returned to callers.
    for factor in (1.0, 0.25, 0.0625, 0.015625):
        edges = [Decimal(str(tau + width * factor * (2 * i / 16 - 1))) for i in range(17)]
        if edges[0] >= edges[-1]:
            continue
        correction_fraction = hstar * Interval(edges[0], edges[-1]).half_power(-3)
        metric_lower = (1 - box("2.5") * correction_fraction).lo
        if metric_lower <= 0 or (1 + correction_fraction).lo <= 0:
            continue
        boxes = [_enclose(terms, a, phase, l, r) for l, r in zip(edges, edges[1:])]
        lhs = _enclose(terms, a, phase, edges[0], edges[0])[1]
        rhs = _enclose(terms, a, phase, edges[-1], edges[-1])[1]
        bounds = {
            "abs_delta_v": min(b[0].lo for b in boxes),
            "abs_delta_tau_slope": min(lhs.hi.copy_negate(), rhs.lo),
            "abs_delta_tau_curvature": min(b[2].lo for b in boxes),
            "abs_delta_theta_curvature": min(b[3].lo for b in boxes),
        }
        if min(bounds.values()) <= 0:
            continue
        if remainders is None:
            tested = "unknown_remainder"
        else:
            tested = (
                "within_sufficient_bounds"
                if all(remainders[k] < v for k, v in bounds.items())
                else "exceeds_sufficient_bounds"
            )
        q = params["next_power"]
        tmin = box(edges[0])
        coefficient = min(
            (box(bounds["abs_delta_v"]) * tmin.half_power(2 * q)).lo,
            (box(bounds["abs_delta_tau_slope"]) * tmin.half_power(2 * q + 2) / q).lo,
            (box(bounds["abs_delta_tau_curvature"]) * tmin.half_power(2 * q + 4) / (q * (q + 1))).lo,
        )
        return {
            "status": "positive_margins",
            "truncated_metric_ratio_lower": str(metric_lower),
            "additional_inverse_power": {"power": q, "abs_C_strictly_below": str(coefficient)},
            "tau_interval": [str(edges[0]), str(edges[-1])],
            "strict_uniform_limits": {k: str(v) for k, v in bounds.items()},
            "remainder_result": tested,
            "assumption": "R is C2 and even about the reported axion phase; supplied limits cover this interval.",
        }
    return {"status": "no_positive_interval_certificate", "remainder_result": "undetermined"}


def _scan(terms, params, hstar, reference, corrected):
    a = params["a"]
    lo, hi = 0.55 * reference, 3 * reference
    grid = sorted({reference, *(lo + (hi - lo) * i / 192 for i in range(193))})
    extrema = []
    for phase in (1, -1):
        ft = _float_terms(terms, a, phase)

        def deriv(t):
            return _evaluate(ft, a, t)[1]

        left, gl = grid[0], deriv(grid[0])
        roots = []
        for right in grid[1:]:
            gr = deriv(right)
            if gl == 0 and left != lo:
                roots.append(left)
            elif gl != 0 and gr != 0 and (gl > 0) != (gr > 0):
                roots.append(_bisect(deriv, left, right))
            left, gl = right, gr
        branch = []
        for tau in roots:
            v, grad, curv, ax = _evaluate(ft, a, tau)
            h = hstar.mid_float() / tau**1.5
            # Truncated K = K0-2h has metric G0(1-5h/2); invert to consistent order.
            inv_real_tree_metric = (2 / 3) * tau**2
            if corrected:
                # Split coordinate curvature into tree and linear pieces for a first-order mass.
                # Metric sign is checked separately to exclude degenerate truncated charts.
                base_terms = _float_terms(terms[:4], a, phase)
                _, _, tree_curv, tree_ax = _evaluate(base_terms, a, tau)
                m_tau = inv_real_tree_metric * (curv + 2.5 * h * tree_curv)
                m_ax = inv_real_tree_metric * (ax + 2.5 * h * tree_ax)
            else:
                m_tau, m_ax = inv_real_tree_metric * curv, inv_real_tree_metric * ax
            metric_factor = 1 - 2.5 * h if corrected else 1
            point = {
                "tau": tau,
                "cosine_phase": phase,
                "energy": v,
                "tau_slope": grad,
                "tau_curvature": curv,
                "theta_curvature": ax,
                "mass2_tau": m_tau,
                "mass2_theta": m_ax,
                "metric_ratio_to_tree": metric_factor,
                "xi_hat_over_two_volume": h,
            }
            branch.append(point)
        for i, point in enumerate(branch):
            if (
                min(
                    point[k]
                    for k in (
                        "energy",
                        "tau_curvature",
                        "theta_curvature",
                        "mass2_tau",
                        "mass2_theta",
                        "metric_ratio_to_tree",
                    )
                )
                <= 0
            ):
                continue
            for barrier in branch[i + 1 :]:
                if barrier["tau_curvature"] < 0 and barrier["energy"] > point["energy"]:
                    point.update(
                        barrier_tau=barrier["tau"], barrier_height=barrier["energy"] - point["energy"]
                    )
                    break
        extrema.extend(branch)
    wells = [pt for pt in extrema if "barrier_tau" in pt]
    return {
        "status": "positive_well_with_barrier" if wells else "no_qualifying_well_in_window",
        "extrema": extrema,
        "wells": wells,
        "scan_interval": [lo, hi],
    }


_REMAINDER_KEYS = (
    "abs_delta_v",
    "abs_delta_tau_slope",
    "abs_delta_tau_curvature",
    "abs_delta_theta_curvature",
)


def check_orders(params, *, remainder=None):
    """Same absolute inputs at tree level and at first order in xi_hat/(2V)."""
    p = _parameters(params)
    supplied = None
    if remainder is not None:
        if set(remainder) != set(_REMAINDER_KEYS):
            raise ValueError("supply all four uniform absolute remainder bounds")
        supplied = {k: Decimal(str(_number(remainder, k))) for k in _REMAINDER_KEYS}
        if min(supplied.values()) < 0:
            raise ValueError("absolute remainder bounds must be nonnegative")
    base, delta, hstar, xi_hat, volume_norm = _series(p)
    ref = _reference_tau(p)
    tree = _scan(base, p, hstar, ref, False)
    corrected = _scan(base + delta, p, hstar, ref, True)
    # Enclose the whole affine path V0 + lambda*dV on one common interval.
    # Uniform slope signs and positive Hessian certify a continuous local branch.
    path = Interval(Decimal(0), Decimal(1))
    homotopy = base + [t._replace(coefficient=t.coefficient * path) for t in delta]
    for well in corrected["wells"]:
        if tree["wells"]:
            proof = _certificate(homotopy, p, hstar * path, well, None)
            well["tree_to_first_order"] = {
                "status": proof["status"],
                "tau_interval": proof.get("tau_interval"),
                "strict_uniform_limits": proof.get("strict_uniform_limits"),
                "domain": "all 0 <= lambda <= 1, V_tree + lambda*delta_V_BBHL, fixed axion phase",
            }
        well["persistence"] = _certificate(base + delta, p, hstar, well, supplied)
    obs = {"tree_well": bool(tree["wells"]), "bbhl_well": bool(corrected["wells"])}
    if tree["wells"]:
        point = tree["wells"][0]
        at = _evaluate(_float_terms(delta, p["a"], point["cosine_phase"]), p["a"], point["tau"])
        obs["delta_at_tree_min"] = dict(
            zip(("energy", "tau_slope", "tau_curvature", "theta_curvature"), at)
        )
    # Evaluate local G0 and the leading bulk correction coefficient independently of any minimum.
    leading = delta[3].coefficient.mid_float() * volume_norm.mid_float() ** 3
    return {
        "model": MODEL,
        "record_id": _id(MODEL, [p, remainder]),
        "params": p,
        "evidence_tier": "conditional_one_modulus_eft",
        "chi": 2 * (p["h11"] - p["h21"]),
        "xi_hat": xi_hat.mid_float(),
        "volume_over_tau_3_2": volume_norm.mid_float(),
        "constant_w_correction_coefficient_per_inverse_volume_cubed": leading,
        "restriction": p["restriction"],
        "orthogonal_moduli_masses": "unassessed",
        "tree": tree,
        "bbhl": corrected,
        "comparison": obs,
        "input_remainder": remainder,
        "singular_bulk": "undetermined_without_warp_profile",
    }


def run_corrections(spec):
    if not isinstance(spec.get("points"), list) or not spec["points"]:
        raise ValueError("supply at least one BBHL point")
    rows = [check_orders(p, remainder=spec.get("remainder")) for p in spec["points"]]
    return {
        "status": "completed",
        "model": MODEL,
        "sources": [SOURCE, NORMALIZATION_SOURCE],
        "summary": {
            "record_count": len(rows),
            "tree_wells": sum(r["comparison"]["tree_well"] for r in rows),
            "bbhl_wells": sum(r["comparison"]["bbhl_well"] for r in rows),
        },
        "records": rows,
        "scope": "Fixed supersymmetrically integrated-out S and complex structure; single positive divisor "
        "basis and single real nonperturbative prefactor. Compare fixed uplift D/tau^p and W at both orders.",
        "unchecked": [
            "source-dependent corrections to uplift and nonperturbative prefactor",
            "heavy-field relaxation",
            "loop, higher alpha-prime and multi-instanton terms",
            "microscopic remainder coefficients",
            "global compactification and ten-dimensional warping",
        ],
    }
