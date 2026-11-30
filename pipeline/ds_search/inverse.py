"""Predict a flux window near a common period zero and challenge it with a new construction."""
import itertools
import json
import math
import statistics
import urllib.request
from collections import Counter
from decimal import Decimal

from .agent import validate_rule, matches
from .cohort_agent import _ask_local, _NoRedirect
from .corrections import check_orders, _reference_tau
from .data import DATA_DIR, iter_ks
from .physics import _bisect, _id
from .quintic import (
    FIELDS,
    _contraction,
    check_geometry,
    check_quintic,
    compare_period_order,
    periods,
)


def _forecast(h1):
    h = (0, h1, -2, 0)

    def imaginary_h(y):
        return _contraction(h, periods(1j * y, order=1)[0]).imag

    lo, hi = 1.71, 10.0
    if imaginary_h(lo) * imaginary_h(hi) >= 0:
        return None
    z = 1j * _bisect(imaginary_h, lo, hi)
    v, dv = periods(z, order=1)
    volume = (
        1j * sum(v[j].conjugate() * v[j + 2] - v[j] * v[j + 2].conjugate() for j in range(2))
    ).real
    return z, v, dv, volume


def _flux_pool(spec):
    rows = {}
    for h1 in spec["ns_e1"]:
        anchor = _forecast(h1)
        if not anchor:
            continue
        z, v, dv, vol = anchor
        h = (0, h1, -2, 0)
        for n in spec["rr_multiples"]:
            base = [0, 11 * n, 0, -2 * n]
            e0star = -_contraction(base, v).real
            for offset in spec["rr_e0_offsets"]:
                f = [round(e0star) + offset, *base[1:]]
                charge = -2 * f[0] + 2 * n * h1
                s = _contraction(f, dv) / _contraction(h, dv)
                if not 0 < charge <= spec["charge_search_cap"] or s.imag <= 0:
                    continue
                pars = dict(zip(FIELDS, [*f, *h]))
                rows[tuple(pars.values())] = {
                    "id": _id("inverse", pars),
                    "flux": pars,
                    "n_flux_cover": charge,
                    "z_anchor_im": z.imag,
                    "forecast_s_real": s.real,
                    "forecast_s_im": s.imag,
                    "forecast_g_s": 1 / s.imag,
                    "forecast_k_cs_s": -math.log(2 * s.imag * vol),
                    "forecast_w0": abs(_contraction(f, v)),
                }
    return list(rows.values())


def _ray_exponent(ray, sources):
    pos = sources["basis_position"]
    n = len(ray["ray"])
    if (
        type(pos) is not int
        or not 0 <= pos < n
        or type(sources["dual_coxeter"]) is not int
        or sources["dual_coxeter"] < 1
    ):
        raise ValueError("invalid divisor basis position or dual Coxeter number")
    k_drr = 0
    for i, j, k, value in ray["triple_intersections"]:
        for a, b, c in set(itertools.permutations((i, j, k))):
            if a == pos:
                k_drr += value * ray["ray"][b] * ray["ray"][c]
    if k_drr <= 0:
        raise ValueError("selected divisor has nonpositive ray volume")
    return (2 * math.pi / sources["dual_coxeter"]) * k_drr / ray["kappa_ray"], k_drr


def _order_inputs(ray, spec, exponent, w, gs, kcs):
    sources = spec["source_assumptions"]
    return dict(
        h11=ray["h11"],
        h21=ray["h21"],
        kappa_ray=ray["kappa_ray"],
        restriction="fixed_kahler_ray",
        g_s=gs,
        k_cs_s=kcs,
        w0_abs=w,
        np_prefactor=sources["np_prefactor"],
        np_exponent=exponent,
        uplift_power=sources["uplift_power"],
        next_power=spec["next_power"],
    )


def _certificate(result, required):
    for well in result["bbhl"]["wells"]:
        bound = well["persistence"].get("additional_inverse_power")
        if (
            bound
            and well.get("tree_to_first_order", {}).get("status") == "positive_margins"
            and required < Decimal(bound["abs_C_strictly_below"])
        ):
            return well
    return None


def _distance(w, limits):
    return max(limits[0] - w, 0.0, w - limits[1])


def _predict(point, spec, ray, exponent, bias):
    w = point["forecast_w0"] + bias
    if not 0 < w < spec["source_assumptions"]["np_prefactor"]:
        return None
    params = _order_inputs(ray, spec, exponent, w, point["forecast_g_s"], point["forecast_k_cs_s"])
    ratio = spec["source_assumptions"]["uplift_ratio_at_proposal"]
    result = check_orders({**params, "uplift_ratio": ratio})
    p = result["params"]
    # Fix both absolute D and the challenged absolute |C| before the full solve.
    required = Decimal(
        str(
            spec["next_fraction_of_reference_energy"]
            * (p["D"] / ratio)
            * _reference_tau(p) ** (p["next_power"] - p["uplift_power"])
        )
    )
    cert = _certificate(result, required)
    predicts = (
        _distance(w, spec["target_w0"]) == 0
        and point["forecast_g_s"] <= spec["max_g_s"]
        and bool(result["tree"]["wells"])
        and cert is not None
    )
    return {
        **point,
        "predicted_w0": w,
        "predicts_joint_pass": predicts,
        "frozen_D": p["D"],
        "required_abs_C": str(required),
        "forecast_bbhl_well": bool(result["bbhl"]["wells"]),
        "forecast_certificate": cert["persistence"]["additional_inverse_power"] if cert else None,
    }


def _challenge(proposal, spec, geom, ray, exponent, on_progress=None):
    _notify(on_progress, "flux", "Solving cubic-period F-terms", candidate_id=proposal["id"])
    flux = check_quintic(proposal["flux"], geom, pivot="complex_structure")
    witness = {**proposal, "checked_flux": flux}
    if not flux["solutions"]:
        return {**witness, "checked_joint_pass": None, "status": "F_term_root_unresolved"}
    # Match the proposed local branch by distance in moduli, independently of target |W0|.
    tolerances = spec["branch_tolerances"]

    def distance(r):
        zerr = (
            abs(complex(r["z_real"], r["z_imag"]) - 1j * proposal["z_anchor_im"])
            / proposal["z_anchor_im"]
        )
        serr = (
            abs(
                complex(
                    r["s_real"] - proposal["forecast_s_real"], r["s_imag"] - proposal["forecast_s_im"]
                )
            )
            / proposal["forecast_s_im"]
        )
        return max(zerr / tolerances["relative_z"], serr / tolerances["relative_s"])

    sol = min(flux["solutions"], key=distance)
    witness["branch_distance_in_tolerance_units"] = distance(sol)
    if distance(sol) > 1:
        return {**witness, "checked_joint_pass": None, "status": "local_flux_branch_unmatched"}
    w = sol["w0_abs"]
    witness.update(measured_w0=w, measured_g_s=sol["g_s"])
    if not 0 < w < spec["source_assumptions"]["np_prefactor"]:
        return {**witness, "checked_joint_pass": False, "status": "outside_tree_reference_branch"}
    params = _order_inputs(ray, spec, exponent, w, sol["g_s"], sol["k_tree_su"])
    _notify(on_progress, "stability", "Reoptimizing radial wells at each order", candidate_id=proposal["id"])
    orders = check_orders({**params, "D": proposal["frozen_D"]})
    accepted_well = _certificate(orders, Decimal(proposal["required_abs_C"]))
    criteria = {
        "target_w0": _distance(w, spec["target_w0"]) == 0,
        "target_g_s": sol["g_s"] <= spec["max_g_s"],
        "tree_positive_well": bool(orders["tree"]["wells"]),
        "first_order_positive_well": bool(orders["bbhl"]["wells"]),
        "common_positive_branch_through_first_order": any(
            well.get("tree_to_first_order", {}).get("status") == "positive_margins"
            for well in orders["bbhl"]["wells"]
        ),
        "joint_branch_and_extra_coefficient_certificate": accepted_well is not None,
    }
    if accepted_well:
        radial_scale = math.sqrt(2 * accepted_well["tau"] / ray["kappa_ray"])
        area = radial_scale * ray["positive_pairing_min"]
        witness["shortest_listed_toric_curve_einstein"] = area
        witness["shortest_listed_toric_curve_string"] = area * math.sqrt(sol["g_s"])
    passed = all(criteria.values())
    if passed:
        _notify(on_progress, "stability", "Checking the quartic-period branch", candidate_id=proposal["id"])
        refinement = compare_period_order(proposal["flux"], geom, sol)
        if refinement["status"] == "matched":
            refined = refinement["solution"]
            if 0 < refined["w0_abs"] < params["np_prefactor"]:
                updated = {
                    **params,
                    "w0_abs": refined["w0_abs"],
                    "g_s": refined["g_s"],
                    "k_cs_s": refined["k_tree_su"],
                }
                order4 = check_orders({**updated, "D": proposal["frozen_D"]})
                well4 = _certificate(order4, Decimal(proposal["required_abs_C"]))
                refinement["radial_orders"] = order4
                refinement["joint_endpoint_preserved"] = (
                    _distance(refined["w0_abs"], spec["target_w0"]) == 0
                    and refined["g_s"] <= spec["max_g_s"]
                    and bool(order4["tree"]["wells"])
                    and well4 is not None
                )
            else:
                refinement["joint_endpoint_preserved"] = False
        else:
            refinement["joint_endpoint_preserved"] = None
        witness["period_order_4"] = refinement
    return {
        **witness,
        "checked_joint_pass": passed,
        "criteria": criteria,
        "orders": orders,
        "status": "eligible_for_next_order_within_ray" if passed else "failed_declared_endpoint",
    }


POLICY_FIELDS = ["f_e0", "f_e1", "f_m1", "h_e1", "n_flux_cover", "forecast_w0", "forecast_g_s"]


def _policy_row(p):
    return {**p["flux"], **{k: p[k] for k in ("n_flux_cover", "forecast_w0", "forecast_g_s")}}


def _choose_supported(model, examples, pool, seed):
    """Let the local agent choose among flux cuts with measured prospective support."""
    menu = {}
    for field in ("f_e0", "f_e1", "f_m1", "h_e1"):
        trials = []
        for cut in sorted({ex["inputs"][field] for ex in examples}):
            for op in ("<=", ">="):
                rule = validate_rule(
                    {"conditions": [{"fields": [field], "op": "value", "cmp": op, "cut": cut}]},
                    POLICY_FIELDS,
                )
                support = sum(matches(rule, r) for r in pool)
                pos = [matches(rule, ex["inputs"]) for ex in examples if ex["label"]]
                neg = [matches(rule, ex["inputs"]) for ex in examples if not ex["label"]]
                if 0 < support < len(pool) and any(pos) and neg:
                    ba = (statistics.mean(pos) + 1 - statistics.mean(neg)) / 2
                    trials.append((ba, -abs(support / len(pool) - 0.5), rule, support))
        if trials:
            ba, _, rule, support = max(trials, key=lambda row: row[:2])
            menu[field] = {
                "rule": rule,
                "training_balanced_accuracy": ba,
                "unlabeled_matches": support,
            }
    if not menu:
        return None, menu
    schema = {
        "type": "object",
        "properties": {"choice": {"type": "string", "enum": list(menu)}},
        "required": ["choice"],
        "additionalProperties": False,
    }
    prompt = {
        "menu": menu,
        "known_examples": examples,
        "task": "Select one supported flux cut to prioritize the next costly constructions. Balance training errors and unexplored coverage.",
    }
    body = {
        "model": model,
        "stream": False,
        "format": schema,
        "options": {"temperature": 0, "seed": seed},
        "messages": [{"role": "user", "content": json.dumps(prompt)}],
    }
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    with opener.open(req, timeout=180) as reply:
        raw = json.load(reply)["message"]["content"]
    choice = json.loads(raw).get("choice")
    return (choice if choice in menu else None), menu


def _request_policy(reviewed, remaining, spec, model, round_number):
    examples = [
        {
            "inputs": _policy_row(r),
            "label": int(r["checked_joint_pass"]),
            "actual_w0": r["measured_w0"],
        }
        for r in reviewed
        if r.get("checked_joint_pass") is not None and "measured_w0" in r
    ]
    evidence = {
        "source": "mirror-quintic local flux construction with a conditional radial EFT",
        "tier": "computed finite-order endpoint on one geometry",
        "endpoint": "hit the W0 and g_s target with a positive radial well satisfying the coefficient challenge",
        "target_w0": spec["target_w0"],
        "max_g_s": spec["max_g_s"],
        "training": examples,
        "baseline": ["forecast_w0"],
        "proposal_use": "Prioritize the next distinct flux assignments in the solver budget. Include at least one raw integer flux component.",
    }
    pool = [_policy_row(r) for r in remaining]
    evidence["unlabeled_pool_feature_ranges"] = {
        k: [min(r[k] for r in pool), max(r[k] for r in pool)] for k in POLICY_FIELDS
    }
    evidence[
        "selection_requirement"
    ] = "The cut should select at least one prior observed positive and a nonempty, proper subset of this pool. One threshold on a raw flux is allowed."
    result = {"training_evidence": evidence, "model": model, "rule": None, "attempts": []}
    actual, raw = _ask_local(model, POLICY_FIELDS, evidence, 41 + round_number, [])
    result["model"] = actual
    entry = {"reply": raw}
    result["attempts"].append(entry)
    try:
        rule = validate_rule(raw, POLICY_FIELDS)
        if not any(
            f in ("f_e0", "f_e1", "f_m1", "h_e1") for c in rule["conditions"] for f in c["fields"]
        ):
            raise ValueError("flux policy must use an integer flux component")
        if any(c["op"] in ("sum", "difference") for c in rule["conditions"]):
            raise ValueError("no commensurate sums declared in this policy")
        support = sum(matches(rule, r) is True for r in pool)
        if not 0 < support < len(pool) or not any(
            ex["label"] and matches(rule, ex["inputs"]) for ex in examples
        ):
            raise ValueError(
                f"This predicate selects {support} of {len(pool)} proposals or misses every checked positive. Use an observed range of a raw flux."
            )
        result.update(rule=rule, pool_matches=support, pool_size=len(pool))
    except ValueError as exc:
        entry["rejection"] = str(exc)
    if result["rule"] is None:
        choice, menu = _choose_supported(model, examples, pool, 100 + round_number)
        result["supported_menu"] = menu
        result["model_choice"] = choice
        if choice is not None:
            result.update(
                rule=menu[choice]["rule"],
                pool_matches=menu[choice]["unlabeled_matches"],
                pool_size=len(pool),
            )
    return result


def _notify(callback, stage, message, **details):
    if callback is not None:
        callback({"stage_id": stage, "message": message, **details})


def run_inverse(spec, *, model=None, on_progress=None):
    for field in ("ns_e1", "rr_multiples", "rr_e0_offsets"):
        if (
            not isinstance(spec.get(field), list)
            or not spec[field]
            or any(type(n) is not int for n in spec[field])
        ):
            raise ValueError(f"{field} needs an integer list")
    for field in ("rounds", "batch", "charge_search_cap", "next_power"):
        if type(spec[field]) is not int or spec[field] < 1:
            raise ValueError(f"{field} must be a positive integer")
    if (
        spec["batch"] < 2
        or not 0 <= spec["target_w0"][0] < spec["target_w0"][1]
        or spec["max_g_s"] <= 0
    ):
        raise ValueError("supply an ordered |W0| window, positive coupling limit and batch >= 2")
    if (
        spec["next_fraction_of_reference_energy"] < 0
        or spec["source_assumptions"]["uplift_ratio_at_proposal"] <= 0
    ):
        raise ValueError("invalid coefficient challenge or uplift ratio")
    if any(spec["branch_tolerances"][k] <= 0 for k in ("relative_z", "relative_s")):
        raise ValueError("branch tolerances must be positive")
    _notify(on_progress, "geometry", "Loading the toric phase and its period family")
    ray = json.loads((DATA_DIR / "mirror_quintic_ray.json").read_text())
    geom = next((r for r in iter_ks(DATA_DIR / "v05.gz") if r["id"] == spec["geometry_id"]), None)
    if (
        geom is None
        or geom["id"] != ray["geometry_id"]
        or set(map(tuple, geom["payload"]["vertices"])) != set(map(tuple, ray["newton_vertices"]))
    ):
        raise ValueError("no matching KS geometry, period basis and tree-level ray")
    check_geometry(geom)
    exponent, k_drr = _ray_exponent(ray, spec["source_assumptions"])
    _notify(on_progress, "geometry", "Verified the KS vertices and the supplied Kähler ray", geometry_id=geom["id"], complete=True)
    _notify(on_progress, "proposal", "Enumerating integer flux pairs")
    remaining = _flux_pool(spec)
    initial_count = len(remaining)
    _notify(on_progress, "proposal", "Enumerated admissible flux pairs within the search budget", integer_pairs=initial_count)
    rounds, reviewed, queue = [], [], []
    for i in range(spec["rounds"]):
        errors = [r["measured_w0"] - r["forecast_w0"] for r in reviewed if "measured_w0" in r]
        bias = statistics.median(errors) if errors else 0.0
        mid = statistics.mean(spec["target_w0"])
        ordered = sorted(
            remaining,
            key=lambda r: (
                max(0.0, r["forecast_g_s"] - spec["max_g_s"]),
                _distance(r["forecast_w0"] + bias, spec["target_w0"]),
                abs(r["forecast_w0"] + bias - mid),
                r["id"],
            ),
        )
        if not remaining:
            break
        policy = (
            _request_policy(reviewed, remaining, spec, model, i + 1) if model and reviewed else None
        )
        if policy and policy["rule"]:
            # A learned rule changes priorities among feasible candidates. The
            # fixed physics objective and the independent checker stay the same.
            ordered.sort(key=lambda r: matches(policy["rule"], _policy_row(r)) is not True)
        # Include boundary controls after the target-matching region.
        inside = [r for r in ordered if _distance(r["forecast_w0"] + bias, spec["target_w0"]) == 0]
        outside = [r for r in ordered if _distance(r["forecast_w0"] + bias, spec["target_w0"]) > 0]
        shortlist = inside[: spec["batch"]] + outside[: spec["batch"]]
        _notify(on_progress, "proposal", "Checking conditional forecasts and selecting controls", round=i + 1)
        predictions = [
            p for r in shortlist if (p := _predict(r, spec, ray, exponent, bias)) is not None
        ]
        hits = [p for p in predictions if p["predicts_joint_pass"]]
        controls = [p for p in predictions if not p["predicts_joint_pass"]]
        n = min(len(hits), spec["batch"] - 1)
        compare = controls[: spec["batch"] - n]
        chosen = hits[: spec["batch"] - len(compare)] + compare
        if not chosen:
            break
        _notify(on_progress, "proposal", "Selected the flux batch", round=i + 1, selected=len(chosen))
        results = []
        for p in chosen:
            result = _challenge(p, spec, geom, ray, exponent, on_progress=on_progress)
            results.append(result)
            _notify(on_progress, "stability" if "orders" in result else "flux",
                    "Recorded candidate checks", round=i + 1, candidate=result)
        for r in results:
            if r.get("period_order_4", {}).get("joint_endpoint_preserved"):
                queue.append(r["id"])
        taken = {r["id"] for r in results}
        remaining = [p for p in remaining if p["id"] not in taken]
        rounds.append(
            {
                "round": i + 1,
                "flux_policy": policy,
                "forecast_bias_from_prior_checks": bias,
                "shortlisted": len(predictions),
                "checked": results,
                "counterexamples": [
                    r["id"]
                    for r in results
                    if r["checked_joint_pass"] is not None
                    and r["predicts_joint_pass"] != r["checked_joint_pass"]
                ],
            }
        )
        reviewed.extend(results)
    _notify(on_progress, "review", "Assembling checks and the follow-up queue", checked=len(reviewed))
    return {
        "geometry_id": geom["id"],
        "spec": spec,
        "ray_source": "data/mirror_quintic_ray.json",
        "kappa_ray": ray["kappa_ray"],
        "kappa_divisor_ray_ray": k_drr,
        "a_effective": exponent,
        "proposal": "At the imaginary root H·Π(z*)=0 through q¹, S*=(F·Π′)/(H·Π′). Near the common flux-period zero, |W0| is approximately |F·Π(z*)|. Later rounds add the median signed calibration error from prior constructed fluxes.",
        "checker": "Twelve fixed starts, independent q³ F-term solve; match the local branch by moduli. Freeze the proposed absolute uplift and |C| before solving. Re-optimize tree and first-order BBHL radial/axion potentials.",
        "summary": {
            "integer_pairs": initial_count,
            "checked": len(reviewed),
            "statuses": dict(Counter(r["status"] for r in reviewed)),
            "period_order_4_preserved": len(queue),
            "prediction_mismatches": sum(len(r["counterexamples"]) for r in rounds),
        },
        "rounds": rounds,
        "next_order_queue": queue,
        "next_calculations": [
            "validate orientifold and compatible flux/brane tadpoles",
            "derive gauge sector, prefactor and uplift microscopically",
            "stabilize transverse Kähler fields and include their mixing",
            "compute actual higher-order coefficients and compare to the reported interval bounds",
            "check the ten-dimensional warp solution",
        ],
        "scope": "Conditional radial EFT and truncated local flux solutions on one toric phase. The charge cap is a search budget. The divisor source, gauge dynamics, fixed uplift prescription and next-order test amplitude are research assumptions.",
    }
