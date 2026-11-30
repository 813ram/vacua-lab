"""Forward construction and prospective falsification in the reduced EFT."""
import math
import random
from collections import Counter, defaultdict

from .agent import ask_local, matches
from .discovery import discover
from .physics import EFT, eft_proposals, check_eft

FEATURES = [
    "w0_abs",
    "np_prefactor",
    "np_exponent",
    "uplift_ratio",
    "correction_ratio",
    "uplift_power",
    "correction_power",
]


def assess(rows, rule, *, details=True):
    counts = Counter()
    mistakes = []
    for r in rows:
        label = r["reduced_ds"]
        pred = matches(rule, r)
        if label is None or pred is None:
            counts["unresolved"] += 1
            continue
        cell = ("true_" if pred == label else "false_") + ("positive" if pred else "negative")
        counts[cell] += 1
        if pred != label and details and len(mistakes) < 16:
            mistakes.append(
                {
                    k: r[k]
                    for k in ["record_id", "shape_block", *FEATURES, "reduced_ds", "assay_status"]
                    if k in r
                }
            )
    tp, fp, tn, fn = [
        counts[k] for k in ("true_positive", "false_positive", "true_negative", "false_negative")
    ]
    ba = (tp / (tp + fn) + tn / (tn + fp)) / 2 if (tp + fn) * (tn + fp) else None
    return {
        "rows": len(rows),
        "counts": dict(counts),
        "balanced_accuracy": ba,
        "counterexamples": mistakes,
    }


def _choose(rule, pool, budget):
    # Deliberately query predicted negatives too, to detect false negatives.
    if not rule:
        return pool[:budget]
    hits, others = [], []
    for p in pool:
        (hits if matches(rule, p) else others).append(p)
    npos = min(len(hits), (budget + 1) // 2)
    neg = others[: budget - npos]
    return hits[: budget - len(neg)] + neg


def _agent_evidence(rows, previous, rng):
    subsets = defaultdict(list)
    for r in rows:
        if r["reduced_ds"] is not None:
            subsets[(r["reduced_ds"], matches(previous, r))].append(r)
    shown = []
    for subset in subsets.values():
        for r in rng.sample(subset, min(6, len(subset))):
            shown.append({k: r[k] for k in FEATURES + ["reduced_ds"] if k in r})
    return {
        "current_rule": previous,
        "observations": shown,
        "available_training_rows": len(rows),
        "training_performance": assess(rows, previous, details=False),
    }


def _off_grid(spec, seed, n=120):
    """Independent interpolation prior within the input box, fixed before scoring."""
    rng = random.Random(seed)
    grid = spec["grid"]

    def between(field, log=False):
        a, b = min(grid[field]), max(grid[field])
        return math.exp(rng.uniform(math.log(a), math.log(b))) if log else rng.uniform(a, b)

    rows = []
    # Restrict to positive-SUSY-reference branch 0 < |W0| < A.
    for _ in range(10 * n):
        if len(rows) == n:
            break
        point = {
            "w0_abs": between("w0_abs", log=True),
            "np_prefactor": between("np_prefactor"),
            "np_exponent": between("np_exponent"),
            "uplift_ratio": between("uplift_ratio"),
            "correction_ratio": between("correction_ratio") if "correction_ratio" in grid else 0.0,
            "uplift_power": rng.choice(grid.get("uplift_power", [3])),
            "correction_power": rng.choice(grid.get("correction_power", [4.5])),
        }
        if point["w0_abs"] < point["np_prefactor"]:
            rows.append(check_eft(point))
    return rows


def run_experiment(spec, *, rounds=2, batch=48, seed=41, model=None):
    if spec.get("model") != EFT or rounds < 1 or batch < 2:
        raise ValueError("experiment needs a KKLT grid, positive round count and batch >= 2")
    proposals = list(eft_proposals(spec))
    if any("uplift_ratio" not in p for p in proposals):
        raise ValueError("adaptive experiment expects an uplift_ratio grid")
    # Different a can give exactly the same normalized profile. Query one randomly
    # chosen representative per shape; omit those copies even inside development.
    rng = random.Random(seed)
    equivalents = defaultdict(list)
    for p in proposals:
        key = tuple(
            p[k]
            for k in (
                "shape_block",
                "uplift_ratio",
                "correction_ratio",
                "uplift_power",
                "correction_power",
            )
        )
        equivalents[key].append(p)
    partition = defaultdict(list)
    for identical in equivalents.values():
        rep = rng.choice(identical)
        partition[rep["shape_block"]].append(rep)
    blocks = sorted(partition)
    rng.shuffle(blocks)
    nseal = max(2, len(blocks) // 5)
    if len(blocks) - nseal < 12:
        raise ValueError(
            "adaptive experiment needs 12 development blocks plus separate final audit blocks"
        )
    sealed = blocks[:nseal]
    seed_points, pool = [], []
    for block in blocks[nseal:]:
        points = partition[block][:]
        rng.shuffle(points)
        n = max(1, len(points) // 3)
        seed_points.extend(points[:n])
        pool.extend(points[n:])
    rng.shuffle(pool)
    checked = list(map(check_eft, seed_points))
    history = []
    challenger = None
    for i in range(rounds + 1):
        search = discover(
            checked,
            "reduced_ds",
            FEATURES,
            group="shape_block",
            baseline=("w0_abs",),
            additive_groups=(("uplift_ratio", "correction_ratio"),),
            seed=seed,
        )
        reference, baseline = search["rule"], search["baseline_rule"]
        rule, provider = reference, "symbolic_search"
        proposals_by_agent = []
        if model:
            evidence = _agent_evidence(checked, challenger or reference, rng)
            response = ask_local(model, FEATURES, evidence, seed + i)
            challenger = response["rule"]
            proposals_by_agent.append(response)
            scores = [
                assess(checked, r, details=False)["balanced_accuracy"]
                for r in (reference, challenger)
            ]
            if scores[1] is not None and (scores[0] is None or scores[1] >= scores[0]):
                rule, provider = challenger, model
        step = {
            "round": i + 1,
            "labeled_before": len(checked),
            "rule": rule,
            "provider": provider,
            "symbolic_search": search,
            "model_proposals": proposals_by_agent,
        }
        history.append(step)
        if i == rounds or not pool:
            break
        chosen = _choose(rule, pool, batch)
        chosen_ids = {p["record_id"] for p in chosen}
        pool = [p for p in pool if p["record_id"] not in chosen_ids]
        feedback = list(map(check_eft, chosen))
        step["prospective"] = assess(feedback, rule)
        step["checked_ids"] = [p["record_id"] for p in feedback]
        checked.extend(feedback)
    # All audit labels first become available after the final rule is frozen.
    audit = [check_eft(p) for block in sealed for p in partition[block]]
    score, base_score = assess(audit, rule), assess(audit, baseline)
    energy_rule = {
        "conditions": [
            {"op": "sum", "fields": ["uplift_ratio", "correction_ratio"], "cmp": ">=", "cut": 1.0}
        ],
        "expression": "uplift_ratio + correction_ratio >= 1 (reference energy >= 0)",
    }
    challenge = _off_grid(spec, seed + 101)
    block_scores = []
    for block in sealed:
        subset = [r for r in audit if r["shape_block"] == block]
        block_scores.append(
            {
                "block": block,
                "rule": assess(subset, rule, details=False)["balanced_accuracy"],
                "baseline": assess(subset, baseline, details=False)["balanced_accuracy"],
            }
        )
    return {
        "status": "evaluated" if score["balanced_accuracy"] is not None else "insufficient_data",
        "model": EFT,
        "seed": seed,
        "endpoint": "reduced_ds",
        "features": FEATURES,
        "scope": "One ansatz, fixed grid. Each block holds out a distinct |W0|/A. The parameter a rescales the axes of the normalized potential.",
        "baseline": "Training-selected small |W0| cut or constant. This EFT has no LCS coordinate.",
        "protocol": "Audit blocks never supply observations or feedback to either proposer. Prospective batches are case-selected.",
        "grid_points": len(proposals),
        "distinct_profiles": len(equivalents),
        "seed_points": len(seed_points),
        "development_checks": len(checked),
        "audit_checks": len(audit),
        "unqueried": len(pool),
        "rounds": history,
        "final_rule": rule,
        "audit": {
            "blocks": sealed,
            "rule": score,
            "baseline": base_score,
            "reference_energy_baseline": assess(audit, energy_rule),
            "by_block": block_scores,
        },
        "continuous_challenge": {
            "sampling": "120 draws, log-uniform |W0|; uniform A,a,uplift and correction within grid bounds; sample powers from grid. Conditional on |W0|<A.",
            "seed": seed + 101,
            "reference_energy_baseline": assess(challenge, energy_rule),
            "rule": assess(challenge, rule),
            "baseline": assess(challenge, baseline),
        },
        "audit_witnesses": [
            {
                k: r[k]
                for k in [
                    "record_id",
                    *FEATURES,
                    "tau_min",
                    "v_min",
                    "barrier_height",
                    "correction_bound",
                ]
                if k in r
            }
            for r in audit
            if r["reduced_ds"] == 1
        ][:3],
    }
