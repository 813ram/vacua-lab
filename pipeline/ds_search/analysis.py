"""Exploratory rank relations and low-cost tree-level observable surrogates."""
import itertools
import math
import random
import statistics
from collections import defaultdict
from numbers import Real

EULER = {"euler", "chi", "euler_characteristic"}
HODGE = {"h11", "h21"}
PROTECTED = {"published_candidate", "reduced_ds", "record_id", "geometry_id", "id", "family"}


def numeric(x):
    return isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x)


def flat(row):
    return {
        **row.get("observables", {}),
        **{k: v for k, v in row.items() if k not in {"observables", "payload"}},
    }


def select_fields(fields, target=None):
    names = list(dict.fromkeys(fields))
    forbidden = set(PROTECTED) | {target}
    if HODGE <= set(names) or target in HODGE or target in EULER:
        forbidden |= EULER | {"q_required_if_mmns"}
    if target in EULER or target == "q_required_if_mmns":
        forbidden |= HODGE | EULER
    if target in {"w0_abs", "w0_re", "w0_im", "log_w0_abs"}:
        forbidden |= {
            "w0_abs",
            "w0_re",
            "w0_im",
            "log_w0_abs",
            "w0_sq",
            "abs_w0",
            "w0_real",
            "w0_imag",
            "k_flux_sector",
            "wgi",
        }
    return [n for n in names if n not in forbidden]


def scope(rows):
    named = [
        r.get("id", r.get("record_id")) for r in rows if r.get("id", r.get("record_id")) is not None
    ]
    if len(set(named)) != len(named):
        raise ValueError("duplicate record IDs within analysis cohort")
    for field in ("tier", "source", "evidence_tier", "units_convention", "endpoint_definition"):
        if len({r.get(field) for r in rows}) > 1:
            raise ValueError(f"select a single {field} before analysis")


def _ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    for _, indices in itertools.groupby(enumerate(order), key=lambda p: values[p[1]]):
        ties = list(indices)
        rank = (ties[0][0] + ties[-1][0]) / 2
        for _, i in ties:
            ranks[i] = rank
    return ranks


def _corr(a, b):
    a0, b0 = statistics.mean(a), statistics.mean(b)
    x = [v - a0 for v in a]
    y = [v - b0 for v in b]
    denom = math.sqrt(sum(v * v for v in x) * sum(v * v for v in y))
    return sum(i * j for i, j in zip(x, y)) / denom if denom else None


def rank_relations(records, features, *, group="family", seed=41, permutations=399, against=None):
    """Rank candidate pairs on training groups and test only the winner on new groups."""
    if permutations < 1:
        raise ValueError("permutations must be positive")
    rows = list(map(flat, records))
    scope(rows)
    fields = select_fields(features)
    if against is not None and against not in fields:
        raise ValueError("--against must be one of the eligible features")
    buckets = defaultdict(list)
    for r in rows:
        if r.get(group) is not None:
            buckets[r[group]].append(r)
    ids = sorted(buckets, key=str)
    rng = random.Random(seed)
    rng.shuffle(ids)
    cut = max(6, len(ids) // 3)
    hold, train = ids[:cut], ids[cut:]
    aggregates = {}
    for key, examples in buckets.items():
        cols = {f: [r[f] for r in examples if numeric(r.get(f))] for f in fields}
        aggregates[key] = {f: statistics.median(values) for f, values in cols.items() if values}

    def aligned(keys, pair):
        return [
            (aggregates[k][pair[0]], aggregates[k][pair[1]])
            for k in keys
            if all(f in aggregates[k] for f in pair)
        ]

    result = {
        "status": "insufficient_data",
        "group": group,
        "groups": len(ids),
        "aggregation": "median per group per observed feature",
        "seed": seed,
        "excluded": [f for f in features if f not in fields],
    }
    candidates = []
    for pair in itertools.combinations(fields, 2):
        if against is not None and against not in pair:
            continue
        points = aligned(train, pair)
        if len(points) < 6:
            continue
        x, y = zip(*points)
        rho = _corr(_ranks(x), _ranks(y))
        if rho is not None:
            candidates.append((abs(rho), pair, rho, len(points)))
    if not candidates:
        return {
            **result,
            "reason": "Need two varying fields on at least six training and six test groups.",
        }
    _, pair, rho, count = max(candidates)
    points = aligned(hold, pair)
    result.update(
        {
            "pair": pair,
            "train_spearman": rho,
            "train_groups_observed": count,
            "pairs_searched": len(candidates),
            "heldout_groups_observed": len(points),
        }
    )
    if len(points) < 6:
        return {**result, "reason": "Too few complete held-out groups."}
    x, y = map(_ranks, zip(*points))
    observed = _corr(x, y)
    if observed is None:
        return {**result, "reason": "Held-out ranks are constant."}
    extreme = 0
    for _ in range(permutations):
        rng.shuffle(y)
        extreme += abs(_corr(x, y)) >= abs(observed) - 1e-12
    return {
        **result,
        "status": "evaluated",
        "heldout_spearman": observed,
        "permutations": permutations,
        "two_sided_permutation_p": (extreme + 1) / (permutations + 1),
        "direction_reproduced": rho * observed > 0,
        "heldout_groups": list(map(str, hold)),
        "interpretation": "Exploratory association of group medians. Permutation assumes exchangeability of held-out groups.",
    }


def _solve(matrix, rhs):
    aug = [row[:] + [v] for row, v in zip(matrix, rhs)]
    for i in range(len(rhs)):
        pivot = max(range(i, len(rhs)), key=lambda j: abs(aug[j][i]))
        aug[i], aug[pivot] = aug[pivot], aug[i]
        v = aug[i][i]
        if abs(v) < 1e-14:
            raise ValueError("singular regression system")
        aug[i] = [x / v for x in aug[i]]
        for j in range(len(rhs)):
            if j != i:
                v = aug[j][i]
                aug[j] = [a - v * b for a, b in zip(aug[j], aug[i])]
    return [r[-1] for r in aug]


def predict(model, row):
    r = flat(row)
    if not all(numeric(r.get(f)) for f in model["fields"]):
        return None
    return model["intercept"] + sum(
        w * (r[f] - mu) / sd
        for f, w, mu, sd in zip(model["fields"], model["weights"], model["means"], model["scales"])
    )


def surrogate(records, target, features, *, group="family", seed=41):
    """Fit ridge on training-standardized scalars and evaluate on unseen geometry groups."""
    rows = list(map(flat, records))
    scope(rows)
    fields = select_fields(features, target)
    valid = [
        r
        for r in rows
        if r.get(group) is not None and all(numeric(r.get(f)) for f in [target, *fields])
    ]
    groups = sorted({r[group] for r in valid}, key=str)
    rng = random.Random(seed)
    rng.shuffle(groups)
    result = {
        "target": target,
        "features": fields,
        "groups": len(groups),
        "complete": len(valid),
        "input_rows": len(rows),
        "seed": seed,
        "group": group,
        "excluded": [f for f in features if f not in fields],
    }
    if len(groups) < 6 or not fields:
        return {
            **result,
            "status": "insufficient_data",
            "reason": "Need six complete groups and eligible inputs.",
        }
    ntest = max(2, len(groups) // 3)
    test_groups = set(groups[:ntest])
    train = [r for r in valid if r[group] not in test_groups]
    test = [r for r in valid if r[group] in test_groups]
    means = [statistics.mean(r[f] for r in train) for f in fields]
    scales = [statistics.pstdev(r[f] for r in train) or 1.0 for f in fields]
    design = [[(r[f] - m) / s for f, m, s in zip(fields, means, scales)] for r in train]
    intercept = statistics.mean(r[target] for r in train)
    columns = list(zip(*design))
    gram = [
        [
            sum(a * b for a, b in zip(ci, cj)) + (1.0 if i == j else 0.0)
            for j, cj in enumerate(columns)
        ]
        for i, ci in enumerate(columns)
    ]
    rhs = [sum(a * (r[target] - intercept) for a, r in zip(col, train)) for col in columns]
    weights = _solve(gram, rhs)
    model = {
        "fields": fields,
        "intercept": intercept,
        "means": means,
        "scales": scales,
        "weights": weights,
    }
    median = statistics.median(r[target] for r in train)
    scores = []
    for k in groups[:ntest]:
        cohort = [r for r in test if r[group] == k]
        scores.append(
            {
                "group": k,
                "n": len(cohort),
                "mae": statistics.mean(abs(predict(model, r) - r[target]) for r in cohort),
                "median_baseline_mae": statistics.mean(abs(median - r[target]) for r in cohort),
            }
        )
    return {
        **result,
        "status": "evaluated",
        "fit": "standardized ridge, penalty 1",
        "model": model,
        "training_rows": len(train),
        "heldout_rows": len(test),
        "heldout": scores,
        "group_mean_mae": statistics.mean(r["mae"] for r in scores),
        "group_mean_baseline_mae": statistics.mean(r["median_baseline_mae"] for r in scores),
    }


def threshold_rows(rows, target, maximum):
    """Define a source-specific binary endpoint without inventing a label for missing data."""
    if not math.isfinite(maximum):
        raise ValueError("endpoint threshold must be finite")
    for original in rows:
        r = flat(original)
        value = r.get(target)
        yield {
            **r,
            "measured_endpoint": int(value <= maximum) if numeric(value) else None,
            "endpoint_definition": f"{target} <= {maximum:g} in source conventions",
        }
