"""Fit interpretable rules on a coherent binary endpoint and test on unseen groups.

All feature filtering, cut points and model selection use the training partition.
Two-factor expressions use the eight strongest univariate variables. Interval
predicates allow a selected endpoint to occur only within a bounded parameter range.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import statistics
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict


def _flat(record):
    row = dict(record.get("observables") or {})
    row.update({k: v for k, v in record.items() if k != "observables"})
    return row


def _number(value):
    if not isinstance(value, (float, int, str)):
        return None
    try:
        x = float(value)
    except (ValueError, OverflowError):
        return None
    return x if math.isfinite(x) else None


def _label(value):
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return int(value.lower() == "true")
    value = _number(value)
    return int(value) if value in (0, 1) else None


def _combine(operation, a, b):
    if a is None or b is None:
        return None
    if operation == "ratio":
        if b == 0:
            return None
        value = a / b
    elif operation == "product":
        value = a * b
    elif operation == "sum":
        value = a + b
    elif operation == "difference":
        value = a - b
    else:
        raise ValueError(f"Unknown expression {operation!r}")
    return value if math.isfinite(value) else None


def _apply_cut(value, condition):
    if value is None:
        return None
    return value <= condition["cut"] if condition["cmp"] == "<=" else value >= condition["cut"]


def score_rule(rule, row):
    """Return True or False if all terms are evaluable, otherwise abstain (None)."""
    if rule is None:
        return None
    if "constant" in rule:
        if not isinstance(rule["constant"], bool):
            raise ValueError("A constant rule requires a boolean.")
        return rule["constant"]
    if not rule.get("conditions"):
        raise ValueError("A rule requires at least one condition.")
    row = _flat(row)
    results = []
    for condition in rule["conditions"]:
        op, fields = condition.get("op"), condition.get("fields")
        arity = {"value": 1, "product": 2, "ratio": 2, "sum": 2, "difference": 2}.get(op)
        if (
            not arity
            or not isinstance(fields, (tuple, list))
            or len(fields) != arity
            or not all(isinstance(k, str) and k for k in fields)
            or condition.get("cmp") not in ("<=", ">=")
            or not isinstance(condition.get("cut"), (int, float))
            or _number(condition["cut"]) is None
        ):
            raise ValueError("Invalid comparison or expression in rule.")
        value = _number(row.get(fields[0]))
        if op != "value":
            value = _combine(op, value, _number(row.get(fields[1])))
        results.append(_apply_cut(value, condition))
    return all(results) if None not in results else None


def _expression(condition):
    op = condition["op"]
    fields = condition["fields"]
    expression = fields[0]
    if op != "value":
        operator = {"product": "*", "ratio": "/", "sum": "+", "difference": "-"}[op]
        expression = f"({fields[0]} {operator} {fields[1]})"
    return f"{expression} {condition['cmp']} {condition['cut']!r}"


def _rule(conditions):
    return {"conditions": conditions, "expression": " AND ".join(map(_expression, conditions))}


def _group(row, key):
    value = row.get(key)
    if value is None and key == "geometry_id":
        value = row.get("family")
    if value is None or isinstance(value, (dict, list)) or not str(value).strip():
        return None
    return str(value)


def _split(groups, seed):
    names = sorted(set(groups))
    random.Random(seed).shuffle(names)
    size = max(4, math.ceil(len(names) / 3))
    return set(names[:size])


def _ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(order)
    for _, indices in itertools.groupby(range(len(order)), key=lambda i: values[order[i]]):
        block = list(indices)
        rank = (block[0] + block[-1]) / 2
        for i in block:
            ranks[order[i]] = rank
    return ranks


def _name(name):
    return "".join(c for c in name.casefold() if c.isalnum())


_EULER = {"euler", "eulercharacteristic", "chi", "chieuler", "chix", "eulerchar"}
_H11 = {"h11", "hodge11"}
_H21 = {"h21", "h12", "hodge21", "hodge12"}
_META = {
    "id",
    "source",
    "source_id",
    "family",
    "tier",
    "weight",
    "multiplicity",
    "label",
    "outcome",
    "target",
    "verified",
    "status",
    "verdict",
    "synthetic",
    "record_type",
    "evidence_kind",
    "rank",
    "score",
    "seed",
    "is_candidate",
    "label_definition",
    "ds_candidate",
    "candidate",
    "is_ds",
    "metastable",
    "vacuum_energy",
    "min_eigenvalue",
    "gradient_norm",
    "hessian_min",
    "v_min",
}
_COHORT = (
    "tier",
    "source",
    "source_id",
    "dataset",
    "dataset_id",
    "evidence_kind",
    "evidence_tier",
    "model",
    "synthetic",
    "label_definition",
    "endpoint_definition",
    "units_convention",
)


def _metadata(name, target, group, exclude):
    key = name.casefold()
    return (
        name in exclude
        or _name(name) == _name(target)
        or name == group
        or key in _META
        or key.endswith(("_id", "_label", "_status", "_passed"))
        or key.startswith(("label_", "outcome_", "target_", "verified_", "source_"))
    )


def _cohort(rows):
    cohort = {}
    for field in _COHORT:
        values = {json.dumps(r.get(field), sort_keys=True, ensure_ascii=False) for r in rows}
        if values == {"null"}:
            continue
        cohort[field] = [json.loads(x) for x in sorted(values)]
    return cohort


def _filter_columns(rows, labels, names, baseline_names, target, group, exclude):
    excluded = {}
    kept = {}
    rank_cache = {}
    requested = {_name(name) for name in names}
    for name in dict.fromkeys([*baseline_names, *names]):
        if _metadata(name, target, group, exclude):
            excluded[name] = "Group, provenance, endpoint or declared downstream observable"
            continue
        if _name(name) in _EULER and requested & _H11 and requested & _H21:
            excluded[name] = "Known CY threefold identity: chi = 2 (h11 - h21)"
            continue
        if name == "q_required_if_mmns" and requested & _H11 and requested & _H21:
            excluded[
                name
            ] = "Derived catalog field: 4 + h11 + h21 under the specified brane assumptions"
            continue
        values = [_number(row.get(name)) for row in rows]
        present = [(v, y) for v, y in zip(values, labels) if v is not None]
        counts = Counter(y for _, y in present)
        totals = Counter(labels)
        if any(counts[y] < max(2, 0.8 * totals[y]) for y in (0, 1)):
            excluded[name] = "Less than 80% observed in a training class, or fewer than two values"
            continue
        unique = {v for v, _ in present}
        if len(unique) < 2:
            excluded[name] = "Constant in training"
            continue
        if len(unique) == 2 and len(set(present)) == 2:
            excluded[
                name
            ] = "Two-valued feature exactly encodes the training endpoint; inspect provenance"
            continue
        mask = tuple(v is not None for v in values)
        ranks = _ranks([v for v in values if v is not None])
        for other, (other_mask, other_ranks) in rank_cache.items():
            if other_mask != mask:
                continue
            if abs(statistics.correlation(ranks, other_ranks)) >= 0.999:
                excluded[
                    name
                ] = f"Monotone or near-monotone training proxy for {other} (|rho| >= 0.999)"
                break
        else:
            kept[name] = values
            rank_cache[name] = (mask, ranks)
    return kept, excluded


def _weights(groups, labels):
    # Each family has total initial weight one. Balance the two classes afterwards.
    sizes = Counter(groups)
    class_weight = [0.0, 0.0]
    for g, y in zip(groups, labels):
        class_weight[y] += 1 / sizes[g]
    return [0.5 / (sizes[g] * class_weight[y]) for g, y in zip(groups, labels)]


def _train_score(predictions, labels, weights):
    return sum(
        w * (0.5 if p is None else int(p == y)) for p, y, w in zip(predictions, labels, weights)
    )


def _cuts(values):
    ordered = sorted(value for value in values if value is not None)
    unique = sorted(set(ordered))
    if len(unique) < 2:
        return []
    # Bound the search and include a separating threshold for binary predictors.
    if len(unique) <= 10:
        return [a / 2 + b / 2 for a, b in zip(unique, unique[1:])]
    mids = set()
    for quantile in (
        0.01,
        0.025,
        0.05,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        0.95,
        0.975,
        0.99,
    ):
        i = min(len(ordered) - 2, int(quantile * (len(ordered) - 1)))
        mids.add(ordered[i] / 2 + ordered[i + 1] / 2)
    return sorted(mids)


def _stumps(op, fields, values, labels, weights, cuts):
    for cut, direction in itertools.product(cuts, ("<=", ">=")):
        condition = {"op": op, "fields": list(fields), "cmp": direction, "cut": cut}
        predictions = [_apply_cut(v, condition) for v in values]
        if predictions.count(True) >= 2 and predictions.count(False) >= 2:
            yield _train_score(predictions, labels, weights), condition, predictions


def _best_interval(op, fields, values, labels, weights, cuts):
    # Compare every interval on the same cut grid as the one-sided rules. Prefix
    # sums give the change from predicting negative to positive inside the interval.
    observed = sorted(
        (v, w if y else -w) for v, y, w in zip(values, labels, weights) if v is not None
    )
    xs = [v for v, _ in observed]
    cumulative = [0.0, *itertools.accumulate(w for _, w in observed)]
    outside = sum(w * (0.5 if v is None else 1 - y) for v, y, w in zip(values, labels, weights))
    best = -1.0
    best_pair = None
    count = 0
    for lo, hi in itertools.combinations(cuts, 2):
        i, j = bisect_left(xs, lo), bisect_right(xs, hi)
        if i == 0 or j == len(xs) or j - i < 2:
            continue
        count += 1
        score = outside + cumulative[j] - cumulative[i]
        if score > best + 1.0e-12:
            best, best_pair = score, (lo, hi)
    conditions = None
    if best_pair:
        conditions = [
            {"op": op, "fields": list(fields), "cmp": op_cmp, "cut": threshold}
            for op_cmp, threshold in zip((">=", "<="), best_pair)
        ]
    return best, conditions, count


def _and(left, right):
    return [None if a is None or b is None else a and b for a, b in zip(left, right)]


def _baseline_directions(name):
    if _name(name) in {"w0abs", "absw0", "w0", "logw0abs", "log10w0abs"}:
        return ("<=",)
    if _name(name) in {"lcsmargin", "lcs", "lcsdistance", "minimz", "minimodulus"}:
        return (">=",)
    return ("<=", ">=")


def _fit(columns, labels, groups, baseline, additive_groups):
    weights = _weights(groups, labels)
    best_score = -1.0
    winning = None
    baseline_score = 0.5
    baseline_rule = {"constant": False, "expression": "always predict endpoint = 0"}
    base_stumps = []
    leaders = {}
    univariate = {}
    scores_by_inputs = {}
    tested = 0

    def consider(value, conditions, count=1):
        nonlocal winning, best_score, tested
        fields = frozenset(f for c in conditions for f in c["fields"])
        scores_by_inputs[fields] = max(scores_by_inputs.get(fields, 0.5), value)
        if any(f not in baseline for f in fields):
            tested += count
            if value > best_score + 1.0e-12:
                best_score, winning = value, _rule(conditions)

    def consider_interval(op, fields, values, cuts):
        value, conditions, count = _best_interval(op, fields, values, labels, weights, cuts)
        if conditions:
            consider(value, conditions, count)

    for name, values in columns.items():
        best_by_direction = {}
        cuts = _cuts(values)
        for value, condition, predictions in _stumps("value", [name], values, labels, weights, cuts):
            direction = condition["cmp"]
            if direction not in best_by_direction or value > best_by_direction[direction][0]:
                best_by_direction[direction] = (value, condition, predictions)
            consider(value, [condition])
            if name in baseline and direction in _baseline_directions(name):
                base_stumps.append((condition, predictions))
                if value > baseline_score + 1.0e-12:
                    baseline_score, baseline_rule = value, _rule([condition])
        if name not in baseline:
            consider_interval("value", [name], values, cuts)
        if best_by_direction:
            univariate[name] = max(item[0] for item in best_by_direction.values())
            leaders[name] = list(best_by_direction.values())

    for (c1, p1), (c2, p2) in itertools.combinations(base_stumps, 2):
        if c1["fields"] == c2["fields"]:
            continue
        predictions = _and(p1, p2)
        value = _train_score(predictions, labels, weights)
        if predictions.count(True) >= 2 and value > baseline_score + 1.0e-12:
            baseline_score, baseline_rule = value, _rule([c1, c2])

    shortlist = sorted(univariate, key=lambda name: (-univariate[name], name))[:8]
    compatible = {
        frozenset(pair)
        for field_group in additive_groups
        for pair in itertools.combinations(field_group, 2)
    }
    for left, right in itertools.combinations(shortlist, 2):
        if left in baseline and right in baseline:
            continue
        expressions = [("product", left, right), ("ratio", left, right), ("ratio", right, left)]
        if frozenset((left, right)) in compatible:
            expressions.extend([("sum", left, right), ("difference", left, right)])
        for op, a, b in expressions:
            values = [_combine(op, x, y) for x, y in zip(columns[a], columns[b])]
            if any(
                sum(v is not None and t == y for v, t in zip(values, labels)) < 0.8 * labels.count(y)
                for y in (0, 1)
            ):
                continue
            cuts = _cuts(values)
            for value, condition, _ in _stumps(op, [a, b], values, labels, weights, cuts):
                consider(value, [condition])
            consider_interval(op, [a, b], values, cuts)
        for (_, c1, p1), (_, c2, p2) in itertools.product(leaders[left], leaders[right]):
            predictions = _and(p1, p2)
            if predictions.count(True) >= 2 and predictions.count(False) >= 2:
                consider(_train_score(predictions, labels, weights), [c1, c2])

    ablation = {}
    if winning:
        for c in winning["conditions"]:
            for field in c["fields"]:
                alternative = max(
                    (v for fields, v in scores_by_inputs.items() if field not in fields), default=0.5
                )
                ablation[field] = {
                    "best_training_score_without": alternative,
                    "selected_minus_alternative": best_score - alternative,
                }
    return (
        winning,
        baseline_rule,
        {
            "candidate_rules_scored": tested,
            "interaction_shortlist": shortlist,
            "permitted_additive_groups": [list(group) for group in additive_groups],
            "univariate_balanced_accuracy": univariate,
            "selected_variable_ablation_within_search_library": ablation,
            "selected_balanced_accuracy": best_score if winning else None,
            "baseline_balanced_accuracy": baseline_score,
        },
    )


def _aggregate(blocks):
    totals = list(map(sum, zip(*blocks)))
    n0, n1, tn, tp, b_tn, b_tp = totals
    if not n0 or not n1:
        return None
    accuracy = (tn / n0 + tp / n1) / 2
    baseline = (b_tn / n0 + b_tp / n1) / 2
    return {
        "balanced_accuracy": accuracy,
        "baseline_balanced_accuracy": baseline,
        "gain": accuracy - baseline,
        "sensitivity": tp / n1,
        "specificity": tn / n0,
        "positive_predictive_value": tp / (tp + n0 - tn) if tp + n0 - tn > 0 else None,
        "prevalence": n1 / (n0 + n1),
    }


def _interval(values):
    if not values:
        return None
    ordered = sorted(values)
    return [
        ordered[math.floor(0.025 * (len(ordered) - 1))],
        ordered[math.ceil(0.975 * (len(ordered) - 1))],
    ]


def _uncertainty(blocks, permutations, seed):
    rng = random.Random(seed)
    bas, gains = [], []
    for _ in range(499):
        metric = _aggregate(rng.choices(blocks, k=len(blocks)))
        if metric:
            bas.append(metric["balanced_accuracy"])
            gains.append(metric["gain"])
    # Under paired exchangeability, swap both model predictions together in a group.
    n0, n1 = (sum(b[i] for b in blocks) for i in (0, 1))
    deltas = [((b[2] - b[4]) / n0 + (b[3] - b[5]) / n1) / 2 for b in blocks]
    nonzero = [d for d in deltas if d != 0]
    observed = sum(nonzero)
    exact = len(nonzero) < permutations.bit_length()
    if exact:
        signs = itertools.product((-1, 1), repeat=len(nonzero))
        count = 2 ** len(nonzero)
    else:
        count = permutations
        signs = (rng.choices((-1, 1), k=len(nonzero)) for _ in range(count))
    extreme = sum(sum(s * d for s, d in zip(draw, nonzero)) >= observed - 1e-12 for draw in signs)
    return {
        "balanced_accuracy_ci95": _interval(bas),
        "gain_ci95": _interval(gains),
        "bootstrap_valid_draws": len(bas),
        "bootstrap_draws": 499,
        "interval_method": "Percentiles from resampling entire held-out groups; draws missing either class are omitted.",
        "paired_group_randomization_p": extreme / count if exact else (1 + extreme) / (1 + count),
        "randomization_draws": count,
        "randomization_exact": exact,
        "null_hypothesis": "Exchanging the two frozen predictors within any held-out group leaves the joint prediction distribution unchanged.",
    }


def _evaluate(test, labels, groups, rule, base, permutations, seed):
    by_group = defaultdict(list)
    examples = []
    confusion = Counter()
    paired_y = Counter()
    n_candidate = n_baseline = 0
    for r, y, g in zip(test, labels, groups):
        p, b = score_rule(rule, r), score_rule(base, r)
        n_candidate += p is not None
        n_baseline += b is not None
        if p is None or b is None:
            continue
        by_group[g].append((y, p, b))
        paired_y[y] += 1
        classification = ("true_" if p == y else "false_") + ("positive" if p else "negative")
        confusion[classification] += 1
        if p and not y and len(examples) < 20:
            examples.append(
                {
                    "id": r.get("id", r.get("record_id")),
                    "group": g,
                    "values": {f: _number(r.get(f)) for c in rule["conditions"] for f in c["fields"]},
                }
            )
    result = {
        "rows": len(test),
        "candidate_evaluable_rows": n_candidate,
        "baseline_evaluable_rows": n_baseline,
        "paired_rows": sum(paired_y.values()),
        "paired_groups": len(by_group),
        "estimand": "Complete paired records, weighted equally per group, then equally per endpoint class for balanced accuracy.",
        "paired_confusion_counts": {
            k: confusion[k]
            for k in ("true_positive", "false_positive", "true_negative", "false_negative")
        },
        "counterexamples": examples,
    }
    if len(by_group) < 4 or any(
        paired_y[y] < 0.8 * labels.count(y)
        or sum(any(row[0] == y for row in block) for block in by_group.values()) < 2
        for y in (0, 1)
    ):
        return result
    blocks = []
    for block in by_group.values():
        n0 = sum(y == 0 for y, _, _ in block)
        tp = sum(y == 1 and p for y, p, _ in block)
        tn = sum(y == 0 and not p for y, p, _ in block)
        b_tp = sum(y == 1 and b for y, _, b in block)
        b_tn = sum(y == 0 and not b for y, _, b in block)
        blocks.append([x / len(block) for x in (n0, len(block) - n0, tn, tp, b_tn, b_tp)])
    result.update(_aggregate(blocks))
    result.update(_uncertainty(blocks, permutations, seed))
    return result


def discover(
    rows,
    target,
    features,
    *,
    group="geometry_id",
    baseline=("w0_abs", "lcs_margin"),
    seed=17,
    permutations=199,
    exclude=(),
    additive_groups=(),
):
    """Search for an enrichment rule for an explicit binary endpoint.

    Supply one observational design and one endpoint definition per call. Disclose
    any additional downstream observables via exclude. Units and basis conventions
    must be the same across rows. additive_groups permits sums/differences only
    among fields explicitly declared mutually commensurate. Unknown labels are skipped.
    The frozen rule is executable via score_rule; test metrics use paired coverage.
    """
    if permutations < 1:
        raise ValueError("permutations must be positive")
    names = list(dict.fromkeys(features))
    baseline = list(dict.fromkeys(baseline))
    report = {
        "status": "insufficient_data",
        "target": target,
        "group": group,
        "seed": seed,
        "reasons": [],
        "rule": None,
        "baseline_rule": None,
        "statement": None,
        "dominant_variables": [],
        "excluded_features": {},
        "heldout": None,
    }
    eligible = []
    input_count = missing_target = invalid_target = missing_group = 0
    for record in rows:
        input_count += 1
        row = _flat(record)
        raw = row.get(target)
        if (
            raw is None
            or (isinstance(raw, float) and math.isnan(raw))
            or (
                isinstance(raw, str)
                and raw.lower().strip() in ("", "na", "n/a", "unknown", "null", "nan")
            )
        ):
            missing_target += 1
            continue
        label = _label(raw)
        if label is None:
            invalid_target += 1
            continue
        family = _group(row, group)
        if family is None:
            missing_group += 1
            continue
        eligible.append((row, label, family))
    records = [x[0] for x in eligible]
    counts = Counter(x[1] for x in eligible)
    groups = {x[2] for x in eligible}
    report["counts"] = {
        "input": input_count,
        "unlabeled": missing_target,
        "invalid_label": invalid_target,
        "missing_group": missing_group,
        "eligible": len(eligible),
        "positives": counts[1],
        "negatives": counts[0],
        "groups": len(groups),
    }
    report["cohort"] = cohort = _cohort(records) if records else {}
    mixed = [key for key, values in cohort.items() if len(values) > 1]
    reasons = report["reasons"]
    if invalid_target:
        reasons.append("The endpoint contains values outside an explicit binary 0/1 label.")
    if mixed:
        reasons.append(
            f"Select a single cohort; mixed provenance or endpoint conventions in {', '.join(mixed)}."
        )
    ids = [
        str(value) for row in records if (value := row.get("id", row.get("record_id"))) is not None
    ]
    if len(set(ids)) < len(ids):
        reasons.append("Duplicate labeled record IDs would overweight repeated observations.")
    if len(groups) < 12:
        reasons.append("At least 12 independent labeled groups are required.")
    if min(counts[0], counts[1]) < 4:
        reasons.append("At least four explicit observations of each endpoint class are required.")
    if not names:
        reasons.append("Specify candidate predictors.")
    if reasons:
        return report
    held_groups = _split(groups, seed)
    train = [r for r in eligible if r[2] not in held_groups]
    test = [r for r in eligible if r[2] in held_groups]
    report["split"] = {
        "train_groups": sorted(groups - held_groups),
        "heldout_groups": sorted(held_groups),
        "train_rows": len(train),
        "heldout_rows": len(test),
    }
    if any(len({r[2] for r in part if r[1] == y}) < 2 for part in (train, test) for y in (0, 1)):
        reasons.append(
            "Each fixed partition needs at least two independent groups representing each class."
        )
        return report
    train_rows, train_y, train_g = map(list, zip(*train))
    columns, excluded = _filter_columns(
        train_rows, train_y, names, baseline, target, group, set(exclude)
    )
    report["excluded_features"] = excluded
    rule, base, details = _fit(
        columns, train_y, train_g, baseline, tuple(map(tuple, additive_groups))
    )
    report["training"] = details
    available = [k for k in baseline if k in columns]
    report["baseline"] = {
        "requested": baseline,
        "available": available,
        "full_coverage": bool(baseline) and len(available) == len(baseline),
        "training_policy": "Search one cut or two-cut conjunctions on training quantiles. Small |W0| uses <=; LCS depth uses >=. A constant predictor is also eligible.",
    }
    if rule is None:
        reasons.append("No eligible rule uses a predictor beyond the baseline.")
        return report
    test_rows, test_y, test_g = map(list, zip(*test))
    metrics = _evaluate(test_rows, test_y, test_g, rule, base, permutations, seed + 1)
    report["heldout"] = metrics
    if "balanced_accuracy" not in metrics:
        reasons.append(
            "Paired holdout coverage is insufficient across endpoint classes or independent groups."
        )
        return report
    variables = list(dict.fromkeys(f for c in rule["conditions"] for f in c["fields"]))
    report.update(
        status="evaluated",
        rule=rule,
        baseline_rule=base,
        dominant_variables=variables,
        statement=f"In independent groups of this cohort, the condition {rule['expression']} predicts enrichment of {target} = 1.",
        falsification=f"Measure {target} on a new cohort with the same endpoint and conventions. A balanced accuracy at or below 0.5 contradicts directional enrichment.",
    )
    report["supports_gain_over_requested_baseline"] = bool(
        report["baseline"]["full_coverage"]
        and metrics["balanced_accuracy_ci95"][0] > 0.5
        and metrics["gain_ci95"][0] > 0
        and metrics["paired_group_randomization_p"] <= 0.05
    )
    return report
