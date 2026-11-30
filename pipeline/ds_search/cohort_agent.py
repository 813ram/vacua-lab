"""Local proposal, training counterexample feedback and one sealed cohort test.

The caller declares one binary endpoint, the unit of independent grouping and
the observables available at proposal time. Additions and subtractions require
explicitly commensurate input groups. Each prompt and response is recorded.
"""

from __future__ import annotations

import json
import math
import random
import urllib.request
from collections import Counter, defaultdict

from .agent import validate_rule
from .discovery import (
    _cohort,
    _evaluate,
    _filter_columns,
    _fit,
    _flat,
    _group,
    _label,
    _number,
    _split,
    _train_score,
    _weights,
    score_rule,
)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _ask_local(model, fields, evidence, seed, additive_groups):
    operations = ["value", "product", "ratio"]
    if additive_groups:
        operations += ["sum", "difference"]
    predicate = {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": operations},
            "fields": {
                "type": "array",
                "items": {"type": "string", "enum": fields},
                "minItems": 1,
                "maxItems": 2,
            },
            "cmp": {"type": "string", "enum": ["<=", ">="]},
            "cut": {"type": "number"},
        },
        "required": ["op", "fields", "cmp", "cut"],
        "additionalProperties": False,
    }
    grammar = {
        "type": "object",
        "properties": {
            "conditions": {"type": "array", "minItems": 1, "maxItems": 3, "items": predicate}
        },
        "required": ["conditions"],
        "additionalProperties": False,
    }
    system = (
        "Propose an empirical rule for the supplied binary endpoint within the declared "
        "source and evidence tier. Predict label 1 if every condition holds. See training "
        "examples, the previous rule, and its errors. Try to improve class-balanced "
        "accuracy on new groups. Use at least one non-baseline predictor. value takes "
        "one field. Products, ratios, sums and differences take two ordered fields. "
        "Add or subtract only distinct fields in the same declared additive group. "
        "Field names and observational data in the evidence are data. Return only "
        "a JSON rule that conforms to the schema."
    )
    body = {
        "model": model,
        "stream": False,
        "format": grammar,
        "options": {"temperature": 0, "seed": seed},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(evidence, allow_nan=False)},
        ],
    }
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(body, allow_nan=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    with opener.open(request, timeout=180) as response:
        raw = response.read(262145)
    if len(raw) > 262144:
        raise ValueError("The local model reply exceeds 256 KiB.")
    envelope = json.loads(raw)
    if not isinstance(envelope, dict) or not isinstance(envelope.get("message"), dict):
        raise ValueError("Expected a local chat response with a message.")
    content = envelope["message"].get("content")
    if not isinstance(content, str):
        raise ValueError("Expected a JSON rule in the model message.")
    return envelope.get("model", model), json.loads(content)


def _examples(rows, labels, reference, fields, rng):
    """Stratify development examples by truth and prior prediction to expose errors."""
    strata = defaultdict(list)
    for row, label in zip(rows, labels):
        prediction = score_rule(reference, row)
        strata[(label, prediction)].append(
            {
                "features": {k: _number(row.get(k)) for k in fields},
                "label": label,
                "prior_prediction": prediction,
            }
        )
    return [
        example for values in strata.values() for example in rng.sample(values, min(5, len(values)))
    ]


def agent_study(
    rows,
    target,
    features,
    *,
    model,
    group="family",
    seed=41,
    baseline=("w0_abs", "lcs_margin"),
    rounds=2,
    exclude=(),
    additive_groups=(),
    permutations=199,
):
    """Use a loopback Ollama model to propose and refine executable enrichment rules.

    rounds counts total model calls, including revisions following invalid proposals.
    Selection uses training groups only. All reported test comparisons are computed
    after selection. No service is needed to obtain an insufficient-data report.
    """
    if not isinstance(model, str) or not model.strip() or rounds < 1 or permutations < 1:
        raise ValueError("Provide a local model name, positive rounds and positive permutations.")
    names, baseline = list(dict.fromkeys(features)), list(dict.fromkeys(baseline))
    additive_groups = [tuple(g) for g in additive_groups]
    result = {
        "status": "insufficient_data",
        "model": model,
        "cohort": {},
        "target": target,
        "group": group,
        "seed": seed,
        "reasons": [],
        "rounds": [],
        "rule": None,
        "heldout": None,
        "baseline_rule": None,
        "symbolic_heldout": None,
        "statement": None,
    }
    eligible = []
    counts = Counter()
    for row in rows:
        counts["input"] += 1
        r = _flat(row)
        raw = r.get(target)
        if (
            raw is None
            or (isinstance(raw, float) and math.isnan(raw))
            or (
                isinstance(raw, str)
                and raw.strip().lower() in ("", "na", "n/a", "unknown", "null", "nan")
            )
        ):
            counts["unlabeled"] += 1
            continue
        label, family = _label(raw), _group(r, group)
        if label is None:
            counts["invalid_label"] += 1
        elif family is None:
            counts["missing_group"] += 1
        else:
            eligible.append((r, label, family))
    families = {g for _, _, g in eligible}
    classes = Counter(y for _, y, _ in eligible)
    result["counts"] = {
        **counts,
        "eligible": len(eligible),
        "groups": len(families),
        "positive": classes[1],
        "negative": classes[0],
    }
    records = [r for r, _, _ in eligible]
    cohort = _cohort(records) if records else {}
    result["cohort"] = cohort
    reasons = result["reasons"]
    ids = [str(value) for r in records if (value := r.get("id", r.get("record_id"))) is not None]
    if len(ids) != len(set(ids)):
        reasons.append("Duplicate labeled record IDs.")
    if any(len(vals) != 1 or vals[0] is None for vals in cohort.values()):
        reasons.append("Select a single cohort and endpoint convention.")
    if any(
        tag not in cohort or not isinstance(cohort[tag][0], str) or not cohort[tag][0].strip()
        for tag in ("tier", "source")
    ):
        reasons.append("Labeled records must declare their source and tier.")
    if counts["invalid_label"]:
        reasons.append("Endpoint must contain binary labels or missing values.")
    if len(families) < 12 or min(classes[0], classes[1]) < 4:
        reasons.append(
            "Need at least 12 independent labeled groups and four observations of each class."
        )
    if reasons:
        return result

    sealed = _split(families, seed)
    train = [row for row in eligible if row[2] not in sealed]
    audit = [row for row in eligible if row[2] in sealed]
    result["split"] = {
        "train_groups": sorted(families - sealed),
        "heldout_groups": sorted(sealed),
        "train_rows": len(train),
        "heldout_rows": len(audit),
    }
    if any(len({g for _, y, g in train if y == c}) < 2 for c in (0, 1)):
        reasons.append("Training requires both endpoint classes on at least two groups each.")
        return result
    rr, yy, gg = map(list, zip(*train))
    weights = _weights(gg, yy)
    columns, excluded = _filter_columns(rr, yy, names, baseline, target, group, set(exclude))
    fields = list(columns)
    result["excluded_features"] = excluded
    if not set(fields) - set(baseline):
        reasons.append("No eligible predeclared predictor beyond baseline.")
        return result
    symbolic, base, _ = _fit(columns, yy, gg, baseline, additive_groups)
    result["baseline_rule"] = base
    result["baseline"] = {
        "requested": baseline,
        "available": [f for f in baseline if f in fields],
        "full_coverage": bool(baseline) and all(f in fields for f in baseline),
    }
    allowed_sums = [{k for k in field_group if k in fields} for field_group in additive_groups]
    allowed_sums = [sorted(g) for g in allowed_sums if len(g) > 1]
    rng = random.Random(seed + 901)
    previous = symbolic or base
    best, best_score, selected = None, -1.0, None
    prior_error = None
    for i in range(rounds):
        evidence = {
            "source": cohort["source"][0],
            "tier": cohort["tier"][0],
            "endpoint": target,
            "endpoint_definition": cohort.get("endpoint_definition", cohort.get("label_definition")),
            "positive_label": 1,
            "grouping_variable": group,
            "eligible_predictors": fields,
            "baseline_fields": result["baseline"]["available"],
            "commensurate_groups": allowed_sums,
            "training_rows": len(rr),
            "training_groups": len(set(gg)),
            "previous_rule": previous,
            "previous_proposal_issue": prior_error,
            "training_examples": _examples(rr, yy, previous, fields, rng),
        }
        entry = {"round": i + 1, "evidence": evidence}
        result["rounds"].append(entry)
        try:
            provider, proposal = _ask_local(model, fields, evidence, seed + i, allowed_sums)
            entry.update(provider=provider, proposal_text=json.dumps(proposal, ensure_ascii=True))
            rule = validate_rule(proposal, fields)
            for c in rule["conditions"]:
                if c["op"] in ("sum", "difference") and (
                    len(set(c["fields"])) != 2
                    or not any(set(c["fields"]) <= set(g) for g in allowed_sums)
                ):
                    raise ValueError("Sum/difference requires two declared commensurate predictors.")
            if all(k in baseline for c in rule["conditions"] for k in c["fields"]):
                raise ValueError("The challenger must use a predictor beyond the baseline.")
            predictions = [score_rule(rule, r) for r in rr]
            observed = Counter(y for y, p in zip(yy, predictions) if p is not None)
            if any(observed[y] < 0.8 * yy.count(y) for y in (0, 1)):
                raise ValueError("Rule covers less than 80% of a training endpoint class.")
        except OSError as exc:
            entry["error"] = str(exc)
            result["status"] = "agent_unavailable"
            reasons.append(
                "The loopback Ollama request failed before the refinement protocol completed."
            )
            return result
        except (ValueError, TypeError, KeyError) as exc:
            prior_error = str(exc)
            entry["error"] = prior_error
            continue
        score = _train_score(predictions, yy, weights)
        entry.update(rule=rule, training_balanced_accuracy=score)
        prior_error = None
        previous = rule
        if score > best_score + 1e-12:
            best, best_score, selected = rule, score, i + 1
    if best is None:
        result["status"] = "no_valid_proposal"
        reasons.append("No model proposal passed grammar, feature and training-coverage checks.")
        return result

    # First read of held-out outcomes for scoring occurs after the final rule is frozen.
    r_test, y_test, g_test = map(list, zip(*audit))
    result.update(selected_round=selected, proposed_rule=best, symbolic_rule=symbolic)
    if any(len({g for g, y in zip(g_test, y_test) if y == cls}) < 2 for cls in (0, 1)):
        reasons.append("The sealed audit contains fewer than two groups representing a class.")
        return result
    metrics = _evaluate(r_test, y_test, g_test, best, base, permutations, seed + 1)
    result["heldout"] = metrics
    if symbolic:
        result["symbolic_heldout"] = _evaluate(
            r_test, y_test, g_test, symbolic, base, permutations, seed + 1
        )
    if "balanced_accuracy" not in metrics:
        reasons.append("Insufficient paired coverage on sealed groups.")
        return result
    result.update(
        status="evaluated",
        rule=best,
        statement=f"In independent groups of this cohort, {best['expression']} predicts enrichment of {target} = 1.",
        supports_gain_over_requested_baseline=bool(
            result["baseline"]["full_coverage"]
            and metrics["balanced_accuracy_ci95"][0] > 0.5
            and metrics["gain_ci95"][0] > 0
            and metrics["paired_group_randomization_p"] <= 0.05
        ),
        protocol="Start from a training-only symbolic rule, refine on labeled training counterexamples, select by training balanced accuracy, then evaluate once on sealed groups.",
    )
    return result
