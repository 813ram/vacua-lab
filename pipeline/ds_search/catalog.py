"""Stream catalog queries and calculate small, basis-independent simplex invariants."""
import gzip
import itertools
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path

from .agent import matches, validate_rule
from .mmns import check_pfv
from .physics import check_eft
from .data import bundled_records, iter_ks, iter_mapped_csv, iter_records


def det4(matrix):
    """Determinant via fraction-free Gaussian elimination over the integers."""
    a = [list(v) for v in matrix]
    sign = last = 1
    for i in range(3):
        j = next((k for k in range(i, 4) if a[k][i]), None)
        if j is None:
            return 0
        if j != i:
            a[j], a[i] = a[i], a[j]
            sign = -sign
        pivot = a[i][i]
        for j in range(i + 1, 4):
            for k in range(i + 1, 4):
                a[j][k] = (a[j][k] * pivot - a[j][i] * a[i][k]) // last
        last = pivot
    return sign * a[3][3]


def simplex_features(vertices):
    if (
        not isinstance(vertices, list)
        or len(vertices) != 5
        or any(
            not isinstance(v, list) or len(v) != 4 or any(type(x) is not int for x in v)
            for v in vertices
        )
    ):
        return {}
    cofactors = [(-1) ** i * det4(vertices[:i] + vertices[i + 1 :]) for i in range(5)]
    if not (all(n > 0 for n in cofactors) or all(n < 0 for n in cofactors)):
        return {}
    index = math.gcd(*cofactors)
    weights = [abs(x) // index for x in cofactors]
    return {
        "simplex_lattice_index": index,
        "simplex_weight_sum": sum(weights),
        "simplex_max_weight": max(weights),
        "simplex_distinct_weights": len(set(weights)),
    }


def enrich(row):
    obs = row["observables"].copy()
    payload = row.get("payload", {})
    if row["tier"] == "geometry":
        obs.update(simplex_features(payload.get("vertices")))
    if "h11" in obs and "h21" in obs:
        # Required total flux charge ONLY under the stated MMNS parity and brane assumptions.
        obs["q_required_if_mmns"] = 4 + obs["h11"] + obs["h21"]
    result = {**row, "observables": obs}
    if row["source"] == "ks4d" and all(
        f in obs for f in ("h11", "h21", "m_points", "m_vertices", "n_points", "n_vertices")
    ):
        pair = sorted(
            (
                (obs["h11"], obs["m_points"], obs["m_vertices"]),
                (obs["h21"], obs["n_points"], obs["n_vertices"]),
            )
        )
        result["ks_mirror_group"] = json.dumps(pair, separators=(",", ":"))
    return result


def records(path=None, *, palp=False, tier=None, source=None):
    if palp and not path:
        raise ValueError("--palp needs an input shard")
    stream = iter_ks(path) if palp else iter_records(path) if path else bundled_records()
    for r in stream:
        if (tier is None or r["tier"] == tier) and (source is None or r["source"] == source):
            yield enrich(r)


def prepare_query(query):
    if "cohort" in query and "rule" in query:
        if query.get("status") != "evaluated" or query["rule"] is None:
            raise ValueError("the discovery report has no evaluated rule")
        cohort = query["cohort"]
        if len(cohort.get("tier", [])) != 1 or len(cohort.get("source", [])) != 1:
            raise ValueError("a transferred discovery rule needs a single canonical tier and source")
        query = {
            "source": cohort["source"][0],
            "tier": cohort["tier"][0],
            **query["rule"],
            "assumption": query.get("statement"),
        }
    if not query.get("source") or query.get("tier") not in ("candidate", "geometry", "flux"):
        raise ValueError("a screen query must declare a tier and source")
    # Reuse the bounded rule grammar. Feature existence is checked on each record.
    conditions = query.get("conditions")
    if not isinstance(conditions, list) or any(
        not isinstance(c, dict)
        or not isinstance(c.get("fields"), list)
        or not all(isinstance(k, str) for k in c["fields"])
        for c in conditions
    ):
        raise ValueError("expected an array of numeric conditions")
    fields = sorted({k for c in conditions for k in c["fields"]})
    rule = validate_rule(query, fields)
    return query, fields, rule


def screen(rows, query, *, limit=25):
    """First matching witnesses in catalog order. Memory usage is bounded by limit."""
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    query, fields, rule = prepare_query(query)
    counts = Counter()
    missing = Counter()
    chosen = []
    for r in rows:
        counts["scanned"] += 1
        if (r["source"], r["tier"]) != (query["source"], query["tier"]):
            counts["outside_scope"] += 1
            continue
        verdict = matches(rule, r)
        key = "unknown" if verdict is None else "match" if verdict else "no_match"
        counts[key] += 1
        if verdict is None:
            missing.update(k for k in fields if k not in r["observables"])
        if verdict and len(chosen) < limit:
            chosen.append(
                {
                    "id": r["id"],
                    "family": r["family"],
                    "features": {k: r["observables"].get(k) for k in fields},
                }
            )
    return {
        "query": rule,
        "tier": query["tier"],
        "source": query["source"],
        "assumption": query.get("assumption"),
        "counts": dict(counts),
        "missing_fields": dict(missing),
        "matches": chosen,
        "interpretation": "Input-stage matches in catalog order. Construction and vacuum checks require additional data.",
    }


def convert(path, dest, mapping=None, shard=None):
    stream = iter_mapped_csv(path, mapping) if mapping is not None else iter_ks(path, shard=shard)
    dest = Path(dest)
    if dest.resolve() == Path(path).resolve():
        raise ValueError("input and output must be distinct")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    count = 0
    try:
        opener = gzip.open if dest.suffix == ".gz" else open
        with opener(temp, "wt", encoding="utf-8") as f:
            for row in stream:
                f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                count += 1
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)
    return count


def charge_search(candidate, geometries, *, limit=5):
    """Map the reduced flux length and charge to necessary Hodge constraints in the MMNS subclass."""
    if (candidate["source"], candidate["tier"]) != ("mmns2024", "candidate"):
        raise ValueError("charge search requires MMNS reduced flux conventions")
    p = candidate["payload"]
    m, k = p["m_flux"], p["k_flux"]
    if not m or len(k) != len(m) or any(type(x) is not int for x in [*m, *k]):
        raise ValueError("M and K must be equally sized integer vectors")
    q = -sum(a * b for a, b in zip(m, k))
    o = candidate["observables"]
    audit = {
        "id": candidate["id"],
        "family": candidate["family"],
        "flux_charge": q,
        "required_charge": 4 + o["h11"] + o["h21"],
        "charge_closes": q == 4 + o["h11"] + o["h21"],
        "dimension_matches": len(m) == o["h21"],
    }
    audit["pfv_algebra"] = check_pfv(candidate)
    if "classical_volume_einstein_ds" in o and "volume_einstein_ds" in o:
        audit["relative_corrected_volume_shift_at_ds"] = (
            o["volume_einstein_ds"] / o["classical_volume_einstein_ds"] - 1
        )
    pn = p.get("p_numerators")
    if pn is not None:
        if len(pn) != len(k) or any(type(x) is not int for x in pn) or p["p_denominator"] <= 0:
            raise ValueError("inconsistent rational p vector")
        audit["k_dot_p_numerator"] = sum(a * b for a, b in zip(k, pn))
    # Fix the dimension and required charge exactly via h11=q-4-len(m), h21=len(m).
    h11 = q - 4 - len(m)
    matches_geo = []
    scanned = hits = 0
    for g in geometries:
        if g["tier"] != "geometry":
            continue
        scanned += 1
        if (g["observables"].get("h11"), g["observables"].get("h21")) == (h11, len(m)):
            hits += 1
            if len(matches_geo) < limit:
                matches_geo.append(g["id"])
    audit["geometry_search"] = {
        "required_h11": h11,
        "required_h21": len(m),
        "scanned": scanned,
        "hits": hits,
        "examples": matches_geo,
        "scope": "Conditional on MMNS involution parities, seven-brane charge, one anti-D3 and zero mobile D3s. A Hodge match does not supply a basis or an involution.",
    }
    # Move within the integer kernel of M at fixed M, respecting only this charge equation.
    neighbors = []
    for i, j in itertools.combinations(range(len(m)), 2):
        d = math.gcd(m[i], m[j])
        if d == 0:
            continue
        for sign in (1, -1):
            v = list(k)
            v[i] += sign * m[j] // d
            v[j] -= sign * m[i] // d
            if v in neighbors:
                continue
            neighbors.append(v)
            if len(neighbors) >= limit:
                break
        if len(neighbors) >= limit:
            break
    audit["integer_charge_witnesses"] = [
        {
            "m_flux": m,
            "k_flux": v,
            "flux_charge": -sum(a * b for a, b in zip(m, v)),
            "status": "charge_preserving_proposal",
            "pfv_algebra": check_pfv(candidate, v),
            "same_basis_as": candidate["id"],
        }
        for v in neighbors[:limit]
    ]
    audit["unchecked_for_moves"] = [
        "membership of new flat direction in the conifold cone",
        "full flux quantization",
        "stabilization and uplift",
        "corrections and 10D consistency",
    ]
    return audit


def project(rows, query, *, limit=12):
    """Necessary-condition projection of a conjecture onto an earlier evidence tier.

    Conjuncts containing unavailable measurements are deferred. A failed known
    conjunct is sufficient to reject a record for this particular follow-up.
    """
    if limit < 0 or not query.get("hypothesis") or not query.get("assumptions"):
        raise ValueError(
            "a transfer needs its scientific hypothesis, assumptions, and nonnegative limit"
        )
    if query.get("target_tier") not in ("geometry", "candidate", "flux") or not query.get(
        "target_source"
    ):
        raise ValueError("declare target_tier and target_source")
    fields = query.get("fields")
    if not isinstance(fields, list) or not fields or not all(isinstance(f, str) for f in fields):
        raise ValueError("declare all allowed fields")
    rule = validate_rule(query, fields)
    counts, reasons = Counter(), Counter()
    checked_bindings = []
    examples = {"ready": [], "needs_measurement": [], "excluded": []}
    for row in rows:
        if (row["tier"], row["source"]) != (query["target_tier"], query["target_source"]):
            continue
        binding = row.get("payload", {}).get("one_modulus_eft")
        if (
            binding is not None
            and row["observables"].get("h11") == 1
            and "well_bound_at_power_4p5" in fields
        ):
            if (
                not isinstance(binding, dict)
                or binding.get("geometry_id") != row["id"]
                or not binding.get("source")
            ):
                raise ValueError(
                    f"one_modulus_eft needs matching geometry_id and source for {row['id']}"
                )
            result = check_eft(binding["parameters"])
            bound = result.get("correction_bound")
            if bound is not None and bound["power"] == 4.5:
                row = {
                    **row,
                    "observables": {
                        **row["observables"],
                        "well_bound_at_power_4p5": bound["extra_abs_correction_ratio_strictly_below"],
                    },
                }
            if len(checked_bindings) < limit:
                checked_bindings.append(
                    {
                        "id": row["id"],
                        "source": binding["source"],
                        "eft_record": result["record_id"],
                        "assay_status": result["assay_status"],
                        "bound": bound,
                    }
                )
        verdicts, needed = [], []
        for c in rule["conditions"]:
            verdict = matches({"conditions": [c]}, row)
            verdicts.append(verdict)
            if verdict is None:
                needed.extend(f for f in c["fields"] if f not in row["observables"])
        status = (
            "excluded" if False in verdicts else "needs_measurement" if None in verdicts else "ready"
        )
        counts[status] += 1
        if status == "needs_measurement":
            reasons.update(set(needed))
        if len(examples[status]) < limit:
            examples[status].append({"id": row["id"], "needed": sorted(set(needed))})
    return {
        "hypothesis": query["hypothesis"],
        "assumptions": query["assumptions"],
        "rule": rule,
        "target_tier": query["target_tier"],
        "target_source": query["target_source"],
        "counts": dict(counts),
        "missing_for_followup": dict(reasons),
        "examples": examples,
        "binding_checks": checked_bindings,
        "interpretation": "A transfer hypothesis nominates follow-up calculations. Every surviving geometry still requires its own construction and validation.",
    }
