"""Dispatch screened catalog entries only to period models with a verified geometry."""
from collections import Counter

from .agent import matches
from .catalog import prepare_query
from .quintic import MODEL, check_geometry, run_quintic


def construct(rows, query, spec, *, limit=1):
    if spec.get("model") != MODEL:
        raise ValueError("catalog flux construction currently implements mirror_quintic_lcs")
    if limit < 1:
        raise ValueError("limit must be positive")
    query, _, rule = prepare_query(query)
    if query["tier"] != "geometry":
        raise ValueError("flux construction requires a geometry-tier query")
    counts, traces, completed = Counter(), [], []
    for r in rows:
        if (r["tier"], r["source"]) != (query["tier"], query["source"]):
            continue
        counts["geometry_rows"] += 1
        verdict = matches(rule, r)
        if verdict is not True:
            counts["unknown" if verdict is None else "excluded"] += 1
            continue
        counts["matched"] += 1
        try:
            check_geometry(r)
        except ValueError:
            counts["periods_unavailable"] += 1
            if len(traces) < 25:
                traces.append({"id": r["id"], "status": "matching period model unavailable"})
            continue
        if spec.get("geometry_id", r["id"]) != r["id"]:
            counts["different_requested_geometry"] += 1
            continue
        if len(completed) >= limit:
            counts["over_budget"] += 1
            continue
        completed.append(run_quintic(spec, r))
    return {
        "query": rule,
        "counts": dict(counts),
        "pending_examples": traces,
        "constructions": completed,
    }
