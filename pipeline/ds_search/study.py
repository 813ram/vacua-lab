"""Reproduce the bundled empirical audits, prediction tasks and model-construction runs."""
import json
from collections import Counter, defaultdict
from pathlib import Path

from .analysis import rank_relations, surrogate
from .catalog import charge_search, project, records
from .construction import construct
from .discovery import discover
from .experiment import run_experiment
from .physics import run_model
from .neural import neural_baseline
from .mmns import check_pfv
from .inverse import run_inverse

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / name).read_text())


def ks_representatives(rows):
    """Conservative blocks: equal or dual-swapped coarse summaries stay together."""
    representatives = {}
    for r in rows:
        o = r["observables"]
        first = (o["h11"], o["m_points"], o["m_vertices"])
        second = (o["h21"], o["n_points"], o["n_vertices"])
        key = tuple(sorted((first, second)))
        orient = (first, second, r["id"])
        if key not in representatives or orient < representatives[key][0]:
            representatives[key] = (orient, r)
    return [r for _, r in representatives.values()]


def run_study(*, seed=41):
    cohorts = defaultdict(list)
    for row in records():
        cohorts[row["tier"]].append(row)
    geometry, flux, published = (cohorts[t] for t in ("geometry", "flux", "candidate"))
    inventory = {}
    for name, rows in cohorts.items():
        coverage = Counter(k for r in rows for k in r["observables"])
        inventory[name] = {
            "rows": len(rows),
            "families": len({r["family"] for r in rows}),
            "sources": sorted({r["source"] for r in rows}),
            "field_coverage": dict(coverage),
        }
    trained = surrogate(
        flux,
        "w0_abs",
        ["h21", "n_flux", "flux_l1", "flux_nonzero_fraction", "flux_max_abs"],
        seed=seed,
    )
    trained[
        "observable_convention"
    ] = "EKS WGI, sqrt(2/pi) exp(K_CS,S/2) |W_flux|. Flux summaries use the archived bases."
    geometry_for_scan = ks_representatives(geometry)
    geom_scope = (
        "One oriented representative of each unordered (h11,M-points,M-vertices) and "
        "(h21,N-points,N-vertices) signature. Orientation chooses the smaller first tuple. "
        "Signatures can group distinct polytopes. Includes possible known Batyrev/weight-system effects."
    )
    # Hodge-to-Hodge correlations can be induced by orientation. Restrict to cross-feature relations.
    geom_corr = rank_relations(
        geometry_for_scan,
        ["h11", "simplex_lattice_index", "simplex_max_weight", "simplex_distinct_weights"],
        against="h11",
        seed=seed,
    ) | {"scope": geom_scope}
    flux_corr = rank_relations(
        flux,
        ["n_flux", "h21", "flux_max_abs", "flux_nonzero_fraction", "w0_abs"],
        against="w0_abs",
        seed=seed,
    )
    output = {
        "seed": seed,
        "inventory": inventory,
        "ks_rank_association": geom_corr,
        "flux_rank_association": flux_corr,
        "w0_surrogate": trained,
        "neural_baselines": {
            target: neural_baseline(
                flux,
                target,
                ["h21", "n_flux", "flux_l1", "flux_nonzero_fraction", "flux_max_abs"],
                seed=seed,
            )
            for target in ("w0_abs", "k_flux_sector", "g_s", "v_tree")
        },
        "published_discovery": discover(
            published,
            "published_candidate",
            ["h11", "h21", "euler", "n_flux", "g_s", "throat_m", "w0_abs"],
            seed=seed,
        ),
        "published_checks": [charge_search(row, geometry, limit=3) for row in published],
        "geometry_to_flux": construct(
            geometry, read("queries/ks_simplex.json"), read("models/mirror_quintic.json")
        ),
        "correction_followup": project(geometry, read("queries/correction_followup.json")),
        "models": {},
        "adaptive_search": run_experiment(read("models/eft.json"), seed=seed),
    }
    ex4 = next(r for r in published if r["id"] == "mmns2024:ex4")
    example_k = [-5, 1, -1, 1, -1]
    output["published_flux_counterexample"] = {
        "family": ex4["family"],
        "parent": ex4["id"],
        "proposed_k": example_k,
        "verifier": check_pfv(ex4, example_k),
    }
    for name in (
        "flux",
        "kklt_reference",
        "bulk",
        "quintic_tree",
        "correction_orders",
        "bulk_classes",
    ):
        spec = read(f"models/{name}.json")
        output["models"][name] = run_model(spec)
    inverse = run_inverse(read("models/inverse_quintic.json"))
    output["inverse_search"] = {
        "geometry_id": inverse["geometry_id"],
        "summary": inverse["summary"],
        "next_order_queue": inverse["next_order_queue"],
        "scope": inverse["scope"],
    }
    return output
