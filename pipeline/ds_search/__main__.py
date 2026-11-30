import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(path):
    return json.loads(Path(path).read_text())


def save(report, path):
    if not path:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=dest.parent, delete=False) as stream:
        temp = stream.name
        try:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            os.replace(temp, dest)
        finally:
            Path(temp).unlink(missing_ok=True)
    print(f"Saved {dest}")


def parser():
    ap = argparse.ArgumentParser(prog="python3 -m ds_search")
    subs = ap.add_subparsers(dest="cmd", required=True)
    exp = subs.add_parser(
        "experiment", help="Run adaptive construction, conjecture and falsification."
    )
    exp.add_argument("--spec", default=ROOT / "models/eft.json")
    exp.add_argument(
        "--rounds", type=int, default=2, help="Number of feedback batches before the audit."
    )
    exp.add_argument("--batch", type=int, default=48)
    exp.add_argument("--ollama", metavar="LOCAL_MODEL")
    exp.add_argument("--seed", type=int, default=41)
    inv = subs.add_parser(
        "inverse", help="Predict and construct fluxes targeting |W0| and a correction tolerance."
    )
    inv.add_argument(
        "--ollama",
        metavar="LOCAL_MODEL",
        help="Use verified earlier flux constructions to propose the next flux-selection rule.",
    )
    inv.add_argument("--spec", default=ROOT / "models/inverse_quintic.json")
    mod = subs.add_parser("model", help="Check every point in a specified physics model grid.")
    mod.add_argument("spec")
    for cmd in (
        "discover",
        "agent-discover",
        "relations",
        "surrogate",
        "neural",
        "screen",
        "project",
        "construct",
        "convert",
        "study",
    ):
        sp = subs.add_parser(
            cmd,
            help={
                "study": "Run the bundled empirical and reduced-model study.",
                "screen": "Stream catalog records against a declared numeric query.",
                "construct": "Screen geometries, propose integer fluxes and solve on supported period families.",
                "project": "Project necessary conditions onto earlier data and queue missing calculations.",
                "convert": "Convert a PALP shard or mapped CSV file to canonical JSONL.",
                "agent-discover": "Ask a local model to propose and revise an executable rule on a labeled cohort.",
                "neural": "Compare a feedforward neural network, ridge and a median on the same held-out geometries.",
                "discover": "Discover a rule for a binary endpoint.",
                "relations": "Find a held-out rank relation.",
                "surrogate": "Fit and evaluate a tree-level observable surrogate.",
            }[cmd],
        )
        if cmd == "study":
            sp.add_argument("--seed", type=int, default=41)
        elif cmd == "convert":
            sp.add_argument("file")
            sp.add_argument("--mapping", help="CSV mapping JSON. Omit for PALP.")
            sp.add_argument("--shard")
            sp.add_argument("--out", required=True, help="Output canonical .jsonl or .jsonl.gz")
        else:
            sp.add_argument(
                "--input", help="Canonical JSONL(.gz) or native PALP with --palp; default bundled."
            )
            sp.add_argument("--palp", action="store_true")
            sp.add_argument("--tier", choices=["geometry", "flux", "candidate"])
            sp.add_argument("--source")
            if cmd in ("screen", "project", "construct"):
                sp.add_argument("query")
                sp.add_argument("--limit", type=int, default=1 if cmd == "construct" else 25)
                if cmd == "construct":
                    sp.add_argument("--spec", default=ROOT / "models/mirror_quintic.json")
            else:
                sp.add_argument("--features", nargs="+", required=True)
                sp.add_argument(
                    "--group",
                    help="Default is geometry family; KS uses dual-symmetric signature blocks.",
                )
                sp.add_argument("--seed", type=int, default=41)
                if cmd == "relations":
                    sp.add_argument(
                        "--against", help="Restrict the search to pairs containing this field."
                    )
                if cmd != "relations":
                    sp.add_argument("--target", required=True)
                if cmd == "agent-discover":
                    sp.add_argument("--ollama", required=True, metavar="LOCAL_MODEL")
                    sp.add_argument("--rounds", type=int, default=2)
                if cmd in ("discover", "agent-discover"):
                    sp.add_argument(
                        "--at-most",
                        type=float,
                        help="Define a binary endpoint from the observed target in source units.",
                    )
                    sp.add_argument("--baseline", nargs="*", default=["w0_abs", "lcs_margin"])
                    sp.add_argument("--exclude", nargs="*", default=[])
        if cmd != "convert":
            sp.add_argument("--out")
    for sp in (mod, exp, inv):
        sp.add_argument("--out")
    return ap


def main():
    args = parser().parse_args()
    if args.cmd == "experiment":
        from .experiment import run_experiment

        report = run_experiment(
            load(args.spec), rounds=args.rounds, batch=args.batch, model=args.ollama, seed=args.seed
        )
    elif args.cmd == "inverse":
        from .inverse import run_inverse

        report = run_inverse(load(args.spec), model=args.ollama)
    elif args.cmd == "model":
        from .physics import run_model

        report = run_model(load(args.spec))
    elif args.cmd == "study":
        from .study import run_study

        report = run_study(seed=args.seed)
    elif args.cmd == "convert":
        from .catalog import convert

        count = convert(args.file, args.out, load(args.mapping) if args.mapping else None, args.shard)
        print(f"Wrote {count} records to {args.out}")
        return
    else:
        from .catalog import records, screen, project

        rows = records(args.input, palp=args.palp, tier=args.tier, source=args.source)
        if hasattr(args, "group") and args.group is None:
            rows = list(rows)
            if rows and all(r.get("ks_mirror_group") is not None for r in rows):
                args.group = "ks_mirror_group"
                if args.cmd == "relations":
                    from .study import ks_representatives

                    rows = ks_representatives(rows)
            else:
                args.group = "family"
        if args.cmd in ("discover", "agent-discover") and args.at_most is not None:
            from .analysis import threshold_rows, select_fields

            rows = threshold_rows(rows, args.target, args.at_most)
            args.exclude.extend(
                f for f in args.features + args.baseline if f not in select_fields([f], args.target)
            )
            args.target = "measured_endpoint"
        if args.cmd == "construct":
            from .construction import construct

            report = construct(rows, load(args.query), load(args.spec), limit=args.limit)
        elif args.cmd in ("screen", "project"):
            operation = screen if args.cmd == "screen" else project
            report = operation(rows, load(args.query), limit=args.limit)
        elif args.cmd == "neural":
            from .neural import neural_baseline

            report = neural_baseline(
                rows, args.target, args.features, group=args.group, seed=args.seed
            )
        elif args.cmd == "agent-discover":
            from .cohort_agent import agent_study

            report = agent_study(
                rows,
                args.target,
                args.features,
                model=args.ollama,
                group=args.group,
                seed=args.seed,
                baseline=args.baseline,
                exclude=args.exclude,
                rounds=args.rounds,
            )
        elif args.cmd == "discover":
            from .discovery import discover

            report = discover(
                rows,
                args.target,
                args.features,
                group=args.group,
                baseline=args.baseline,
                exclude=args.exclude,
                seed=args.seed,
            )
        elif args.cmd == "relations":
            from .analysis import rank_relations

            report = rank_relations(
                rows, args.features, group=args.group, seed=args.seed, against=args.against
            )
        else:
            from .analysis import surrogate

            report = surrogate(rows, args.target, args.features, group=args.group, seed=args.seed)
    save(report, args.out)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        sys.exit(f"ds_search: {exc}")
