"""Replay the frozen challenge and render results/reduced_wells.png (Matplotlib)."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ds_search.agent import matches
from ds_search.experiment import _off_grid, assess


def main():
    results = json.loads((ROOT / "results/study.json").read_text())["adaptive_search"]
    spec = json.loads((ROOT / "models/eft.json").read_text())
    rule, challenge = results["final_rule"], results["continuous_challenge"]
    rows = _off_grid(spec, challenge["seed"], challenge["rule"]["rows"])
    score = assess(rows, rule, details=False)
    if len(rows) != 120 or score["counts"] != challenge["rule"]["counts"]:
        raise ValueError("Replay did not reproduce the 120-draw challenge")
    bounds = {}
    for condition in rule["conditions"]:
        if condition["op"] != "sum" or set(condition["fields"]) != {
            "uplift_ratio",
            "correction_ratio",
        }:
            raise ValueError("This figure requires an interval in uplift + correction")
        bounds[condition["cmp"]] = condition["cut"]
    lo, hi = bounds[">="], bounds["<="]
    if len(rule["conditions"]) != 2 or not lo < hi:
        raise ValueError("Expected a two-sided interval")

    points = {"true_positive": [], "true_negative": [], "false_positive": [], "false_negative": []}
    for row in rows:
        observed, predicted = row["reduced_ds"], matches(rule, row)
        if observed not in (0, 1) or predicted is None:
            raise ValueError("Encountered an unresolved challenge point")
        name = ("true_" if observed == predicted else "false_") + (
            "positive" if predicted else "negative"
        )
        points[name].append((row["uplift_ratio"], row["correction_ratio"]))

    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.unicode_minus": True})
    fig, ax = plt.subplots(figsize=(10.1, 5.7))
    fig.subplots_adjust(left=0.115, right=0.974, top=0.785, bottom=0.245)
    ink, muted, teal, red = "#182c36", "#536772", "#00766f", "#a13023"
    fig.text(
        0.115,
        0.935,
        "Positive wells in the one-modulus KKLT potential",
        fontsize=19,
        fontweight="bold",
        color=ink,
    )
    chosen = len(points["true_positive"]) + len(points["false_positive"])
    fig.text(
        0.115,
        0.862,
        rf"The learned band  ${lo:g} \leq u+c \leq {hi:g}$  selects {chosen} of "
        f"{len(rows)} independent challenge points.",
        fontsize=12,
        color=ink,
    )
    x0, x1 = min(spec["grid"]["uplift_ratio"]), max(spec["grid"]["uplift_ratio"])
    y0, y1 = min(spec["grid"]["correction_ratio"]), max(spec["grid"]["correction_ratio"])
    ax.fill_betweenx([y0, y1], [lo - y0, lo - y1], [hi - y0, hi - y1], color="#deefeb", zorder=0)
    for cut in (lo, hi):
        ax.plot([cut - y0, cut - y1], [y0, y1], color=teal, lw=1.4, ls=(0, (4, 3)))
    styles = (
        ("true_positive", "Positive well", "o", teal),
        ("true_negative", "No well outside band", "x", muted),
        ("false_positive", "False positive (no well)", "D", red),
        ("false_negative", "Missed positive well", "*", red),
    )
    for name, label, marker, color in styles:
        if not points[name]:
            continue
        x, y = zip(*points[name])
        edge = (
            {"facecolors": "white", "edgecolors": color}
            if name == "false_positive"
            else {"color": color}
        )
        ax.scatter(
            x,
            y,
            marker=marker,
            s=58 if name.startswith("false") else 31,
            linewidths=1.7 if name.startswith("false") else 1.1,
            label=f"{label} ({len(points[name])})",
            zorder=4 if name.startswith("false") else 3,
            **edge,
        )
    ax.set(
        xlim=(x0 - 0.045, x1 + 0.045),
        ylim=(y0 - 0.02, y1 + 0.02),
        xlabel=r"Normalized uplift, $u$",
        ylabel=r"Normalized correction, $c$",
    )
    ax.tick_params(length=0, pad=7, labelcolor=ink)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_locator(MultipleLocator(0.25))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.grid(True, color="#b6c4c7", lw=0.55, alpha=0.55)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(-0.006, -0.26),
        ncols=4,
        frameon=False,
        fontsize=10.5,
        handletextpad=0.4,
        columnspacing=1.8,
        borderaxespad=0,
    )
    fig.text(
        0.115,
        0.042,
        r"Both axes give potential contributions in units of $|V_{\rm AdS}|$ at the "
        "supersymmetric reference point.",
        fontsize=10,
        color=muted,
    )
    fig.savefig(ROOT / "results/reduced_wells.png", dpi=210, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
