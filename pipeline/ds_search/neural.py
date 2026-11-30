"""A small feedforward baseline for predicting continuous preselected observables.

The architecture, number of epochs, optimizer and learning rate are fixed before
evaluation. All normalization and fitting use only training geometries. The
linear and constant comparators are computed by analysis.surrogate on exactly
the same complete observations. Inputs must be available before the flux solve.
"""

from __future__ import annotations

import math
import random
import statistics

from .analysis import flat, numeric, select_fields, surrogate


# These quantities depend on the solved flux configuration or a later vacuum
# check. Explicitly prevent leakage when a catalog user requests all columns.
_POST_SOLVE = {
    "g_s",
    "gs",
    "dilaton",
    "tau_re",
    "tau_im",
    "tau_real",
    "tau_imag",
    "s_real",
    "s_imag",
    "u_im",
    "s_im",
    "z_imag",
    "z_real",
    "k_tree_su",
    "k_flux_sector",
    "v_tree_per_exp_k_kahler",
    "fterm_relative_residual",
    "w0",
    "w0_abs",
    "w0_real",
    "w0_imag",
    "w0_re",
    "w0_im",
    "log_w0_abs",
    "w0_sq",
    "abs_w0",
    "wgi",
    "mass_min",
    "v_min",
    "g_s_m",
    "published_candidate",
    "reduced_ds",
    "flux_sector_pass",
    "vacuum_energy",
}
_WIDTH = 8
_EPOCHS = 45
_BATCH = 32
_STEP = 0.006


def _standardized(model, row):
    return [
        (row[name] - mean) / scale
        for name, mean, scale in zip(model["fields"], model["input_means"], model["input_scales"])
    ]


def _forward(weights, x, width):
    """Packed weights: one (input vector, bias) per hidden unit, then output weights and bias."""
    stride = len(x) + 1
    hidden = []
    for j in range(width):
        offset = j * stride
        z = weights[offset + len(x)]
        for i, v in enumerate(x):
            z += v * weights[offset + i]
        hidden.append(math.tanh(z))
    output = weights[-1]
    base = width * stride
    for j, activation in enumerate(hidden):
        output += weights[base + j] * activation
    return output, hidden


def predict_network(model, row):
    """Replay a saved network; return None when an input is missing or nonfinite."""
    row = flat(row)
    if any(not numeric(row.get(name)) for name in model["fields"]):
        return None
    output, _ = _forward(model["weights"], _standardized(model, row), model["hidden_width"])
    return model["target_mean"] + model["target_scale"] * output


def _fit(train, target, ridge, seed):
    rng = random.Random(seed)
    fields = ridge["fields"]
    dim = len(fields)
    target_std = statistics.pstdev(r[target] for r in train)
    model = {
        "fields": fields,
        "input_means": ridge["means"],
        "input_scales": ridge["scales"],
        "hidden_width": _WIDTH,
        "activation": "tanh",
        "output_activation": "linear",
        "target_mean": statistics.mean(r[target] for r in train),
        "target_scale": target_std or 1.0,
        "constant_training_target": target_std == 0,
    }
    if target_std == 0:
        model["weights"] = [0.0] * (_WIDTH * (dim + 2) + 1)
        return model
    std_targets = [(r[target] - model["target_mean"]) / model["target_scale"] for r in train]
    data = list(zip((_standardized(model, r) for r in train), std_targets))
    width = model["hidden_width"]
    stride = dim + 1
    weights = []
    for _ in range(width):
        weights.extend(rng.uniform(-math.sqrt(3 / dim), math.sqrt(3 / dim)) for _ in fields)
        weights.append(0.0)
    weights.extend(rng.uniform(-math.sqrt(3 / width), math.sqrt(3 / width)) for _ in range(width))
    weights.append(0.0)
    first, second = [0.0] * len(weights), [0.0] * len(weights)
    step = 0
    for _ in range(_EPOCHS):
        rng.shuffle(data)
        for start in range(0, len(data), _BATCH):
            batch = data[start : start + _BATCH]
            grad = [0.0] * len(weights)
            for x, y in batch:
                pred, hidden = _forward(weights, x, width)
                residual = pred - y
                grad[-1] += residual
                for j, activation in enumerate(hidden):
                    index = width * stride + j
                    grad[index] += residual * activation
                    delta = residual * weights[index] * (1 - activation * activation)
                    offset = j * stride
                    grad[offset + dim] += delta
                    for i, val in enumerate(x):
                        grad[offset + i] += delta * val
            step += 1
            b1, b2 = 1 - 0.9**step, 1 - 0.999**step
            for i, total in enumerate(grad):
                g = total / len(batch)
                first[i] = 0.9 * first[i] + 0.1 * g
                second[i] = 0.999 * second[i] + 0.001 * g * g
                weights[i] -= _STEP * (first[i] / b1) / (math.sqrt(second[i] / b2) + 1e-8)
    model["weights"] = weights
    return model


def neural_baseline(rows, target, features, *, group="family", seed=41):
    """Compare a fixed one-hidden-layer MLP, ridge and median on a common holdout.

    Complete-case filtering and the split use the same criteria as the ridge
    baseline. Returned weights can be evaluated with predict_network.
    """
    rows = list(map(flat, rows))
    features = list(dict.fromkeys(features))
    fields = [
        f
        for f in select_fields(features, target)
        if f.casefold() not in _POST_SOLVE
        and f != group
        and not f.casefold().endswith(("_id", "_label", "_status"))
    ]
    ridge = surrogate(rows, target, fields, group=group, seed=seed)
    report = {
        k: ridge[k]
        for k in ("status", "target", "features", "groups", "complete", "input_rows", "seed", "group")
    }
    report["excluded"] = [f for f in features if f not in fields]
    if ridge["status"] != "evaluated":
        return {**report, "reason": ridge["reason"]}
    valid = [
        r
        for r in rows
        if r.get(group) is not None and all(numeric(r.get(f)) for f in (target, *fields))
    ]
    heldout = {result["group"] for result in ridge["heldout"]}
    train = [r for r in valid if r[group] not in heldout]
    network = _fit(train, target, ridge["model"], seed)
    results = []
    for base in ridge["heldout"]:
        records = [r for r in valid if r[group] == base["group"]]
        errors = [abs(predict_network(network, r) - r[target]) for r in records]
        results.append(
            {
                "group": base["group"],
                "rows": len(records),
                "neural_mae": statistics.mean(errors),
                "ridge_mae": base["mae"],
                "median_mae": base["median_baseline_mae"],
            }
        )
    scores = {
        name: statistics.mean(r[f"{name}_mae"] for r in results)
        for name in ("neural", "ridge", "median")
    }
    return {
        **report,
        "model": network,
        "training_rows": len(train),
        "heldout_rows": ridge["heldout_rows"],
        "training_groups": sorted({r[group] for r in train}, key=str),
        "heldout": results,
        "mae_by_model": scores,
        "metric": "Mean absolute error in original target units, averaged equally across held-out groups.",
        "fit": {
            "hidden_layers": [network["hidden_width"]],
            "epochs": 0 if network["constant_training_target"] else _EPOCHS,
            "batch_size": _BATCH,
            "optimizer": "Adam",
            "learning_rate": _STEP,
            "loss": "half squared error of standardized target",
            "initialization_seed": seed,
            "early_stopping": False,
        },
    }
