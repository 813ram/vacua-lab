"""A local conjecture agent. Every output must describe an executable numerical predicate."""
import json
import math
import urllib.request

from .discovery import score_rule as matches

OPS = ("value", "sum", "difference", "product", "ratio")


def validate_rule(rule, fields):
    conditions = rule.get("conditions") if isinstance(rule, dict) else None
    if not isinstance(conditions, list) or not 1 <= len(conditions) <= 3:
        raise ValueError("a proposal needs one to three conditions")
    approved = []
    for c in conditions:
        if not isinstance(c, dict) or c.get("op") not in OPS or c.get("cmp") not in ("<=", ">="):
            raise ValueError("unknown predicate")
        args, t = c.get("fields"), c.get("cut")
        if not isinstance(args, list) or len(args) != (1 if c["op"] == "value" else 2):
            raise ValueError("incorrect predicate arity")
        if any(not isinstance(k, str) or k not in fields for k in args):
            raise ValueError("proposal uses an unavailable variable")
        if type(t) not in (int, float) or not math.isfinite(t):
            raise ValueError("cut must be finite")
        approved.append({"op": c["op"], "fields": args, "cmp": c["cmp"], "cut": t})
    symbols = {"sum": "+", "difference": "-", "product": "*", "ratio": "/"}

    def pretty(c):
        f = c["fields"]
        expr = f[0] if len(f) == 1 else f"({f[0]} {symbols[c['op']]} {f[1]})"
        return f"{expr} {c['cmp']} {c['cut']:g}"

    return {"conditions": approved, "expression": " AND ".join(map(pretty, approved))}


def ask_local(model, fields, evidence, seed):
    condition = {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": list(OPS)},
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
    schema = {
        "type": "object",
        "properties": {
            "conditions": {"type": "array", "items": condition, "minItems": 1, "maxItems": 3}
        },
        "required": ["conditions"],
        "additionalProperties": False,
    }
    instructions = (
        "Propose a falsifiable rule predicting a positive local well with a barrier "
        "in this one-modulus KKLT numerical experiment. Return a conjunction of 1 to 3 thresholds. "
        "value takes 1 field; sum, difference, product and ratio take 2 ordered fields. "
        "uplift_ratio and correction_ratio are signed contributions measured at the SUSY AdS radius "
        "in units of its absolute vacuum energy. Correct past false positives and false negatives. "
        "Only uplift_ratio and correction_ratio may be added or subtracted; those have common units. "
        "A rule is only a conjecture. Use pre-check input variables. Available fields: "
        + ", ".join(fields)
    )
    body = {
        "model": model,
        "stream": False,
        "format": schema,
        "options": {"temperature": 0, "seed": seed},
        "messages": [
            {"role": "system", "content": instructions},
            {"role": "user", "content": json.dumps(evidence, allow_nan=False)},
        ],
    }
    attempts = []
    for _ in range(2):
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/chat",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as response:
            message = json.load(response)
        raw = message["message"]["content"]
        try:
            rule = validate_rule(json.loads(raw), fields)
            if any(
                c["op"] in ("sum", "difference")
                and set(c["fields"]) != {"uplift_ratio", "correction_ratio"}
                for c in rule["conditions"]
            ):
                raise ValueError(
                    "only the normalized uplift and correction are declared commensurate"
                )
            return {
                "model": message.get("model", model),
                "rule": rule,
                "observations_shown": evidence,
                "invalid_proposals": attempts,
            }
        except ValueError as exc:
            attempts.append({"reply": raw, "reason": str(exc)})
            body["messages"].extend(
                [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": "Revise the proposed rule. " + str(exc)},
                ]
            )
    return {
        "model": model,
        "rule": None,
        "observations_shown": evidence,
        "invalid_proposals": attempts,
    }
