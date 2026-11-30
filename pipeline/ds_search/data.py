"""Streaming readers for geometry, flux-solution and published-candidate evidence."""

from __future__ import annotations

import csv
import gzip
import json
import math
import re
from pathlib import Path
from typing import Any, Iterator, Literal, TypedDict

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
Tier = Literal["geometry", "flux", "candidate"]


class RequiredFields(TypedDict):
    id: str
    family: str
    source: str
    tier: Tier
    observables: dict[str, int | float]


class Record(RequiredFields, total=False):
    payload: dict[str, Any]


def _open(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    return opener(path, "rt", encoding="utf-8-sig", newline="")


def validate_record(row: Record) -> Record:
    """Validate a single canonical row. Missing measurements are absent keys."""
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    for name in ("id", "family", "source"):
        if not isinstance(row.get(name), str) or not row[name].strip():
            raise ValueError(f"{name} must be a nonempty string")
    if row.get("tier") not in ("geometry", "flux", "candidate"):
        raise ValueError("tier must be geometry, flux or candidate")
    obs = row.get("observables")
    if not isinstance(obs, dict):
        raise ValueError("observables must be an object")
    for key, value in obs.items():
        if not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", key):
            raise ValueError(f"invalid observable name {key!r}")
        if type(value) not in (int, float) or (type(value) is float and not math.isfinite(value)):
            raise ValueError(f"{key} must be a finite real number")
    for name in ("h11", "h21"):
        if name in obs and (obs[name] < 0 or obs[name] != int(obs[name])):
            raise ValueError(f"{name} must be a nonnegative integer")
    if {"h11", "h21", "euler"} <= obs.keys() and obs["euler"] != 2 * (obs["h11"] - obs["h21"]):
        raise ValueError("inconsistent CY threefold Euler characteristic")
    if "payload" in row and not isinstance(row["payload"], dict):
        raise ValueError("payload must be an object")
    if "published_candidate" in obs and obs["published_candidate"] not in (0, 1):
        raise ValueError("published_candidate must be binary when known")
    # Check nested structures, including any optional caller-supplied metadata.
    json.dumps(row, allow_nan=False)
    return row


def iter_records(path: str | Path) -> Iterator[Record]:
    """Read one canonical JSON object per line, optionally gzip compressed."""
    with _open(path) as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield validate_record(json.loads(line))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc


_HEADER = re.compile(
    r"\s*(\d+)\s+(\d+)\s+M:\s*(\d+)\s+(\d+)\s+N:\s*(\d+)\s+(\d+)"
    r"\s+H:\s*(\d+)\s*,\s*(\d+)\s+\[\s*([+-]?\d+)\s*\]\s*"
)


def iter_ks(path: str | Path, *, shard: str | None = None) -> Iterator[Record]:
    """Read original 4D KS ASCII matrices with PALP headers and optional footer.

    Use the official shard name for stable IDs even when a copy has been renamed.
    The coordinates are in the M lattice. Hodge numbers follow the printed header.
    """
    name = shard or Path(path).name.split(".")[0]
    if not name:
        raise ValueError("supply a shard name for stable geometry IDs")
    count = 0
    closed = False
    with _open(path) as stream:
        lines = enumerate(stream, 1)
        for number, line in lines:
            value = line.strip()
            if not value:
                continue
            if value.startswith("#NF:"):
                if closed or value.split(":", 1)[1].strip() != str(count):
                    raise ValueError(f"{path}:{number}: mismatched PALP polytope count")
                closed = True
                continue
            if closed and re.fullmatch(r"done\s*\([^)]*\)", value):
                continue
            header = _HEADER.fullmatch(line)
            if not header or closed:
                raise ValueError(f"{path}:{number}: expected a 4D KS header")
            rows, cols, mp, mv, np_, nv, h11, h21, chi = map(int, header.groups())
            if (rows, cols) not in ((4, mv), (mv, 4)) or mv < 5 or nv < 5:
                raise ValueError(f"{path}:{number}: inconsistent vertex matrix dimensions")
            matrix = []
            for _ in range(rows):
                pair = next(lines, None)
                if pair is None:
                    raise ValueError(f"{path}:{number}: truncated vertex matrix")
                line_no, content = pair
                try:
                    coordinates = list(map(int, content.split()))
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_no}: noninteger vertex coordinate") from exc
                if len(coordinates) != cols:
                    raise ValueError(f"{path}:{line_no}: incomplete vertex matrix")
                matrix.append(coordinates)
            vertices = [list(v) for v in zip(*matrix)] if rows == 4 else matrix
            if len({tuple(v) for v in vertices}) != mv:
                raise ValueError(f"{path}:{number}: repeated polytope vertices")
            count += 1
            key = f"ks4d:{name}:{count}"
            yield validate_record(
                {
                    "id": key,
                    "family": key,
                    "source": "ks4d",
                    "tier": "geometry",
                    "observables": {
                        "h11": h11,
                        "h21": h21,
                        "euler": chi,
                        "m_points": mp,
                        "m_vertices": mv,
                        "n_points": np_,
                        "n_vertices": nv,
                    },
                    "payload": {
                        "vertices": vertices,
                        "shard": name,
                        "ordinal": count,
                        "lattice": "M",
                    },
                }
            )


def _parse_number(text):
    return int(text) if re.fullmatch(r"[+-]?\d+", text) else float(text)


def iter_mapped_csv(path: str | Path, mapping: dict) -> Iterator[Record]:
    """Map explicit CSV/TSV columns and metadata to records; see data/README.md."""
    id_col = mapping["id_column"]
    family_col = mapping.get("family_column")
    obs_cols = mapping.get("observables", {})
    payload_cols = mapping.get("payload_json", {})
    required = {id_col, *obs_cols.values(), *payload_cols.values()}
    if family_col:
        required.add(family_col)
    elif not mapping.get("family"):
        raise ValueError("supply family_column or a fixed family")
    delimiter = mapping.get("delimiter", ",")
    with _open(path) as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError(f"{path}: duplicate column header")
        missing = required - set(fields)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for row in reader:
            try:
                if None in row or any(v is None for v in row.values()):
                    raise ValueError("row width differs from header")
                observables = {
                    k: _parse_number(row[c].strip()) for k, c in obs_cols.items() if row[c].strip()
                }
                payload = {k: json.loads(row[c]) for k, c in payload_cols.items() if row[c].strip()}
                yield validate_record(
                    {
                        "id": row[id_col],
                        "source": mapping["source"],
                        "tier": mapping["tier"],
                        "family": row[family_col] if family_col else mapping["family"],
                        "observables": observables,
                        "payload": payload,
                    }
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc


def bundled_records() -> Iterator[Record]:
    """Yield all local empirical tiers without network access."""
    yield from iter_ks(DATA_DIR / "v05.gz")
    yield from iter_records(DATA_DIR / "jax_flux.jsonl.gz")
    yield from iter_records(DATA_DIR / "published_candidates.jsonl")
