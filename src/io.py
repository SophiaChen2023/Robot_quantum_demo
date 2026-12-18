"""Input/output helpers for cost matrices, experiment configs and result tables."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .problem import AssignmentProblem, ProblemValidationError


def load_cost_matrix(path: str | Path) -> np.ndarray:
    """Load a square cost matrix from a CSV or JSON file.

    CSV: a plain numeric matrix (an optional single header row is skipped).
    JSON: either a bare nested list, or an object with a ``cost_matrix`` key.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"cost matrix file not found: {p}")
    suffix = p.suffix.lower()
    if suffix == ".json":
        with p.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if isinstance(payload, dict):
            if "cost_matrix" not in payload:
                raise ProblemValidationError(
                    "JSON object must contain a 'cost_matrix' key"
                )
            raw: Any = payload["cost_matrix"]
        else:
            raw = payload
    elif suffix in {".csv", ".txt", ".dat"}:
        # Plain numeric matrix. Some spreadsheets export a header row; on a
        # parse failure we retry with skiprows=1 rather than silently dropping
        # data or coercing strings to NaN.
        try:
            raw = np.loadtxt(p, delimiter=",", dtype=float, ndmin=2)
        except ValueError:
            raw = np.loadtxt(p, delimiter=",", dtype=float, ndmin=2, skiprows=1)
    else:
        raise ProblemValidationError(f"unsupported file extension: {p.suffix}")

    try:
        matrix = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ProblemValidationError(
            f"could not parse a numeric cost matrix from {p}"
        ) from exc
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise ProblemValidationError(
            f"cost matrix in {p} must be non-empty and square, got {matrix.shape}"
        )
    if not np.all(np.isfinite(matrix)):
        raise ProblemValidationError(f"cost matrix in {p} contains NaN/inf")
    return matrix


def load_instance(
    path: str | Path,
    penalty: float | None = None,
    seed: int | None = None,
) -> tuple[AssignmentProblem, dict[str, Any]]:
    """Load an instance and its optional penalty/seed metadata.

    A CLI ``penalty`` overrides the value stored in a JSON instance file.
    """
    p = Path(path)
    extra: dict[str, Any] = {}
    if p.suffix.lower() == ".json":
        with p.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if isinstance(payload, dict):
            extra = {k: v for k, v in payload.items() if k != "cost_matrix"}
    matrix = load_cost_matrix(p)
    A = penalty if penalty is not None else float(extra.get("penalty", 20.0))
    problem = AssignmentProblem(matrix, penalty=A, name=str(extra.get("name", p.stem)))
    if seed is not None:
        extra["seed"] = int(seed)
    extra.setdefault("seed", 0)
    extra["source_path"] = str(p)
    return problem, extra


def load_json(path: str | Path) -> Any:
    """Read a JSON file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_json(path: str | Path, payload: Any) -> None:
    """Write a JSON file, creating parent directories when needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, default=_json_default)
        fh.write("\n")


def _json_default(obj: Any) -> Any:
    """Convert numpy scalars/arrays for JSON serialisation."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"cannot serialise {type(obj)!r}")


def write_csv(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write a list of dictionaries as a CSV file with a stable header."""
    rows = list(rows)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text("", encoding="utf-8")
        return
    fieldnames: Sequence[str] = list(dict.fromkeys(k for r in rows for k in r))
    with p.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_value(v) for k, v in row.items()})


def _csv_value(value: Any) -> Any:
    """Flatten small containers so CSV cells stay readable."""
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple, np.ndarray)):
        return json.dumps(_json_default(value) if isinstance(value, np.ndarray) else value)
    if isinstance(value, np.generic):
        return value.item()
    return value
