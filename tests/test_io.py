"""Tests for CSV/JSON instance loading and result-file helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.io import load_cost_matrix, load_instance, save_json, write_csv
from src.problem import ProblemValidationError, EXAMPLE_COST_MATRIX


def test_load_csv_and_json_return_identical_matrix(tmp_path: Path) -> None:
    """Both supported input formats must produce the same cost matrix."""
    csv_path = tmp_path / "costs.csv"
    csv_path.write_text("3,6,8\n5,2,7\n6,4,1\n", encoding="utf-8")
    json_path = tmp_path / "costs.json"
    save_json(json_path, {"cost_matrix": EXAMPLE_COST_MATRIX.tolist()})
    assert np.array_equal(load_cost_matrix(csv_path), EXAMPLE_COST_MATRIX)
    assert np.array_equal(load_cost_matrix(json_path), EXAMPLE_COST_MATRIX)


def test_csv_header_row_is_skipped(tmp_path: Path) -> None:
    """A single non-numeric header row must not break CSV parsing."""
    path = tmp_path / "with_header.csv"
    path.write_text("r0,r1,r2\n3,6,8\n5,2,7\n6,4,1\n", encoding="utf-8")
    assert np.array_equal(load_cost_matrix(path), EXAMPLE_COST_MATRIX)


def test_json_instance_carries_penalty_seed_and_name(tmp_path: Path) -> None:
    """Instance metadata is preserved and CLI overrides take precedence."""
    path = tmp_path / "instance.json"
    save_json(
        path,
        {
            "name": "demo",
            "cost_matrix": EXAMPLE_COST_MATRIX.tolist(),
            "penalty": 5.0,
            "seed": 77,
        },
    )
    problem, extra = load_instance(path, seed=123)
    assert problem.penalty == 5.0
    assert problem.name == "demo"
    assert extra["seed"] == 123
    overridden, _ = load_instance(path, penalty=50.0)
    assert overridden.penalty == 50.0


def test_invalid_files_are_rejected(tmp_path: Path) -> None:
    """Non-square matrices and JSON objects without cost_matrix must fail."""
    bad = tmp_path / "bad.csv"
    bad.write_text("1,2,3\n4,5,6\n", encoding="utf-8")
    with pytest.raises(ProblemValidationError):
        load_cost_matrix(bad)
    missing = tmp_path / "missing.json"
    missing.write_text(json.dumps({"penalty": 1}), encoding="utf-8")
    with pytest.raises(ProblemValidationError):
        load_cost_matrix(missing)
    with pytest.raises(FileNotFoundError):
        load_cost_matrix(tmp_path / "absent.csv")


def test_write_csv_produces_a_readable_table(tmp_path: Path) -> None:
    """Result CSVs contain a stable header and JSON-encoded nested fields."""
    path = tmp_path / "out" / "rows.csv"
    write_csv(path, [{"a": 1, "b": None}, {"a": 2, "b": [1, 2]}])
    text = path.read_text(encoding="utf-8")
    assert "a,b" in text
    assert "[1, 2]" in text
