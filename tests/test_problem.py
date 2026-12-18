"""Tests for problem validation, constraint checks and the built-in instance."""

from __future__ import annotations

import numpy as np
import pytest

from src.problem import (
    EXAMPLE_COST_MATRIX,
    AssignmentProblem,
    ConstraintReport,
    ProblemValidationError,
)


def test_example_optimal_cost_is_six() -> None:
    """The 3x3 example has a unique minimum-cost assignment of cost 6.

    We verify it by enumerating all 3! = 6 permutation assignments instead of
    hard-coding the answer inside a solver.
    """
    import itertools

    problem = AssignmentProblem.example(penalty=20.0)
    costs = [
        sum(problem.cost_matrix[i, perm[i]] for i in range(problem.n))
        for perm in itertools.permutations(range(problem.n))
    ]
    assert min(costs) == 6.0
    assert costs.count(6.0) == 1


def test_penalized_energy_of_optimal_assignment() -> None:
    """For a feasible assignment the penalty terms vanish, so E(x) = cost."""
    problem = AssignmentProblem.example(20.0)
    x = np.eye(3, dtype=np.int8).reshape(-1)
    assert problem.penalized_energy(x) == pytest.approx(6.0)
    assert problem.linear_cost(x) == pytest.approx(6.0)
    assert problem.is_feasible(x)


def test_constraint_report_detects_violations() -> None:
    """Row/column occupancy reports must distinguish legal and illegal states."""
    problem = AssignmentProblem.example(20.0)
    feasible = np.eye(3, dtype=np.int8).reshape(-1)
    report = problem.constraint_report(feasible)
    assert isinstance(report, ConstraintReport)
    assert report.feasible
    assert report.row_violations == 0 and report.column_violations == 0

    # Two robots share task 0 while task 2 is left unassigned.
    x = np.zeros(9, dtype=np.int8)
    x[0] = 1
    x[3] = 1
    bad = problem.constraint_report(x)
    assert not bad.feasible
    assert bad.row_violations == 1  # robot 2 has zero tasks
    assert bad.column_violations == 3  # task 0 doubled, tasks 1 and 2 empty
    assert problem.penalized_energy(x) > problem.penalized_energy(feasible)


@pytest.mark.parametrize(
    "matrix",
    [
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],  # non-square
        [[1.0, 2.0], [3.0, np.nan]],  # NaN entry
        [[1.0, 2.0], [3.0, np.inf]],  # infinite entry
        [1.0, 2.0, 3.0],  # 1-D
        np.zeros((0, 0)),  # empty
        [[1.0, "oops"], [2.0, 3.0]],  # non-numeric
    ],
)
def test_invalid_matrices_are_rejected(matrix: object) -> None:
    """Malformed cost matrices must raise ProblemValidationError."""
    with pytest.raises(ProblemValidationError):
        AssignmentProblem(matrix, penalty=20.0)


@pytest.mark.parametrize("penalty", [-1.0, -0.0001, float("nan"), float("inf")])
def test_invalid_penalties_are_rejected(penalty: float) -> None:
    """Negative and non-finite penalty weights must be rejected."""
    with pytest.raises(ProblemValidationError):
        AssignmentProblem(EXAMPLE_COST_MATRIX, penalty=penalty)


def test_zero_penalty_is_allowed_but_has_infeasible_ground_state() -> None:
    """A = 0 is mathematically legal; constraints are then simply absent."""
    problem = AssignmentProblem.example(0.0)
    assert problem.penalty == 0.0
    zeros = np.zeros(9, dtype=np.int8)
    assert problem.penalized_energy(zeros) == 0.0


def test_bitstring_validation_and_conversion() -> None:
    """Flatten/reshape helpers must reject wrong length and non-binary values."""
    problem = AssignmentProblem.example(20.0)
    with pytest.raises(ProblemValidationError):
        problem.validate_bitstring(np.array([0, 1]))
    with pytest.raises(ProblemValidationError):
        problem.validate_bitstring(np.array([0, 1, 2] + [0] * 6))
    x = np.eye(3, dtype=np.int8).reshape(-1)
    assert np.array_equal(problem.from_matrix(problem.to_matrix(x)), x)
    table = problem.assignment_table(x)
    assert table == [
        {"robot": 0, "task": 0, "cost": 3.0},
        {"robot": 1, "task": 1, "cost": 2.0},
        {"robot": 2, "task": 2, "cost": 1.0},
    ]
    assert "R0->T0" in problem.format_assignment(x)
