"""Tests for the symmetric QUBO convention and its equivalence to E(x)."""

from __future__ import annotations

import numpy as np
import pytest

from src.problem import AssignmentProblem
from src.qubo import QUBOModel, build_qubo, build_qubo_from_arrays


def test_qubo_matrix_entries_for_three_by_three() -> None:
    """Check the analytic expansion of the square penalties.

    Q[k,k] = C[k] - 2A, Q[k,l] = A for same-row/same-column pairs, 0 else,
    and the constant offset is 2*A*n. There are 18 conflicting pairs in 3x3.
    """
    problem = AssignmentProblem.example(20.0)
    model = build_qubo(problem)
    assert isinstance(model, QUBOModel)
    assert model.is_symmetric
    assert model.offset == pytest.approx(120.0)
    assert np.array_equal(
        np.diag(model.Q), (problem.cost_matrix.reshape(-1) - 40.0)
    )
    assert model.Q[0, 1] == pytest.approx(20.0)  # same row
    assert model.Q[0, 3] == pytest.approx(20.0)  # same column
    assert model.Q[0, 4] == 0.0  # different row and column
    assert int(np.count_nonzero(np.triu(model.Q, k=1))) == 18


def test_symmetric_off_diagonal_split_is_correct() -> None:
    """x^T Q x counts Q[k,l] twice, so the 2*A cross term requires Q=A."""
    problem = AssignmentProblem.example(20.0)
    model = build_qubo(problem)
    x = np.zeros(9, dtype=np.int8)
    x[0] = 1
    x[1] = 1  # robot 0 takes two tasks: one row violation
    expected = problem.penalized_energy(x)
    assert model.energy(x) == pytest.approx(expected)
    # Doubling the stored off-diagonal entry would break the identity.
    doubled = model.Q.copy()
    doubled[0, 1] *= 2
    doubled[1, 0] *= 2
    assert float(x @ doubled @ x + model.offset) != pytest.approx(expected)


def test_qubo_matches_original_penalty_on_all_512_states() -> None:
    """Exhaustive equivalence between x^T Q x + c and the square-penalty form."""
    from src.ising import all_bitstrings

    problem = AssignmentProblem.example(20.0)
    model = build_qubo(problem)
    X = all_bitstrings(9)
    assert X.shape == (512, 9)
    original = np.array([problem.penalized_energy(x) for x in X])
    assert np.allclose(model.energy_many(X), original, atol=1e-12)


@pytest.mark.parametrize("penalty", [0.0, 0.1, 1.0, 5.0, 20.0, 100.0])
def test_qubo_identity_holds_for_many_penalties(penalty: float) -> None:
    """The expansion is algebraic, so it must hold for every A >= 0."""
    rng = np.random.default_rng(11)
    C = rng.uniform(0, 10, size=(3, 3))
    problem = AssignmentProblem(C, penalty)
    model = build_qubo_from_arrays(C, penalty)
    for _ in range(50):
        x = rng.integers(0, 2, size=9).astype(np.int8)
        assert model.energy(x) == pytest.approx(problem.penalized_energy(x))


def test_penalty_too_small_makes_qubo_ground_state_infeasible() -> None:
    """With A=0.1 the unconstrained all-zero state beats the assignment."""
    problem = AssignmentProblem.example(0.1)
    model = build_qubo(problem)
    from src.ising import all_bitstrings

    X = all_bitstrings(9)
    energies = model.energy_many(X)
    ground = X[int(np.argmin(energies))]
    assert not problem.is_feasible(ground)
    assert np.count_nonzero(ground) == 0


def test_qubo_energy_rejects_bad_shapes() -> None:
    """Energy evaluators must fail loudly on wrong input dimensions."""
    model = build_qubo(AssignmentProblem.example(20.0))
    with pytest.raises(ValueError):
        model.energy(np.zeros(3))
    with pytest.raises(ValueError):
        model.energy_many(np.zeros((2, 3)))
