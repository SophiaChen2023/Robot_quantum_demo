"""Tests for the classical solvers and the shared SolverResult contract."""

from __future__ import annotations

import numpy as np
import pytest

from src.problem import AssignmentProblem
from src.qubo import build_qubo
from src.solvers import SOLVERS, solve
from src.solvers.base import SolverLimitError, SolverResult


def test_hungarian_matches_brute_force_on_small_instances() -> None:
    """The Hungarian baseline must reproduce exhaustive optimum for n=2..4."""
    rng = np.random.default_rng(31415)
    for n in (2, 3, 4):
        for _ in range(5):
            C = rng.integers(1, 20, size=(n, n)).astype(float)
            exact = solve(C, 20.0, solver="brute_force")
            hungarian = solve(C, 20.0, solver="hungarian")
            assert hungarian.objective_cost == pytest.approx(exact.objective_cost)
            assert hungarian.feasible and exact.feasible


def test_brute_force_reports_qubo_ground_state_diagnostics() -> None:
    """Brute force exposes whether the QUBO ground state is actually feasible."""
    strong = solve(AssignmentProblem.example(20.0).cost_matrix, 20.0, solver="brute_force")
    assert strong.metadata["global_min_is_feasible"] is True
    assert strong.metadata["qubo_energy_gap"] == pytest.approx(0.0)
    assert strong.metadata["num_states"] == 512
    assert strong.metadata["num_feasible_states"] == 6

    weak = solve(AssignmentProblem.example(0.1).cost_matrix, 0.1, solver="brute_force")
    assert weak.objective_cost == pytest.approx(6.0)  # exact assignment optimum
    assert weak.metadata["global_min_is_feasible"] is False
    assert weak.metadata["qubo_energy_gap"] > 0.0


def test_brute_force_respects_variable_limit() -> None:
    """Exponential enumeration must refuse to explode on large instances."""
    C = np.arange(25, dtype=float).reshape(5, 5)
    with pytest.raises(SolverLimitError):
        solve(C, 20.0, solver="brute_force", max_variables=16)


def test_simulated_annealing_is_reproducible() -> None:
    """The same seed must produce the same trajectory and final state."""
    C = AssignmentProblem.example(20.0).cost_matrix
    a = solve(C, 20.0, seed=99, solver="simulated_annealing", num_iterations=1500)
    b = solve(C, 20.0, seed=99, solver="simulated_annealing", num_iterations=1500)
    assert np.array_equal(a.bitstring, b.bitstring)
    assert a.energy == pytest.approx(b.energy)
    assert a.metadata["incremental_energy_error"] < 1e-9


def test_simulated_annealing_reports_no_feasible_state_without_repair() -> None:
    """With a tiny penalty the lowest-energy state is infeasible and reported honestly."""
    C = AssignmentProblem.example(0.1).cost_matrix
    result = solve(C, 0.1, seed=3, solver="simulated_annealing", num_iterations=2000)
    assert not result.feasible
    assert result.assignment is None
    assert result.objective_cost is None


@pytest.mark.parametrize("name", sorted(SOLVERS))
def test_all_solvers_follow_unified_interface(name: str) -> None:
    """Every solver returns a self-consistent SolverResult on the demo instance."""
    C = AssignmentProblem.example(20.0).cost_matrix
    problem = AssignmentProblem(C, 20.0)
    qubo = build_qubo(problem)
    kwargs: dict[str, object] = {}
    if name == "simulated_annealing":
        kwargs = {"num_iterations": 2000}
    if name == "qaoa":
        kwargs = {"p": 1, "shots": 256, "maxiter": 12}
    result = solve(C, 20.0, seed=7, solver=name, **kwargs)

    assert isinstance(result, SolverResult)
    assert result.solver_name == name
    assert isinstance(result.metadata, dict)
    assert result.runtime_seconds >= 0.0
    assert result.bitstring is not None and result.bitstring.shape == (9,)
    assert set(np.unique(result.bitstring)).issubset({0, 1})
    assert result.energy == pytest.approx(qubo.energy(result.bitstring))
    assert result.feasible == problem.is_feasible(result.bitstring)
    if result.feasible:
        assert result.assignment is not None
        assert result.assignment.shape == (3, 3)
        assert result.objective_cost == pytest.approx(problem.linear_cost(result.bitstring))
    else:
        assert result.assignment is None
        assert result.objective_cost is None


def test_unknown_solver_is_rejected() -> None:
    """The registry must fail clearly on an unknown solver name."""
    with pytest.raises(ValueError, match="unknown solver"):
        solve(np.eye(2), 20.0, solver="does_not_exist")
