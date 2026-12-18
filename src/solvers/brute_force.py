"""Exhaustive search over all 2^(n*n) binary states (small instances only)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ..ising import all_bitstrings
from ..problem import AssignmentProblem
from ..qubo import build_qubo
from .base import BaseSolver, SolverLimitError, SolverResult


class BruteForceSolver(BaseSolver):
    """Enumerates the full QUBO spectrum and the exact optimal assignment."""

    name = "brute_force"

    def solve(
        self,
        cost_matrix: Any,
        penalty: float,
        seed: int = 0,
        max_variables: int = 16,
        **kwargs: Any,
    ) -> SolverResult:
        """Return the minimum-cost feasible assignment and QUBO ground state info."""
        del seed
        start = time.perf_counter()
        problem = self._problem(cost_matrix, penalty)
        N = problem.num_variables
        if N > max_variables:
            raise SolverLimitError(
                f"brute_force refuses {N} variables (limit {max_variables}, "
                f"would enumerate {1 << N} states)"
            )
        qubo = build_qubo(problem)
        # Integer i encodes basis state x with x[k] = (i >> k) & 1, i.e. qubit
        # k / variable k in the least-significant bit k. This matches Qiskit's
        # statevector amplitude ordering and all_bitstrings().
        X = all_bitstrings(N, max_states=1 << max_variables)
        energies = qubo.energy_many(X)

        # A permutation matrix is exactly a state whose every row AND every
        # column sums to 1. Filtering the full spectrum gives the exact
        # assignment optimum without a separate permutation loop.
        matrix = X.reshape(-1, problem.n, problem.n)
        feasible_mask = np.all(matrix.sum(axis=2) == 1, axis=1) & np.all(
            matrix.sum(axis=1) == 1, axis=1
        )
        feasible_indices = np.nonzero(feasible_mask)[0]
        if feasible_indices.size == 0:
            raise RuntimeError("internal error: no permutation states found")

        feasible_costs = X[feasible_indices] @ problem.cost_matrix.reshape(-1)
        best_idx = int(feasible_indices[int(np.argmin(feasible_costs))])
        # Keep `bitstring` flattened (uniform with the other solvers) but expose
        # `assignment` as the (n, n) matrix.
        x = X[best_idx].copy()
        assignment = problem.to_matrix(x)
        global_min_idx = int(np.argmin(energies))

        return SolverResult(
            solver_name=self.name,
            assignment=assignment,
            feasible=True,
            objective_cost=problem.linear_cost(x),
            energy=qubo.energy(x),
            runtime_seconds=time.perf_counter() - start,
            bitstring=x,
            metadata={
                "num_states": int(X.shape[0]),
                "num_feasible_states": int(feasible_indices.size),
                "global_min_qubo_energy": float(energies[global_min_idx]),
                "global_min_bitstring": X[global_min_idx].tolist(),
                "global_min_is_feasible": bool(feasible_mask[global_min_idx]),
                "qubo_energy_gap": float(
                    qubo.energy(x) - energies[global_min_idx]
                ),
                "max_variables": int(max_variables),
                "penalty": problem.penalty,
            },
        )
