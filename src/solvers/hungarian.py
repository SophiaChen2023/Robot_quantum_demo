"""Classical optimal baseline via scipy.optimize.linear_sum_assignment."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..qubo import build_qubo
from .base import BaseSolver, SolverResult


class HungarianSolver(BaseSolver):
    """Hungarian (Jonker-Volgenant) algorithm for the linear assignment problem."""

    name = "hungarian"

    def solve(
        self,
        cost_matrix: Any,
        penalty: float,
        seed: int = 0,
        **kwargs: Any,
    ) -> SolverResult:
        """Return the exact minimum-cost one-to-one assignment."""
        del seed
        start = time.perf_counter()
        problem = self._problem(cost_matrix, penalty)
        rows, columns = linear_sum_assignment(problem.cost_matrix)
        assignment = np.zeros((problem.n, problem.n), dtype=np.int8)
        assignment[rows, columns] = 1
        x = assignment.reshape(-1).copy()
        # For a feasible state all penalty terms vanish, so its QUBO energy is
        # exactly the linear assignment cost. Reporting the QUBO energy here
        # lets the experiment layer compare solvers on one common energy scale.
        return SolverResult(
            solver_name=self.name,
            assignment=assignment,
            feasible=True,
            objective_cost=problem.linear_cost(x),
            energy=build_qubo(problem).energy(x),
            runtime_seconds=time.perf_counter() - start,
            bitstring=x,
            metadata={
                "algorithm": "scipy.optimize.linear_sum_assignment",
                "row_ind": rows.tolist(),
                "col_ind": columns.tolist(),
                "penalty": problem.penalty,
            },
        )
