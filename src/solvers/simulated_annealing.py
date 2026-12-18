"""Classical simulated annealing on the QUBO energy landscape.

This is a classical stochastic search, not a quantum algorithm. The reported
assignment is the lowest-energy state visited; no constraint repair is applied.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ..qubo import build_qubo
from .base import BaseSolver, SolverResult


class SimulatedAnnealingSolver(BaseSolver):
    """Single-bit-flip Metropolis search with a geometric cooling schedule."""

    name = "simulated_annealing"

    def solve(
        self,
        cost_matrix: Any,
        penalty: float,
        seed: int = 0,
        num_iterations: int = 5000,
        restarts: int = 1,
        initial_temperature: float | None = None,
        final_temperature: float | None = None,
        **kwargs: Any,
    ) -> SolverResult:
        """Minimise the QUBO energy and report the best state actually visited."""
        if num_iterations < 1 or restarts < 1:
            raise ValueError("num_iterations and restarts must be positive")
        start = time.perf_counter()
        problem = self._problem(cost_matrix, penalty)
        qubo = build_qubo(problem)
        Q = qubo.Q
        N = problem.num_variables
        # Temperature defaults are derived from the largest QUBO coefficient so
        # that a proposed flip has a comparable acceptance scale for A=0.1 and
        # A=100. Cooling is geometric: T(step) = t0 * (tf/t0)^(step/(steps-1)).
        t0 = float(initial_temperature) if initial_temperature is not None else 2.0 * float(np.max(np.abs(Q)))
        tf = float(final_temperature) if final_temperature is not None else max(1e-6, t0 / 1000.0)
        if t0 <= 0 or tf <= 0 or tf > t0:
            raise ValueError("temperatures must satisfy 0 < tf <= t0")

        best_x: np.ndarray | None = None
        best_energy = float("inf")
        best_feasible_cost: float | None = None
        feasible_visits = 0
        total_steps = 0
        energy_history: list[float] = []
        history_stride = max(1, (num_iterations * restarts) // 200)

        for restart in range(restarts):
            rng = np.random.default_rng(int(seed) + 1000003 * restart)
            x = rng.integers(0, 2, size=N).astype(np.int8)
            # Maintain qx = Q @ x. When x changes by d*e_k, qx changes by
            # d*Q[:,k]. This makes each Metropolis proposal O(N) instead of
            # recomputing the O(N^2) quadratic form from scratch.
            qx = Q @ x.astype(float)
            energy = float(x.astype(float) @ qx + qubo.offset)
            log_ratio = np.log(tf / t0) / max(1, num_iterations - 1)
            for step in range(num_iterations):
                temperature = t0 * np.exp(log_ratio * step)
                k = int(rng.integers(0, N))
                d = 1.0 - 2.0 * float(x[k])
                # Exact energy change for x' = x + d*e_k (Q symmetric):
                #   (x+d e)^T Q (x+d e) - x^T Q x = 2 d (Q x)_k + d^2 Q_kk
                # and d^2 = 1 for a binary flip.
                delta = 2.0 * d * qx[k] + Q[k, k]
                if delta <= 0.0 or rng.random() < np.exp(-delta / temperature):
                    x[k] = np.int8(x[k] + int(d))
                    qx = qx + d * Q[:, k]
                    energy += delta
                if energy < best_energy - 1e-12:
                    best_energy = energy
                    best_x = x.copy()
                if problem.is_feasible(x):
                    feasible_visits += 1
                    cost = problem.linear_cost(x)
                    if best_feasible_cost is None or cost < best_feasible_cost:
                        best_feasible_cost = cost
                total_steps += 1
                if total_steps % history_stride == 0:
                    energy_history.append(float(best_energy))

        assert best_x is not None
        # Recompute the energy from scratch: the incremental update above is an
        # optimisation and must never be trusted without this cross-check.
        recomputed = qubo.energy(best_x)
        feasible = problem.is_feasible(best_x)
        # No repair: if the lowest-energy state is infeasible we report that
        # honestly instead of forcing a permutation on the caller.
        assignment = problem.to_matrix(best_x) if feasible else None
        return SolverResult(
            solver_name=self.name,
            assignment=assignment,
            feasible=feasible,
            objective_cost=problem.linear_cost(best_x) if feasible else None,
            energy=recomputed,
            runtime_seconds=time.perf_counter() - start,
            bitstring=best_x.copy(),
            metadata={
                "num_iterations": int(num_iterations),
                "restarts": int(restarts),
                "total_steps": int(total_steps),
                "initial_temperature": t0,
                "final_temperature": tf,
                "best_energy": float(best_energy),
                "incremental_energy_error": abs(float(best_energy) - recomputed),
                "best_feasible_cost_seen": best_feasible_cost,
                "feasible_visit_ratio": feasible_visits / total_steps,
                "energy_history": energy_history,
                "seed": int(seed),
                "penalty": problem.penalty,
            },
        )
