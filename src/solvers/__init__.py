"""Solver registry and the project-level ``solve`` convenience function.

Importing this package registers all four solvers. ``solve`` is the single
entry point used by the experiment scripts: it dispatches by solver name and
always returns a :class:`~src.solvers.base.SolverResult`.
"""

from __future__ import annotations

from typing import Any

from .base import BaseSolver, SolverLimitError, SolverResult
from .brute_force import BruteForceSolver
from .hungarian import HungarianSolver
from .qaoa import (
    QAOASolver,
    build_qaoa_circuit,
    circuit_metrics,
    cost_energy_vector,
    decode_bitstring,
    normalized_coefficients,
    sample_counts,
)
from .simulated_annealing import SimulatedAnnealingSolver

# Registry of solver names -> solver classes. The experiment layer iterates
# over this mapping so that adding a solver never requires editing the CLI.
SOLVERS: dict[str, type[BaseSolver]] = {
    BruteForceSolver.name: BruteForceSolver,
    HungarianSolver.name: HungarianSolver,
    SimulatedAnnealingSolver.name: SimulatedAnnealingSolver,
    QAOASolver.name: QAOASolver,
}


def get_solver(name: str) -> BaseSolver:
    """Instantiate a solver by its registry name."""
    try:
        return SOLVERS[name]()
    except KeyError as exc:
        raise ValueError(
            f"unknown solver {name!r}; available: {sorted(SOLVERS)}"
        ) from exc


def solve(
    cost_matrix: Any,
    penalty: float,
    seed: int = 0,
    solver: str = "hungarian",
    **kwargs: Any,
) -> SolverResult:
    """Solve an instance with the named solver and return its result."""
    return get_solver(solver).solve(cost_matrix, penalty, seed=seed, **kwargs)


__all__ = [
    "BaseSolver",
    "SolverLimitError",
    "SolverResult",
    "SOLVERS",
    "get_solver",
    "solve",
    "BruteForceSolver",
    "HungarianSolver",
    "SimulatedAnnealingSolver",
    "QAOASolver",
    "build_qaoa_circuit",
    "circuit_metrics",
    "cost_energy_vector",
    "decode_bitstring",
    "normalized_coefficients",
    "sample_counts",
]
