"""Unified solver interface and result container."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

from ..problem import AssignmentProblem


class SolverLimitError(RuntimeError):
    """Raised when a solver is asked to exceed a configured resource limit."""


@dataclass
class SolverResult:
    """Result returned by every solver.

    ``assignment`` and ``objective_cost`` are None when the solver did not
    obtain a feasible solution; such a result is never silently repaired.
    ``energy`` always refers to the reported bitstring (feasible or not).
    """

    solver_name: str
    assignment: np.ndarray | None
    feasible: bool
    objective_cost: float | None
    energy: float
    runtime_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)
    bitstring: np.ndarray | None = None

    def __post_init__(self) -> None:
        # Enforce the contract at construction time so every experiment row can
        # trust these invariants without re-validating each result.
        if not isinstance(self.solver_name, str) or not self.solver_name:
            raise ValueError("solver_name must be a non-empty string")
        if not isinstance(self.feasible, bool):
            raise ValueError("feasible must be a bool")
        if self.runtime_seconds < 0:
            raise ValueError("runtime_seconds must be non-negative")
        # A feasible result MUST carry a solution; an infeasible result MUST
        # NOT carry a linear cost. This is what makes "no constraint repair"
        # mechanically checkable rather than just a promise in the docs.
        if self.feasible and (self.assignment is None or self.objective_cost is None):
            raise ValueError("a feasible result must carry an assignment and cost")
        if not self.feasible and self.objective_cost is not None:
            raise ValueError("an infeasible result must not carry a linear cost")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary of this result."""
        return {
            "solver_name": self.solver_name,
            "assignment": None if self.assignment is None else self.assignment.tolist(),
            "feasible": self.feasible,
            "objective_cost": self.objective_cost,
            "energy": self.energy,
            "runtime_seconds": self.runtime_seconds,
            "bitstring": None if self.bitstring is None else self.bitstring.tolist(),
            "metadata": self.metadata,
        }


class BaseSolver(ABC):
    """Abstract base class for all solvers."""

    name: ClassVar[str] = "base"

    def _problem(self, cost_matrix: Any, penalty: float) -> AssignmentProblem:
        """Build and validate the problem instance."""
        return AssignmentProblem(cost_matrix, penalty)

    @abstractmethod
    def solve(
        self,
        cost_matrix: Any,
        penalty: float,
        seed: int = 0,
        **kwargs: Any,
    ) -> SolverResult:
        """Solve one instance and return a SolverResult."""
        raise NotImplementedError
