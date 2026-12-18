"""Definition and validation of the multi-robot task assignment problem.

The binary variable x[i, j] is 1 when robot i executes task j. The flattened
variable index is k = i * n + j. The original constrained objective is

    E(x) = sum_ij C[i,j] x[i,j]
           + A sum_i (sum_j x[i,j] - 1)^2
           + A sum_j (sum_i x[i,j] - 1)^2

where A is a non-negative penalty weight.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

EXAMPLE_COST_MATRIX: np.ndarray = np.array(
    [[3.0, 6.0, 8.0], [5.0, 2.0, 7.0], [6.0, 4.0, 1.0]], dtype=float
)


class ProblemValidationError(ValueError):
    """Raised when a cost matrix, penalty weight or solution vector is invalid."""


@dataclass(frozen=True)
class ConstraintReport:
    """Row/column occupancy of a candidate solution and its feasibility."""

    row_sums: np.ndarray
    column_sums: np.ndarray

    @property
    def feasible(self) -> bool:
        """True iff every robot and every task is used exactly once."""
        return bool(
            np.all(self.row_sums == 1) and np.all(self.column_sums == 1)
        )

    @property
    def row_violations(self) -> int:
        """Number of robots whose assignment count differs from one."""
        return int(np.count_nonzero(self.row_sums != 1))

    @property
    def column_violations(self) -> int:
        """Number of tasks whose assignment count differs from one."""
        return int(np.count_nonzero(self.column_sums != 1))

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary."""
        return {
            "feasible": self.feasible,
            "row_sums": self.row_sums.tolist(),
            "column_sums": self.column_sums.tolist(),
            "row_violations": self.row_violations,
            "column_violations": self.column_violations,
        }


@dataclass(frozen=True)
class AssignmentProblem:
    """A square assignment instance together with its penalty weight.

    Attributes:
        cost_matrix: shape (n, n), finite floating point costs.
        penalty: penalty weight A >= 0.
        name: instance label used in reports.
    """

    cost_matrix: np.ndarray
    penalty: float
    name: str = "instance"

    def __post_init__(self) -> None:
        # ---- Input validation (system boundary) --------------------------------
        # Everything downstream (QUBO, Ising, QAOA) assumes a finite square
        # float matrix and a non-negative scalar penalty. Validating once here
        # means the numeric kernels do not need defensive checks on every call.
        raw = self.cost_matrix
        try:
            matrix = np.asarray(raw, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ProblemValidationError(
                "cost_matrix must be a numeric 2-D square array"
            ) from exc
        if matrix.ndim != 2:
            raise ProblemValidationError(
                f"cost_matrix must be 2-D, got ndim={matrix.ndim}"
            )
        if matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
            raise ProblemValidationError(
                f"cost_matrix must be non-empty and square, got shape={matrix.shape}"
            )
        if not np.all(np.isfinite(matrix)):
            raise ProblemValidationError("cost_matrix contains NaN or infinity")

        try:
            penalty = float(self.penalty)
        except (TypeError, ValueError) as exc:
            raise ProblemValidationError("penalty must be a finite scalar") from exc
        if not np.isfinite(penalty):
            raise ProblemValidationError("penalty must be finite")
        # A = 0 is deliberately allowed: it represents the unconstrained QUBO
        # and is used by the penalty ablation experiment to show that the
        # ground state then becomes infeasible. Only A < 0 is rejected.
        if penalty < 0.0:
            raise ProblemValidationError(
                f"penalty must be non-negative, got {penalty}"
            )
        if not isinstance(self.name, str):
            raise ProblemValidationError("name must be a string")

        # The dataclass is frozen, so validated/normalised values are written
        # via object.__setattr__ rather than normal attribute assignment.
        object.__setattr__(self, "cost_matrix", matrix)
        object.__setattr__(self, "penalty", penalty)

    @classmethod
    def example(cls, penalty: float = 20.0) -> "AssignmentProblem":
        """Return the built-in 3x3 instance whose optimal cost is 6."""
        return cls(EXAMPLE_COST_MATRIX.copy(), penalty=penalty, name="example_3x3")

    @property
    def n(self) -> int:
        """Number of robots (and tasks)."""
        return int(self.cost_matrix.shape[0])

    @property
    def num_variables(self) -> int:
        """Number of binary variables, n squared."""
        return self.n * self.n

    def index(self, robot: int, task: int) -> int:
        """Map a (robot, task) pair to its flattened variable index."""
        return robot * self.n + task

    def validate_bitstring(self, x: np.ndarray) -> np.ndarray:
        """Validate a flattened binary vector and return it as int8."""
        arr = np.asarray(x)
        if arr.ndim != 1 or arr.size != self.num_variables:
            raise ProblemValidationError(
                f"x must be a 1-D vector of length {self.num_variables}, "
                f"got shape {arr.shape}"
            )
        try:
            arr = arr.astype(float)
        except (TypeError, ValueError) as exc:
            raise ProblemValidationError("x must be numeric") from exc
        if not np.all(np.isfinite(arr)) or not np.all((arr == 0) | (arr == 1)):
            raise ProblemValidationError("x must contain only binary values 0/1")
        return arr.astype(np.int8)

    def to_matrix(self, x: np.ndarray) -> np.ndarray:
        """Reshape a flattened binary vector into an (n, n) assignment matrix."""
        return self.validate_bitstring(x).reshape(self.n, self.n)

    def from_matrix(self, assignment: np.ndarray) -> np.ndarray:
        """Flatten an (n, n) assignment matrix into a binary vector."""
        arr = np.asarray(assignment)
        if arr.shape != (self.n, self.n):
            raise ProblemValidationError(
                f"assignment must have shape {(self.n, self.n)}, got {arr.shape}"
            )
        return self.validate_bitstring(arr.reshape(-1))

    def constraint_report(self, x: np.ndarray) -> ConstraintReport:
        """Compute per-robot and per-task assignment counts."""
        matrix = self.to_matrix(x)
        return ConstraintReport(
            row_sums=matrix.sum(axis=1).astype(int),
            column_sums=matrix.sum(axis=0).astype(int),
        )

    def is_feasible(self, x: np.ndarray) -> bool:
        """True iff x satisfies all one-to-one assignment constraints."""
        return self.constraint_report(x).feasible

    def linear_cost(self, x: np.ndarray) -> float:
        """Return sum_ij C[i,j] x[i,j]; defined for any binary vector."""
        x = self.validate_bitstring(x)
        return float(self.cost_matrix.reshape(-1) @ x)

    def penalized_energy(self, x: np.ndarray) -> float:
        """Evaluate the original square-penalty objective E(x) directly.

        This is the ground truth used to validate the QUBO and Ising energies.
        It intentionally does NOT reuse the QUBO matrix: an error in the
        algebraic expansion must be detectable by comparing the two.
        """
        matrix = self.to_matrix(x)
        rows = matrix.sum(axis=1)
        columns = matrix.sum(axis=0)
        # (row_sum - 1)^2 and (column_sum - 1)^2 are zero iff the state is a
        # permutation matrix; any violation costs at least A per squared term.
        return float(
            np.sum(self.cost_matrix * matrix)
            + self.penalty * np.sum((rows - 1.0) ** 2)
            + self.penalty * np.sum((columns - 1.0) ** 2)
        )

    def assignment_table(self, x: np.ndarray) -> list[dict[str, Any]]:
        """Convert a solution into readable (robot, task, cost) records."""
        matrix = self.to_matrix(x)
        return [
            {
                "robot": int(i),
                "task": int(j),
                "cost": float(self.cost_matrix[i, j]),
            }
            for i, j in zip(*np.nonzero(matrix))
        ]

    def format_assignment(self, x: np.ndarray) -> str:
        """Return a compact assignment string."""
        rows = self.assignment_table(x)
        if not rows:
            return "(no assigned tasks)"
        return " | ".join(
            f"R{r['robot']}->T{r['task']} (cost={r['cost']:g})" for r in rows
        )
