"""QUBO construction with an explicitly symmetric Q matrix.

Convention (important): E(x) = x^T Q x + const, with Q symmetric. A diagonal
entry Q[k,k] stores its linear coefficient once, while an off-diagonal entry
Q[k,l] (k != l) contributes TWICE through x^T Q x. Therefore a cross term
2*A*x[k]*x[l] in the expanded objective is stored as Q[k,l] = A, not 2*A.

Expanding the square penalties gives, with N = n*n variables,

    E(x) = 2*A*n + sum_k (C[k] - 2*A) x[k]
           + 2*A * sum_{k<l, same row or same column} x[k] x[l]

so Q[k,k] = C[k] - 2*A, Q[k,l] = A for conflicting pairs, and const = 2*A*n.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .problem import AssignmentProblem


@dataclass(frozen=True)
class QUBOModel:
    """Symmetric QUBO model E(x) = x^T Q x + offset.

    Attributes:
        Q: symmetric (N, N) matrix of floats.
        offset: constant energy bias c.
        penalty: penalty weight A used to build this model.
        n: number of robots/tasks.
    """

    Q: np.ndarray
    offset: float
    penalty: float
    n: int

    @property
    def num_variables(self) -> int:
        """Number of binary variables N = n*n."""
        return int(self.Q.shape[0])

    @property
    def is_symmetric(self) -> bool:
        """True iff Q equals its transpose."""
        return bool(np.allclose(self.Q, self.Q.T))

    def energy(self, x: np.ndarray) -> float:
        """Evaluate x^T Q x + offset for one binary vector."""
        v = np.asarray(x, dtype=float).reshape(-1)
        if v.size != self.num_variables:
            raise ValueError(f"x must have length {self.num_variables}")
        return float(v @ self.Q @ v + self.offset)

    def energy_many(self, X: np.ndarray) -> np.ndarray:
        """Evaluate energies for a batch of binary vectors of shape (m, N)."""
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != self.num_variables:
            raise ValueError(f"X must have shape (m, {self.num_variables})")
        return np.einsum("ij,jk,ik->i", arr, self.Q, arr) + self.offset

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable description of the model."""
        return {
            "Q": self.Q.tolist(),
            "offset": self.offset,
            "penalty": self.penalty,
            "n": self.n,
            "num_variables": self.num_variables,
            "symmetric": self.is_symmetric,
        }


def build_qubo(problem: AssignmentProblem) -> QUBOModel:
    """Build the symmetric QUBO matrix and constant offset for an instance."""
    n = problem.n
    A = problem.penalty
    N = problem.num_variables
    Q = np.zeros((N, N), dtype=float)

    # Linear part of (1): E = 2An + sum_k (C[k] - 2A) x[k] + ...
    # The -2A comes from -2A*x[k] contributed by each of the two families of
    # square penalties (row family and column family).
    for i in range(n):
        for j in range(n):
            k = problem.index(i, j)
            Q[k, k] = problem.cost_matrix[i, j] - 2.0 * A

    # Row conflicts: two tasks assigned to the SAME robot. The expanded cross
    # coefficient is 2A, but x^T Q x counts Q[k,l] twice, so we store A.
    for i in range(n):
        for j in range(n):
            for j2 in range(j + 1, n):
                k, l = problem.index(i, j), problem.index(i, j2)
                Q[k, l] = A
                Q[l, k] = A

    # Column conflicts: two robots assigned to the SAME task. For n >= 2 a
    # pair cannot share both a row and a column, so no entry is overwritten.
    for j in range(n):
        for i in range(n):
            for i2 in range(i + 1, n):
                k, l = problem.index(i, j), problem.index(i2, j)
                Q[k, l] = A
                Q[l, k] = A

    # The constant 2An = n (from row penalties) + n (from column penalties).
    model = QUBOModel(Q=Q, offset=2.0 * A * n, penalty=A, n=n)
    if not model.is_symmetric:
        raise AssertionError("internal error: QUBO matrix is not symmetric")
    return model


def build_qubo_from_arrays(cost_matrix: Any, penalty: float) -> QUBOModel:
    """Convenience wrapper that builds an AssignmentProblem first."""
    return build_qubo(AssignmentProblem(cost_matrix, penalty))
