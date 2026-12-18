"""QUBO to Ising conversion for x[k] = (1 - s[k]) / 2, s[k] in {-1, +1}.

The resulting Hamiltonian is

    H = cI + sum_k h[k] Z[k] + sum_{k<l} J[k,l] Z[k] Z[l]

where Z acts on computational basis states with eigenvalue s = +1 for |0>
and s = -1 for |1>. With the symmetric QUBO convention,

    cI = c + 1/2 sum_k Q[k,k] + 1/2 sum_{k<l} Q[k,l]
    h[k] = -1/2 (Q[k,k] + sum_{l != k} Q[k,l])
    J[k,l] = 1/2 Q[k,l]

J is stored as a symmetric matrix with a zero diagonal, and the energy is
evaluated with the strictly upper triangular part so that each k<l pair is
counted exactly once.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .problem import ProblemValidationError
from .qubo import QUBOModel


@dataclass(frozen=True)
class IsingModel:
    """Ising Hamiltonian coefficients for a QUBO model."""

    h: np.ndarray
    J: np.ndarray
    offset: float
    num_variables: int

    def __post_init__(self) -> None:
        if self.h.shape != (self.num_variables,):
            raise ProblemValidationError("h has an invalid shape")
        if self.J.shape != (self.num_variables, self.num_variables):
            raise ProblemValidationError("J has an invalid shape")
        if not np.allclose(self.J, self.J.T):
            raise ProblemValidationError("J must be symmetric")
        if not np.allclose(np.diag(self.J), 0.0):
            raise ProblemValidationError("J diagonal must be zero")

    @property
    def upper_J(self) -> np.ndarray:
        """Strictly upper triangular part of J (one term per pair)."""
        return np.triu(self.J, k=1)

    def energy_from_spins(self, s: np.ndarray) -> float:
        """Evaluate cI + h.s + sum_{k<l} J[k,l] s[k] s[l]."""
        v = np.asarray(s, dtype=float).reshape(-1)
        if v.size != self.num_variables:
            raise ValueError(f"s must have length {self.num_variables}")
        return float(self.offset + self.h @ v + v @ self.upper_J @ v)

    def energy_many_spins(self, S: np.ndarray) -> np.ndarray:
        """Vectorised energy evaluation for a batch of spin vectors."""
        arr = np.asarray(S, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != self.num_variables:
            raise ValueError(f"S must have shape (m, {self.num_variables})")
        U = self.upper_J
        return self.offset + arr @ self.h + np.einsum("ij,jk,ik->i", arr, U, arr)

    def energy_from_bits(self, x: np.ndarray) -> float:
        """Evaluate the Ising energy of a QUBO bit vector x."""
        return self.energy_from_spins(bits_to_spins(x))

    def coefficient_scale(self) -> float:
        """Largest absolute non-constant coefficient, used to normalise QAOA."""
        scale = max(float(np.max(np.abs(self.h))), float(np.max(np.abs(self.J))))
        return scale if scale > 0.0 else 1.0

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable description of the Hamiltonian."""
        return {
            "h": self.h.tolist(),
            "J": self.J.tolist(),
            "offset": float(self.offset),
            "num_variables": self.num_variables,
            "coefficient_scale": self.coefficient_scale(),
        }


def qubo_to_ising(qubo: QUBOModel) -> IsingModel:
    """Convert a symmetric QUBO model into Ising coefficients."""
    Q = qubo.Q
    diagonal = np.diag(Q)
    # Off-diagonal part only; keeping Q symmetric makes the transformation
    # formulas below valid without any extra case distinctions.
    off = Q - np.diag(diagonal)

    # h[k] = -1/2 (Q[k,k] + sum_{l!=k} Q[k,l]).
    # The minus sign is a consequence of the SPECIFIED substitution
    # x = (1 - s)/2 (the opposite of the common x = (1 + s)/2 convention).
    h = -0.5 * (diagonal + off.sum(axis=1))
    # J[k,l] = Q[k,l]/2 for k<l; stored symmetrically, used via triu(J, 1).
    J = 0.5 * off
    # cI = c + 1/2 sum_k Q[k,k] + 1/2 sum_{k<l} Q[k,l].
    # np.triu(off, 1) selects each unordered pair exactly once.
    cI = float(qubo.offset + 0.5 * diagonal.sum() + 0.5 * np.triu(off, k=1).sum())
    return IsingModel(h=h, J=J, offset=cI, num_variables=qubo.num_variables)


def bits_to_spins(x: np.ndarray) -> np.ndarray:
    """Convert binary x in {0,1} to spins s = 1 - 2x in {+1,-1}."""
    arr = np.asarray(x, dtype=float)
    return 1.0 - 2.0 * arr


def spins_to_bits(s: np.ndarray) -> np.ndarray:
    """Convert spins s in {+1,-1} back to binary x = (1 - s) / 2."""
    arr = np.asarray(s, dtype=float)
    return ((1.0 - arr) / 2.0).astype(np.int8)


def all_bitstrings(num_variables: int, max_states: int = 1 << 20) -> np.ndarray:
    """Enumerate every binary vector of length num_variables.

    Index k of a row corresponds to Qiskit qubit k (the least significant
    bit of the computational basis integer).
    """
    if num_variables < 1:
        raise ProblemValidationError("num_variables must be positive")
    if (1 << num_variables) > max_states:
        raise ProblemValidationError(
            f"enumeration of {num_variables} variables exceeds max_states={max_states}"
        )
    states = np.arange(1 << num_variables, dtype=np.int64)
    return ((states[:, None] >> np.arange(num_variables)) & 1).astype(np.int8)


def energy_spectrum(model: IsingModel) -> np.ndarray:
    """Return the Ising energy of every computational basis state.

    Entry i is H(s) for the basis state whose integer index is i, with qubit k
    encoded in bit k (little endian), matching Qiskit's statevector ordering.
    """
    X = all_bitstrings(model.num_variables)
    return model.energy_many_spins(bits_to_spins(X))
