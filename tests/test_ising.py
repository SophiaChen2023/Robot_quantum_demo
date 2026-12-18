"""Tests for the QUBO -> Ising transformation and the spin/bit conventions."""

from __future__ import annotations

import numpy as np
import pytest

from src.ising import (
    IsingModel,
    all_bitstrings,
    bits_to_spins,
    energy_spectrum,
    qubo_to_ising,
    spins_to_bits,
)
from src.problem import AssignmentProblem
from src.qubo import build_qubo


def test_ising_formula_for_hand_computable_two_variable_case() -> None:
    """Verify h, J and cI against a manually expanded 2-variable QUBO."""
    from types import SimpleNamespace

    Q = np.array([[4.0, 3.0], [3.0, -2.0]])
    # A minimal QUBO-like object: only Q, offset and num_variables are needed
    # by qubo_to_ising, so no fake robot dimension has to be invented here.
    qubo = SimpleNamespace(Q=Q, offset=7.0, num_variables=2)
    model = qubo_to_ising(qubo)
    # cI = c + 0.5*(4-2) + 0.5*3 = 9.5
    assert model.offset == pytest.approx(9.5)
    assert model.h[0] == pytest.approx(-0.5 * (4.0 + 3.0))
    assert model.h[1] == pytest.approx(-0.5 * (-2.0 + 3.0))
    assert model.J[0, 1] == pytest.approx(1.5)
    for x in all_bitstrings(2):
        assert model.energy_from_bits(x) == pytest.approx(float(x @ Q @ x) + 7.0)


def test_spin_bit_convention_matches_specification() -> None:
    """x = (1 - s)/2 means s=+1 -> x=0 and s=-1 -> x=1."""
    x = np.array([0, 1, 0, 1], dtype=np.int8)
    s = bits_to_spins(x)
    assert np.array_equal(s, np.array([1.0, -1.0, 1.0, -1.0]))
    assert np.array_equal(spins_to_bits(s), x)


def test_qubo_ising_original_energies_match_all_512_states() -> None:
    """Core acceptance test: three energy formulations agree on all states."""
    problem = AssignmentProblem.example(20.0)
    qubo = build_qubo(problem)
    ising = qubo_to_ising(qubo)
    assert isinstance(ising, IsingModel)
    X = all_bitstrings(9)
    assert X.shape[0] == 512

    original = np.array([problem.penalized_energy(x) for x in X])
    qubo_energies = qubo.energy_many(X)
    ising_energies = ising.energy_many_spins(bits_to_spins(X))
    # energy_spectrum() indexes basis states by integer (qubit k in bit k);
    # comparing it with the explicit batch evaluation also checks that the
    # little-endian convention used by QAOA matches the Ising formulas.
    spectrum = energy_spectrum(ising)

    assert np.allclose(qubo_energies, original, atol=1e-12)
    assert np.allclose(ising_energies, original, atol=1e-12)
    assert np.allclose(spectrum, original, atol=1e-12)
    assert np.max(np.abs(ising_energies - qubo_energies)) < 1e-10


def test_ising_identity_for_multiple_penalties_and_matrices() -> None:
    """The conversion is algebraic; validate it on random non-symmetric-cost instances."""
    rng = np.random.default_rng(2024)
    for A in [0.0, 0.1, 1.0, 5.0, 20.0, 100.0]:
        C = rng.uniform(0, 30, size=(3, 3))
        problem = AssignmentProblem(C, A)
        qubo = build_qubo(problem)
        ising = qubo_to_ising(qubo)
        X = all_bitstrings(9)[::7]
        assert np.allclose(
            ising.energy_many_spins(bits_to_spins(X)),
            qubo.energy_many(X),
            atol=1e-9,
        )


def test_ising_model_rejects_invalid_shapes() -> None:
    """Constructor guards must catch non-symmetric J and bad shapes."""
    with pytest.raises(ValueError):
        IsingModel(h=np.zeros(2), J=np.zeros((2, 2)), offset=0.0, num_variables=3)
    with pytest.raises(ValueError):
        IsingModel(
            h=np.zeros(2),
            J=np.array([[0.0, 1.0], [0.0, 0.0]]),
            offset=0.0,
            num_variables=2,
        )
