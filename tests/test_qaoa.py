"""Tests for QAOA circuit construction, bit ordering and reproducibility."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from src.ising import all_bitstrings, qubo_to_ising
from src.problem import AssignmentProblem
from src.qubo import build_qubo
from src.solvers import (
    build_qaoa_circuit,
    circuit_metrics,
    cost_energy_vector,
    decode_bitstring,
    normalized_coefficients,
    sample_counts,
    solve,
)
from src.solvers.base import SolverLimitError


def _coefficients() -> tuple[np.ndarray, np.ndarray, float]:
    """Return the normalised Ising coefficients of the built-in 3x3 instance."""
    problem = AssignmentProblem.example(20.0)
    return normalized_coefficients(qubo_to_ising(build_qubo(problem)))


def test_qaoa_circuit_qubit_and_gate_counts() -> None:
    """9 variables -> 9 qubits; 18 ZZ pairs -> 18 two-qubit gates per layer."""
    h, J, _ = _coefficients()
    for p in (1, 2):
        circuit = build_qaoa_circuit(h, J, [0.3] * p, [0.2] * p)
        assert isinstance(circuit, QuantumCircuit)
        assert circuit.num_qubits == 9
        metrics = circuit_metrics(circuit)
        assert metrics["num_qubits"] == 9
        assert metrics["two_qubit_gate_count"] == 18 * p
        assert metrics["gate_counts"].get("rzz") == 18 * p
        assert metrics["circuit_depth"] > 0
        assert "measure" not in metrics["gate_counts"]


def test_decode_bitstring_maps_qubit_k_to_variable_k() -> None:
    """Qiskit prints big-endian keys; the rightmost character is qubit 0."""
    assert np.array_equal(decode_bitstring("000000001", 9), np.array([1, 0, 0, 0, 0, 0, 0, 0, 0]))
    assert np.array_equal(decode_bitstring("100000000", 9), np.array([0, 0, 0, 0, 0, 0, 0, 0, 1]))
    assert np.array_equal(decode_bitstring("101", 3), np.array([1, 0, 1]))
    with pytest.raises(ValueError):
        decode_bitstring("01", 9)


def test_real_sampling_decodes_to_prepared_basis_state() -> None:
    """End-to-end check: prepare |1> on qubits {0,3,8} and decode every shot."""
    circuit = QuantumCircuit(9)
    for qubit in (0, 3, 8):
        circuit.x(qubit)
    circuit.measure_all()
    counts = sample_counts(circuit, shots=128, seed=2024)
    assert sum(counts.values()) == 128
    expected = np.zeros(9, dtype=np.int8)
    expected[[0, 3, 8]] = 1
    for key in counts:
        assert np.array_equal(decode_bitstring(key, 9), expected)


def test_statevector_ordering_matches_ising_energy_vector() -> None:
    """Bit ordering used by the QAOA expectation must match decoded samples.

    We evaluate the same final state twice: once with the precomputed Ising
    energy vector (integer index i -> qubit k in bit k), and once by decoding
    each basis index into x and evaluating the QUBO energy. They must agree.
    """
    problem = AssignmentProblem.example(20.0)
    qubo = build_qubo(problem)
    ising = qubo_to_ising(qubo)
    h, J, scale = normalized_coefficients(ising)
    circuit = build_qaoa_circuit(h, J, [0.7], [0.4])
    probabilities = np.abs(Statevector.from_instruction(circuit).data) ** 2

    E_vec = cost_energy_vector(h, J)
    fast_expectation = float(probabilities @ E_vec)
    X = all_bitstrings(9)
    decoded_expectation = float(probabilities @ ((qubo.energy_many(X) - ising.offset) / scale))
    assert fast_expectation == pytest.approx(decoded_expectation, abs=1e-9)
    assert ising.offset + scale * fast_expectation == pytest.approx(
        float(probabilities @ qubo.energy_many(X)), abs=1e-9
    )


def test_qaoa_result_reports_raw_samples_without_repair() -> None:
    """QAOA metadata must declare that it is simulation, not hardware, and no repair."""
    result = solve(
        AssignmentProblem.example(20.0).cost_matrix,
        20.0,
        seed=11,
        solver="qaoa",
        p=1,
        shots=256,
        maxiter=12,
    )
    meta = result.metadata
    assert meta["hardware_executed"] is False
    assert meta["constraint_repair_applied"] is False
    assert meta["num_qubits"] == 9
    assert meta["shots"] == 256
    assert 0.0 <= meta["feasible_ratio"] <= 1.0
    assert 0.0 <= meta["optimal_hit_rate"] <= 1.0
    assert sum(meta["counts"].values()) == 256
    assert len(meta["optimization_history"]) == meta["num_objective_evaluations"]
    assert meta["optimization_seconds"] >= meta["simulation_seconds"]
    assert "Hungarian" in meta["reference_note"]


def test_qaoa_is_reproducible_with_fixed_seed() -> None:
    """Same seed -> identical optimiser trajectory, counts and reported state."""
    C = AssignmentProblem.example(20.0).cost_matrix
    kwargs = {"p": 1, "shots": 256, "maxiter": 12}
    a = solve(C, 20.0, seed=123, solver="qaoa", **kwargs)
    b = solve(C, 20.0, seed=123, solver="qaoa", **kwargs)
    assert a.metadata["counts"] == b.metadata["counts"]
    assert a.metadata["final_gammas"] == b.metadata["final_gammas"]
    assert a.metadata["final_betas"] == b.metadata["final_betas"]
    assert np.array_equal(a.bitstring, b.bitstring)
    assert a.feasible == b.feasible
    assert a.energy == pytest.approx(b.energy)


def test_qaoa_respects_qubit_resource_limit() -> None:
    """n=5 would need 25 qubits; the solver must refuse rather than fake a result."""
    C = np.arange(25, dtype=float).reshape(5, 5)
    with pytest.raises(SolverLimitError, match="max_qubits"):
        solve(C, 20.0, solver="qaoa", p=1, shots=64, maxiter=3, max_qubits=16)


def test_qaoa_accepts_p2_and_custom_initial_params() -> None:
    """p=2 must build a deeper circuit and accept explicit starting angles."""
    result = solve(
        AssignmentProblem.example(20.0).cost_matrix,
        20.0,
        seed=5,
        solver="qaoa",
        p=2,
        shots=128,
        maxiter=8,
        initial_params=[0.5, 0.6, 0.2, 0.3],
    )
    assert result.metadata["two_qubit_gate_count"] == 36
    assert len(result.metadata["final_gammas"]) == 2
    assert len(result.metadata["final_betas"]) == 2
