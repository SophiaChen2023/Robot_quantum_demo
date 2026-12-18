"""QAOA on a local Qiskit Aer simulator.

The cost Hamiltonian is built from the Ising coefficients of the current
instance; no circuit is hard-coded for a particular cost matrix. QAOA state:

    |psi(g,b)> = prod_{l=1..p} exp(-i b_l sum_k X_k) exp(-i g_l H_C) |+>^N

with H_C = sum_k h[k] Z[k] + sum_{k<l} J[k,l] Z[k] Z[l] (the constant energy
offset only contributes a global phase and is restored when evaluating energy).

Gate identities (Qiskit conventions):
    exp(-i g h Z)      = RZ(2 g h)
    exp(-i g J Z Z)    = RZZ(2 g J)
    exp(-i b X)        = RX(2 b)

Parameter optimisation uses an exact statevector expectation (deterministic),
while the reported samples come from a shot-based Aer simulation. All results
are LOCAL SIMULATIONS, never executions on quantum hardware.
"""

from __future__ import annotations

import math
import time
from typing import Any, Sequence

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from scipy.optimize import linear_sum_assignment, minimize

from ..ising import IsingModel, all_bitstrings, bits_to_spins, qubo_to_ising  # noqa: F401
from ..problem import AssignmentProblem
from ..qubo import build_qubo
from .base import BaseSolver, SolverLimitError, SolverResult


def decode_bitstring(key: str, num_variables: int) -> np.ndarray:
    """Decode a Qiskit counts key into the binary vector x.

    Qiskit prints measurement keys in big-endian display order: the RIGHTMOST
    character is the measurement of qubit 0. Variable index k is mapped to
    qubit k, hence x[k] = int(key[::-1][k]). With x = (1 - s)/2, a measured
    |1> (s = -1) corresponds to x = 1, so no further inversion is needed.
    """
    cleaned = key.replace(" ", "").replace("_", "")
    if len(cleaned) < num_variables:
        raise ValueError(
            f"counts key {key!r} is shorter than {num_variables} qubits"
        )
    reversed_key = cleaned[::-1][:num_variables]
    if any(ch not in "01" for ch in reversed_key):
        raise ValueError(f"counts key {key!r} contains non-binary characters")
    return np.array([int(ch) for ch in reversed_key], dtype=np.int8)


def normalized_coefficients(ising: IsingModel) -> tuple[np.ndarray, np.ndarray, float]:
    """Return h/scale, J/scale and the scale used for QAOA angle ranges."""
    scale = ising.coefficient_scale()
    # Dividing every non-constant coefficient by the largest magnitude keeps
    # gamma in [0, 2*pi] meaningful for A=0.1 and A=100 alike. The optimiser
    # minimises <H_C'>; the true mean energy is offset + scale * <H_C'>.
    return ising.h / scale, ising.J / scale, scale


def cost_energy_vector(h: np.ndarray, J: np.ndarray) -> np.ndarray:
    """Expectation of the (constant-free) cost Hamiltonian in each basis state.

    Entry i corresponds to computational basis integer i with qubit k encoded
    in bit k, matching Qiskit's statevector amplitude ordering.
    """
    N = h.size
    X = all_bitstrings(N)
    # s = 1 - 2x turns the QUBO bit vector into Z eigenvalues (+1/-1).
    # Row i of S is the spin configuration of computational basis state i,
    # where variable k is bit k of i. This is exactly Qiskit's statevector
    # amplitude ordering (qubit 0 = least significant bit).
    S = bits_to_spins(X)
    # triu(J,1) keeps one term per k<l pair; einsum computes
    #   sum_{k<l} J[k,l] s_i[k] s_i[l]  for every basis state i at once.
    U = np.triu(J, k=1)
    return S @ h + np.einsum("ij,jk,ik->i", S, U, S)


def build_qaoa_circuit(
    h: np.ndarray,
    J: np.ndarray,
    gammas: Sequence[float],
    betas: Sequence[float],
    measure: bool = False,
) -> QuantumCircuit:
    """Build a p-layer QAOA circuit from arbitrary Ising coefficients."""
    if len(gammas) != len(betas) or len(gammas) < 1:
        raise ValueError("gammas and betas must have the same positive length")
    p = len(gammas)
    N = int(h.size)
    if J.shape != (N, N):
        raise ValueError("J has an incompatible shape")
    U = np.triu(J, k=1)
    # Only pairs with a non-zero coefficient need a gate. For an n-robot
    # instance this is n^2(n-1) pairs (same-row or same-column conflicts).
    pairs = [(int(k), int(l)) for k, l in zip(*np.nonzero(np.abs(U) > 1e-15))]

    qc = QuantumCircuit(N)
    qc.h(range(N))  # uniform superposition |+>^N, the QAOA initial state
    for layer in range(p):
        gamma = float(gammas[layer])
        beta = float(betas[layer])
        # Cost layer exp(-i gamma H_C): RZ(2 gamma h) and RZZ(2 gamma J).
        # The constant offset is omitted because it only adds a global phase.
        for k in range(N):
            if abs(h[k]) > 1e-15:
                qc.rz(2.0 * gamma * float(h[k]), k)
        for k, l in pairs:
            qc.rzz(2.0 * gamma * float(U[k, l]), k, l)
        # Mixer layer exp(-i beta sum_k X_k): commuting single-qubit rotations.
        for k in range(N):
            qc.rx(2.0 * beta, k)
    if measure:
        qc.measure_all()
    return qc


def circuit_metrics(circuit: QuantumCircuit) -> dict[str, Any]:
    """Report qubit count, depth, gate counts and two-qubit gate count."""
    two_qubit = sum(1 for inst in circuit.data if len(inst.qubits) == 2)
    return {
        "num_qubits": int(circuit.num_qubits),
        "circuit_depth": int(circuit.depth()),
        "two_qubit_gate_count": int(two_qubit),
        "gate_counts": {str(k): int(v) for k, v in circuit.count_ops().items()},
    }


def sample_counts(circuit: QuantumCircuit, shots: int, seed: int) -> dict[str, int]:
    """Run a measurement circuit on a seeded local AerSimulator."""
    if shots < 1:
        raise ValueError("shots must be positive")
    simulator = AerSimulator(seed_simulator=int(seed))
    compiled = transpile(circuit, simulator)
    result = simulator.run(compiled, shots=int(shots)).result()
    counts: dict[str, int] = result.get_counts()
    if sum(counts.values()) != shots:
        raise RuntimeError("Aer returned a shot count different from the request")
    return counts


class QAOASolver(BaseSolver):
    """p-layer QAOA optimised with a classical optimiser on a local simulator."""

    name = "qaoa"
    backend_description = "qiskit_aer.AerSimulator (local simulator, NOT quantum hardware)"

    def solve(
        self,
        cost_matrix: Any,
        penalty: float,
        seed: int = 0,
        p: int = 1,
        shots: int = 1024,
        maxiter: int = 40,
        optimizer: str = "COBYLA",
        max_qubits: int = 16,
        initial_params: Sequence[float] | None = None,
        **kwargs: Any,
    ) -> SolverResult:
        """Optimise QAOA angles, sample the final state and report raw statistics."""
        if p < 1 or p > 4:
            raise ValueError("p must be in [1, 4] (p=1 and p=2 are validated)")
        if shots < 1:
            raise ValueError("shots must be positive")
        if maxiter < 1:
            raise ValueError("maxiter must be positive")
        start = time.perf_counter()
        problem = self._problem(cost_matrix, penalty)
        N = problem.num_variables
        if N > max_qubits:
            raise SolverLimitError(
                f"QAOA needs {N} qubits, exceeding max_qubits={max_qubits}; "
                "statevector memory would be prohibitive"
            )

        qubo = build_qubo(problem)
        ising = qubo_to_ising(qubo)
        h, J, scale = normalized_coefficients(ising)
        # E_vec[i] = <i|H_C'|i>. Because it depends only on the coefficients,
        # it is computed ONCE; each optimiser evaluation is then a single
        # statevector plus a dot product with the probability vector.
        E_vec = cost_energy_vector(h, J)

        # Independent verification that the QAOA Hamiltonian really encodes
        # the QUBO: cI + scale*E_vec must reproduce the QUBO energy of every
        # basis state. This also validates the little-endian bit ordering.
        X_all = all_bitstrings(N)
        qubo_spectrum = qubo.energy_many(X_all)
        hamiltonian_error = float(
            np.max(np.abs((ising.offset + scale * E_vec) - qubo_spectrum))
        )

        history: list[dict[str, Any]] = []
        simulation_seconds = 0.0
        num_evaluations = 0

        def objective(params: np.ndarray) -> float:
            nonlocal simulation_seconds, num_evaluations
            t = time.perf_counter()
            # COBYLA is unbounded, so clip angles into their physical ranges
            # before building the circuit. The optimiser still sees the raw
            # params; only the evaluated circuit uses clipped values.
            gammas = np.clip(np.asarray(params[:p], dtype=float), 0.0, 2.0 * math.pi)
            betas = np.clip(np.asarray(params[p:], dtype=float), 0.0, math.pi)
            circuit = build_qaoa_circuit(h, J, gammas, betas, measure=False)
            # Exact statevector expectation (no shot noise) makes the classical
            # optimisation deterministic and reproducible for a fixed seed.
            amplitudes = Statevector.from_instruction(circuit).data
            value = float(np.dot(np.abs(amplitudes) ** 2, E_vec))
            simulation_seconds += time.perf_counter() - t
            num_evaluations += 1
            history.append(
                {
                    "evaluation": num_evaluations,
                    "objective": value,
                    "gammas": gammas.tolist(),
                    "betas": betas.tolist(),
                }
            )
            return value

        rng = np.random.default_rng(int(seed))
        if initial_params is None:
            x0 = np.concatenate(
                [rng.uniform(0.1, math.pi, size=p), rng.uniform(0.05, math.pi / 2, size=p)]
            )
        else:
            x0 = np.asarray(initial_params, dtype=float)
            if x0.size != 2 * p:
                raise ValueError("initial_params must contain p gammas and p betas")

        optimization_start = time.perf_counter()
        optimisation = minimize(
            objective,
            x0,
            method=optimizer,
            options={"maxiter": int(maxiter), "rhobeg": 0.5},
        )
        best_params = np.clip(np.asarray(optimisation.x, dtype=float), 0.0, 2.0 * math.pi)
        gammas = best_params[:p]
        betas = np.clip(best_params[p:], 0.0, math.pi)
        # Re-evaluate the clipped parameters so the reported expectation always
        # corresponds to the circuit that is actually sampled below.
        final_expectation = float(objective(best_params))
        optimization_seconds = time.perf_counter() - optimization_start

        final_circuit = build_qaoa_circuit(h, J, gammas, betas, measure=False)
        metrics = circuit_metrics(final_circuit)
        measured_circuit = build_qaoa_circuit(h, J, gammas, betas, measure=True)
        sampling_start = time.perf_counter()
        counts = sample_counts(measured_circuit, int(shots), int(seed))
        sampling_seconds = time.perf_counter() - sampling_start

        # The Hungarian cost is used ONLY to define "optimal hit rate". It is
        # never used to replace, repair or re-rank any sampled bitstring.
        reference_rows, reference_columns = linear_sum_assignment(problem.cost_matrix)
        reference_cost = float(problem.cost_matrix[reference_rows, reference_columns].sum())

        feasible_shots = 0
        optimal_shots = 0
        best_feasible_x: np.ndarray | None = None
        best_feasible_energy = math.inf
        best_feasible_cost: float | None = None
        best_any_x: np.ndarray | None = None
        best_any_energy = math.inf
        # Walk the RAW counts. Every reported statistic is a property of these
        # samples; infeasible states are counted in the denominator of the
        # feasible ratio and never converted into a feasible assignment.
        for key, count in counts.items():
            x = decode_bitstring(key, N)
            energy = qubo.energy(x)
            if energy < best_any_energy:
                best_any_energy = energy
                best_any_x = x
            if problem.is_feasible(x):
                feasible_shots += count
                cost = problem.linear_cost(x)
                if abs(cost - reference_cost) < 1e-9:
                    optimal_shots += count
                if energy < best_feasible_energy:
                    best_feasible_energy = energy
                    best_feasible_cost = cost
                    best_feasible_x = x

        feasible = best_feasible_x is not None
        reported_x = best_feasible_x if feasible else best_any_x
        assert reported_x is not None
        assignment = problem.to_matrix(reported_x) if feasible else None

        return SolverResult(
            solver_name=self.name,
            assignment=assignment,
            feasible=feasible,
            objective_cost=best_feasible_cost if feasible else None,
            energy=qubo.energy(reported_x),
            runtime_seconds=time.perf_counter() - start,
            bitstring=reported_x.copy(),
            metadata={
                "backend": self.backend_description,
                "hardware_executed": False,
                "p": int(p),
                "shots": int(shots),
                "seed": int(seed),
                "optimizer": optimizer,
                "maxiter": int(maxiter),
                "num_qubits": metrics["num_qubits"],
                "circuit_depth": metrics["circuit_depth"],
                "two_qubit_gate_count": metrics["two_qubit_gate_count"],
                "gate_counts": metrics["gate_counts"],
                "normalization_scale": scale,
                "hamiltonian_consistency_error": hamiltonian_error,
                "final_gammas": gammas.tolist(),
                "final_betas": betas.tolist(),
                "final_cost_expectation": final_expectation,
                "final_qubo_energy_expectation": ising.offset + scale * final_expectation,
                "optimizer_success": bool(optimisation.success),
                "optimizer_message": str(optimisation.message),
                "num_objective_evaluations": num_evaluations,
                "optimization_history": history,
                "optimization_seconds": optimization_seconds,
                "simulation_seconds": simulation_seconds,
                "sampling_seconds": sampling_seconds,
                "feasible_ratio": feasible_shots / int(shots),
                "optimal_hit_rate": optimal_shots / int(shots),
                "best_feasible_cost": best_feasible_cost,
                "unique_states_sampled": len(counts),
                "counts": counts,
                "reference_optimal_cost": reference_cost,
                "reference_note": (
                    "Hungarian cost is used only to define the hit-rate metric; "
                    "it never modifies or repairs QAOA samples"
                ),
                "penalty": problem.penalty,
                "constraint_repair_applied": False,
            },
        )
