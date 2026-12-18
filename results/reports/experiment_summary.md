# Robot Quantum Optimization Demo - experiment report

All values below are computed from `results/raw/experiment_*.csv`, which are written by `experiments/run_benchmark.py` in this run. Nothing is interpolated, extrapolated or fabricated.

## 1. Reproducibility

- UTC timestamp: 2026-11-27T15:33:38+00:00
- Python 3.10.12 on Linux-5.15.0-198-generic-x86_64-with-glibc2.35
- numpy 2.2.6, scipy 1.15.3, matplotlib 3.10.9, Qiskit 2.6.2, Aer 0.17.2, pytest 8.3.5
- base seed: 42; random solvers repeated per experiment (A: 3, B: 3, C: 3, D: 2); derived seed = base + 1000*repeat (+7 for QAOA)
- config: `configs/default.json`; full copy in `run_manifest.json`
- backend: `qiskit_aer.AerSimulator`, local statevector optimisation plus shot sampling. **No quantum hardware was used.**

## 2. Time accounting

`runtime_seconds` = total solve time. For QAOA, `optimization_seconds` is the classical optimiser wall time, `simulation_seconds` is the portion spent in statevector evaluations inside it, and `sampling_seconds` is the final shot-based simulation. Classical CPU time and simulator time are not comparable to quantum hardware execution time; no speedup is claimed.

## 3. Experiment A - correctness

- Enumerated states: 512
- max |E_original - E_QUBO| = 0
- max |E_original - E_Ising| = 0
- QUBO offset c = 120, Ising offset cI = 141
- exact optimum cost = 6

| solver | feasible | cost | QUBO energy | gap | runtime (s) | feasible ratio | hit rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| brute_force | True | 6 | 6 | 0 | 0.000489 | n/a | n/a |
| hungarian | True | 6 | 6 | 0 | 0.0001285 | n/a | n/a |
| simulated_annealing | True | 6 | 6 | 0 | 0.1939 | n/a | n/a |
| simulated_annealing | True | 6 | 6 | 0 | 0.186 | n/a | n/a |
| simulated_annealing | True | 6 | 6 | 0 | 0.1851 | n/a | n/a |
| qaoa | True | 6 | 6 | 0 | 0.2416 | 0.1396 | 0.0127 |
| qaoa | True | 6 | 6 | 0 | 0.2379 | 0.1416 | 0.01074 |
| qaoa | True | 6 | 6 | 0 | 0.2389 | 0.01562 | 0.00293 |

The QUBO, Ising and original square-penalty energies agree on every state; Hungarian and brute force agree on the optimum. QAOA figures are raw sampling statistics from a local simulator.

## 4. Experiment B - penalty ablation

QAOA summary (mean +/- sample std over repeats):

| A | runs | feasible ratio | best feasible cost | hit rate | mean QUBO energy | final <H_C> |
| --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 3 | 0.05371 +/- 0.079 | 6 +/- 0 | 0.05371 +/- 0.079 | 5.769 | -3.861 |
| 1 | 3 | 0.02604 +/- 0.033 | 6 +/- 0 | 0.02344 +/- 0.03 | 11.13 | -3.174 |
| 5 | 3 | 0.04297 +/- 0.053 | 6 +/- 0 | 0.01204 +/- 0.013 | 34.45 | -1.839 |
| 20 | 3 | 0.1006 +/- 0.074 | 6 +/- 0 | 0.009766 +/- 0.0068 | 94.06 | -1.956 |
| 100 | 3 | 0.08594 +/- 0.069 | 6 +/- 0 | 0.01107 +/- 0.008 | 337.4 | -2.727 |

QUBO ground-state feasibility (brute force, all 512 states): A=0.1: False, A=1: False, A=5: True, A=20: True, A=100: True.

Simulated annealing summary (same penalty sweep):

| A | runs | feasible success | optimal success | mean best energy |
| --- | --- | --- | --- | --- |
| 0.1 | 3 | 0 | 0 | 0.6 |
| 1 | 3 | 0 | 0 | 5 |
| 5 | 3 | 1 | 1 | 6 |
| 20 | 3 | 1 | 1 | 6 |
| 100 | 3 | 1 | 1 | 6 |

Normalised-Hamiltonian cost signal (computed by the same code as QAOA):

| A | coefficient scale | max(C) / scale |
| --- | --- | --- |
| 0.1 | 4.1 | 1.95122 |
| 1 | 5 | 1.6 |
| 5 | 9 | 0.888889 |
| 20 | 24 | 0.333333 |
| 100 | 104 | 0.0769231 |

Interpretation (derived from the tables above):

- For small A the exhaustive QUBO ground state is infeasible (A=0.1: feasible=False), because violating a constraint costs less than the saved assignment cost; penalty terms are part of the energy, so an optimiser legitimately prefers an invalid state. Simulated annealing shows the same failure mode.
- The QAOA coefficient scale grows from 4.1 to 104 as A goes from 0.1 to 100, while max(C) stays 8. The relative cost signal max(C)/scale therefore changes from 1.95122 to 0.0769231: with large A the cost differences between feasible assignments are a smaller part of the normalised Hamiltonian that the optimiser sees.
- These are observations about THIS simulator, optimiser and shot budget, not general claims about QAOA or quantum hardware.

## 5. Experiment C - scaling with n

| n | solver | runs | mean runtime (s) | std | feasible success | optimal success | mean gap (feasible runs) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | brute_force | 1 | 0.0001741 | 0 | 1 | 1 | 0 |
| 2 | hungarian | 1 | 0.000104 | 0 | 1 | 1 | 0 |
| 2 | qaoa | 3 | 0.1613 | 0.0017 | 1 | 1 | 0 |
| 2 | simulated_annealing | 3 | 0.1894 | 0.002 | 1 | 1 | 0 |
| 3 | brute_force | 1 | 0.0004163 | 0 | 1 | 1 | 0 |
| 3 | hungarian | 1 | 0.0001261 | 0 | 1 | 1 | 0 |
| 3 | qaoa | 3 | 0.3383 | 0.0022 | 1 | 1 | 0 |
| 3 | simulated_annealing | 3 | 0.1889 | 0.0033 | 1 | 0.667 | 0.3333 |
| 4 | brute_force | 1 | 0.05451 | 0 | 1 | 1 | 0 |
| 4 | hungarian | 1 | 0.0001887 | 0 | 1 | 1 | 0 |
| 4 | qaoa | 3 | 3.797 | 0.088 | 0.667 | 0.667 | 0 |
| 4 | simulated_annealing | 3 | 0.185 | 0.0017 | 1 | 1 | 0 |

- Generated instances are stored in `data/generated/` (numpy PCG64 seed 2024).

- **Skipped n=5:** n=5 requires 25 qubits (2^25 = 33,554,432 statevector amplitudes, about 512 MiB for complex128) and 100 ZZ interactions per QAOA layer. This exceeds the configured 16-qubit statevector cap, so no n=5 quantum result is reported.

- A QAOA run that samples no feasible state is reported as `feasible=False` with `objective_cost=n/a`; no Hungarian repair is applied.

## 6. Experiment D - QAOA depth and shot budget

| p | shots | runs | mean feasible ratio | mean hit rate | mean runtime (s) | mean sampling (s) | unique states |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 256 | 2 | 0.1582 | 0.01367 | 0.2264 | 0.1041 | 145 |
| 1 | 1024 | 2 | 0.1406 | 0.01172 | 0.2512 | 0.1224 | 282 |
| 1 | 4096 | 2 | 0.1294 | 0.01318 | 0.2424 | 0.113 | 416.5 |
| 2 | 256 | 2 | 0.332 | 0.04688 | 0.3346 | 0.1179 | 105.5 |
| 2 | 1024 | 2 | 0.3213 | 0.05762 | 0.3336 | 0.1193 | 205.5 |
| 2 | 4096 | 2 | 0.3334 | 0.06042 | 0.354 | 0.1358 | 312.5 |

See `figures/qaoa_convergence.png` for the actual optimiser trajectories recorded in `results/raw/qaoa_runs.json`.

## 7. Conclusions and limits

1. The QUBO/Ising transformation is exact for this model: the exhaustive energy test over all enumerated states gives floating-point agreement.
2. Hungarian solves this linear assignment problem exactly and much faster than any quantum-inspired method here; a simple assignment problem does not need a quantum computer.
3. QAOA on a local simulator produces feasible samples with a shot-dependent probability. Its role here is to demonstrate a complete modelling/verification pipeline, not to show quantum advantage.
4. Classical CPU wall time and local statevector simulation wall time measure different things; they must not be read as a quantum speedup.
5. No quantum hardware token, backend or hardware result exists in this project; every quantum-tagged number comes from `AerSimulator`.

## 8. Artefacts

- Raw per-run CSV: `results/raw/experiment_{A,B,C,D}.csv`
- Aggregated CSV: `results/raw/experiment_{A,B,C,D}_summary.csv`
- Full QAOA counts and optimiser histories: `results/raw/qaoa_runs.json`
- Run log: `results/raw/benchmark.log`
- Manifest (versions, seeds, config): `results/raw/run_manifest.json`
- Figures: `results/figures/*.png`
