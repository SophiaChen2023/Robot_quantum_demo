# Experiment A - correctness verification

- Generated: 2026-12-01T03:28:36+00:00
- Python 3.10.12, Qiskit 2.6.2, Aer 0.17.2
- Instance: `example_3x3`, n=3, A=20, seed=42
- States compared: 512 (feasible permutations: 6)
- max |E_original - E_QUBO| = 0
- max |E_original - E_Ising| = 0
- QUBO offset c = 120, Ising offset cI = 141
- Brute-force optimum cost = 6; assignment: R0->T0 (cost=3) | R1->T1 (cost=2) | R2->T2 (cost=1)

| solver | feasible | cost | QUBO energy | optimality gap | runtime (s) |
| --- | --- | --- | --- | --- | --- |
| brute_force | True | 6 | 6.0000 | 0 | 0.0004 |
| hungarian | True | 6 | 6.0000 | 0 | 0.0001 |
| simulated_annealing | True | 6 | 6.0000 | 0 | 0.1950 |
| qaoa | True | 6 | 6.0000 | 0 | 0.2340 |

## QAOA raw sampling statistics (no repair applied)

- Backend: `qiskit_aer.AerSimulator (local simulator, NOT quantum hardware)` (hardware_executed=False)
- p=1, shots=1024, qubits=9, depth=14, two-qubit gates=18
- feasible ratio = 0.139648, optimal hit rate = 0.010742, best feasible cost = 6.0
- optimisation 0.0971s (statevector simulation inside it: 0.0957s), shot sampling 0.1275s
- The Hungarian cost appears only as a hit-rate reference; it is never used to modify QAOA samples.

## Interpretation

All three energy formulations agree on every enumerated state, so the QUBO/Ising mapping is verified mathematically. Hungarian and brute force agree on the exact optimum. QAOA is reported as raw samples from a LOCAL SIMULATOR; its hit rate is a sampling statistic, not a quantum speedup claim.
