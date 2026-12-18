# Robot Quantum Optimization Demo

An executable, testable and reproducible demo of **multi-robot task allocation
modelled as QUBO/Ising and solved by classical algorithms and QAOA on a local quantum simulator**.

Pipeline:

```
cost matrix (CSV/JSON)
  -> AssignmentProblem (constraints + validation)
  -> QUBO (symmetric Q, constant offset)
  -> Ising (h, J, offset)
  -> brute force / Hungarian / simulated annealing / QAOA (Qiskit Aer)
  -> feasibility + energy verification
  -> experiments A/B/C/D -> CSV, JSON, figures, Markdown report
```

> **Honesty statement.** Every "quantum" result in this repository comes from
> `qiskit_aer.AerSimulator`, a **local classical simulator**. No quantum
> hardware was used, no quantum advantage is claimed, and classical CPU time
> is never compared to hardware execution time. QAOA samples are never
> repaired by the Hungarian solver; an infeasible sample is reported as such.

---

## 1. Environment (Python 3.10 or 3.11)

The project was built and verified on **Python 3.10.12**. Create an isolated
environment inside the project directory:

```bash
cd robot-quantum-demo
python3 -m venv --without-pip .venv          # see note below
curl -fsSL https://bootstrap.pypa.io/pip/get-pip.py -o /tmp/get-pip.py
.venv/bin/python /tmp/get-pip.py
.venv/bin/python -m pip install -r requirements.txt
```

**Why `--without-pip`?** On this machine the system Python has the `venv`
module but **no `ensurepip`** (`python3 -m ensurepip --version` prints
`No module named ensurepip`), so plain `python3 -m venv .venv` cannot bootstrap
pip. Bootstrapping with `get-pip.py` solves it. If your Python does have
`ensurepip`, the ordinary `python3 -m venv .venv` works and you can skip the
two `get-pip` lines.

Verified pinned versions (`pip index versions` was used to check availability
before pinning; do not assume other versions work):

| package    | version |
| ---------- | ------- |
| numpy      | 2.2.6   |
| scipy      | 1.15.3  |
| matplotlib | 3.10.9  |
| qiskit     | 2.6.2   |
| qiskit-aer | 0.17.2  |
| pytest     | 8.3.5   |

`qiskit==2.6.2` **requires `numpy>=2.0`**; pinning numpy 1.26.x produces a pip
`ResolutionImpossible`. The complete transitive freeze is saved at
[results/raw/pip_freeze.txt](results/raw/pip_freeze.txt).

No network access or quantum hardware token is needed after installation:
everything runs locally. If PyPI is unreachable, `pip install` is the only
step that fails; the project itself has no online dependency.

---

## 2. Quick start (copy-paste)

```bash
cd robot-quantum-demo

# 1) all tests (54 cases)
.venv/bin/python -m pytest -q

# 2) 3x3 demo / experiment A: all four solvers + 512-state energy verification
.venv/bin/python experiments/run_demo.py \
  --instance data/example_3x3.json --penalty 20 --seed 42 \
  --solvers brute_force hungarian simulated_annealing qaoa \
  --p 1 --shots 1024 --maxiter 40

# 3) experiments A, B, C, D (about 30 s on this machine)
.venv/bin/python experiments/run_benchmark.py \
  --config configs/default.json --experiments A B C D

# 4) inspect what was produced
find results -type f | sort
cat results/reports/demo_report.md
cat results/reports/experiment_summary.md
```

Expected highlights (from the committed run):

- 3x3 optimum cost **6** (`R0->T0, R1->T1, R2->T2`), verified by exhaustive
  enumeration, not hard-coded.
- `max |E_original - E_QUBO| = 0`, `max |E_original - E_Ising| = 0` over all
  **512** binary states.
- QAOA on the demo: 9 qubits, depth 14, 18 two-qubit gates, 1024 shots,
  feasible ratio 0.1396, optimal hit rate 0.0107.
- Hungarian: exact, ~0.0001 s; QAOA: ~0.22 s on a CPU simulator. **Not** a
  speedup comparison.

---

## 3. Command-line entry points

### `experiments/run_demo.py`

| option                                            | default                   | meaning                                                      |
| ------------------------------------------------- | ------------------------- | ------------------------------------------------------------ |
| `--instance`                                    | `data/example_3x3.json` | CSV or JSON cost matrix                                      |
| `--penalty`                                     | value in file / 20        | penalty weight `A >= 0`                                    |
| `--seed`                                        | 42                        | master random seed                                           |
| `--solvers`                                     | all four                  | subset of `brute_force hungarian simulated_annealing qaoa` |
| `--p`                                           | 1                         | QAOA layers (1 or 2 validated)                               |
| `--shots`                                       | 1024                      | Aer measurement shots                                        |
| `--maxiter`                                     | 40                        | classical optimiser iterations                               |
| `--sa-iterations`                               | 5000                      | simulated annealing steps                                    |
| `--max-qubits`                                  | 16                        | resource cap; exceeding it records a skip                    |
| `--raw-dir`, `--figure-dir`, `--report-dir` | `results/*`             | output locations                                             |

Example with a different instance and a single solver:

```bash
.venv/bin/python experiments/run_demo.py \
  --instance data/generated/random_n4.json --penalty 20 \
  --solvers hungarian --seed 7
```

### `experiments/run_benchmark.py`

| option                                            | default                  | meaning                                  |
| ------------------------------------------------- | ------------------------ | ---------------------------------------- |
| `--config`                                      | `configs/default.json` | full experiment configuration            |
| `--experiments`                                 | `A B C D`              | subset to execute                        |
| `--seed`                                        | config seed              | override master seed                     |
| `--repeats`                                     | per-experiment config    | override repeat count for random solvers |
| `--raw-dir`, `--figure-dir`, `--report-dir` | config                   | output locations                         |

Example of a fast partial run:

```bash
.venv/bin/python experiments/run_benchmark.py --experiments B --repeats 1
```

`configs/default.json` contains all instance paths, penalty values, shot
budgets, p values, repeat counts, random seeds and resource limits. Generated
instances are written to `data/generated/` during experiment C so every input
is traceable.

### Library API

```python
from src.solvers import solve
from src.problem import AssignmentProblem
from src.qubo import build_qubo
from src.ising import qubo_to_ising

C = [[3, 6, 8], [5, 2, 7], [6, 4, 1]]
result = solve(C, penalty=20.0, seed=42, solver="hungarian")
print(result.objective_cost, result.assignment)

problem = AssignmentProblem(C, penalty=20.0)
qubo = build_qubo(problem)
ising = qubo_to_ising(qubo)
print(qubo.energy(result.bitstring), ising.energy_from_bits(result.bitstring))
```

All solvers share `solve(cost_matrix, penalty, seed, **kwargs) -> SolverResult`
with fields `solver_name`, `assignment`, `feasible`, `objective_cost`,
`energy`, `runtime_seconds`, `metadata` and `bitstring`.

---

## 4. Project layout

robot-quantum-demo/
  README.md                     this file
  requirements.txt              pinned runtime dependencies
  pytest.ini                    pytest configuration
  configs/default.json          master experiment configuration
  data/
    example_3x3.csv             built-in cost matrix (CSV)
    example_3x3.json            built-in instance (JSON, with A and seed)
    generated/                  seeded random instances from experiment C
  src/
    problem.py                  validation, constraints, original E(x)
    qubo.py                     symmetric QUBO construction
    ising.py                    QUBO -> Ising conversion, all-state helpers
    io.py                       CSV/JSON loaders and result writers
    versions.py                 timestamps + installed versions
    solvers/
      base.py                   SolverResult contract + BaseSolver
      brute_force.py            exhaustive search (capped at 16 variables)
      hungarian.py              scipy linear_sum_assignment baseline
      simulated_annealing.py    classical Metropolis QUBO search
      qaoa.py                   generic Ising-driven QAOA on AerSimulator
  experiments/
    run_demo.py                 3x3 demo / experiment A driver
    run_benchmark.py            experiments A, B, C, D + figures + report
  tests/                        54 pytest cases
  results/
    raw/                        CSV, JSON, log, manifest, pip freeze
    figures/                    PNG charts
    reports/                    Markdown reports
  docs/
    MATH.md                     full derivation


---

## 5. What each experiment does

| id | purpose                                                                                                 | config key       |
| -- | ------------------------------------------------------------------------------------------------------- | ---------------- |
| A  | Correctness: 512-state energy identity, all four solvers, exact optimum                                 | `experiment_A` |
| B  | Penalty ablation `A = 0.1, 1, 5, 20, 100`: feasible ratio, best cost, hit rate, optimiser convergence | `experiment_B` |
| C  | Scaling `n = 2, 3, 4`: runtime, feasibility, optimality gap, resource limits                          | `experiment_C` |
| D  | QAOA `p = 1, 2` x `shots = 256, 1024, 4096`: sampling statistics and cost                           | `experiment_D` |

Deterministic solvers (brute force, Hungarian) run once per setting; random
solvers (simulated annealing, QAOA) repeat with derived seeds
`seed = base + 1000*repeat (+7 for QAOA)`. Means, sample standard deviations,
feasible success rates and optimal success rates are written to
`results/raw/experiment_*_summary.csv`.

**Time columns.** `runtime_seconds` is total solve time. For QAOA,
`optimization_seconds` is the classical optimiser window,
`simulation_seconds` is the statevector work inside that window, and
`sampling_seconds` is the final shot-based simulation. These are CPU-side
measurements of a simulator, not hardware timings.

---

## 6. Results and reproducibility

| artefact                                         | content                                                                      |
| ------------------------------------------------ | ---------------------------------------------------------------------------- |
| `results/raw/demo_run.json`                    | demo config, environment, QUBO matrix, verification, all solver results      |
| `results/raw/experiment_A_verification.json`   | 512-state energy identity check                                              |
| `results/raw/experiment_{A,B,C,D}.csv`         | one row per solver/repeat/setting                                            |
| `results/raw/experiment_{A,B,C,D}_summary.csv` | mean / std / success rate                                                    |
| `results/raw/qaoa_runs.json`                   | full QAOA metadata: counts, optimiser history, circuit metrics               |
| `results/raw/run_manifest.json`                | UTC time, Python/platform, all installed versions, seeds, full config, skips |
| `results/raw/benchmark.log`                    | complete benchmark log                                                       |
| `results/raw/resource_skips.json`              | explicit reasons for skipped runs                                            |
| `results/raw/pip_freeze.txt`                   | exact installed package set                                                  |
| `results/figures/*.png`                        | spectrum, penalty ablation, scaling, p/shots, convergence                    |
| `results/reports/*.md`                         | demo report and full experiment report                                       |

Every generated JSON/CSV carries (directly or via `run_manifest.json`) a UTC
timestamp, dependency versions and the random seeds used.

---

## 7. Known limits and skipped items

- **No quantum hardware.** `AerSimulator` is a local classical simulator.
  `metadata["hardware_executed"]` is always `False`.
- **n=5 skipped.** 25 qubits means 2^25 statevector amplitudes (~512 MiB for
  complex128) and 100 `RZZ` gates per QAOA layer, above the configured
  16-qubit cap. The reason is recorded in
  `results/raw/resource_skips.json` and in the experiment report. No n=5
  numbers are present anywhere.
- **Shallow QAOA can fail.** For n=4, one of three QAOA repeats in the
  committed benchmark sampled no feasible state; its CSV row has
  `feasible=False` and an empty cost. This is reported, not repaired.
- **No quantum advantage.** Hungarian is exact and faster on these instances.
- **No hybrid repair solver.** If you add one, label it as a separate hybrid
  algorithm - do not merge it into the raw QAOA output.

---

## 8. Troubleshooting

| symptom                              | cause / fix                                                                                                                                 |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `No module named ensurepip`        | use the `--without-pip` + `get-pip.py` recipe above                                                                                     |
| `ResolutionImpossible` on numpy    | Qiskit 2.6.2 needs numpy>=2.0; use `requirements.txt` as-is                                                                               |
| `SolverLimitError: ... max_qubits` | raise `--max-qubits` only if you have the RAM; 25 qubits is ~512 MiB for one statevector                                                  |
| QAOA returns `feasible=False`      | expected for hard instances / small shots; increase `--shots`, `--p` or `--maxiter`, or read the raw `counts` in `qaoa_runs.json` |
| matplotlib tries to open a window    | scripts already force `matplotlib.use("Agg")`; keep that line                                                                             |
| Qiskit prints many `Pass:` lines   | scripts set the qiskit logger to WARNING; do not raise root level to DEBUG                                                                  |

---

## 9. Further reading

- [docs/MATH.md](docs/MATH.md) - full QUBO/Ising/QAOA derivation, worked 3x3
  numbers, penalty bounds and bit-ordering rules.
