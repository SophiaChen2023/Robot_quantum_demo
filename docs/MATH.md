# Mathematical derivation

All formulas in this document are implemented and executable in `src/`. The
acceptance test `tests/test_ising.py::test_qubo_ising_original_energies_match_all_512_states`
compares the three energy formulations on every one of the 512 states of the
built-in 3x3 instance. The observed maximum absolute difference is exactly 0.

---

## 1. Problem and notation

- `n` robots and `n` tasks, one-to-one assignment.
- Cost `C[i,j] >= 0`: travel distance, time or energy for robot `i` doing task `j`.
- Binary variable `x[i,j] = 1` iff robot `i` executes task `j`.
- Flattened index `k = i*n + j`, so there are `N = n^2` binary variables.
- `A >= 0` is the penalty weight. `C[k]` denotes `cost_matrix` flattened.

The constrained objective is

```
E(x) = sum_ij C[i,j] x[i,j]
     + A sum_i (sum_j x[i,j] - 1)^2       (one task per robot)
     + A sum_j (sum_i x[i,j] - 1)^2       (one robot per task)
```

`src/problem.py::AssignmentProblem.penalized_energy` evaluates this expression
literally; it is the ground truth for every test in the project.

---

## 2. Expanding the square penalties into a QUBO

Use the binary identity `x^2 = x`. For one row `i`, with `r_i = sum_j x[i,j]`:

```
(sum_j x[i,j])^2 = sum_j x[i,j]^2 + 2 sum_{j<j'} x[i,j] x[i,j']
                 = sum_j x[i,j]   + 2 sum_{j<j'} x[i,j] x[i,j']
```

Therefore

```
(r_i - 1)^2 = r_i^2 - 2 r_i + 1
            = - sum_j x[i,j] + 2 sum_{j<j'} x[i,j] x[i,j'] + 1
```

Summing over all `n` rows gives

```
sum_i (r_i - 1)^2 = n - sum_{ij} x[i,j] + 2 sum_i sum_{j<j'} x[i,j] x[i,j']
```

and identically for the column sums `c_j`:

```
sum_j (c_j - 1)^2 = n - sum_{ij} x[i,j] + 2 sum_j sum_{i<i'} x[i,j] x[i',j]
```

Adding both penalties:

```
penalty(x) = 2n - 2 sum_k x[k] + 2 sum_{(k,l) in conflicts} x[k] x[l]
```

where `conflicts` is the set of unordered pairs of variables that share a row
OR share a column. For `n >= 2`, two distinct variables cannot simultaneously
share a row and a column, so no pair is counted twice. In the 3x3 case there
are `n * C(n,2) = 3*3 = 9` row conflicts and `9` column conflicts, i.e. 18
distinct pairs.

The full energy becomes

```
E(x) = 2*A*n  +  sum_k (C[k] - 2*A) x[k]  +  2*A sum_{(k,l) in conflicts} x[k] x[l]      (1)
```

### Symmetric Q matrix convention

We require `E(x) = x^T Q x + c` with `Q` symmetric. Because

```
x^T Q x = sum_k Q[k,k] x[k] + 2 sum_{k<l} Q[k,l] x[k] x[l],
```

a cross term `2*A*x[k]*x[l]` in (1) must be stored as `Q[k,l] = A` (NOT `2A`).
This halving is the single most common QUBO modelling mistake. Therefore

```
c       = 2*A*n
Q[k,k]  = C[k] - 2*A
Q[k,l]  = A           if k,l share a row or a column (k != l)
Q[k,l]  = 0           otherwise
```

`src/qubo.py::build_qubo` implements exactly this, and asserts symmetry.

### Worked 3x3 check (A = 20)

```
n = 3, N = 9, c = 2*20*3 = 120
sum_k C[k] = 3+6+8+5+2+7+6+4+1 = 42
sum_k Q[k,k] = 42 - 9*40 = -318
sum_{k<l} Q[k,l] = 18 * 20 = 360
```

For the diagonal assignment `x[0,0]=x[1,1]=x[2,2]=1` there are no conflicting
pairs, so

```
E = 120 + (3-40) + (2-40) + (1-40) = 120 - 114 = 6
```

which equals the assignment cost `3+2+1 = 6`. Brute force confirms this is the
minimum over all `3! = 6` permutations and that the QUBO ground state is
feasible for `A = 20` (`results/raw/experiment_A_verification.json`).

### Choosing A

For `n >= 2` the smallest possible penalty of any infeasible state is `2A`
(for example, one row with two assignments and another row with zero, while
all columns still sum to one). A sufficient condition for the QUBO ground
state to be feasible is

```
2*A + min_cost(x_infeasible) > optimal_feasible_cost
```

and since costs are non-negative, `2*A > n * max(C)` is a matrix-independent
sufficient bound. For the 3x3 example `n*max(C) = 24`, so `A > 12` is safe;
`A = 20` is used. The experiment B sweep confirms the failure mode: for
`A = 0.1` and `A = 1` the global QUBO minimum is the all-zero (infeasible)
state, while for `A >= 5` it is a feasible permutation
(`results/raw/experiment_B_summary.csv`,
`results/reports/experiment_summary.md`).

---

## 3. QUBO to Ising

The specification uses

```
x[k] = (1 - s[k]) / 2,     s[k] in {-1, +1}
```

so `s = +1` (computational `|0>`) means `x = 0`, and `s = -1` (`|1>`) means
`x = 1`. This is the OPPOSITE of the more common `x = (1+s)/2` convention, and
it is why the linear coefficients have a minus sign.

For a symmetric `Q`:

```
x^T Q x + c = c + sum_k Q[k,k] x[k] + 2 sum_{k<l} Q[k,l] x[k] x[l]
```

Insert `x[k] = (1 - s[k])/2` and
`x[k] x[l] = (1 - s[k] - s[l] + s[k] s[l]) / 4`:

```
2 Q[k,l] x[k] x[l] = (Q[k,l]/2) (1 - s[k] - s[l] + s[k] s[l])
```

Collecting terms gives

```
H = cI + sum_k h[k] Z[k] + sum_{k<l} J[k,l] Z[k] Z[l]

cI     = c + 1/2 sum_k Q[k,k] + 1/2 sum_{k<l} Q[k,l]
h[k]   = -1/2 ( Q[k,k] + sum_{l != k} Q[k,l] )
J[k,l] = 1/2 Q[k,l]
```

`Z|s> = s|s>` with `s = +1` for `|0>` and `s = -1` for `|1>`, so evaluating
`H` on a spin configuration is simply
`cI + h.s + sum_{k<l} J[k,l] s[k] s[l]`. `src/ising.py` stores `J` as a
symmetric matrix with a zero diagonal and uses `np.triu(J, 1)` so each pair
is counted exactly once.

### Worked 3x3 check (A = 20)

```
cI = 120 + 0.5*(-318) + 0.5*360 = 120 - 159 + 180 = 141
```

Each variable has 4 conflicting partners (2 in its row, 2 in its column), so
`sum_{l != k} Q[k,l] = 4*20 = 80` and

```
h[k] = -0.5 * (C[k] - 40 + 80) = -0.5 * (C[k] + 40)
J[k,l] = 10  for each of the 18 conflicting pairs
```

Consistency check at the all-zero state `x = 0`, i.e. all `s = +1`:

```
sum_k h[k] = -0.5*(42 + 9*40) = -201
sum_{k<l} J[k,l] = 18*10 = 180
H = 141 - 201 + 180 = 120 = E(0) = c       OK
```

`src/ising.py::qubo_to_ising` implements these formulas. The test
`tests/test_ising.py` verifies them on a hand-computable 2-variable QUBO and
on all 512 states of the 3x3 instance (max error 0).

---

## 4. QAOA circuit construction

The cost Hamiltonian is `H_C = cI + sum h Z + sum_{k<l} J Z Z`. The constant
`cI` contributes only a global phase, so it is dropped from the circuit and
restored when converting expectations back to QUBO energies.

### Normalisation

Coefficients grow with `A` (for `A=100` the largest coefficient is `104`). We
divide by

```
lambda = max( max_k |h[k]|, max_{k,l} |J[k,l]| )
```

so `h' = h/lambda`, `J' = J/lambda` and the angles live in
`gamma in [0, 2*pi]`, `beta in [0, pi]`. The true mean QUBO energy of a state
is recovered as `cI + lambda * <H'_C>`. The solver records `lambda` in
`metadata["normalization_scale"]`.

### Gate identities (Qiskit conventions)

```
exp(-i gamma h[k] Z[k])          = RZ(2 gamma h'[k])      on qubit k
exp(-i gamma J[k,l] Z[k]Z[l])    = RZZ(2 gamma J'[k,l])   on qubits k,l
exp(-i beta sum_k X[k])          = product_k RX(2 beta)
```

because `RZ(theta) = exp(-i theta Z/2)` and
`RZZ(theta) = exp(-i theta Z (x) Z/2)`. The p-layer state is

```
|psi> = prod_{l=1..p} exp(-i beta_l H_M) exp(-i gamma_l H_C) |+>^N
```

with `H_M = sum_k X[k]` and `|+>^N` prepared by `H` on every qubit.
`src/solvers/qaoa.py::build_qaoa_circuit` generates this circuit from the
coefficients of the CURRENT instance; no circuit is hard-coded for 3x3. For
the built-in instance there are 18 `RZZ` gates per layer (36 for `p=2`).

### Parameter optimisation

`scipy.optimize.minimize(method="COBYLA")` minimises the EXACT statevector
expectation of `H'_C`, which is deterministic:

```
E_i = h'.s_i + sum_{k<l} J'[k,l] s_i[k] s_i[l]      (precomputed once)
<H'_C> = sum_i |amplitude_i|^2 * E_i
```

`src/solvers/qaoa.py::cost_energy_vector` precomputes `E_i` for all `2^N`
basis states, so each optimiser evaluation only needs one statevector and one
dot product. The solver verifies `cI + lambda*E_i == QUBO_energy(x_i)` for all
states and records the worst error as
`metadata["hamiltonian_consistency_error"]` (observed ~4e-14).

### Shot sampling and bit ordering

After optimisation the same angles are used to build a measured circuit run on
`qiskit_aer.AerSimulator` with `seed_simulator=seed` and the configured
`shots`. Qiskit prints counts keys in big-endian DISPLAY order: the RIGHTMOST
character is qubit 0. Variable `k` is mapped to qubit `k`, hence

```
x[k] = int(key[::-1][k])
```

and `s[k] = 1 - 2*x[k]`, consistent with `x = (1-s)/2`. The test
`tests/test_qaoa.py::test_real_sampling_decodes_to_prepared_basis_state`
prepares a known basis state on a real Aer backend and decodes every shot;
`test_statevector_ordering_matches_ising_energy_vector` checks that the
integer-indexed statevector amplitudes and the decoded bitstrings produce the
same energy.

### Reported statistics (raw samples, no repair)

```
feasible_ratio     = (# shots satisfying all assignment constraints) / shots
optimal_hit_rate   = (# shots that are feasible AND have cost == exact optimum) / shots
best_feasible_cost = min cost among sampled feasible states
```

The exact optimum used for the hit rate comes from
`scipy.optimize.linear_sum_assignment` ONLY as an evaluation metric; it never
modifies the QAOA samples (`metadata["reference_note"]`). If no feasible shot
is observed, the solver returns `feasible=False`, `assignment=None`,
`objective_cost=None`, and `constraint_repair_applied=False`. No hybrid
"repair" solver is implemented in this project.

---

## 5. What is and is not verified

Verified by executable code:

- algebraic identity `E_original == E_QUBO == E_Ising` on all 512 states;
- exact optimum cost 6 by exhaustive enumeration of permutations;
- Hungarian == brute force on random 2x2, 3x3, 4x4 instances;
- QAOA circuit has `N = n^2` qubits and `n^2 (n-1)` two-qubit `RZZ` gates per layer;
- reproducibility under a fixed Aer seed;
- resource limits: brute force refuses `N > 16`, QAOA refuses `N > 16` qubits.

The number of ZZ interaction pairs for general `n` is
`2 * n * C(n,2) = n^2 (n-1)`, i.e. 18 for `n=3`, 48 for `n=4`, 100 for `n=5`.

NOT claimed:

- any quantum speedup or quantum advantage;
- any execution on real quantum hardware (all results are `AerSimulator`);
- any optimality guarantee for QAOA or simulated annealing;
- any result for `n=5` (25 qubits) - it was skipped for the resource reason
  recorded in `results/raw/resource_skips.json`.
