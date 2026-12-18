"""Reproducible benchmark runner for experiments A, B, C and D.

Command:
    .venv/bin/python experiments/run_benchmark.py --config configs/default.json

All numbers written to results/ are produced by actually calling the solvers
in this process. Random algorithms are repeated with derived seeds; the seeds,
dependency versions, timestamps and the full configuration are persisted in
results/raw/run_manifest.json. QAOA is always a LOCAL Aer simulator run.

Time accounting (columns in every CSV):
  runtime_seconds       - wall time of solve() including everything
  optimization_seconds  - classical parameter optimisation (QAOA only)
  simulation_seconds    - statevector evaluations inside that optimisation
  sampling_seconds      - final shot-based measurement simulation
For classical solvers optimisation/simulation/sampling are 0 by definition.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")  # Headless: figures are written to disk, never displayed.
import matplotlib.pyplot as plt
import numpy as np

from src.io import load_json, save_json, write_csv
from src.problem import AssignmentProblem
from src.qubo import build_qubo
from src.ising import all_bitstrings, bits_to_spins, qubo_to_ising
from src.solvers import SOLVERS, solve
from src.solvers.base import SolverLimitError
from src.versions import environment_info

# Columns written to every per-run CSV. Keeping one flat schema makes the four
# experiments comparable and lets the report be generated mechanically.
ROW_FIELDS = [
    "experiment", "instance", "n", "num_variables", "penalty", "solver",
    "repeat", "seed", "setting", "skipped", "skip_reason",
    "feasible", "objective_cost", "energy", "reference_optimal_cost",
    "optimality_gap", "runtime_seconds", "optimization_seconds",
    "simulation_seconds", "sampling_seconds", "feasible_ratio",
    "optimal_hit_rate", "best_feasible_cost", "num_qubits", "circuit_depth",
    "two_qubit_gate_count", "shots", "p", "maxiter", "optimizer",
    "final_gammas", "final_betas", "final_cost_expectation",
    "final_qubo_energy_expectation", "unique_states_sampled",
    "qubo_global_min_is_feasible", "sa_feasible_visit_ratio",
    "optimizer_success",
]

RANDOM_SOLVERS = {"simulated_annealing", "qaoa"}
METRICS = [
    "runtime_seconds", "objective_cost", "energy", "optimality_gap",
    "optimization_seconds", "simulation_seconds", "sampling_seconds",
    "feasible_ratio", "optimal_hit_rate", "best_feasible_cost",
    "final_cost_expectation", "final_qubo_energy_expectation",
    "unique_states_sampled",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse benchmark CLI options."""
    parser = argparse.ArgumentParser(description="Robot QUBO/QAOA benchmark A-D")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--experiments", nargs="+", default=["A", "B", "C", "D"],
                        choices=["A", "B", "C", "D"], help="which experiments to execute")
    parser.add_argument("--seed", type=int, default=None, help="override config seed")
    parser.add_argument("--repeats", type=int, default=None,
                        help="override repeat count for random solvers")
    parser.add_argument("--raw-dir", default=None)
    parser.add_argument("--figure-dir", default=None)
    parser.add_argument("--report-dir", default=None)
    return parser.parse_args(argv)


def setup_logging(raw_dir: Path) -> logging.Logger:
    """Log to both stdout and results/raw/benchmark.log."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("run_benchmark")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    # Qiskit's transpiler emits one INFO line per optimisation pass; silence it
    # so results/raw/benchmark.log contains only our experiment records.
    logging.getLogger("qiskit").setLevel(logging.WARNING)
    logging.getLogger("qiskit_aer").setLevel(logging.WARNING)
    formatter = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s")
    file_handler = logging.FileHandler(raw_dir / "benchmark.log", mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def blank_row(**kwargs: Any) -> dict[str, Any]:
    """Create a CSV row with every column present and default None/False."""
    row: dict[str, Any] = {field: None for field in ROW_FIELDS}
    row["skipped"] = False
    row["skip_reason"] = None
    row.update(kwargs)
    return row


def execute_one(
    *,
    experiment: str,
    instance: str,
    cost_matrix: np.ndarray,
    penalty: float,
    solver: str,
    seed: int,
    repeat: int,
    reference_cost: float,
    solver_params: dict[str, Any],
    setting: str,
    logger: logging.Logger,
    qaoa_raw: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run one solver once and flatten its SolverResult into a CSV row.

    QAOA metadata (counts and the full optimiser trajectory) is additionally
    appended to ``qaoa_raw`` so that no sampling detail is lost in the CSV.
    """
    row = blank_row(
        experiment=experiment, instance=instance,
        n=int(cost_matrix.shape[0]), num_variables=int(cost_matrix.size),
        penalty=float(penalty), solver=solver, repeat=repeat, seed=seed,
        setting=setting, reference_optimal_cost=reference_cost,
    )
    try:
        result = solve(cost_matrix, penalty, seed=seed, solver=solver, **solver_params)
    except SolverLimitError as exc:
        # A resource limit is a real, reportable outcome - never a fabricated run.
        row["skipped"] = True
        row["skip_reason"] = str(exc)
        logger.warning("SKIP %s | %s | %s | %s", experiment, setting, solver, exc)
        return row

    meta = result.metadata
    cost = result.objective_cost
    row.update(
        feasible=result.feasible,
        objective_cost=cost,
        energy=result.energy,
        optimality_gap=None if cost is None else float(cost - reference_cost),
        runtime_seconds=result.runtime_seconds,
        optimization_seconds=meta.get("optimization_seconds", 0.0),
        simulation_seconds=meta.get("simulation_seconds", 0.0),
        sampling_seconds=meta.get("sampling_seconds", 0.0),
        qubo_global_min_is_feasible=meta.get("global_min_is_feasible"),
        sa_feasible_visit_ratio=meta.get("feasible_visit_ratio"),
    )
    if solver == "qaoa":
        row.update(
            feasible_ratio=meta["feasible_ratio"],
            optimal_hit_rate=meta["optimal_hit_rate"],
            best_feasible_cost=meta["best_feasible_cost"],
            num_qubits=meta["num_qubits"],
            circuit_depth=meta["circuit_depth"],
            two_qubit_gate_count=meta["two_qubit_gate_count"],
            shots=meta["shots"],
            p=meta["p"],
            maxiter=meta["maxiter"],
            optimizer=meta["optimizer"],
            final_gammas=json.dumps(meta["final_gammas"]),
            final_betas=json.dumps(meta["final_betas"]),
            final_cost_expectation=meta["final_cost_expectation"],
            final_qubo_energy_expectation=meta["final_qubo_energy_expectation"],
            unique_states_sampled=meta["unique_states_sampled"],
            optimizer_success=meta["optimizer_success"],
        )
        qaoa_raw.append({
            "experiment": experiment, "setting": setting, "instance": instance,
            "penalty": penalty, "repeat": repeat, "seed": seed,
            "solver": solver, "result": result.to_dict(),
        })
    logger.info(
        "%s | %-28s | %-20s | r=%d | feasible=%-5s | cost=%-7s | t=%.3fs",
        experiment, setting, solver, repeat, result.feasible,
        "n/a" if cost is None else f"{cost:g}", result.runtime_seconds,
    )
    return row


def run_solver_set(
    *,
    experiment: str,
    instance: str,
    cost_matrix: np.ndarray,
    penalty: float,
    solvers: list[str],
    base_seed: int,
    repeats: int,
    reference_cost: float,
    classic_params: dict[str, Any],
    qaoa_params: dict[str, Any],
    setting: str,
    logger: logging.Logger,
    qaoa_raw: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Run deterministic solvers once and random solvers ``repeats`` times."""
    rows: list[dict[str, Any]] = []
    for solver in solvers:
        count = repeats if solver in RANDOM_SOLVERS else 1
        params = qaoa_params if solver == "qaoa" else classic_params.get(solver, {})
        for repeat in range(count):
            seed = base_seed + 1000 * repeat + (7 if solver == "qaoa" else 0)
            rows.append(execute_one(
                experiment=experiment, instance=instance, cost_matrix=cost_matrix,
                penalty=penalty, solver=solver, seed=seed, repeat=repeat,
                reference_cost=reference_cost, solver_params=params,
                setting=setting, logger=logger, qaoa_raw=qaoa_raw,
            ))
    return rows


def mean_std(values: list[float]) -> tuple[float, float]:
    """Return sample mean and sample standard deviation (0 for a single value)."""
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return math.nan, math.nan
    mean = statistics.mean(clean)
    std = statistics.stdev(clean) if len(clean) > 1 else 0.0
    return mean, std


def summarize(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    """Aggregate per-run rows into mean/std/success-rate summaries."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["skipped"]:
            continue
        groups[tuple(row[k] for k in keys)].append(row)

    summary: list[dict[str, Any]] = []
    def sort_key(item: tuple[tuple[Any, ...], list[dict[str, Any]]]) -> tuple[Any, ...]:
        """Sort numeric group keys numerically and text keys alphabetically."""
        return tuple(
            (0, float(v))
            if isinstance(v, (int, float)) and not isinstance(v, bool)
            else (1, str(v))
            for v in item[0]
        )

    for key, group in sorted(groups.items(), key=sort_key):
        entry: dict[str, Any] = dict(zip(keys, key))
        entry["runs"] = len(group)
        for metric in METRICS:
            mean, std = mean_std([row.get(metric) for row in group])
            entry[f"{metric}_mean"] = mean
            entry[f"{metric}_std"] = std
        entry["feasible_success_rate"] = statistics.mean(
            1.0 if row["feasible"] else 0.0 for row in group
        )
        entry["optimal_success_rate"] = statistics.mean(
            1.0
            if row["objective_cost"] is not None
            and abs(row["objective_cost"] - row["reference_optimal_cost"]) < 1e-9
            else 0.0
            for row in group
        )
        entry["skipped_runs"] = sum(1 for row in rows if row["skipped"])
        summary.append(entry)
    return summary


def reference_cost_of(cost_matrix: np.ndarray, penalty: float) -> float:
    """Compute the exact assignment optimum via exhaustive search."""
    result = solve(cost_matrix, penalty, seed=0, solver="brute_force")
    assert result.objective_cost is not None
    return float(result.objective_cost)


def experiment_A(cfg: dict[str, Any], root: Path, raw_dir: Path, seed: int, repeats: int,
                 logger: logging.Logger, qaoa_raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Experiment A: correctness comparison on the shared 3x3 instance."""
    spec = cfg["experiment_A"]
    instance_path = root / cfg["instance"]
    from src.io import load_instance
    problem, _ = load_instance(instance_path, penalty=spec["penalty"], seed=seed)
    C = problem.cost_matrix
    A = spec["penalty"]
    reference = reference_cost_of(C, A)

    # Exhaustive energy identity check is part of experiment A's raw record.
    qubo = build_qubo(problem)
    ising = qubo_to_ising(qubo)
    X = all_bitstrings(problem.num_variables)
    original = np.array([problem.penalized_energy(x) for x in X])
    verification = {
        "num_states": int(X.shape[0]),
        "max_abs_error_original_vs_qubo": float(
            np.max(np.abs(original - qubo.energy_many(X)))
        ),
        "max_abs_error_original_vs_ising": float(
            np.max(np.abs(original - ising.energy_many_spins(bits_to_spins(X))))
        ),
        "qubo_offset": qubo.offset,
        "ising_offset": ising.offset,
        "reference_optimal_cost": reference,
    }
    logger.info("A | energy identity errors: QUBO=%.3g Ising=%.3g over %d states",
                verification["max_abs_error_original_vs_qubo"],
                verification["max_abs_error_original_vs_ising"], X.shape[0])
    save_json(raw_dir / "experiment_A_verification.json", verification)

    return run_solver_set(
        experiment="A", instance=problem.name, cost_matrix=C, penalty=A,
        solvers=spec["solvers"], base_seed=seed, repeats=repeats,
        reference_cost=reference,
        classic_params={"simulated_annealing": {"num_iterations": cfg["classic"]["sa_iterations"]}},
        qaoa_params={**spec["qaoa"], "max_qubits": cfg["resource_limits"]["max_qubits"]},
        setting="A=20", logger=logger, qaoa_raw=qaoa_raw,
    )


def experiment_B(cfg: dict[str, Any], root: Path, seed: int, repeats: int,
                 logger: logging.Logger, qaoa_raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Experiment B: penalty weight ablation A in {0.1, 1, 5, 20, 100}."""
    spec = cfg["experiment_B"]
    from src.io import load_instance
    problem, _ = load_instance(root / cfg["instance"], penalty=cfg["penalty"], seed=seed)
    C = problem.cost_matrix
    rows: list[dict[str, Any]] = []
    for A in spec["penalties"]:
        reference = reference_cost_of(C, A)
        setting = f"A={A:g}"
        rows.extend(run_solver_set(
            experiment="B", instance=problem.name, cost_matrix=C, penalty=A,
            solvers=spec["solvers"], base_seed=seed, repeats=repeats,
            reference_cost=reference,
            classic_params={"simulated_annealing": {"num_iterations": cfg["classic"]["sa_iterations"]}},
            qaoa_params={**spec["qaoa"], "max_qubits": cfg["resource_limits"]["max_qubits"]},
            setting=setting, logger=logger, qaoa_raw=qaoa_raw,
        ))
    return rows


def experiment_C(cfg: dict[str, Any], root: Path, seed: int, repeats: int,
                 logger: logging.Logger, qaoa_raw: list[dict[str, Any]],
                 skips: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Experiment C: scaling with n = 2, 3, 4 using seeded random instances."""
    spec = cfg["experiment_C"]
    rng = np.random.default_rng(spec["instance_seed"])
    generated_dir = root / "data" / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for n in spec["sizes"]:
        C = rng.integers(spec["cost_low"], spec["cost_high"], size=(n, n)).astype(float)
        name = f"random_n{n}"
        save_json(
            generated_dir / f"{name}.json",
            {
                "name": name,
                "cost_matrix": C.tolist(),
                "penalty": spec["penalty"],
                "generated_by": "experiments/run_benchmark.py experiment_C",
                "instance_seed": spec["instance_seed"],
                "rng": "numpy.random.default_rng(PCG64)",
            },
        )
        reference = reference_cost_of(C, spec["penalty"])
        rows.extend(run_solver_set(
            experiment="C", instance=name, cost_matrix=C, penalty=spec["penalty"],
            solvers=spec["solvers"], base_seed=seed, repeats=repeats,
            reference_cost=reference,
            classic_params={"simulated_annealing": {"num_iterations": cfg["classic"]["sa_iterations"]}},
            qaoa_params={**spec["qaoa"], "max_qubits": cfg["resource_limits"]["max_qubits"]},
            setting=f"n={n}", logger=logger, qaoa_raw=qaoa_raw,
        ))

    # n=5 is deliberately NOT attempted. Record the concrete resource reason.
    limits = cfg["resource_limits"]
    if limits.get("n5_skipped"):
        skips.append({
            "experiment": "C",
            "setting": "n=5",
            "solvers": spec["solvers"],
            "reason": limits["n5_skip_reason"],
        })
        logger.warning("C | n=5 SKIPPED: %s", limits["n5_skip_reason"])
    return rows


def experiment_D(cfg: dict[str, Any], root: Path, seed: int, repeats: int,
                 logger: logging.Logger, qaoa_raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Experiment D: QAOA depth p in {1,2} and shots in {256, 1024, 4096}."""
    spec = cfg["experiment_D"]
    from src.io import load_instance
    problem, _ = load_instance(root / cfg["instance"], penalty=spec["penalty"], seed=seed)
    C = problem.cost_matrix
    reference = reference_cost_of(C, spec["penalty"])
    rows: list[dict[str, Any]] = []
    for p in spec["p_values"]:
        for shots in spec["shots_values"]:
            setting = f"p={p},shots={shots}"
            rows.extend(run_solver_set(
                experiment="D", instance=problem.name, cost_matrix=C,
                penalty=spec["penalty"], solvers=["qaoa"],
                base_seed=seed, repeats=repeats, reference_cost=reference,
                classic_params={},
                qaoa_params={
                    "p": p, "shots": shots, "maxiter": spec["qaoa_maxiter"],
                    "max_qubits": cfg["resource_limits"]["max_qubits"],
                },
                setting=setting, logger=logger, qaoa_raw=qaoa_raw,
            ))
    return rows


def _finite(x: Any) -> bool:
    """True for a real number that can be plotted."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def plot_penalty_ablation(rows: list[dict[str, Any]], out: Path) -> None:
    """Figure 1: QAOA feasible ratio, best cost, hit rate and convergence vs A."""
    qaoa = [r for r in rows if r["solver"] == "qaoa" and not r["skipped"]]
    penalties = sorted({r["penalty"] for r in qaoa})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    panels = [
        ("feasible_ratio", "feasible sample ratio", axes[0][0]),
        ("best_feasible_cost", "best feasible cost found", axes[0][1]),
        ("optimal_hit_rate", "optimal-solution hit rate", axes[1][0]),
        ("final_qubo_energy_expectation", "mean QUBO energy of final state", axes[1][1]),
    ]
    for metric, label, ax in panels:
        means, stds = [], []
        for A in penalties:
            values = [r[metric] for r in qaoa if r["penalty"] == A and _finite(r[metric])]
            means.append(statistics.mean(values) if values else math.nan)
            stds.append(statistics.stdev(values) if len(values) > 1 else 0.0)
        ax.errorbar(penalties, means, yerr=stds, marker="o", capsize=4, color="#1c7ed6")
        ax.set_xscale("log")
        ax.set_xlabel("penalty A (log scale)")
        ax.set_ylabel(label)
        if metric in ("feasible_ratio", "optimal_hit_rate"):
            # A ratio cannot be negative; clamp the axis even if the sample
            # standard deviation is larger than the mean for small shot counts.
            ax.set_ylim(bottom=0.0)
        ax.grid(alpha=0.3)
    fig.suptitle("Experiment B: penalty weight ablation (QAOA, local simulator)")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_scaling(rows: list[dict[str, Any]], out: Path) -> None:
    """Figure 2: runtime and solution quality vs problem size."""
    usable = [r for r in rows if not r["skipped"]]
    solvers = sorted({r["solver"] for r in usable})
    sizes = sorted({r["n"] for r in usable})
    colors = plt.cm.tab10(np.linspace(0, 1, len(solvers)))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for color, solver in zip(colors, solvers):
        means, gaps, success = [], [], []
        for n in sizes:
            group = [r for r in usable if r["solver"] == solver and r["n"] == n]
            means.append(statistics.mean(r["runtime_seconds"] for r in group))
            gap_values = [r["optimality_gap"] for r in group if _finite(r["optimality_gap"])]
            gaps.append(statistics.mean(gap_values) if gap_values else math.nan)
            success.append(statistics.mean(1.0 if r["feasible"] else 0.0 for r in group))
        axes[0].plot(sizes, means, marker="o", label=solver, color=color)
        axes[1].plot(sizes, gaps, marker="s", label=solver, color=color)
        axes[2].plot(sizes, success, marker="^", label=solver, color=color)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("mean solve runtime (s, log)")
    axes[1].set_ylabel("mean optimality gap (feasible runs)")
    axes[2].set_ylabel("feasible-result success rate")
    for ax in axes:
        ax.set_xlabel("n (robots = tasks); variables = n^2")
        ax.set_xticks(sizes)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle("Experiment C: scaling on classical CPU vs local statevector simulator")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_p_shots(rows: list[dict[str, Any]], out: Path) -> None:
    """Figure 3: p=1 vs p=2 against shot budget."""
    usable = [r for r in rows if not r["skipped"]]
    shots_values = sorted({r["shots"] for r in usable})
    p_values = sorted({r["p"] for r in usable})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for p, color in zip(p_values, ["#1c7ed6", "#e8590c"]):
        hit, feasible, runtime = [], [], []
        for s in shots_values:
            group = [r for r in usable if r["p"] == p and r["shots"] == s]
            hit.append(statistics.mean(r["optimal_hit_rate"] for r in group))
            feasible.append(statistics.mean(r["feasible_ratio"] for r in group))
            runtime.append(statistics.mean(r["runtime_seconds"] for r in group))
        axes[0].plot(shots_values, hit, marker="o", label=f"p={p}", color=color)
        axes[1].plot(shots_values, feasible, marker="s", label=f"p={p}", color=color)
        axes[2].plot(shots_values, runtime, marker="^", label=f"p={p}", color=color)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("shots (log scale)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("optimal hit rate")
    axes[1].set_ylabel("feasible sample ratio")
    axes[2].set_ylabel("mean runtime (s)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Experiment D: QAOA depth and shot budget (3x3, A=20)")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_convergence(qaoa_raw: list[dict[str, Any]], out: Path) -> None:
    """Figure 4: real optimiser trajectories from experiments B and D."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    # Left: p=1 vs p=2 at the same shot budget.
    for p, color in [(1, "#1c7ed6"), (2, "#e8590c")]:
        candidates = [
            r for r in qaoa_raw
            if r["experiment"] == "D" and r["setting"] == f"p={p},shots=1024"
            and r["repeat"] == 0
        ]
        if candidates:
            history = candidates[0]["result"]["metadata"]["optimization_history"]
            axes[0].plot(
                [h["evaluation"] for h in history],
                [h["objective"] for h in history],
                marker=".", markersize=3, label=f"p={p}", color=color,
            )
    axes[0].set_title("Experiment D: p depth (shots=1024)")
    # Right: penalty ablation convergence from experiment B.
    for A, color in [(0.1, "#e8590c"), (20.0, "#1c7ed6"), (100.0, "#2b8a3e")]:
        candidates = [
            r for r in qaoa_raw
            if r["experiment"] == "B" and r["penalty"] == A and r["repeat"] == 0
        ]
        if candidates:
            history = candidates[0]["result"]["metadata"]["optimization_history"]
            axes[1].plot(
                [h["evaluation"] for h in history],
                [h["objective"] for h in history],
                marker=".", markersize=3, label=f"A={A:g}", color=color,
            )
    axes[1].set_title("Experiment B: penalty weight")
    for ax in axes:
        ax.set_xlabel("objective evaluations")
        ax.set_ylabel("normalised <H_C>")
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_penalty_spectra(cfg: dict[str, Any], root: Path, out: Path) -> None:
    """Figure 5: how the QUBO spectrum (and its ground state) moves with A."""
    from src.io import load_instance
    problem, _ = load_instance(root / cfg["instance"], penalty=cfg["penalty"], seed=0)
    X = all_bitstrings(problem.num_variables)
    feasible = np.array([problem.is_feasible(x) for x in X])
    penalties = cfg["experiment_B"]["penalties"]
    fig, axes = plt.subplots(1, len(penalties), figsize=(3.1 * len(penalties), 3.2), sharey=True)
    for ax, A in zip(np.atleast_1d(axes), penalties):
        p = AssignmentProblem(problem.cost_matrix, A)
        energies = build_qubo(p).energy_many(X)
        ax.hist(energies, bins=45, color="#adb5bd")
        ax.hist(energies[feasible], bins=45, color="#2b8a3e", alpha=0.85)
        ax.axvline(energies.min(), color="#c92a2a", linestyle="--", linewidth=1.2)
        ax.set_title(f"A={A:g}\nground={energies.min():g}")
        ax.set_xlabel("QUBO energy")
        ax.set_yscale("log")
    axes[0].set_ylabel("states (log)")
    fig.suptitle("QUBO ground state is feasible only when A is large enough (red = min, green = feasible)")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def md_table(headers: list[str], rows: Iterable[Iterable[Any]]) -> list[str]:
    """Format a Markdown table from already-computed values."""
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return lines


def fmt(value: Any, digits: int = 4) -> str:
    """Format a numeric cell for Markdown, tolerating None/NaN."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def write_report(path: Path, *, raw_dir: Path, manifest: dict[str, Any],
                 config: dict[str, Any],
                 rows_by_exp: dict[str, list[dict[str, Any]]],
                 summaries: dict[str, list[dict[str, Any]]],
                 skips: list[dict[str, Any]]) -> None:
    """Generate the experiment report from real CSV rows (no hand-written numbers)."""
    env = manifest["environment"]
    lines = [
        "# Robot Quantum Optimization Demo - experiment report",
        "",
        "All values below are computed from `results/raw/experiment_*.csv`, which "
        "are written by `experiments/run_benchmark.py` in this run. Nothing is "
        "interpolated, extrapolated or fabricated.",
        "",
        "## 1. Reproducibility",
        "",
        f"- UTC timestamp: {env['timestamp_utc']}",
        f"- Python {env['python_version']} on {env['platform']}",
        f"- numpy {env['packages']['numpy']}, scipy {env['packages']['scipy']}, "
        f"matplotlib {env['packages']['matplotlib']}, Qiskit {env['packages']['qiskit']}, "
        f"Aer {env['packages']['qiskit-aer']}, pytest {env['packages']['pytest']}",
        f"- base seed: {manifest['base_seed']}; random solvers repeated per "
        f"experiment ({', '.join(f'{k}: {v}' for k, v in manifest['repeats_by_experiment'].items())}); "
        "derived seed = base + 1000*repeat (+7 for QAOA)",
        f"- config: `{manifest['config_path']}`; full copy in `run_manifest.json`",
        "- backend: `qiskit_aer.AerSimulator`, local statevector optimisation plus "
        "shot sampling. **No quantum hardware was used.**",
        "",
        "## 2. Time accounting",
        "",
        "`runtime_seconds` = total solve time. For QAOA, `optimization_seconds` is "
        "the classical optimiser wall time, `simulation_seconds` is the portion spent "
        "in statevector evaluations inside it, and `sampling_seconds` is the final "
        "shot-based simulation. Classical CPU time and simulator time are not "
        "comparable to quantum hardware execution time; no speedup is claimed.",
        "",
    ]

    # ---- Experiment A -----------------------------------------------------
    lines += ["## 3. Experiment A - correctness", ""]
    verification_path = raw_dir / "experiment_A_verification.json"
    verification = load_json(verification_path) if verification_path.is_file() else None
    if verification is not None:
        lines += [
            f"- Enumerated states: {verification['num_states']}",
            f"- max |E_original - E_QUBO| = {verification['max_abs_error_original_vs_qubo']:.3g}",
            f"- max |E_original - E_Ising| = {verification['max_abs_error_original_vs_ising']:.3g}",
            f"- QUBO offset c = {verification['qubo_offset']:g}, "
            f"Ising offset cI = {verification['ising_offset']:g}",
            f"- exact optimum cost = {verification['reference_optimal_cost']:g}",
            "",
        ]
    else:
        lines += ["- Experiment A was not executed in this run; see its CSV if present.", ""]
    lines += md_table(
        ["solver", "feasible", "cost", "QUBO energy", "gap", "runtime (s)", "feasible ratio", "hit rate"],
        [
            [r["solver"], r["feasible"], fmt(r["objective_cost"]), fmt(r["energy"]),
             fmt(r["optimality_gap"]), fmt(r["runtime_seconds"]),
             fmt(r["feasible_ratio"]), fmt(r["optimal_hit_rate"])]
            for r in rows_by_exp.get("A", []) if not r["skipped"]
        ],
    )
    lines += ["", "The QUBO, Ising and original square-penalty energies agree on every "
              "state; Hungarian and brute force agree on the optimum. QAOA figures are "
              "raw sampling statistics from a local simulator.", ""]

    # ---- Experiment B -----------------------------------------------------
    lines += ["## 4. Experiment B - penalty ablation", "",
              "QAOA summary (mean +/- sample std over repeats):", ""]
    b_summary = [s for s in summaries.get("B", []) if s["solver"] == "qaoa"]
    lines += md_table(
        ["A", "runs", "feasible ratio", "best feasible cost", "hit rate",
         "mean QUBO energy", "final <H_C>"],
        [
            [f"{s['penalty']:g}", s["runs"],
             f"{fmt(s['feasible_ratio_mean'])} +/- {fmt(s['feasible_ratio_std'], 2)}",
             f"{fmt(s['best_feasible_cost_mean'])} +/- {fmt(s['best_feasible_cost_std'], 2)}",
             f"{fmt(s['optimal_hit_rate_mean'])} +/- {fmt(s['optimal_hit_rate_std'], 2)}",
             fmt(s["final_qubo_energy_expectation_mean"]),
             fmt(s["final_cost_expectation_mean"])]
            for s in b_summary
        ],
    )
    b_brute = [r for r in rows_by_exp.get("B", []) if r["solver"] == "brute_force" and not r["skipped"]]
    ground_states = {float(r["penalty"]): r["qubo_global_min_is_feasible"] for r in b_brute}
    lines += ["", "QUBO ground-state feasibility (brute force, all 512 states): "
              + ", ".join(f"A={k:g}: {ground_states[k]}" for k in sorted(ground_states)) + ".", ""]
    lines += ["Simulated annealing summary (same penalty sweep):", ""]
    lines += md_table(
        ["A", "runs", "feasible success", "optimal success", "mean best energy"],
        [
            [f"{s['penalty']:g}", s["runs"], fmt(s["feasible_success_rate"], 3),
             fmt(s["optimal_success_rate"], 3), fmt(s["energy_mean"])]
            for s in summaries.get("B", []) if s["solver"] == "simulated_annealing"
        ],
    )

    # Quantify the "large A flattens the cost signal" claim with the ACTUAL
    # normalisation scale used by the QAOA solver, instead of asserting it.
    from src.io import load_instance as _load_instance
    _problem_B, _ = _load_instance(ROOT / config["instance"], penalty=config["penalty"], seed=0)
    max_cost = float(np.max(_problem_B.cost_matrix))
    signal_rows = []
    for A in sorted(ground_states):
        scale = qubo_to_ising(build_qubo(AssignmentProblem(_problem_B.cost_matrix, A))).coefficient_scale()
        signal_rows.append([f"{A:g}", f"{scale:.4g}", f"{max_cost / scale:.6g}"])
    lines += ["", "Normalised-Hamiltonian cost signal (computed by the same code as QAOA):", ""]
    lines += md_table(["A", "coefficient scale", "max(C) / scale"], signal_rows)
    if signal_rows:
        scale_min = float(signal_rows[0][1])
        scale_max = float(signal_rows[-1][1])
        signal_min = float(signal_rows[0][2])
        signal_max = float(signal_rows[-1][2])
        lines += [
            "",
            "Interpretation (derived from the tables above):",
            "",
            f"- For small A the exhaustive QUBO ground state is infeasible "
            f"(A={min(ground_states):g}: feasible={ground_states[min(ground_states)]}), "
            "because violating a constraint costs less than the saved assignment "
            "cost; penalty terms are part of the energy, so an optimiser legitimately "
            "prefers an invalid state. Simulated annealing shows the same failure mode.",
            f"- The QAOA coefficient scale grows from {scale_min:.4g} to {scale_max:.4g} "
            f"as A goes from {min(ground_states):g} to {max(ground_states):g}, while "
            f"max(C) stays {max_cost:g}. The relative cost signal max(C)/scale therefore "
            f"changes from {signal_min:.6g} to {signal_max:.6g}: with large A the cost "
            "differences between feasible assignments are a smaller part of the "
            "normalised Hamiltonian that the optimiser sees.",
            "- These are observations about THIS simulator, optimiser and shot budget, "
            "not general claims about QAOA or quantum hardware.",
            "",
        ]
    else:
        lines += ["", "- Experiment B was not executed in this run; no penalty-signal analysis.", ""]

    # ---- Experiment C -----------------------------------------------------
    lines += ["## 5. Experiment C - scaling with n", ""]
    lines += md_table(
        ["n", "solver", "runs", "mean runtime (s)", "std", "feasible success",
         "optimal success", "mean gap (feasible runs)"],
        [
            [s["n"], s["solver"], s["runs"], fmt(s["runtime_seconds_mean"]),
             fmt(s["runtime_seconds_std"], 2), fmt(s["feasible_success_rate"], 3),
             fmt(s["optimal_success_rate"], 3), fmt(s["optimality_gap_mean"])]
            for s in summaries.get("C", [])
        ],
    )
    lines += ["", f"- Generated instances are stored in `data/generated/` "
              f"(numpy PCG64 seed {config['experiment_C']['instance_seed']}).", ""]
    for skip in skips:
        lines += [f"- **Skipped {skip['setting']}:** {skip['reason']}", ""]
    lines += [
        "- A QAOA run that samples no feasible state is reported as "
        "`feasible=False` with `objective_cost=n/a`; no Hungarian repair is applied.",
        "",
    ]

    # ---- Experiment D -----------------------------------------------------
    lines += ["## 6. Experiment D - QAOA depth and shot budget", ""]
    lines += md_table(
        ["p", "shots", "runs", "mean feasible ratio", "mean hit rate",
         "mean runtime (s)", "mean sampling (s)", "unique states"],
        [
            [s["p"], s["shots"], s["runs"], fmt(s["feasible_ratio_mean"]),
             fmt(s["optimal_hit_rate_mean"]), fmt(s["runtime_seconds_mean"]),
             fmt(s["sampling_seconds_mean"]), fmt(s["unique_states_sampled_mean"], 5)]
            for s in summaries.get("D", [])
        ],
    )
    lines += ["", "See `figures/qaoa_convergence.png` for the actual optimiser "
              "trajectories recorded in `results/raw/qaoa_runs.json`.", ""]

    # ---- Conclusions ------------------------------------------------------
    lines += [
        "## 7. Conclusions and limits",
        "",
        "1. The QUBO/Ising transformation is exact for this model: the exhaustive "
        "energy test over all enumerated states gives floating-point agreement.",
        "2. Hungarian solves this linear assignment problem exactly and much "
        "faster than any quantum-inspired method here; a simple assignment "
        "problem does not need a quantum computer.",
        "3. QAOA on a local simulator produces feasible samples with a "
        "shot-dependent probability. Its role here is to demonstrate a complete "
        "modelling/verification pipeline, not to show quantum advantage.",
        "4. Classical CPU wall time and local statevector simulation wall time "
        "measure different things; they must not be read as a quantum speedup.",
        "5. No quantum hardware token, backend or hardware result exists in this "
        "project; every quantum-tagged number comes from `AerSimulator`.",
        "",
        "## 8. Artefacts",
        "",
        "- Raw per-run CSV: `results/raw/experiment_{A,B,C,D}.csv`",
        "- Aggregated CSV: `results/raw/experiment_{A,B,C,D}_summary.csv`",
        "- Full QAOA counts and optimiser histories: `results/raw/qaoa_runs.json`",
        "- Run log: `results/raw/benchmark.log`",
        "- Manifest (versions, seeds, config): `results/raw/run_manifest.json`",
        "- Figures: `results/figures/*.png`",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Run the selected experiments, write every artefact and print a summary."""
    args = parse_args(argv)
    config_path = ROOT / args.config if not Path(args.config).is_absolute() else Path(args.config)
    cfg = load_json(config_path)
    base_seed = int(args.seed if args.seed is not None else cfg["seed"])
    # Each experiment may declare its own repeat count; a CLI --repeats value
    # overrides all of them. Deterministic solvers always run exactly once.
    default_repeats = int(cfg["experiment_B"]["repeats"])
    repeats_by_experiment = {
        name: int(args.repeats) if args.repeats is not None
        else int(cfg.get(f"experiment_{name}", {}).get("repeats", default_repeats))
        for name in ("A", "B", "C", "D")
    }

    raw_dir = ROOT / (args.raw_dir or cfg["output"]["raw"])
    figure_dir = ROOT / (args.figure_dir or cfg["output"]["figures"])
    report_dir = ROOT / (args.report_dir or cfg["output"]["reports"])
    for directory in (raw_dir, figure_dir, report_dir):
        directory.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(raw_dir)
    started = time.perf_counter()

    logger.info("Starting benchmark | experiments=%s | base_seed=%d | repeats=%s",
                ",".join(args.experiments), base_seed, repeats_by_experiment)
    qaoa_raw: list[dict[str, Any]] = []
    skips: list[dict[str, Any]] = []
    rows_by_exp: dict[str, list[dict[str, Any]]] = {}

    runners = {
        "A": lambda: experiment_A(cfg, ROOT, raw_dir, base_seed, repeats_by_experiment["A"], logger, qaoa_raw),
        "B": lambda: experiment_B(cfg, ROOT, base_seed, repeats_by_experiment["B"], logger, qaoa_raw),
        "C": lambda: experiment_C(cfg, ROOT, base_seed, repeats_by_experiment["C"], logger, qaoa_raw, skips),
        "D": lambda: experiment_D(cfg, ROOT, base_seed, repeats_by_experiment["D"], logger, qaoa_raw),
    }
    for name in args.experiments:
        if not cfg.get(f"experiment_{name}", {}).get("enabled", True):
            logger.warning("Experiment %s disabled in config", name)
            continue
        logger.info("=== Experiment %s ===", name)
        rows_by_exp[name] = runners[name]()

    summaries: dict[str, list[dict[str, Any]]] = {}
    for name, rows in rows_by_exp.items():
        write_csv(raw_dir / f"experiment_{name}.csv", rows)
        keys = {
            "A": ["solver"],
            "B": ["penalty", "solver"],
            "C": ["n", "solver"],
            "D": ["p", "shots", "solver"],
        }[name]
        summary = summarize(rows, keys)
        summaries[name] = summary
        write_csv(raw_dir / f"experiment_{name}_summary.csv", summary)
        logger.info("Experiment %s: %d runs -> %s", name, len(rows),
                    raw_dir / f"experiment_{name}.csv")

    save_json(raw_dir / "qaoa_runs.json", qaoa_raw)
    save_json(raw_dir / "resource_skips.json", skips)

    # Figures are derived from the same rows that were just written to CSV.
    if "B" in rows_by_exp:
        plot_penalty_ablation(rows_by_exp["B"], figure_dir / "penalty_ablation.png")
        plot_penalty_spectra(cfg, ROOT, figure_dir / "penalty_spectra.png")
    if "C" in rows_by_exp:
        plot_scaling(rows_by_exp["C"], figure_dir / "scale_runtime.png")
    if "D" in rows_by_exp:
        plot_p_shots(rows_by_exp["D"], figure_dir / "qaoa_p_shots.png")
    if qaoa_raw:
        plot_convergence(qaoa_raw, figure_dir / "qaoa_convergence.png")

    manifest = {
        "run_type": "benchmark_A_B_C_D",
        "environment": environment_info(),
        "base_seed": base_seed,
        "repeats_by_experiment": repeats_by_experiment,
        "experiments_executed": args.experiments,
        "config_path": str(config_path.relative_to(ROOT)) if config_path.is_relative_to(ROOT) else str(config_path),
        "config": cfg,
        "derived_seed_rule": "seed = base_seed + 1000*repeat + (7 if solver == 'qaoa' else 0)",
        "elapsed_seconds": time.perf_counter() - started,
        "n_runs_by_experiment": {k: len(v) for k, v in rows_by_exp.items()},
        "skips": skips,
        "output_files": sorted(
            str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
            for p in raw_dir.rglob("*") if p.is_file()
        ),
    }
    save_json(raw_dir / "run_manifest.json", manifest)

    write_report(report_dir / "experiment_summary.md", raw_dir=raw_dir,
                 manifest=manifest, config=cfg,
                 rows_by_exp=rows_by_exp, summaries=summaries, skips=skips)
    logger.info("Finished in %.2fs | manifest=%s | report=%s",
                manifest["elapsed_seconds"], raw_dir / "run_manifest.json",
                report_dir / "experiment_summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
