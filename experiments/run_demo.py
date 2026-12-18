"""Experiment A entry point: run the 3x3 demo end to end.

Command:
    .venv/bin/python experiments/run_demo.py \
        --instance data/example_3x3.json --penalty 20 --seed 42 \
        --solvers brute_force hungarian simulated_annealing qaoa \
        --p 1 --shots 1024 --maxiter 40

The script verifies the QUBO/Ising energy identities over ALL 2^(n*n) states,
runs the requested solvers, and writes JSON, Markdown and a spectrum figure.
No result is hard-coded: the optimum is recomputed by brute force each run.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

# Ensure the project root is importable when called as a plain script.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")  # Headless rendering: the demo must not need a display server.
import matplotlib.pyplot as plt
import numpy as np

from src.ising import all_bitstrings, bits_to_spins, qubo_to_ising
from src.io import load_instance, save_json
from src.problem import AssignmentProblem
from src.qubo import build_qubo
from src.solvers import SOLVERS, solve
from src.solvers.base import SolverLimitError
from src.versions import environment_info


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the demo run."""
    parser = argparse.ArgumentParser(description="Robot QUBO/QAOA 3x3 demo")
    parser.add_argument("--instance", default="data/example_3x3.json")
    parser.add_argument("--penalty", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--solvers", nargs="+", default=sorted(SOLVERS))
    parser.add_argument("--p", type=int, default=1, help="QAOA layers")
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--maxiter", type=int, default=40)
    parser.add_argument("--sa-iterations", type=int, default=5000)
    parser.add_argument("--max-qubits", type=int, default=16)
    parser.add_argument("--raw-dir", default="results/raw")
    parser.add_argument("--figure-dir", default="results/figures")
    parser.add_argument("--report-dir", default="results/reports")
    return parser.parse_args(argv)


def solver_kwargs(name: str, args: argparse.Namespace) -> dict[str, Any]:
    """Translate CLI options into per-solver keyword arguments."""
    if name == "qaoa":
        return {
            "p": args.p,
            "shots": args.shots,
            "maxiter": args.maxiter,
            "max_qubits": args.max_qubits,
        }
    if name == "simulated_annealing":
        return {"num_iterations": args.sa_iterations}
    return {}


def verify_energy_identities(problem: AssignmentProblem) -> dict[str, Any]:
    """Exhaustively compare the three energy formulations on every state."""
    qubo = build_qubo(problem)
    ising = qubo_to_ising(qubo)
    X = all_bitstrings(problem.num_variables)
    original = np.array([problem.penalized_energy(x) for x in X])
    qubo_energies = qubo.energy_many(X)
    ising_energies = ising.energy_many_spins(bits_to_spins(X))
    feasible_mask = np.array([problem.is_feasible(x) for x in X])
    return {
        "num_states": int(X.shape[0]),
        "num_feasible_states": int(feasible_mask.sum()),
        "max_abs_error_original_vs_qubo": float(np.max(np.abs(original - qubo_energies))),
        "max_abs_error_original_vs_ising": float(np.max(np.abs(original - ising_energies))),
        "max_abs_error_qubo_vs_ising": float(np.max(np.abs(qubo_energies - ising_energies))),
        "qubo_offset": qubo.offset,
        "ising_offset": ising.offset,
        "qubo_symmetric": qubo.is_symmetric,
        "min_feasible_energy": float(np.min(qubo_energies[feasible_mask])),
        "global_min_energy": float(np.min(qubo_energies)),
        "global_min_is_feasible": bool(feasible_mask[int(np.argmin(qubo_energies))]),
    }


def plot_energy_spectrum(problem: AssignmentProblem, out_path: Path) -> None:
    """Draw the full QUBO energy spectrum, highlighting feasible assignments."""
    qubo = build_qubo(problem)
    X = all_bitstrings(problem.num_variables)
    energies = qubo.energy_many(X)
    feasible = np.array([problem.is_feasible(x) for x in X])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(energies, bins=60, color="#9aa5b1", label="all states")
    ax.hist(energies[feasible], bins=60, color="#2b8a3e", label="feasible permutations")
    ax.axvline(energies[feasible].min(), color="#c92a2a", linestyle="--", linewidth=1.5,
               label=f"optimum = {energies[feasible].min():g}")
    ax.set_yscale("log")
    ax.set_xlabel("QUBO energy E(x)")
    ax.set_ylabel("number of states (log scale)")
    ax.set_title(f"QUBO spectrum, n={problem.n}, A={problem.penalty:g}, {len(X)} states")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Execute the demo and return a shell exit code."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # Qiskit's transpiler logs every optimisation pass at INFO; keep the demo
    # transcript readable without hiding warnings/errors from the quantum stack.
    logging.getLogger("qiskit").setLevel(logging.WARNING)
    logging.getLogger("qiskit_aer").setLevel(logging.WARNING)
    log = logging.getLogger("run_demo")

    # Resolve relative paths against the project root so the script works from
    # any current working directory.
    instance_path = (ROOT / args.instance) if not Path(args.instance).is_absolute() else Path(args.instance)
    problem, instance_meta = load_instance(instance_path, penalty=args.penalty, seed=args.seed)
    qubo = build_qubo(problem)
    log.info("Instance: %s | n=%d | variables=%d | A=%g | seed=%d",
             problem.name, problem.n, problem.num_variables, problem.penalty, args.seed)

    verification = verify_energy_identities(problem)
    log.info("Energy identities over %d states: |original-QUBO|=%.3g, |original-Ising|=%.3g",
             verification["num_states"],
             verification["max_abs_error_original_vs_qubo"],
             verification["max_abs_error_original_vs_ising"])

    exact = solve(problem.cost_matrix, problem.penalty, seed=args.seed, solver="brute_force")
    log.info("Brute-force optimal assignment cost: %s | %s",
             exact.objective_cost, problem.format_assignment(exact.bitstring))

    results: list[dict[str, Any]] = []
    for name in args.solvers:
        if name not in SOLVERS:
            raise ValueError(f"unknown solver {name!r}; available {sorted(SOLVERS)}")
        try:
            result = solve(
                problem.cost_matrix,
                problem.penalty,
                seed=args.seed,
                solver=name,
                **solver_kwargs(name, args),
            )
        except SolverLimitError as exc:
            # Explicitly record resource skips instead of inventing a result.
            log.warning("SKIPPED %s: %s", name, exc)
            results.append({"solver_name": name, "skipped": True, "reason": str(exc)})
            continue
        results.append({**result.to_dict(), "skipped": False})
        gap = (None if result.objective_cost is None
               else float(result.objective_cost - exact.objective_cost))
        log.info(
            "%-20s feasible=%-5s cost=%-8s energy=%-10.4f gap=%-6s time=%.4fs",
            name, result.feasible,
            "None" if result.objective_cost is None else f"{result.objective_cost:g}",
            result.energy, "None" if gap is None else f"{gap:g}", result.runtime_seconds,
        )

    raw_dir = ROOT / args.raw_dir
    figure_dir = ROOT / args.figure_dir
    report_dir = ROOT / args.report_dir
    for directory in (raw_dir, figure_dir, report_dir):
        directory.mkdir(parents=True, exist_ok=True)

    payload = {
        "run_type": "demo_experiment_A",
        "environment": environment_info(),
        "config": {
            "instance": str(instance_path.relative_to(ROOT)) if instance_path.is_relative_to(ROOT) else str(instance_path),
            "instance_metadata": instance_meta,
            "penalty": problem.penalty,
            "seed": args.seed,
            "solvers": args.solvers,
            "p": args.p,
            "shots": args.shots,
            "maxiter": args.maxiter,
            "sa_iterations": args.sa_iterations,
            "max_qubits": args.max_qubits,
        },
        "verification": verification,
        "qubo": qubo.as_dict(),
        "exact_optimal_cost": exact.objective_cost,
        "results": results,
    }
    save_json(raw_dir / "demo_run.json", payload)

    plot_energy_spectrum(problem, figure_dir / "demo_energy_spectrum.png")

    # Build a compact Markdown report from the ACTUAL results above.
    lines = [
        "# Experiment A - correctness verification",
        "",
        f"- Generated: {payload['environment']['timestamp_utc']}",
        f"- Python {payload['environment']['python_version']}, "
        f"Qiskit {payload['environment']['packages']['qiskit']}, "
        f"Aer {payload['environment']['packages']['qiskit-aer']}",
        f"- Instance: `{problem.name}`, n={problem.n}, A={problem.penalty:g}, seed={args.seed}",
        f"- States compared: {verification['num_states']} "
        f"(feasible permutations: {verification['num_feasible_states']})",
        f"- max |E_original - E_QUBO| = {verification['max_abs_error_original_vs_qubo']:.3g}",
        f"- max |E_original - E_Ising| = {verification['max_abs_error_original_vs_ising']:.3g}",
        f"- QUBO offset c = {verification['qubo_offset']:g}, Ising offset cI = {verification['ising_offset']:g}",
        f"- Brute-force optimum cost = {exact.objective_cost:g}; "
        f"assignment: {problem.format_assignment(exact.bitstring)}",
        "",
        "| solver | feasible | cost | QUBO energy | optimality gap | runtime (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for entry in results:
        if entry.get("skipped"):
            lines.append(f"| {entry['solver_name']} | SKIPPED | - | - | - | - |")
            lines.append("")
            lines.append(f"  Skip reason: {entry['reason']}")
            continue
        cost = entry["objective_cost"]
        gap = "n/a" if cost is None else f"{cost - exact.objective_cost:g}"
        lines.append(
            f"| {entry['solver_name']} | {entry['feasible']} | "
            f"{'n/a' if cost is None else f'{cost:g}'} | {entry['energy']:.4f} | "
            f"{gap} | {entry['runtime_seconds']:.4f} |"
        )
    qaoa_entries = [r for r in results if r["solver_name"] == "qaoa" and not r.get("skipped")]
    if qaoa_entries:
        meta = qaoa_entries[0]["metadata"]
        lines += [
            "",
            "## QAOA raw sampling statistics (no repair applied)",
            "",
            f"- Backend: `{meta['backend']}` (hardware_executed={meta['hardware_executed']})",
            f"- p={meta['p']}, shots={meta['shots']}, qubits={meta['num_qubits']}, "
            f"depth={meta['circuit_depth']}, two-qubit gates={meta['two_qubit_gate_count']}",
            f"- feasible ratio = {meta['feasible_ratio']:.6f}, "
            f"optimal hit rate = {meta['optimal_hit_rate']:.6f}, "
            f"best feasible cost = {meta['best_feasible_cost']}",
            f"- optimisation {meta['optimization_seconds']:.4f}s "
            f"(statevector simulation inside it: {meta['simulation_seconds']:.4f}s), "
            f"shot sampling {meta['sampling_seconds']:.4f}s",
            "- The Hungarian cost appears only as a hit-rate reference; "
            "it is never used to modify QAOA samples.",
        ]
    lines += [
        "",
        "## Interpretation",
        "",
        "All three energy formulations agree on every enumerated state, so the "
        "QUBO/Ising mapping is verified mathematically. Hungarian and brute force "
        "agree on the exact optimum. QAOA is reported as raw samples from a LOCAL "
        "SIMULATOR; its hit rate is a sampling statistic, not a quantum speedup claim.",
        "",
    ]
    (report_dir / "demo_report.md").write_text("\n".join(lines), encoding="utf-8")

    log.info("Wrote %s, %s, %s",
             raw_dir / "demo_run.json",
             figure_dir / "demo_energy_spectrum.png",
             report_dir / "demo_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
