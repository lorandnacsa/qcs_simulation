#!/usr/bin/env python3
"""run_noise_study.py — Hardware Noise Characterisation Experiment.

Replicates and extends hardware noise analysis using the modular core/ package.
Runs all EXPERIMENTS noise presets (ideal, depolarizing, thermal, readout, all_1q,
full_device) across time steps, computes RMSE and amplitude-retention metrics,
and exports breakdown figures.

Usage:
    PYTHONPATH=/workspace python qcs_simulation/experiments/run_noise_study.py
    PYTHONPATH=/workspace python qcs_simulation/experiments/run_noise_study.py --shots 50000 --study noise
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit_aer import AerSimulator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from qcs_simulation.utils.config import DEFAULT_CONFIG
from qcs_simulation.utils.io import save_raw_row
from qcs_simulation.core.circuit import build_qcs_circuit
from qcs_simulation.core.noise import build_hardware_noise_model, EXPERIMENTS
from qcs_simulation.core.measurement import compute_node_expectations_from_counts
from qcs_simulation.core.analysis import (
    compute_rmse,
    fit_oscillation_curve,
    preskill_error_bound,
)

OMEGA = DEFAULT_CONFIG.omega
NUM_SHOTS = DEFAULT_CONFIG.num_shots
TIMES = np.linspace(0, 2 * np.pi / OMEGA, 30)

# Theoretical amplitudes from the 4-party singlet protocol (Oujaa et al.)
AMPLITUDES = {"Bob": 1 / 3, "Charlie": -2 / 3, "Dave": -2 / 3}


# --- Protocol Runner ---

def run_protocol_step(
    t: float,
    noise_flags: dict,
    shots: int = NUM_SHOTS,
    epsilon: float = 0.0,
) -> tuple[dict, dict]:
    """Execute one time-step of the QCS circuit with the given hardware noise flags.

    Args:
        t: Precession duration for receiver qubits.
        noise_flags: Noise flag configuration dict passed to build_hardware_noise_model.
        shots: Number of Aer measurement shots.
        epsilon: Preskill phase injection angle (radians).

    Returns:
        tuple[dict, dict]: (means_dict, errors_dict) mapping node names to values.
    """
    nm = build_hardware_noise_model(**noise_flags)
    sim = AerSimulator(noise_model=nm)
    qc = build_qcs_circuit(times=[t, t, t], omega=OMEGA, epsilon=epsilon)
    counts = sim.run(qc, shots=shots).result().get_counts()
    exps = compute_node_expectations_from_counts(counts)
    # Convert tuple to separate mean/err dicts (backward compat with plotting)
    means = {n: v[0] for n, v in exps.items()}
    errors = {n: v[1] for n, v in exps.items()}
    return means, errors


# --- Analysis Functions ---

def compare_noise_sources(shots: int, out_dir: Path, csv_path: Path) -> None:
    """Sweep all EXPERIMENTS over time, plot oscillations and residuals.

    Args:
        shots: Number of Aer measurement shots per step.
        out_dir: Output directory for figures.
        csv_path: Path to output raw telemetry CSV.
    """
    node = "Bob"
    theory = AMPLITUDES[node] * np.cos(OMEGA * TIMES)

    fig, axes = plt.subplots(
        len(EXPERIMENTS), 2, figsize=(12, 3 * len(EXPERIMENTS)), sharex=True
    )

    for row, (label, flags) in enumerate(EXPERIMENTS.items()):
        vals, errs = [], []
        for t in TIMES:
            m, e = run_protocol_step(t, flags, shots=shots)
            vals.append(m[node])
            errs.append(e[node])
            save_raw_row(csv_path, {
                "round_id": 0, "node": node, "t_nominal": t,
                "t_local": t, "t_wait_memory": 0.0,
                "measurement_outcome": 0, "exp_val_x": m[node],
                "std_err_x": e[node], "noise_model": label,
            })

        vals = np.array(vals)
        errs = np.array(errs)
        residuals = vals - theory

        ax = axes[row, 0]
        ax.plot(TIMES, theory, "k--", linewidth=2, label="theory")
        ax.errorbar(TIMES, vals, yerr=errs, fmt="o", capsize=3, label="sim")
        ax.set_ylabel(label, fontsize=9)
        ax.grid(alpha=0.3)
        if row == 0:
            ax.legend(fontsize=8)

        axr = axes[row, 1]
        axr.axhline(0, linestyle="--", linewidth=1)
        axr.plot(TIMES, residuals, "o-")
        axr.set_ylabel("residual", fontsize=9)
        axr.grid(alpha=0.3)

    axes[-1, 0].set_xlabel(r"$\omega t$")
    axes[-1, 1].set_xlabel(r"$\omega t$")
    axes[0, 0].set_title("Dynamics")
    axes[0, 1].set_title("Residuals")
    plt.tight_layout()

    fig_path = out_dir / "qcs_noise_breakdown.png"
    plt.savefig(fig_path, dpi=200)
    print(f"Saved → {fig_path}")


def rmse_analysis(shots: int) -> None:
    """Print RMSE table across all experiments and nodes.

    Args:
        shots: Number of Aer measurement shots per step.
    """
    print("\nRMSE ANALYSIS")
    print(f"{'experiment':15s}  {'Bob':>8s}  {'Charlie':>10s}  {'Dave':>8s}")
    print("-" * 50)
    for label, flags in EXPERIMENTS.items():
        errs = {n: [] for n in AMPLITUDES}
        for t in TIMES:
            m, _ = run_protocol_step(t, flags, shots=shots)
            for n, amp in AMPLITUDES.items():
                errs[n].append((m[n] - amp * np.cos(OMEGA * t)) ** 2)
        rmses = {n: np.sqrt(np.mean(errs[n])) for n in AMPLITUDES}
        print(f"{label:15s}  {rmses['Bob']:8.5f}  {rmses['Charlie']:10.5f}  {rmses['Dave']:8.5f}")


def oscillation_fit_analysis(shots: int, out_dir: Path) -> None:
    """Fit oscillations across experiments and plot amplitude-retention, phase, RMSE.

    Args:
        shots: Number of Aer measurement shots per step.
        out_dir: Output directory for metrics figure.
    """
    print("\nOSCILLATION FIT ANALYSIS")
    fit_results: dict = {}

    for label, flags in EXPERIMENTS.items():
        fit_results[label] = {}
        for node in ["Bob", "Charlie", "Dave"]:
            vals = []
            for t in TIMES:
                m, _ = run_protocol_step(t, flags, shots=shots)
                vals.append(m[node])
            res = fit_oscillation_curve(
                TIMES, np.array(vals),
                initial_omega=OMEGA,
                initial_amplitude=abs(AMPLITUDES[node]),
            )
            fit_results[label][node] = res
            print(f"  {label:15s} {node}: A={res['amplitude']:+.4f}  "
                  f"phase={res['phase']:+.4f}  RMSE={res['rmse']:.5f}")

    # Plot metrics
    exp_names = list(EXPERIMENTS.keys())
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    metrics = [
        ("amplitude", "Fitted Amplitude"),
        ("phase", "Phase Drift (rad)"),
        ("rmse", "RMSE"),
    ]
    colors_map = {"Bob": "tab:blue", "Charlie": "tab:orange", "Dave": "tab:green"}

    for ax, (key, ylabel) in zip(axes, metrics):
        for node in ["Bob", "Charlie", "Dave"]:
            y = [fit_results[exp][node].get(key, float("nan")) for exp in exp_names]
            ax.plot(exp_names, y, "o-", label=node, color=colors_map[node])
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend()

    axes[-1].set_xlabel("Noise model")
    plt.tight_layout()
    fig_path = out_dir / "qcs_fit_metrics.png"
    plt.savefig(fig_path, dpi=200)
    print(f"Saved → {fig_path}")


# --- CLI Interface ---

def parse_args() -> argparse.Namespace:
    """Parse command line arguments for the noise characterisation study."""
    p = argparse.ArgumentParser(description="QCS hardware noise characterisation")
    p.add_argument("--shots", type=int, default=NUM_SHOTS,
                   help="Shots per time step (default: %(default)s)")
    p.add_argument("--study", choices=["noise", "fit", "all"], default="all")
    return p.parse_args()


def main() -> None:
    """Main execution entry point."""
    args = parse_args()
    cfg = DEFAULT_CONFIG
    cfg.ensure_directories()

    csv_path = cfg.data_raw_dir / "qcs_noise_study.csv"
    out_dir = cfg.data_figures_dir

    if args.study in ("noise", "all"):
        print(">>> Noise breakdown sweep <<<")
        compare_noise_sources(args.shots, out_dir, csv_path)

    if args.study in ("fit", "all"):
        rmse_analysis(args.shots)
        oscillation_fit_analysis(args.shots, out_dir)


if __name__ == "__main__":
    main()
