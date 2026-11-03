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
from qcs_simulation.core.noise import (
    build_hardware_noise_model,
    build_realistic_network_noise_model,
    compute_fiber_transmission,
    compute_overall_link_efficiency,
    FiberLinkNoiseParams,
    EXPERIMENTS,
)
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


def fiber_distance_scaling_study(
    shots: int,
    out_dir: Path,
    csv_path: Path,
    distances_km: list[float] = [1.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0],
) -> None:
    """Sweep optical fiber link distance to quantify realistic photon attenuation,
    dephasing, and visibility loss across metropolitan to regional scales.

    Args:
        shots: Base shot budget per step.
        out_dir: Output directory for plots.
        csv_path: Telemetry CSV path.
        distances_km: List of fiber link distances in km.
    """
    print("\n" + "=" * 75)
    print("  FIBER LINK DISTANCE SCALING STUDY (1 km to 50 km)")
    print("=" * 75)
    print(f"  {'Dist (km)':>10s}  {'Transmission':>14s}  {'Overall Eff':>13s}  {'Eff Shots':>11s}  {'Visibility':>12s}  {'ω·δt Sim':>11s}  {'ω·δt Theory':>12s}")
    print("  " + "-" * 85)

    params = FiberLinkNoiseParams()
    times = np.linspace(0, 2 * np.pi / OMEGA, 16)
    node = "Bob"
    th_amp = AMPLITUDES[node]

    transmissions = []
    visibilities = []
    timing_errors_sim = []
    timing_errors_theory = []

    for d in distances_km:
        eta_trans = compute_fiber_transmission(d, params)
        eta_overall = compute_overall_link_efficiency(d, params)
        eff_shots = max(10, int(shots * eta_overall))

        # Memory dwell time ~ flight delay + classical processing delay
        flight_delay_s = (d * 1000.0) / 2.0e8
        wait_s = flight_delay_s + 1e-6

        nm = build_realistic_network_noise_model(
            fiber_lengths_km={"Bob": d, "Charlie": d, "Dave": d},
            wait_times={"Bob": wait_s, "Charlie": wait_s, "Dave": wait_s},
            link_params=params,
            gate_depolarizing_error=1e-3,
        )
        sim = AerSimulator(noise_model=nm)

        measured_vals = []
        for t in times:
            qc = build_qcs_circuit(times=[t, t, t], omega=OMEGA)
            cnts = sim.run(qc, shots=shots).result().get_counts()
            exps = compute_node_expectations_from_counts(cnts, effective_shots={node: eff_shots})
            measured_vals.append(exps[node][0])

        measured_vals = np.array(measured_vals)
        res = fit_oscillation_curve(times, measured_vals, initial_omega=OMEGA, initial_amplitude=th_amp)

        fit_amp = abs(res["amplitude"])
        vis = fit_amp / th_amp
        omega_dt_sim = abs(res["phase"])
        omega_dt_theory = np.sqrt(1.0 / (2.0 * eff_shots) + 4.0 * (1.0 - 0.99))

        transmissions.append(eta_trans)
        visibilities.append(vis)
        timing_errors_sim.append(omega_dt_sim)
        timing_errors_theory.append(omega_dt_theory)

        print(f"  {d:>10.1f}  {eta_trans*100:>13.2f}%  {eta_overall*100:>12.2f}%  {eff_shots:>11d}  {vis:>12.4f}  {omega_dt_sim:>11.5f}  {omega_dt_theory:>12.5f}")

    # Plot distance scaling
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Panel 1: Visibility & Transmission
    ax1.plot(distances_km, [t * 100 for t in transmissions], "o--", color="tab:blue", label="Fiber Transmission η_fiber (%)")
    ax1.plot(distances_km, [v * 100 for v in visibilities], "s-", color="tab:purple", label="Signal Visibility V (%)")
    ax1.set_xlabel("Fiber Link Distance (km)", fontsize=11)
    ax1.set_ylabel("Efficiency / Visibility (%)", fontsize=11)
    ax1.set_title("(a) Photon Transmission & Oscillation Visibility vs Distance", fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10)

    # Panel 2: Timing Error Scaling
    ax2.plot(distances_km, timing_errors_theory, "k--", label=r"Theoretical Bound $\omega\delta t_{\rm bound}$")
    ax2.plot(distances_km, timing_errors_sim, "o-", color="tab:red", label=r"Simulated $\omega\delta t$")
    ax2.set_xlabel("Fiber Link Distance (km)", fontsize=11)
    ax2.set_ylabel(r"Timing Uncertainty $\omega\delta t$ (rad)", fontsize=11)
    ax2.set_title("(b) Timing Error Degradation with Fiber Attenuation", fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=10)

    plt.tight_layout()
    dist_fig_path = out_dir / "qcs_distance_scaling.png"
    plt.savefig(dist_fig_path, dpi=200)
    print(f"\nDistance scaling figure saved → {dist_fig_path}\n" + "=" * 75)


# --- CLI Interface ---

def parse_args() -> argparse.Namespace:
    """Parse command line arguments for the noise characterisation study."""
    p = argparse.ArgumentParser(description="QCS hardware noise characterisation")
    p.add_argument("--shots", type=int, default=NUM_SHOTS,
                   help="Shots per time step (default: %(default)s)")
    p.add_argument("--study", choices=["noise", "fit", "distance", "all"], default="all")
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

    if args.study in ("distance", "all"):
        fiber_distance_scaling_study(args.shots, out_dir, csv_path)


if __name__ == "__main__":
    main()
