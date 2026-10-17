#!/usr/bin/env python3
"""run_preskill_benchmark.py — Preskill Phase Error Scaling Verification.

Implements the theoretical timing-error formula from Oujaa et al.:

    ω·δt ≈ √( 1/(2M) + 4(1 - F_super) )

Sweeps over supersinglet fidelities and shot counts, compares simulated
RMS timing error against the theoretical bound, and exports scaling figures.

Usage:
    PYTHONPATH=/workspace python qcs_simulation/experiments/run_preskill_benchmark.py
    PYTHONPATH=/workspace python qcs_simulation/experiments/run_preskill_benchmark.py --trials 20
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
from qcs_simulation.core.measurement import compute_node_expectations_from_counts
from qcs_simulation.core.analysis import preskill_error_bound

OMEGA = DEFAULT_CONFIG.omega
AMPLITUDES = {"Bob": 1 / 3, "Charlie": -2 / 3, "Dave": -2 / 3}

# Peak sensitivity for timing error: cos(ωt) ≈ 0  →  t = π/(2ω)
T_SENSITIVITY = np.pi / (2 * OMEGA)


# --- Protocol Runner ---

def run_step(epsilon: float, shots: int) -> dict[str, float]:
    """Run one QCS shot-count trial with Preskill phase ε (no noise).

    Args:
        epsilon: Preskill phase injection angle (radians).
        shots: Number of Aer measurement shots.

    Returns:
        dict[str, float]: Mapping of receiver node names to measured expectation <X>.
    """
    qc = build_qcs_circuit(times=[T_SENSITIVITY] * 3, omega=OMEGA, epsilon=epsilon)
    counts = AerSimulator().run(qc, shots=shots).result().get_counts()
    exps = compute_node_expectations_from_counts(counts)
    return {n: v[0] for n, v in exps.items()}


# --- Scaling Verification ---

def verify_preskill_scaling(
    fidelities: list[float],
    shot_counts: list[int],
    num_trials: int,
    csv_path: Path,
    out_dir: Path,
) -> dict:
    """Sweep fidelities × shot counts, compare sim vs. theory.

    Args:
        fidelities: List of supersinglet state fidelities F_super.
        shot_counts: List of shot counts / copies M.
        num_trials: Repetitions per parameter combination.
        csv_path: Output CSV file path.
        out_dir: Output directory for plots.

    Returns:
        dict: Harvested scaling telemetry across fidelities and shot counts.
    """
    print(f"\n{'='*70}")
    print("PRESKILL TIMING ERROR SCALING   ω·δt = √(1/2M + 4(1−F))")
    print(f"{'='*70}")

    results: dict = {}

    for F in fidelities:
        epsilon = np.arccos(np.sqrt(F))
        results[F] = {"M": [], "sim": [], "theory": [], "bias": [], "std": []}

        print(f"\n  F = {F}  (ε = {epsilon:.4f} rad)")
        print(f"  {'Shots':>8s}  {'ω·δt sim':>12s}  {'ω·δt theory':>13s}  {'δt(Cs) [ps]':>14s}  {'bias':>10s}  {'std':>10s}")
        print("  " + "-" * 76)

        for M in shot_counts:
            theory = np.sqrt(1.0 / (2 * M) + 4 * (1 - F))
            trial_shifts = []

            for _ in range(num_trials):
                m = run_step(epsilon, shots=M)
                y_est = np.mean([m[n] / AMPLITUDES[n] for n in AMPLITUDES])
                y_clip = np.clip(y_est, -1.0, 1.0)
                trial_shifts.append(-np.arcsin(y_clip))

            arr = np.array(trial_shifts)
            bias = float(np.mean(arr))
            std = float(np.std(arr))
            omega_dt_sim = float(np.sqrt(np.mean(arr ** 2)))
            dt_cs_ps = omega_dt_sim * 17.3  # Oujaa et al. p. 4: ω^{-1} = 17.3 ps for Cs

            results[F]["M"].append(M)
            results[F]["sim"].append(omega_dt_sim)
            results[F]["theory"].append(theory)
            results[F]["bias"].append(bias)
            results[F]["std"].append(std)

            save_raw_row(csv_path, {
                "round_id": M, "node": "avg",
                "t_nominal": F, "t_local": epsilon,
                "t_wait_memory": 0.0, "measurement_outcome": M,
                "exp_val_x": omega_dt_sim, "std_err_x": std,
                "noise_model": f"F={F}",
            })

            print(f"  {M:>8d}  {omega_dt_sim:>12.5f}  {theory:>13.5f}  {dt_cs_ps:>12.2f} ps  {bias:>10.5f}  {std:>10.5f}")

    return results


# --- Dynamics Study ---

def preskill_dynamics_study(
    fidelities: list[float],
    shots: int,
    out_dir: Path,
) -> None:
    """Plot time-domain oscillation waveforms for each fidelity level.

    Args:
        fidelities: List of supersinglet state fidelities F_super.
        shots: Number of measurement shots per time step.
        out_dir: Output directory for generated figure.
    """
    times = np.linspace(0, 2 * np.pi / OMEGA, 25)
    node = "Bob"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    colors = {1.0: "tab:black", 0.99: "tab:blue", 0.90: "tab:red"}

    extracted_phases = []
    theoretical_phases = []

    for F in fidelities:
        epsilon = 0.0 if F >= 1.0 else np.arccos(np.sqrt(F))
        c = colors.get(F, "tab:purple")
        expected_phase = 2.0 * epsilon
        theoretical_phases.append(expected_phase)

        sim_vals, sim_errs = [], []
        for t in times:
            qc = build_qcs_circuit([t, t, t], omega=OMEGA, epsilon=epsilon)
            counts = AerSimulator().run(qc, shots=shots).result().get_counts()
            exps = compute_node_expectations_from_counts(counts)
            sim_vals.append(exps[node][0])
            sim_errs.append(exps[node][1])

        sim_vals = np.array(sim_vals)
        sim_errs = np.array(sim_errs)

        # Simple cosine phase fit
        def fit_fn(t, A, phi):
            return A * np.cos(OMEGA * t - phi)

        from scipy.optimize import curve_fit
        popt, _ = curve_fit(fit_fn, times, sim_vals,
                            p0=[AMPLITUDES[node], expected_phase], maxfev=10000)
        extracted_phases.append(popt[1])

        theory_curve = AMPLITUDES[node] * np.cos(OMEGA * times - expected_phase)
        label = f"F={F}  (theory Δφ={expected_phase:.3f}, fit φ={popt[1]:.3f})"
        ax1.plot(times, theory_curve, "--", color=c, alpha=0.7)
        ax1.errorbar(times, sim_vals, yerr=sim_errs, fmt="o",
                     color=c, capsize=2, label=label)

    ax1.set_xlabel(r"$\omega t$")
    ax1.set_ylabel(rf"$\langle X_B \rangle$")
    ax1.set_title("Preskill Phase Dynamics")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.plot(theoretical_phases, theoretical_phases, "k--", label=r"$\Delta\phi = 2\epsilon$")
    ax2.plot(theoretical_phases, extracted_phases, "ro", markersize=8, label="Fitted φ")
    ax2.set_xlabel(r"Theoretical $2\epsilon$ (rad)")
    ax2.set_ylabel(r"Fitted $\phi_{\rm fit}$ (rad)")
    ax2.set_title("Phase Extraction Verification")
    ax2.grid(alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    fig_path = out_dir / "qcs_preskill_dynamics.png"
    plt.savefig(fig_path, dpi=200)
    print(f"Saved → {fig_path}")


# --- Scaling Figure ---

def plot_scaling(results: dict, out_dir: Path) -> None:
    """Plot timing error standard deviation as a function of shot count M.

    Args:
        results: Results dictionary returned from verify_preskill_scaling.
        out_dir: Output directory for saving the figure.
    """
    M_dense = np.logspace(0, 5, 300)
    sql = 1.0 / np.sqrt(2 * M_dense)
    colors = {0.9: "tab:red", 0.99: "tab:blue", 0.999: "tab:green"}

    plt.figure(figsize=(9, 6))
    plt.plot(M_dense, sql, "k:", linewidth=1.5, label="SQL 1/√(2M)")

    for F, data in results.items():
        c = colors.get(F, "tab:purple")
        theory_dense = np.sqrt(1.0 / (2 * M_dense) + 4 * (1 - F))
        plt.plot(M_dense, theory_dense, "-", color=c, linewidth=2,
                 label=rf"Theory $F={F}$")
        plt.axhline(2 * np.sqrt(1 - F), linestyle="--", color=c, alpha=0.3)
        plt.plot(data["M"], data["sim"], "o", color=c, markersize=6,
                 label=rf"Sim $F={F}$")

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"Copies / shots $M$")
    plt.ylabel(r"$\omega\,\delta t$")
    plt.title(r"Preskill Timing Error:  $\omega\delta t = \sqrt{1/2M + 4(1-F)}$")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(fontsize=9, loc="lower left")
    plt.tight_layout()

    fig_path = out_dir / "qcs_preskill_error_scaling.png"
    plt.savefig(fig_path, dpi=200)
    print(f"Saved → {fig_path}")


# --- CLI Interface ---

def parse_args() -> argparse.Namespace:
    """Parse command line arguments for the Preskill benchmark."""
    p = argparse.ArgumentParser(description="Preskill phase scaling verification")
    p.add_argument("--trials", type=int, default=10,
                   help="Number of trials per point (default: %(default)s)")
    p.add_argument("--shots_dynamics", type=int, default=20000,
                   help="Shots for dynamics curve sweep (default: %(default)s)")
    p.add_argument("--study", choices=["scaling", "dynamics", "all"], default="all")
    return p.parse_args()


def main() -> None:
    """Main execution entry point."""
    args = parse_args()
    cfg = DEFAULT_CONFIG
    cfg.ensure_directories()
    csv_path = cfg.data_raw_dir / "qcs_preskill_scaling.csv"
    out_dir = cfg.data_figures_dir

    fidelities = [0.9, 0.99, 0.999]
    shot_counts = [10, 30, 100, 300, 1000, 3000, 10000]

    if args.study in ("scaling", "all"):
        results = verify_preskill_scaling(
            fidelities, shot_counts, args.trials, csv_path, out_dir
        )
        plot_scaling(results, out_dir)

    if args.study in ("dynamics", "all"):
        preskill_dynamics_study(fidelities, args.shots_dynamics, out_dir)


if __name__ == "__main__":
    main()
