#!/usr/bin/env python3
"""run_noise_study.py — Hardware Noise Characterisation Experiment.

Project extension (the paper, Oujaa et al. arXiv:2510.16895, contains no hardware-noise
analysis): runs the distinct hardware noise presets (ideal gates, depolarizing, thermal,
readout, all_1q) across one clock period, computes RMSE and amplitude-retention metrics,
and exports breakdown figures. A second study sweeps the fibre length of a directly
distributed (unpurified) supersinglet.

Known modelling limits:
  * Hardware noise acts per gate only; the free precession is a noiseless Rz, so the
    oscillation does not decay with the interrogation time.
  * The distance study sends |S_N> through the fibre without the paper's purification
    stage and assumes a shared phase convention (no Preskill phase is injected).

Usage:
    PYTHONPATH=/workspace python qcs_simulation/experiments/run_noise_study.py
    PYTHONPATH=/workspace python qcs_simulation/experiments/run_noise_study.py --shots 50000 --study noise
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit_aer import AerSimulator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from qcs_simulation.utils.config import DEFAULT_CONFIG
from qcs_simulation.utils.io import reset_csv, save_raw_row
from qcs_simulation.utils.config import FIBER_SPEED_M_PER_S
from qcs_simulation.core.circuit import build_qcs_circuit, simulate_qcs_shots
from qcs_simulation.core.noise import (
    build_hardware_noise_model,
    compute_fiber_transmission,
    compute_overall_link_efficiency,
    FiberLinkNoiseParams,
    QCSNoiseSpec,
    EXPERIMENTS,
)
from qcs_simulation.core.measurement import (
    NODE_INDEX_MAP,
    THEORETICAL_AMPLITUDES,
    apply_detection_model,
    compute_node_expectations_from_counts,
    expectations_from_detections,
    extract_clock_skew_from_oscillation,
    fit_cosine,
)
from qcs_simulation.core.analysis import compute_rmse, preskill_error_bound, single_node_phase_error

OMEGA = DEFAULT_CONFIG.omega
NUM_SHOTS = DEFAULT_CONFIG.num_shots
# One full period without the duplicate end point (omega t = 2 pi == 0)
TIMES = np.linspace(0, 2 * np.pi / OMEGA, 30, endpoint=False)

# Theoretical amplitudes from the 4-party singlet protocol (Oujaa et al. Eq. 8)
AMPLITUDES = THEORETICAL_AMPLITUDES
RECEIVERS = ["Bob", "Charlie", "Dave"]

# Presets that are distinct for this circuit. "shots_only" has the same flags as "ideal"
# (both are noiseless gates + shot noise) and "full_device" only adds CX noise, which is a
# no-op here because the QCS circuit contains no CX gate.
STUDY_PRESETS = {k: v for k, v in EXPERIMENTS.items() if k not in ("shots_only", "full_device")}

# Random-stream labels (see QCSConfig.aer_seed)
_STREAM_HARDWARE = 31


# --- Protocol Runner ---

def run_protocol_step(
    t: float,
    noise_flags: dict,
    shots: int = NUM_SHOTS,
    epsilon: float = 0.0,
    seed: Optional[int] = None,
) -> tuple[dict, dict]:
    """Execute one time-step of the QCS circuit with the given hardware noise flags.

    Args:
        t: Precession duration for receiver qubits.
        noise_flags: Noise flag configuration dict passed to build_hardware_noise_model.
        shots: Number of Aer measurement shots.
        epsilon: Preskill phase injection angle (radians).
        seed: Simulator seed. Every run must get its own, well-separated seed: Aer derives
            the per-shot streams of a circuit with mid-circuit measurement from
            seed + shot index, so equal (or neighbouring) seeds give correlated shot noise.

    Returns:
        tuple[dict, dict]: (means_dict, errors_dict) mapping node names to values.
    """
    nm = build_hardware_noise_model(**noise_flags)
    seed = DEFAULT_CONFIG.seed if seed is None else seed
    sim = AerSimulator(noise_model=nm, seed_simulator=seed)
    qc = build_qcs_circuit(times=[t, t, t], omega=OMEGA, epsilon=epsilon)
    counts = sim.run(qc, shots=shots).result().get_counts()
    exps = compute_node_expectations_from_counts(counts)
    # Convert tuple to separate mean/err dicts (backward compat with plotting)
    means = {n: v[0] for n, v in exps.items()}
    errors = {n: v[1] for n, v in exps.items()}
    return means, errors


_SWEEP_CACHE: dict = {}


def sweep_preset(label: str, shots: int) -> tuple[dict, dict]:
    """Time sweep of one preset, simulated once and shared by all analyses.

    Returns:
        (means, errors): {node: array over TIMES}.
    """
    key = (label, shots)
    if key not in _SWEEP_CACHE:
        preset_idx = list(EXPERIMENTS).index(label)
        means = {n: [] for n in RECEIVERS}
        errors = {n: [] for n in RECEIVERS}
        for k, t in enumerate(TIMES):
            seed = DEFAULT_CONFIG.aer_seed(_STREAM_HARDWARE, preset_idx, k)
            m, e = run_protocol_step(t, EXPERIMENTS[label], shots=shots, seed=seed)
            for n in RECEIVERS:
                means[n].append(m[n])
                errors[n].append(e[n])
        _SWEEP_CACHE[key] = ({n: np.array(v) for n, v in means.items()},
                             {n: np.array(v) for n, v in errors.items()})
    return _SWEEP_CACHE[key]


# --- Analysis Functions ---

def compare_noise_sources(shots: int, out_dir: Path, csv_path: Path) -> None:
    """Sweep the presets over time, plot oscillations and residuals.

    Args:
        shots: Number of Aer measurement shots per step.
        out_dir: Output directory for figures.
        csv_path: Path to output raw telemetry CSV.
    """
    node = "Bob"
    theory = AMPLITUDES[node] * np.cos(OMEGA * TIMES)

    fig, axes = plt.subplots(
        len(STUDY_PRESETS), 2, figsize=(12, 3 * len(STUDY_PRESETS)), sharex=True
    )

    for row, label in enumerate(STUDY_PRESETS):
        means, errors = sweep_preset(label, shots)
        for n in RECEIVERS:
            for k, t in enumerate(TIMES):
                save_raw_row(csv_path, {
                    "round_id": k, "node": n, "t_nominal": t,
                    "t_local": t, "t_wait_memory": 0.0,
                    "measurement_outcome": "dynamic", "exp_val_x": means[n][k],
                    "std_err_x": errors[n][k], "noise_model": label,
                })

        vals, errs = means[node], errors[node]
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
        axr.errorbar(TIMES, residuals, yerr=errs, fmt="o-", capsize=2)
        axr.set_ylabel("residual", fontsize=9)
        axr.grid(alpha=0.3)

    axes[-1, 0].set_xlabel(r"$\omega t$")
    axes[-1, 1].set_xlabel(r"$\omega t$")
    axes[0, 0].set_title(f"Dynamics ({node})")
    axes[0, 1].set_title("Residuals")
    plt.tight_layout()

    fig_path = out_dir / "qcs_noise_breakdown.png"
    plt.savefig(fig_path, dpi=200)
    print(f"Saved → {fig_path}")


def rmse_analysis(shots: int) -> None:
    """Print RMSE (simulation vs ideal theory) across presets and nodes.

    The last row is the pure shot-noise expectation sqrt(mean(1 - <X>^2) / shots): an RMSE
    at that level means the preset is indistinguishable from the ideal signal.

    Args:
        shots: Number of Aer measurement shots per step.
    """
    print("\nRMSE ANALYSIS (vs ideal A_n cos(wt))")
    print(f"{'experiment':15s}  {'Bob':>8s}  {'Charlie':>10s}  {'Dave':>8s}")
    print("-" * 50)
    theory = {n: AMPLITUDES[n] * np.cos(OMEGA * TIMES) for n in RECEIVERS}
    for label in STUDY_PRESETS:
        means, _ = sweep_preset(label, shots)
        rmses = {n: compute_rmse(theory[n], means[n]) for n in RECEIVERS}
        print(f"{label:15s}  {rmses['Bob']:8.5f}  {rmses['Charlie']:10.5f}  {rmses['Dave']:8.5f}")
    floor = {n: float(np.sqrt(np.mean(1 - theory[n] ** 2) / shots)) for n in RECEIVERS}
    print("-" * 50)
    print(f"{'shot-noise':15s}  {floor['Bob']:8.5f}  {floor['Charlie']:10.5f}  {floor['Dave']:8.5f}")


def oscillation_fit_analysis(shots: int, out_dir: Path) -> None:
    """Fit <X_n>(t) = A cos(omega t - phi) per preset; plot amplitude retention, phase, RMSE.

    Uses the project-wide convention of `core.measurement.fit_cosine`: known omega, signed
    amplitude fixed by the node's group, so phi / omega is directly the apparent clock skew.

    Args:
        shots: Number of Aer measurement shots per step.
        out_dir: Output directory for metrics figure.
    """
    print("\nOSCILLATION FIT ANALYSIS  [model A cos(wt - phi)]")
    fit_results: dict = {}

    for label in STUDY_PRESETS:
        means, errors = sweep_preset(label, shots)
        fit_results[label] = {}
        for node in RECEIVERS:
            res = fit_cosine(TIMES, means[node], OMEGA, AMPLITUDES[node],
                             sigma=np.maximum(errors[node], 1e-6))
            res["retention"] = res["amplitude"] / AMPLITUDES[node]
            fit_results[label][node] = res
            print(f"  {label:15s} {node:8s}: A={res['amplitude']:+.4f} "
                  f"(retention {res['retention']:.3f})  "
                  f"phi={res['phase']:+.4f} ± {res['phase_err']:.4f} rad  RMSE={res['rmse']:.5f}")

    # Plot metrics
    exp_names = list(STUDY_PRESETS.keys())
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    colors_map = {"Bob": "tab:blue", "Charlie": "tab:orange", "Dave": "tab:green"}

    for node in RECEIVERS:
        r = [fit_results[e][node] for e in exp_names]
        axes[0].plot(exp_names, [x["retention"] for x in r], "o-", label=node, color=colors_map[node])
        axes[1].errorbar(exp_names, [x["phase"] for x in r], yerr=[x["phase_err"] for x in r],
                         fmt="o-", capsize=3, label=node, color=colors_map[node])
        axes[2].plot(exp_names, [x["rmse"] for x in r], "o-", label=node, color=colors_map[node])
    axes[1].axhline(0, color="k", linewidth=0.8, linestyle="--")
    for ax, ylabel in zip(axes, [r"Amplitude retention $A_{fit}/A_n$", r"Fitted phase $\varphi$ (rad)",
                                 "Fit RMSE"]):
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
    distances_km: tuple[float, ...] = (1.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0),
) -> None:
    """Sweep optical fiber link distance to quantify realistic photon attenuation,
    dephasing, and visibility loss across metropolitan to regional scales.

    The supersinglet is distributed directly (no purification), see module docstring.

    Args:
        shots: Base shot budget per step.
        out_dir: Output directory for plots.
        csv_path: Telemetry CSV path.
        distances_km: Fiber link distances in km.
    """
    print("\n" + "=" * 100)
    print("  FIBER LINK DISTANCE SCALING STUDY (direct, unpurified distribution)")
    print("=" * 100)
    print(f"  {'Dist (km)':>10s}  {'Transmission':>12s}  {'Overall Eff':>11s}  {'Eff Shots':>9s}  "
          f"{'Visibility':>10s}  {'|phi_fit|':>9s}  {'σφ fit':>8s}  {'σφ 1-node':>9s}  {'Eq.9 F=1':>9s}")
    print("  " + "-" * 96)

    params = FiberLinkNoiseParams()
    times = np.linspace(0, 2 * np.pi / OMEGA, 16, endpoint=False)
    node = "Bob"
    th_amp = AMPLITUDES[node]

    transmissions, visibilities = [], []
    phase_abs, sigma_fit, sigma_node, sigma_eq9 = [], [], [], []

    for i, d in enumerate(distances_km):
        eta_trans = compute_fiber_transmission(d, params)
        eta_overall = compute_overall_link_efficiency(d, params)
        # Memory dwell ~ classical feed-forward latency (flight + 1 µs processing)
        wait_s = (d * 1000.0) / FIBER_SPEED_M_PER_S + 1e-6
        spec = QCSNoiseSpec(
            fiber_lengths_km={r: d for r in RECEIVERS},
            wait_times_s={r: wait_s for r in RECEIVERS},
            link_params=params, gate_error=1e-3,
        )
        eff = spec.efficiencies(RECEIVERS)
        measured_vals, measured_errs, n_herald = [], [], []
        for k, t in enumerate(times):
            bits = simulate_qcs_shots([t], shots, seed=DEFAULT_CONFIG.aer_seed(77, i, k), omega=OMEGA, noise=spec)
            det = apply_detection_model(bits, [node], NODE_INDEX_MAP, efficiencies=eff,
                                        dark_count_prob=params.dark_count_rate,
                                        rng=DEFAULT_CONFIG.rng(78, i, k))
            mean, err, n_h = expectations_from_detections(det)[node]
            measured_vals.append(mean)
            measured_errs.append(err)
            n_herald.append(n_h)
            save_raw_row(csv_path, {
                "round_id": k, "node": node, "t_nominal": t, "t_local": t,
                "t_wait_memory": wait_s, "measurement_outcome": "dynamic",
                "exp_val_x": mean, "std_err_x": err, "noise_model": f"fiber_{d:g}km",
            })
        total_copies = int(np.sum(n_herald))
        eff_shots = int(np.mean(n_herald))

        fit = extract_clock_skew_from_oscillation(times, np.array(measured_vals), OMEGA, node=node,
                                                  sigma=np.array(measured_errs))
        vis = fit["fitted_amplitude"] / th_amp
        # True phase is 0: |phi_fit| is the realised error, phase_err_rad its 1-sigma estimate.
        transmissions.append(eta_trans)
        visibilities.append(vis)
        phase_abs.append(abs(fit["fitted_phase_rad"]))
        sigma_fit.append(fit["phase_err_rad"])
        sigma_node.append(single_node_phase_error(th_amp, vis, total_copies))
        # Paper Eq. 9 shot-noise term for the same number of copies (optimistic reference)
        sigma_eq9.append(OMEGA * preskill_error_bound(total_copies, 1.0, OMEGA))

        print(f"  {d:>10.1f}  {eta_trans*100:>11.2f}%  {eta_overall*100:>10.2f}%  {eff_shots:>9d}  "
              f"{vis:>10.4f}  {phase_abs[-1]:>9.5f}  {sigma_fit[-1]:>8.5f}  {sigma_node[-1]:>9.5f}  "
              f"{sigma_eq9[-1]:>9.5f}")

    # Plot distance scaling
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    distances = list(distances_km)

    # Panel 1: Visibility & Transmission
    ax1.plot(distances, [t * 100 for t in transmissions], "o--", color="tab:blue", label="Fiber Transmission η_fiber (%)")
    ax1.plot(distances, [v * 100 for v in visibilities], "s-", color="tab:purple", label="Signal Visibility V (%)")
    ax1.set_xlabel("Fiber Link Distance (km)", fontsize=11)
    ax1.set_ylabel("Efficiency / Visibility (%)", fontsize=11)
    ax1.set_title("(a) Photon Transmission & Oscillation Visibility vs Distance", fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10)

    # Panel 2: Timing Error Scaling
    ax2.plot(distances, sigma_node, "k-", label=r"Single-node shot noise $\sqrt{2/((VA)^2 M)}$")
    ax2.plot(distances, sigma_eq9, "k:", label=r"Paper Eq. 9 shot-noise term $\sqrt{1/2M}$ (F=1)")
    ax2.errorbar(distances, phase_abs, yerr=sigma_fit, fmt="o", color="tab:red", capsize=3,
                 label=rf"Simulated $|\omega\,\delta t|$ ({node} fit) ± 1σ")
    ax2.set_yscale("log")
    ax2.set_xlabel("Fiber Link Distance (km)", fontsize=11)
    ax2.set_ylabel(r"Timing Uncertainty $\omega\delta t$ (rad)", fontsize=11)
    ax2.set_title("(b) Timing Error Degradation with Fiber Attenuation", fontsize=12)
    ax2.grid(True, alpha=0.3, which="both")
    ax2.legend(fontsize=9)

    plt.tight_layout()
    dist_fig_path = out_dir / "qcs_distance_scaling.png"
    plt.savefig(dist_fig_path, dpi=200)
    print(f"\nDistance scaling figure saved → {dist_fig_path}\n" + "=" * 100)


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
    reset_csv(csv_path)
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
