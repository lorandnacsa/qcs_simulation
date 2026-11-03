#!/usr/bin/env python3
"""run_comprehensive_qcs_experiment.py — Comprehensive QCS Simulation Experiment.

Unifies all realistic physical mechanisms into a single end-to-end experiment:
  1. SeQUeNCe Discrete-Event Network:
     - 4-node metropolitan star network (Alice ↔ Bob 10 km, Charlie 20 km, Dave 15 km)
     - Physical fiber flight delays (~4.9 μs/km) and classical FPGA latency
     - Single-qubit quantum memories holding qubits during channel transit (T1=1.0s, T2=100ms)
     - Asynchronous local clocks with nanosecond skews, ppm drifts, and picosecond jitter
  2. Preskill Phase Problem (Oujaa et al. arXiv:2510.16895):
     - Distributed supersinglet with imperfect fidelity F_super = 0.99
     - Remnant Preskill phase error ε = arccos(√F_super) ≈ 0.1002 rad
     - Shifts the reference frame by 2ε ≈ 0.2003 rad (3.19 ns at 10 MHz)
  3. Realistic Device Noise:
     - Memory thermal relaxation parameterized by SeQUeNCe dwell times
     - Fiber link depolarizing noise based on distance (0.1%/km)
     - Gate depolarizing error (0.1%)
     - Readout measurement errors (P(0->1)=1%, P(1->0)=2%)
  4. Dual-Level Synchronization Analytics:
     - Level 1: Absolute clock estimation against Alice (bounded by Oujaa et al. Eq. 9)
     - Level 2: Relative clock synchronization between receivers (Preskill phase cancels!)
     - Level 3: Normalized multi-party signal f_bar(t) (Eq. 39)

Usage:
    PYTHONPATH=/workspace python qcs_simulation/experiments/run_comprehensive_qcs_experiment.py
    PYTHONPATH=/workspace python qcs_simulation/experiments/run_comprehensive_qcs_experiment.py --shots 8192 --fidelity 0.99
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from sequence.kernel.timeline import Timeline

from qcs_simulation.utils.config import (
    get_physical_metrology_config,
    FREQ_CESIUM_133,
    FREQ_RF_10MHZ,
    FREQ_STRONTIUM_87,
)
from qcs_simulation.utils.io import save_raw_row
from qcs_simulation.network.topology import build_qcs_star_topology
from qcs_simulation.network.protocol import QCSProtocol
from qcs_simulation.core.measurement import (
    extract_clock_skew_from_oscillation,
    compute_normalized_qcs_signal,
    THEORETICAL_AMPLITUDES,
)
from qcs_simulation.core.analysis import preskill_error_bound


# --- CLI Interface ---

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the comprehensive experiment."""
    p = argparse.ArgumentParser(description="Comprehensive Realistic QCS Experiment")
    p.add_argument("--standard", type=str, choices=["cesium", "rf_10mhz", "strontium"], default="cesium",
                   help="Clock oscillator standard (default: %(default)s, matching Oujaa et al. Page 4)")
    p.add_argument("--shots", type=int, default=4096,
                   help="Measurement shots per time step (default: %(default)s)")
    p.add_argument("--fidelity", type=float, default=0.99,
                   help="Supersinglet fidelity F_super (default: %(default)s)")
    p.add_argument("--freq_mhz", type=float, default=None,
                   help="Custom clock oscillator frequency in MHz (overrides --standard if set)")
    p.add_argument("--num_steps", type=int, default=25,
                   help="Number of time steps across 1 period (default: %(default)s)")
    return p.parse_args()


# --- Main Experiment Runner ---

def main() -> None:
    """Execute the comprehensive end-to-end QCS simulation and analytics."""
    args = parse_args()

    # 1. Physical Configuration: Choose Clock Standard
    if args.freq_mhz is not None:
        freq_hz = args.freq_mhz * 1e6
        standard_name = f"Custom ({args.freq_mhz:.2f} MHz)"
    elif args.standard == "cesium":
        freq_hz = FREQ_CESIUM_133
        standard_name = "Cesium-133 Atomic Standard (Oujaa et al. Page 4)"
    elif args.standard == "strontium":
        freq_hz = FREQ_STRONTIUM_87
        standard_name = "Strontium-87 Optical Lattice Standard"
    else:
        freq_hz = FREQ_RF_10MHZ
        standard_name = "10 MHz RF Standard (Laboratory Metrology)"

    cfg = get_physical_metrology_config(
        frequency_hz=freq_hz,
        num_shots=args.shots,
        num_steps=args.num_steps,
    )
    cfg.ensure_directories()
    OMEGA = cfg.omega
    period_s = 1.0 / freq_hz
    times = np.array(cfg.default_times)

    # 2. Preskill phase error from state fidelity (Oujaa et al. Eqs. 77-81)
    F_super = float(args.fidelity)
    epsilon = float(np.arccos(np.sqrt(np.clip(F_super, 0.0, 1.0))))
    preskill_phase_shift = 2.0 * epsilon  # rad
    preskill_time_shift_s = preskill_phase_shift / OMEGA  # seconds

    # 3. Asynchronous Node Parameters (Ground Truth, scaled naturally to carrier period)
    # At Cesium (period ≈ 108.78 ps), skews are fractional period offsets: +15 ps, -25 ps, +8 ps
    # At 10 MHz (period = 100 ns), skews are +15 ns, -25 ns, +8 ns
    skew_scale = period_s / 100.0e-9  # normalized to 100 ns baseline
    clock_params = {
        "Bob": {"offset": 15.0e-9 * skew_scale, "drift": 1.2e-6, "jitter_std": 0.01 * period_s},
        "Charlie": {"offset": -25.0e-9 * skew_scale, "drift": -2.1e-6, "jitter_std": 0.015 * period_s},
        "Dave": {"offset": 8.0e-9 * skew_scale, "drift": 0.7e-6, "jitter_std": 0.008 * period_s},
    }

    # 4. Realistic Noise Parameters
    gate_depol = 1e-3  # 0.1% single-qubit gate error
    fiber_depol_per_km = 1e-3  # 0.1% per km depolarizing in fiber
    readout_rates = (0.01, 0.02)  # P(0->1) = 1%, P(1->0) = 2%

    print(f"\n{'='*78}")
    print(f"  COMPREHENSIVE QUANTUM CLOCK SYNCHRONIZATION EXPERIMENT")
    print(f"{'='*78}")
    print(f"  Standard             : {standard_name}")
    print(f"  Clock Frequency f0   : {freq_hz/1e9:.4f} GHz (Period T0 = {period_s*1e12:.2f} ps, ω = {OMEGA:.4e} rad/s)")
    print(f"  Supersinglet Fidelity: F_super = {F_super:.4f}")
    print(f"  Remnant Preskill ε   : {epsilon:.4f} rad (2ε shift = {preskill_phase_shift:.4f} rad, Δt_ε = {preskill_time_shift_s*1e12:.3f} ps)")
    print(f"  Shots per Time Step  : M = {args.shots}")
    print(f"  Fiber Links          : Bob 10 km (49 µs), Charlie 20 km (98 µs), Dave 15 km (73 µs)")
    print(f"  Quantum Memory       : T1 = {cfg.default_t1:.1f} s, T2 = {cfg.default_t2*1e3:.0f} ms")
    print(f"  Device Noise         : Gate Depol {gate_depol*100:.1f}%, Readout {readout_rates}, Fiber Depol {fiber_depol_per_km*100:.1f}%/km")
    print(f"  Injected Clocks      : Bob: {clock_params['Bob']['offset']*1e12:+.2f} ps | "
          f"Charlie: {clock_params['Charlie']['offset']*1e12:+.2f} ps | "
          f"Dave: {clock_params['Dave']['offset']*1e12:+.2f} ps")
    print(f"{'='*78}\n")

    # Storage arrays
    all_results = {"Bob": [], "Charlie": [], "Dave": []}
    all_errors = {"Bob": [], "Charlie": [], "Dave": []}
    norm_signals = []
    norm_errors = []
    out_csv = cfg.data_raw_dir / "qcs_comprehensive_experiment.csv"

    # Simulation loop across interrogation time steps
    for step_idx, t in enumerate(times):
        tl = Timeline()
        topo = build_qcs_star_topology(tl, config=cfg, clock_params=clock_params)
        tl.init()

        protocol = QCSProtocol(topo, shots_per_round=args.shots, omega=OMEGA)

        target_times = {r: float(t) for r in ["Bob", "Charlie", "Dave"]}
        res = protocol.run_round(
            round_id=step_idx,
            target_local_times=target_times,
            apply_noise=True,
            epsilon=epsilon,
            gate_depolarizing_error=gate_depol,
            readout_error_rates=readout_rates,
            depolarizing_rate_per_km=fiber_depol_per_km,
        )

        exps = res["expectations"]
        for node in ["Bob", "Charlie", "Dave"]:
            mean, err = exps[node]
            all_results[node].append(mean)
            all_errors[node].append(err)

            save_raw_row(
                filepath=out_csv,
                row_data={
                    "round_id": step_idx,
                    "node": node,
                    "t_nominal": t,
                    "t_local": res["target_local_times"][node],
                    "t_wait_memory": res["wait_times_s"][node],
                    "measurement_outcome": "dynamic",
                    "exp_val_x": mean,
                    "std_err_x": err,
                    "noise_model": f"realistic_F={F_super}",
                },
            )

        # Multi-party normalized signal per Oujaa et al. Eq. (39)
        norm_val, norm_err = compute_normalized_qcs_signal(exps)
        norm_signals.append(norm_val)
        norm_errors.append(norm_err)

        t_ns = t * 1e9
        print(
            f"Step {step_idx:2d} | t={t_ns:6.2f} ns  "
            f"Bob: {exps['Bob'][0]:+.4f}  "
            f"Charlie: {exps['Charlie'][0]:+.4f}  "
            f"Dave: {exps['Dave'][0]:+.4f}  "
            f"f_bar: {norm_val:+.4f}"
        )

    print(f"\nRaw telemetry saved → {out_csv}")

    # --- Analytics: Clock Skew Inversion & Preskill Cancellation ---
    print(f"\n{'='*78}")
    print(f"  SYNCHRONIZATION VERIFICATION & SKEW RECOVERY ANALYSIS")
    print(f"{'='*78}")

    extracted_metrics = {}
    for node in ["Bob", "Charlie", "Dave"]:
        y_sim = np.array(all_results[node])
        # Phase shift: Φ = ω * θ_node + 2ε
        expected_total_phase = OMEGA * clock_params[node]["offset"] + preskill_phase_shift
        fit_info = extract_clock_skew_from_oscillation(
            times=times,
            exp_vals=y_sim,
            omega=OMEGA,
            node=node,
            initial_phase_guess=expected_total_phase,
        )
        extracted_metrics[node] = fit_info

    # Determine natural display unit
    if period_s < 1e-9:  # Period < 1 ns (Microwave/Optical, e.g. Cesium 108.78 ps)
        unit_name = "ps"
        unit_scale = 1e12
    else:  # RF / Classical standard (10 MHz, 100 ns)
        unit_name = "ns"
        unit_scale = 1e9

    print(f"\n1. ABSOLUTE RECOVERY AGAINST ALICE (Includes Remnant Preskill Phase 2ε):")
    print(f"  {'Node':8s}  {'Dist (km)':>9s}  {f'True θ ({unit_name})':>14s}  {f'Apparent ({unit_name})':>15s}  {f'Calibrated θ̂ ({unit_name})':>18s}  {'Error (ps)':>12s}  {'Visibility':>11s}  {'Fit RMSE':>10s}")
    print("  " + "-" * 105)

    distances = {"Bob": 10.0, "Charlie": 20.0, "Dave": 15.0}

    for node in ["Bob", "Charlie", "Dave"]:
        inj_s = clock_params[node]["offset"]
        apparent_s = extracted_metrics[node]["estimated_skew_s"]  # contains θ + 2ε/ω
        calibrated_s = apparent_s - preskill_time_shift_s        # subtracts nominal 2ε/ω
        err_ps = (calibrated_s - inj_s) * 1e12
        fit_amp = extracted_metrics[node]["fitted_amplitude"]
        th_amp = THEORETICAL_AMPLITUDES[node]
        visibility = abs(fit_amp / th_amp)

        print(
            f"  {node:8s}  "
            f"{distances[node]:>9.1f}  "
            f"{inj_s * unit_scale:>14.3f}  "
            f"{apparent_s * unit_scale:>15.3f}  "
            f"{calibrated_s * unit_scale:>18.3f}  "
            f"{err_ps:>12.3f}  "
            f"{visibility:>11.4f}  "
            f"{extracted_metrics[node]['rmse']:>10.4f}"
        )

    theoretical_dt_s = preskill_error_bound(n_shots=args.shots, fidelity=F_super, omega=OMEGA)
    theoretical_dt_ps = theoretical_dt_s * 1e12
    print(f"\n  Theoretical baseline error bound (Oujaa et al. Eq. 9): δt_theory = {theoretical_dt_ps:.3f} ps")

    print("\n2. RELATIVE SYNCHRONIZATION BETWEEN RECEIVERS (Preskill Phase Cancels Exactly):")
    print(f"  {'Receiver Pair':15s}  {f'True Δθ ({unit_name})':>14s}  {f'Estimated Δθ̂ ({unit_name})':>18s}  {'Relative Error (ps)':>20s}")
    print("  " + "-" * 76)

    pairs = [("Bob", "Charlie"), ("Bob", "Dave"), ("Charlie", "Dave")]
    pair_errors_ps = {}

    for n1, n2 in pairs:
        true_delta_s = clock_params[n2]["offset"] - clock_params[n1]["offset"]
        phi1 = extracted_metrics[n1]["fitted_phase_rad"]
        phi2 = extracted_metrics[n2]["fitted_phase_rad"]
        est_delta_s = (phi2 - phi1) / OMEGA
        rel_err_ps = (est_delta_s - true_delta_s) * 1e12
        pair_errors_ps[f"{n1}-{n2}"] = rel_err_ps

        print(
            f"  {n1}-{n2:11s}  "
            f"{true_delta_s * unit_scale:>14.3f}  "
            f"{est_delta_s * unit_scale:>18.3f}  "
            f"{rel_err_ps:>20.3f}"
        )

    print(f"{'='*78}\n")

    # --- Publication-Quality Figure 1: Dynamics & Cancellation ---
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0])

    ax_osc = fig.add_subplot(gs[0, :])      # Top: All node oscillations
    ax_norm = fig.add_subplot(gs[1, 0])     # Bottom-left: Normalized signal f_bar
    ax_bar = fig.add_subplot(gs[1, 1])      # Bottom-right: Relative clock errors

    t_plot = times * unit_scale
    colors = {"Bob": "tab:blue", "Charlie": "tab:orange", "Dave": "tab:green"}

    # Panel (a): Node Oscillations
    for node in ["Bob", "Charlie", "Dave"]:
        amp_th = THEORETICAL_AMPLITUDES[node]
        inj_skew = clock_params[node]["offset"]
        waveform_th = amp_th * np.cos(OMEGA * (times - inj_skew) - preskill_phase_shift)
        sim_vals = np.array(all_results[node])
        err_vals = np.array(all_errors[node])

        ax_osc.plot(t_plot, waveform_th, "--", color=colors[node], alpha=0.8,
                    label=rf"{node} Theory ($\theta={inj_skew*unit_scale:+.1f}\,${unit_name}, $+2\epsilon$)")
        ax_osc.errorbar(t_plot, sim_vals, yerr=err_vals, fmt="o-", color=colors[node],
                        capsize=3, label=rf"{node} Sim (Fit $\hat{{\Phi}}={extracted_metrics[node]['fitted_phase_rad']:+.2f}\,$rad)")

    ax_osc.set_ylabel(r"Expectation Value $\langle X_n \rangle$", fontsize=11)
    ax_osc.set_xlabel(f"Nominal Interrogation Time ({unit_name})", fontsize=11)
    ax_osc.set_title(
        f"(a) Multi-Node Oscillations under {standard_name}\n"
        f"F_super={F_super}, 2ε={preskill_phase_shift:.3f} rad ({preskill_time_shift_s*unit_scale:.2f} {unit_name}), M={args.shots} shots",
        fontsize=12,
    )
    ax_osc.grid(True, alpha=0.3)
    ax_osc.legend(fontsize=9, loc="upper right", ncol=2)

    # Panel (b): Normalized Signal f_bar(t) = cos(ωt - 2ε)
    theory_norm = np.cos(OMEGA * times - preskill_phase_shift)
    ax_norm.plot(t_plot, theory_norm, "k--", linewidth=2,
                 label=r"Theory: $\cos(\omega t - 2\epsilon)$")
    ax_norm.errorbar(t_plot, norm_signals, yerr=norm_errors, fmt="s-",
                     color="tab:purple", capsize=3, label=r"Combined $\bar{f}(t)$ Sim")
    ax_norm.set_xlabel(f"Nominal Time ({unit_name})", fontsize=11)
    ax_norm.set_ylabel(r"Normalized Signal $\bar{f}(t)$", fontsize=11)
    ax_norm.set_title(r"(b) Multi-Party Unified Signal (Oujaa et al. Eq. 39)", fontsize=11)
    ax_norm.grid(True, alpha=0.3)
    ax_norm.legend(fontsize=9)

    # Panel (c): Relative Skew Errors (Demonstrating Preskill Cancellation)
    pair_labels = list(pair_errors_ps.keys())
    errors_list = [pair_errors_ps[p] for p in pair_labels]
    bar_colors = ["tab:cyan" if abs(e) < theoretical_dt_ps else "tab:red" for e in errors_list]

    bars = ax_bar.bar(pair_labels, errors_list, color=bar_colors, width=0.5, edgecolor="black")
    ax_bar.axhline(0, color="black", linewidth=1)
    ax_bar.axhline(+theoretical_dt_ps, color="gray", linestyle="--", label=rf"Bound $\pm\delta t_{{\rm theory}}$ ($\pm{theoretical_dt_ps:.1f}\,$ps)")
    ax_bar.axhline(-theoretical_dt_ps, color="gray", linestyle="--")

    for bar, err in zip(bars, errors_list):
        y_pos = err + (15 if err >= 0 else -30)
        ax_bar.text(bar.get_x() + bar.get_width()/2, y_pos, f"{err:+.1f} ps",
                    ha="center", fontsize=10, fontweight="bold")

    ax_bar.set_ylabel("Relative Clock Skew Error (ps)", fontsize=11)
    ax_bar.set_title(r"(c) Preskill Cancellation: Relative Skew Errors $\Delta\theta_{ij}$", fontsize=11)
    ax_bar.grid(True, alpha=0.3, axis="y")
    ax_bar.legend(fontsize=9, loc="lower right")

    # Save Figure 1
    plt.tight_layout()
    fig_path = cfg.data_figures_dir / "qcs_comprehensive_experiment.png"
    plt.savefig(fig_path, dpi=200)
    print(f"Publication-quality figure saved → {fig_path}\n")

    # --- Figure 2: Complete Network Clock Comparison (Including Alice) ---
    plot_all_clocks_comparison(
        cfg=cfg,
        clock_params=clock_params,
        extracted_metrics=extracted_metrics,
        preskill_time_shift_s=preskill_time_shift_s,
        OMEGA=OMEGA,
        unit_scale=unit_scale,
        unit_name=unit_name,
        standard_name=standard_name,
        F_super=F_super,
        theoretical_dt_ps=theoretical_dt_ps,
    )


def plot_all_clocks_comparison(
    cfg,
    clock_params: dict,
    extracted_metrics: dict,
    preskill_time_shift_s: float,
    OMEGA: float,
    unit_scale: float,
    unit_name: str,
    standard_name: str,
    F_super: float,
    theoretical_dt_ps: float,
) -> None:
    """Generate a dedicated publication-quality figure comparing all clocks including Alice.

    Args:
        cfg: QCS configuration object.
        clock_params: Injected ground-truth clock parameters.
        extracted_metrics: Fitted metrics from oscillation data.
        preskill_time_shift_s: Theoretical uncalibrated time shift 2ε/ω in seconds.
        OMEGA: Carrier angular frequency standard (rad/s).
        unit_scale: Scaling multiplier to convert seconds to display unit (ps or ns).
        unit_name: Display unit string ('ps' or 'ns').
        standard_name: Textual description of the chosen standard.
        F_super: Supersinglet state fidelity.
        theoretical_dt_ps: Theoretical error bound in picoseconds.
    """
    all_nodes = ["Alice", "Bob", "Charlie", "Dave"]
    node_colors = {
        "Alice": "tab:purple",
        "Bob": "tab:blue",
        "Charlie": "tab:orange",
        "Dave": "tab:green",
    }

    # Complete clock offsets relative to Alice (Alice = 0.0)
    true_skews = {"Alice": 0.0}
    apparent_skews = {"Alice": 0.0}
    calibrated_skews = {"Alice": 0.0}

    for n in ["Bob", "Charlie", "Dave"]:
        true_skews[n] = clock_params[n]["offset"]
        apparent_skews[n] = extracted_metrics[n]["estimated_skew_s"]
        calibrated_skews[n] = apparent_skews[n] - preskill_time_shift_s

    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0], hspace=0.35, wspace=0.28)

    ax_bars = fig.add_subplot(gs[0, 0])
    ax_pairs = fig.add_subplot(gs[0, 1])
    ax_mat = fig.add_subplot(gs[1, :])

    # Panel A: Clock Offsets of All Nodes (Relative to Alice)
    x = np.arange(len(all_nodes))
    w = 0.26

    true_vals = [true_skews[n] * unit_scale for n in all_nodes]
    app_vals = [apparent_skews[n] * unit_scale for n in all_nodes]
    cal_vals = [calibrated_skews[n] * unit_scale for n in all_nodes]

    rects1 = ax_bars.bar(x - w, true_vals, w, label="True Injected Offset θ", color="steelblue", edgecolor="black")
    rects2 = ax_bars.bar(x, app_vals, w, label=r"Apparent (with $+2\epsilon/\omega$)", color="salmon", edgecolor="black")
    rects3 = ax_bars.bar(x + w, cal_vals, w, label=r"Calibrated Estimate $\hat{\theta}$", color="mediumseagreen", edgecolor="black")

    ax_bars.axhline(0, color="black", linewidth=1)
    ax_bars.set_xticks(x)
    ax_bars.set_xticklabels(all_nodes, fontsize=11, fontweight="bold")
    ax_bars.set_ylabel(f"Clock Offset relative to Alice ({unit_name})", fontsize=11)
    ax_bars.set_title(f"(a) All Node Clocks vs. Alice Reference ({unit_name})\n[Alice = 0.0 {unit_name} Master Standard]", fontsize=11)
    ax_bars.grid(True, alpha=0.3, axis="y")
    ax_bars.legend(fontsize=9, loc="upper left")

    # Annotate values on bars
    for i, n in enumerate(all_nodes):
        if n == "Alice":
            continue
        err_ps = (calibrated_skews[n] - true_skews[n]) * 1e12
        ax_bars.text(x[i] + w, cal_vals[i] + (0.5 if cal_vals[i] >= 0 else -1.2),
                     f"Err: {err_ps:+.2f} ps", ha="center", fontsize=8.5, fontweight="bold", color="darkgreen")

    # Panel B: Pairwise Clock Differences for ALL Pairs (Including Alice)
    all_pairs = [
        ("Alice", "Bob"),
        ("Alice", "Charlie"),
        ("Alice", "Dave"),
        ("Bob", "Charlie"),
        ("Bob", "Dave"),
        ("Charlie", "Dave"),
    ]
    pair_labels = [f"{p1}↔{p2}" for p1, p2 in all_pairs]
    pair_true = []
    pair_est = []
    pair_errors_ps = []

    for p1, p2 in all_pairs:
        t1, t2 = true_skews[p1], true_skews[p2]
        c1, c2 = calibrated_skews[p1], calibrated_skews[p2]
        delta_true = (t2 - t1) * unit_scale
        delta_est = (c2 - c1) * unit_scale
        err_ps = ((c2 - c1) - (t2 - t1)) * 1e12

        pair_true.append(delta_true)
        pair_est.append(delta_est)
        pair_errors_ps.append(err_ps)

    y_pos = np.arange(len(pair_labels))
    ax_pairs.barh(y_pos - 0.16, pair_true, 0.32, label="True Difference Δθ", color="cornflowerblue", edgecolor="black")
    ax_pairs.barh(y_pos + 0.16, pair_est, 0.32, label="Estimated Difference Δθ̂", color="lightcoral", edgecolor="black")

    ax_pairs.set_yticks(y_pos)
    ax_pairs.set_yticklabels(pair_labels, fontsize=10, fontweight="bold")
    ax_pairs.set_xlabel(f"Clock Time Difference ({unit_name})", fontsize=11)
    ax_pairs.set_title("(b) Pairwise Clock Differences Across All 6 Node Pairs", fontsize=11)
    ax_pairs.grid(True, alpha=0.3, axis="x")
    ax_pairs.legend(fontsize=9, loc="lower right")

    for i, (err, val) in enumerate(zip(pair_errors_ps, pair_est)):
        ax_pairs.text(val + (0.3 if val >= 0 else -0.3), y_pos[i] + 0.16,
                      f"δ: {err:+.2f} ps", va="center", ha="left" if val >= 0 else "right",
                      fontsize=8.5, fontweight="bold")

    # Panel C: Full 4x4 Pairwise Synchronization Error Matrix (ps)
    error_matrix_ps = np.zeros((4, 4))
    for i, n1 in enumerate(all_nodes):
        for j, n2 in enumerate(all_nodes):
            if i == j:
                error_matrix_ps[i, j] = 0.0
            else:
                # Pairwise synchronization error |(c2 - c1) - (t2 - t1)| in ps
                t_diff = true_skews[n2] - true_skews[n1]
                c_diff = calibrated_skews[n2] - calibrated_skews[n1]
                error_matrix_ps[i, j] = abs((c_diff - t_diff) * 1e12)

    im = ax_mat.imshow(error_matrix_ps, cmap="YlGnBu", vmin=0.0, vmax=max(0.15, np.max(error_matrix_ps) * 1.2))

    ax_mat.set_xticks(np.arange(4))
    ax_mat.set_yticks(np.arange(4))
    ax_mat.set_xticklabels(all_nodes, fontsize=11, fontweight="bold")
    ax_mat.set_yticklabels(all_nodes, fontsize=11, fontweight="bold")
    ax_mat.set_title(
        f"(c) Pairwise Clock Synchronization Error Matrix |Δθ̂_ij - Δθ_ij| (in Picoseconds)\n"
        f"Standard: {standard_name} | F_super = {F_super:.4f} | Bound: δt_theory = {theoretical_dt_ps:.3f} ps",
        fontsize=11,
    )

    cbar = plt.colorbar(im, ax=ax_mat, orientation="vertical", pad=0.02, shrink=0.85)
    cbar.set_label("Absolute Error (ps)", fontsize=10)

    for i in range(4):
        for j in range(4):
            val = error_matrix_ps[i, j]
            text_color = "white" if val > 0.08 else "black"
            cell_text = f"{val:.3f} ps" if val > 0 else "0.000 ps\n(Self)"
            ax_mat.text(j, i, cell_text, ha="center", va="center", color=text_color,
                        fontsize=10.5, fontweight="bold")

    fig2_path = cfg.data_figures_dir / "qcs_all_clocks_comparison.png"
    plt.savefig(fig2_path, dpi=200, bbox_inches="tight")
    print(f"Dedicated All-Clocks Comparison figure saved → {fig2_path}\n")


if __name__ == "__main__":
    main()
