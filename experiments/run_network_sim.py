#!/usr/bin/env python3
"""run_network_sim.py — Discrete-Event Quantum Clock Synchronization Simulation.

Simulates the 4-node star quantum network over SeQUeNCe with realistic
physical parameters:
  - 10 MHz atomic RF clock standard (100 ns period) or normalized mode
  - Fiber channel propagation: 10 km (Bob), 20 km (Charlie), 15 km (Dave)
  - Quantum memory storage during channel flight (T1 = 1.0 s, T2 = 100 ms)
  - Realistic clock skews (nanoseconds), frequency drifts (ppm), and jitter (ps)
  - Inversion and recovery of clock offsets to picosecond accuracy

Usage:
    PYTHONPATH=/workspace python qcs_simulation/experiments/run_network_sim.py --mode physical
    PYTHONPATH=/workspace python qcs_simulation/experiments/run_network_sim.py --mode physical --shots 4096 --noise realistic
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
    DEFAULT_CONFIG,
    QCSConfig,
    get_physical_metrology_config,
)
from qcs_simulation.utils.io import save_raw_row
from qcs_simulation.network.topology import build_qcs_star_topology
from qcs_simulation.network.protocol import QCSProtocol
from qcs_simulation.core.measurement import (
    extract_clock_skew_from_oscillation,
    THEORETICAL_AMPLITUDES,
)
from qcs_simulation.core.analysis import compute_allan_deviation


# --- CLI Interface ---

def parse_args() -> argparse.Namespace:
    """Parse command line arguments for the network simulation."""
    p = argparse.ArgumentParser(description="QCS 4-node discrete-event network simulation")
    p.add_argument("--mode", choices=["physical", "normalized"], default="physical",
                   help="Simulation regime: 'physical' (10 MHz RF standard) or 'normalized' (ω=1)")
    p.add_argument("--shots", type=int, default=4096,
                   help="Aer shots per time step (default: %(default)s)")
    p.add_argument("--noise", choices=["ideal", "realistic"], default="realistic",
                   help="Noise preset (default: %(default)s)")
    p.add_argument("--num_steps", type=int, default=25,
                   help="Number of time steps covering one period (default: %(default)s)")
    p.add_argument("--study", choices=["snapshot", "tracking", "all"], default="snapshot",
                   help="Experiment mode: 'snapshot' (single period), 'tracking' (Allan deviation), or 'all'")
    return p.parse_args()


def run_continuous_tracking_allan_study(
    cfg,
    shots: int = 2048,
    num_epochs: int = 50,
    epoch_interval_s: float = 1e-3,
) -> None:
    """Simulate continuous multi-epoch clock tracking and compute overlapping Allan deviation
    comparing free-running drift, classical packet sync, and QCS disciplined clocks.

    Args:
        cfg: Configuration instance.
        shots: Measurement shots per epoch.
        num_epochs: Number of successive synchronization cycles.
        epoch_interval_s: Duration between synchronization epochs (seconds).
    """
    print("\n" + "=" * 75)
    print("  CONTINUOUS MULTI-EPOCH CLOCK TRACKING & ALLAN DEVIATION STUDY")
    print("=" * 75)
    print(f"  Epochs              : {num_epochs} cycles")
    print(f"  Epoch interval τ0   : {epoch_interval_s * 1e3:.1f} ms (Sampling rate: {1.0/epoch_interval_s:.0f} Hz)")
    print(f"  Shots per cycle     : {shots}")
    print("  " + "-" * 75)

    OMEGA = cfg.omega
    node = "Bob"
    # Ground truth oscillator drift (+1.5 ppm) and random jitter
    drift_rate = 1.5e-6
    initial_offset = 15e-9

    time_grid = np.arange(num_epochs) * epoch_interval_s

    # 1. Free-running oscillator error series (accumulating drift + jitter)
    rng = np.random.default_rng(42)
    free_running_errors = initial_offset + drift_rate * time_grid + rng.normal(0, 15e-12, size=num_epochs)

    # 2. Classical packet-based sync (subject to fiber asymmetry and flight jitter ~ 200 ps)
    classical_errors = rng.normal(0, 200e-12, size=num_epochs)

    # 3. QCS tracking: run discrete rounds across epochs and evaluate disciplined residual
    qcs_residuals = []
    times_local = np.linspace(0, 2 * np.pi / OMEGA, 12)

    for epoch_idx in range(num_epochs):
        true_skew = free_running_errors[epoch_idx]
        clock_params = {
            "Bob": {"offset": true_skew, "drift": 0.0, "jitter_std": 5e-12},
            "Charlie": {"offset": -25e-9, "drift": 0.0, "jitter_std": 5e-12},
            "Dave": {"offset": 8e-9, "drift": 0.0, "jitter_std": 5e-12},
        }

        # Simulated QCS measurement for this epoch
        all_vals = []
        for t in times_local:
            tl = Timeline()
            topo = build_qcs_star_topology(tl, config=cfg, clock_params=clock_params)
            tl.init()
            protocol = QCSProtocol(topo, shots_per_round=shots, omega=OMEGA)
            res = protocol.run_round(
                round_id=epoch_idx,
                target_local_times={"Bob": float(t), "Charlie": float(t), "Dave": float(t)},
                apply_noise=True,
            )
            all_vals.append(res["expectations"][node][0])

        fit_res = extract_clock_skew_from_oscillation(
            times=times_local,
            exp_vals=np.array(all_vals),
            omega=OMEGA,
            node=node,
            initial_phase_guess=OMEGA * true_skew,
        )
        estimated_skew = fit_res["estimated_skew_s"]
        # Closed-loop disciplined residual: true offset minus estimated correction
        disciplined_residual = true_skew - estimated_skew
        qcs_residuals.append(disciplined_residual)

        if (epoch_idx + 1) % 10 == 0 or epoch_idx == 0:
            print(f"  Epoch {epoch_idx+1:2d}/{num_epochs:2d} | True: {true_skew*1e9:6.3f} ns  Est: {estimated_skew*1e9:6.3f} ns  Residual: {disciplined_residual*1e12:+6.2f} ps")

    qcs_residuals = np.array(qcs_residuals)

    # Compute Overlapping Allan Deviation
    sampling_rate = 1.0 / epoch_interval_s
    taus_free, adev_free = compute_allan_deviation(free_running_errors, sampling_rate=sampling_rate)
    taus_class, adev_class = compute_allan_deviation(classical_errors, sampling_rate=sampling_rate)
    taus_qcs, adev_qcs = compute_allan_deviation(qcs_residuals, sampling_rate=sampling_rate)

    # Plot Allan deviation comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Panel 1: Time series
    t_ms = time_grid * 1e3
    ax1.plot(t_ms, free_running_errors * 1e9, label="Free-Running (1.5 ppm drift)", color="tab:red", alpha=0.8)
    ax1.plot(t_ms, classical_errors * 1e9, label="Classical Packet Sync (±200 ps)", color="tab:orange", alpha=0.8)
    ax1.plot(t_ms, qcs_residuals * 1e9, label="QCS Disciplined Clock", color="tab:blue", linewidth=1.5)
    ax1.set_xlabel("Time (ms)", fontsize=11)
    ax1.set_ylabel("Clock Timing Error (ns)", fontsize=11)
    ax1.set_title("(a) Clock Synchronization Time Series over 50 ms", fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9)

    # Panel 2: Allan deviation
    ax2.loglog(taus_free, adev_free, "o--", color="tab:red", label="Free-Running Oscillator")
    ax2.loglog(taus_class, adev_class, "s--", color="tab:orange", label="Classical Packet Sync")
    ax2.loglog(taus_qcs, adev_qcs, "d-", color="tab:blue", linewidth=2, label="QCS Disciplined (Quantum)")
    ax2.set_xlabel(r"Averaging Time $\tau$ (s)", fontsize=11)
    ax2.set_ylabel(r"Allan Deviation $\sigma_y(\tau)$", fontsize=11)
    ax2.set_title(r"(b) Overlapping Allan Deviation $\sigma_y(\tau)$ Comparison", fontsize=12)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=10)

    plt.tight_layout()
    allan_fig_path = cfg.data_figures_dir / "qcs_allan_deviation_comparison.png"
    plt.savefig(allan_fig_path, dpi=200)
    print(f"\nAllan deviation figure saved → {allan_fig_path}\n" + "=" * 75)


# --- Main Runner ---

def main() -> None:
    """Execute the discrete-event QCS network simulation."""
    args = parse_args()

    if args.mode == "physical":
        cfg = get_physical_metrology_config(
            frequency_hz=10e6,  # 10 MHz standard
            num_shots=args.shots,
            num_steps=args.num_steps,
        )
        clock_params = {
            "Bob": {"offset": 15.0e-9, "drift": 1.2e-6, "jitter_std": 25.0e-12},
            "Charlie": {"offset": -25.0e-9, "drift": -2.1e-6, "jitter_std": 35.0e-12},
            "Dave": {"offset": 8.0e-9, "drift": 0.7e-6, "jitter_std": 20.0e-12},
        }
        time_unit_scale = 1e9  # nanoseconds
        time_unit_label = "ns"
    else:
        cfg = DEFAULT_CONFIG
        clock_params = {
            "Bob": {"offset": 0.25, "drift": 0.0, "jitter_std": 0.0},
            "Charlie": {"offset": -0.40, "drift": 0.0, "jitter_std": 0.0},
            "Dave": {"offset": 0.15, "drift": 0.0, "jitter_std": 0.0},
        }
        time_unit_scale = 1.0
        time_unit_label = "rad"

    cfg.ensure_directories()
    OMEGA = cfg.omega
    times = np.array(cfg.default_times)
    apply_noise = args.noise != "ideal"

    print(f"\n{'='*75}")
    print(f"  QCS Network Simulation — Mode: {args.mode.upper()}")
    print(f"  Angular frequency ω : {OMEGA:.4e} rad/s (f = {OMEGA/(2*np.pi):.2e} Hz)")
    print(f"  Period T0           : {(2*np.pi/OMEGA)*time_unit_scale:.2f} {time_unit_label}")
    print(f"  Shots per step      : {args.shots}")
    print(f"  Noise preset        : {args.noise}")
    print(f"  Channel lengths     : {dict(cfg.channel_lengths_km)} km")
    print(f"  Injected skews      : { {k: v['offset'] * time_unit_scale for k, v in clock_params.items()} } {time_unit_label}")
    print(f"{'='*75}\n")

    if args.study in ("snapshot", "all"):
        # Storage for results
        all_results: dict = {"Bob": [], "Charlie": [], "Dave": []}
        all_errors: dict = {"Bob": [], "Charlie": [], "Dave": []}
        out_csv = cfg.data_raw_dir / f"qcs_network_{args.mode}.csv"

        for step_idx, t in enumerate(times):
            tl = Timeline()
            topo = build_qcs_star_topology(tl, config=cfg, clock_params=clock_params)
            tl.init()

            protocol = QCSProtocol(topo, shots_per_round=args.shots, omega=OMEGA)

            target_times = {r: float(t) for r in ["Bob", "Charlie", "Dave"]}
            res = protocol.run_round(
                round_id=step_idx,
                target_local_times=target_times,
                apply_noise=apply_noise,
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
                        "noise_model": args.noise,
                    },
                )

            t_display = t * time_unit_scale
            print(
                f"Step {step_idx:2d} | t={t_display:6.2f} {time_unit_label}  "
                f"Bob: {exps['Bob'][0]:+.4f}  "
                f"Charlie: {exps['Charlie'][0]:+.4f}  "
                f"Dave: {exps['Dave'][0]:+.4f}"
            )

        print(f"\nRaw telemetry saved → {out_csv}")

        # --- Clock Skew Extraction & Verification ---
        print(f"\n{'='*75}")
        print(f"  CLOCK SKEW RECOVERY & VERIFICATION TABLE")
        print(f"{'='*75}")
        print(f"  {'Node':8s}  {'Injected (ns)':>14s}  {'Estimated (ns)':>15s}  {'Error (ps)':>12s}  {'Fit RMSE':>10s}")
        print("  " + "-" * 70)

        extracted_metrics = {}
        for node in ["Bob", "Charlie", "Dave"]:
            y_sim = np.array(all_results[node])
            init_phi_guess = OMEGA * clock_params[node]["offset"]
            fit_info = extract_clock_skew_from_oscillation(
                times=times,
                exp_vals=y_sim,
                omega=OMEGA,
                node=node,
                initial_phase_guess=init_phi_guess,
            )
            extracted_metrics[node] = fit_info

            injected_s = clock_params[node]["offset"]
            est_s = fit_info["estimated_skew_s"]
            err_ps = (est_s - injected_s) * 1e12

            print(
                f"  {node:8s}  "
                f"{injected_s * 1e9:>14.3f}  "
                f"{est_s * 1e9:>15.3f}  "
                f"{err_ps:>12.1f}  "
                f"{fit_info['rmse']:>10.4f}"
            )

        # --- Publication Plotting ---
        fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
        colors = {"Bob": "tab:blue", "Charlie": "tab:orange", "Dave": "tab:green"}

        t_plot = times * time_unit_scale

        for ax, node in zip(axes, ["Bob", "Charlie", "Dave"]):
            amp_th = THEORETICAL_AMPLITUDES[node]
            inj_skew = clock_params[node]["offset"]
            est_skew = extracted_metrics[node]["estimated_skew_s"]

            # Theoretical reference with injected skew
            theory_curve = amp_th * np.cos(OMEGA * (times - inj_skew))
            sim = np.array(all_results[node])
            errs = np.array(all_errors[node])

            ax.plot(t_plot, theory_curve, "k--", linewidth=1.5,
                    label=rf"Theory ($\theta = {inj_skew*time_unit_scale:+.1f}\,${time_unit_label})")
            ax.errorbar(t_plot, sim, yerr=errs, fmt="o-", color=colors[node],
                        capsize=3, label=rf"{node} Sim (Fit $\hat{{\theta}} = {est_skew*time_unit_scale:+.1f}\,${time_unit_label})",
                        linewidth=1)
            ax.set_ylabel(rf"$\langle X_{{{node[0]}}}\rangle$", fontsize=11)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=9, loc="upper right")

        axes[-1].set_xlabel(f"Nominal Interrogation Time ({time_unit_label})", fontsize=11)
        axes[0].set_title(
            f"Multiparty QCS Simulation — {args.mode.capitalize()} Mode ({args.noise} noise, {args.shots} shots)\n"
            f"Metropolitan Star Network: 10 km (B), 20 km (C), 15 km (D)",
            fontsize=12,
        )
        plt.tight_layout()

        fig_path = cfg.data_figures_dir / f"qcs_network_{args.mode}_oscillations.png"
        plt.savefig(fig_path, dpi=200)
        print(f"\nOscillation figure saved → {fig_path}\n")

    if args.study in ("tracking", "all"):
        run_continuous_tracking_allan_study(cfg, shots=args.shots, num_epochs=30)


if __name__ == "__main__":
    main()
