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
    return p.parse_args()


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


if __name__ == "__main__":
    main()
