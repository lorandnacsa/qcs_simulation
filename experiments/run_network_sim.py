#!/usr/bin/env python3
"""run_network_sim.py — Discrete-Event Quantum Clock Synchronization Simulation.

Simulates the 4-node star quantum network over SeQUeNCe with realistic
physical parameters:
  - 10 MHz atomic RF clock standard (100 ns period) or normalized mode
  - Fiber channel propagation: 10 km (Bob), 20 km (Charlie), 15 km (Dave)
  - Quantum memory storage during channel flight (T1 = 1.0 s, T2 = 100 ms)
  - Realistic clock skews (nanoseconds), frequency drifts (ppm), and jitter (ps)
  - Recovery of clock offsets (modulo one clock period T0) from single-node cosine fits

Accuracy: delta_t = delta_phi / omega. With M_tot heralded copies a single-node fit reaches
delta_phi ~ sqrt(2 / ((V A_n)^2 M_tot)); at 10 MHz (1/omega = 15.9 ns) and the default
25 x 4096 copies this is a few hundred ps, not ps. Picosecond-level timing needs a GHz /
optical clock transition (the paper's ~10 ps estimate is for Cs) or far more copies.

NOTE: this script uses the `direct` resource: |S_4> distributed from Alice in ONE shared phase
convention, without purification. That is the phase-assumption-DEPENDENT setting the paper
sets out to remove; it isolates the network/clock/noise mechanics. The paper's protocol
(purification in local frames + distillation, `prepared` resource) is used by
run_comprehensive_qcs_experiment.py and run_realistic_network_campaign.py.

Usage:
    PYTHONPATH=/workspace python qcs_simulation/experiments/run_network_sim.py --mode physical
    PYTHONPATH=/workspace python qcs_simulation/experiments/run_network_sim.py --mode physical --shots 4096 --noise realistic
"""

import argparse
import sys
from dataclasses import replace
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
from qcs_simulation.utils.io import reset_csv, save_raw_row
from qcs_simulation.network.topology import build_qcs_star_topology
from qcs_simulation.network.protocol import QCSProtocol
from qcs_simulation.core.measurement import (
    extract_clock_skew_from_oscillation,
    THEORETICAL_AMPLITUDES,
)
from qcs_simulation.core.analysis import preskill_error_bound, single_node_phase_error

# Memory coherence of the physical mode expressed in clock periods (10 MHz reference):
# T1 = 1 s = 1e7 periods, T2 = 0.1 s = 1e6 periods.
REFERENCE_FREQ_HZ = 10e6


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
        # Normalized units (omega = 1): one period lasts 2*pi time units, so the memory
        # T1/T2 must be rescaled to the same number of clock periods as in physical mode;
        # otherwise the interrogation time (up to 2*pi) dwarfs T2 = 0.1 and erases the signal.
        period = 2 * np.pi / DEFAULT_CONFIG.omega
        cfg = replace(
            DEFAULT_CONFIG,
            default_t1=DEFAULT_CONFIG.default_t1 * REFERENCE_FREQ_HZ * period,
            default_t2=DEFAULT_CONFIG.default_t2 * REFERENCE_FREQ_HZ * period,
            default_times=np.linspace(0.0, period, args.num_steps, endpoint=False).tolist(),
        )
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
    print("  Resource            : direct |S_4> in a shared phase convention (phase-assumption-dependent)")
    print(f"{'='*75}\n")

    if args.study in ("snapshot", "all"):
        # Storage for results
        all_results: dict = {"Bob": [], "Charlie": [], "Dave": []}
        all_errors: dict = {"Bob": [], "Charlie": [], "Dave": []}
        out_csv = cfg.data_raw_dir / f"qcs_network_{args.mode}.csv"
        reset_csv(out_csv)
        true_offsets: dict = {"Bob": [], "Charlie": [], "Dave": []}
        heralded: dict = {"Bob": 0, "Charlie": 0, "Dave": 0}

        for step_idx, t in enumerate(times):
            tl = Timeline()
            topo = build_qcs_star_topology(tl, config=cfg, clock_params=clock_params, rng_stream=step_idx)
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
                true_offsets[node].append(res["true_clock_offsets_s"][node])
                heralded[node] += res["heralded_shots"][node]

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
        period_s = 2 * np.pi / OMEGA
        err_scale, err_label = (1e12, "ps") if args.mode == "physical" else (1.0, "rad")
        print(f"\n{'='*100}")
        print(f"  CLOCK SKEW RECOVERY & VERIFICATION TABLE")
        print(f"{'='*100}")
        print("  Ground truth = clock offset at the measurement instant: theta_0 + drift * T0 (+ jitter)")
        print(f"  Skews are recovered modulo one period T0 = {period_s*time_unit_scale:.2f} {time_unit_label}; "
              "the branch comes from a coarse prior (T0/4 grid).")
        print(f"  {'Node':8s}  {f'theta(t) ({time_unit_label})':>14s}  {f'Estimated ({time_unit_label})':>15s}  "
              f"{f'Error ({err_label})':>12s}  {f'1σ fit ({err_label})':>12s}  {'Error/σ':>8s}  "
              f"{f'1-node SN ({err_label})':>15s}  {f'Eq.9 F=1 ({err_label})':>15s}  {'Visib.':>7s}")
        print("  " + "-" * 118)

        extracted_metrics = {}
        for node in ["Bob", "Charlie", "Dave"]:
            y_sim = np.array(all_results[node])
            injected_s = float(np.mean(true_offsets[node]))
            # Coarse prior, as from classical synchronisation: the true offset rounded to a
            # quarter-period grid (accurate to T0/8). It only selects the 2*pi branch.
            coarse_s = np.round(injected_s / (period_s / 4)) * (period_s / 4)
            fit_info = extract_clock_skew_from_oscillation(
                times=times,
                exp_vals=y_sim,
                omega=OMEGA,
                node=node,
                initial_phase_guess=OMEGA * coarse_s,
                sigma=np.maximum(np.array(all_errors[node]), 1e-6),
            )
            extracted_metrics[node] = fit_info

            est_s = fit_info["estimated_skew_s"]
            err_s = est_s - injected_s
            sig_s = fit_info["skew_err_s"]
            vis = fit_info["fitted_amplitude"] / THEORETICAL_AMPLITUDES[node]
            # Expected shot-noise floor of this single-node estimator, and the paper's
            # (more optimistic) Eq. 9 shot-noise term for the same number of copies.
            sn_s = single_node_phase_error(THEORETICAL_AMPLITUDES[node], vis, heralded[node]) / OMEGA
            eq9_s = preskill_error_bound(max(1, heralded[node]), 1.0, OMEGA)

            print(
                f"  {node:8s}  "
                f"{injected_s * time_unit_scale:>14.3f}  "
                f"{est_s * time_unit_scale:>15.3f}  "
                f"{err_s * err_scale:>12.4f}  "
                f"{sig_s * err_scale:>12.4f}  "
                f"{err_s / sig_s:>8.2f}  "
                f"{sn_s * err_scale:>15.4f}  "
                f"{eq9_s * err_scale:>15.4f}  "
                f"{vis:>7.3f}"
            )

        # --- Publication Plotting ---
        fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
        colors = {"Bob": "tab:blue", "Charlie": "tab:orange", "Dave": "tab:green"}

        t_plot = times * time_unit_scale

        for ax, node in zip(axes, ["Bob", "Charlie", "Dave"]):
            amp_th = THEORETICAL_AMPLITUDES[node]
            inj_skew = float(np.mean(true_offsets[node]))
            est_skew = extracted_metrics[node]["estimated_skew_s"]

            # Theoretical reference with injected skew
            theory_curve = amp_th * np.cos(OMEGA * (times - inj_skew))
            sim = np.array(all_results[node])
            errs = np.array(all_errors[node])

            ax.plot(t_plot, theory_curve, "k--", linewidth=1.5,
                    label=rf"Ideal theory, V=1 ($\theta = {inj_skew*time_unit_scale:+.1f}\,${time_unit_label})")
            ax.errorbar(t_plot, sim, yerr=errs, fmt="o-", color=colors[node],
                        capsize=3, label=rf"{node} Sim (Fit $\hat{{\theta}} = {est_skew*time_unit_scale:+.1f}\,${time_unit_label})",
                        linewidth=1)
            ax.set_ylabel(rf"$\langle X_{{{node[0]}}}\rangle$", fontsize=11)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=9, loc="upper right")

        axes[-1].set_xlabel(f"Nominal Interrogation Time ({time_unit_label})", fontsize=11)
        axes[0].set_title(
            f"Multiparty QCS Simulation — {args.mode.capitalize()} Mode ({args.noise} noise, {args.shots} shots)\n"
            "Star network: " + ", ".join(f"{k[0]} {v:g} km" for k, v in cfg.channel_lengths_km.items()),
            fontsize=12,
        )
        plt.tight_layout()

        fig_path = cfg.data_figures_dir / f"qcs_network_{args.mode}_oscillations.png"
        plt.savefig(fig_path, dpi=200)
        print(f"\nOscillation figure saved → {fig_path}\n")

    if args.study in ("tracking", "all"):
        # Realistic tracking on one persistent timeline lives in the campaign script; it uses
        # this run's physical config (frequency, memory T1/T2, link lengths, seed).
        if args.mode != "physical":
            raise SystemExit("--study tracking needs --mode physical (normalized units have no physical clock rates)")
        from qcs_simulation.experiments.run_realistic_network_campaign import tracking_allan_study
        tracking_allan_study(cfg, shots=args.shots, num_epochs=30, label=f"netsim_{OMEGA / (2 * np.pi) / 1e6:g}MHz")


if __name__ == "__main__":
    main()
