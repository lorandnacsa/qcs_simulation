#!/usr/bin/env python3
"""run_comprehensive_qcs_experiment.py — end-to-end QCS experiment on a 4-node star network.

Pipeline (Oujaa et al. Fig. 1, Steps 1-8):
  1. Resource (default `--resource prepared`, the paper's protocol):
       fibre links with independent, unknown lab phase conventions
         -> BBPSSW purification in the local frames to a common target fidelity
            + <ZZ> sector check (Steps 1-3)
         -> supersinglet distillation (Ahmad et al.; Step 4) with memory decoherence.
     The resulting state is defined in each lab's own phase convention, so no shared phase
     reference is assumed. `--resource direct` instead ships |S_4> from Alice in a single
     shared convention (phase-assumption-DEPENDENT; the paper's worst-case residual phase
     eps = arccos(sqrt F) is then injected on Alice's qubit, Eqs. 77-81).
  2. SeQUeNCe discrete-event network: fibre flight/classical latency, quantum memories,
     local clocks with offset, ppm drift and jitter (Bob 10 km, Charlie 20 km, Dave 15 km).
  3. Device noise: memory dwell (all parties incl. Alice), gate depolarising error, readout
     error (Alice's readout error flips the broadcast feed-forward bit), detector efficiency,
     dark counts.
  4. Analysis (no knowledge of the residual phase is used):
       - each receiver fits <X_n>(t) = V A_n cos(w(t - theta_n) - 2 eps) -> theta_n + 2 eps/w;
         the residual-phase term 2 eps/w is part of the error, not subtracted;
       - relative offsets between receivers (a residual phase on Alice's side is common-mode
         and cancels; independent per-lab phases would not, see validate_against_paper.py V7);
       - per-receiver normalised signals <X_n>/A_n, each compared with its own
         cos(w(t - theta_n) - 2 eps). Receivers are NOT averaged: their clocks differ.
     The 2pi branch is chosen with a coarse prior (true offset rounded to a quarter period,
     standing in for classical pre-synchronisation); the fit itself uses no truth.

Usage:
    PYTHONPATH=/workspace python qcs_simulation/experiments/run_comprehensive_qcs_experiment.py
    PYTHONPATH=/workspace python qcs_simulation/experiments/run_comprehensive_qcs_experiment.py --resource direct --fidelity 0.99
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

from qcs_simulation.core.analysis import single_node_phase_error
from qcs_simulation.core.measurement import THEORETICAL_AMPLITUDES, extract_clock_skew_from_oscillation
from qcs_simulation.core.noise import LINK_PRESETS
from qcs_simulation.core.preparation import prepare_supersinglet
from qcs_simulation.experiments.run_realistic_network_campaign import prep_config, random_phases
from qcs_simulation.network.protocol import QCSProtocol
from qcs_simulation.network.topology import build_qcs_star_topology
from qcs_simulation.utils.config import (
    FREQ_CESIUM_133,
    FREQ_RF_10MHZ,
    FREQ_STRONTIUM_87,
    get_physical_metrology_config,
)
from qcs_simulation.utils.io import reset_csv, save_raw_row

RECEIVERS = ["Bob", "Charlie", "Dave"]
DISTANCES = {"Bob": 10.0, "Charlie": 20.0, "Dave": 15.0}


def parse_args() -> argparse.Namespace:
    """Parse the command-line options (clock standard, shots, resource mode, ...)."""
    p =argparse.ArgumentParser(description="Comprehensive realistic QCS experiment")
    p.add_argument("--standard", choices=["cesium", "rf_10mhz", "strontium"], default="cesium",
                   help="Clock standard (default: %(default)s)")
    p.add_argument("--shots", type=int, default=4096, help="Copies per time step (default: %(default)s)")
    p.add_argument("--resource", choices=["prepared", "direct"], default="prepared",
                   help="prepared: purified/distilled in local frames (paper); direct: shared phase convention")
    p.add_argument("--fidelity", type=float, default=0.99,
                   help="direct mode only: F_super defining the injected worst-case residual phase")
    p.add_argument("--link", choices=sorted(LINK_PRESETS), default="stabilized",
                   help="Fibre link preset (default: %(default)s)")
    p.add_argument("--phase_seed", type=int, default=12, help="Seed of the random lab phase conventions")
    p.add_argument("--freq_mhz", type=float, default=None, help="Custom frequency in MHz (overrides --standard)")
    p.add_argument("--num_steps", type=int, default=25, help="Time steps across one period (default: %(default)s)")
    p.add_argument("--seed", type=int, default=1234, help="Master seed of the network/shot simulation")
    return p.parse_args()


def simulate(args, out_csv=None, verbose=True) -> dict:
    """Run one scan and fit it. Returns a dict with the raw signals, fits and errors."""
    log = print if verbose else (lambda *a, **k: None)
    if args.freq_mhz is not None:
        freq_hz, standard_name = args.freq_mhz * 1e6, f"Custom ({args.freq_mhz:.2f} MHz)"
    else:
        freq_hz, standard_name = {
            "cesium": (FREQ_CESIUM_133, "Cs-133 hyperfine standard"),
            "strontium": (FREQ_STRONTIUM_87, "Sr-87 optical lattice standard"),
            "rf_10mhz": (FREQ_RF_10MHZ, "10 MHz RF standard"),
        }[args.standard]

    cfg = get_physical_metrology_config(frequency_hz=freq_hz, num_shots=args.shots, num_steps=args.num_steps,
                                        seed=args.seed)
    cfg.ensure_directories()
    omega = cfg.omega
    period_s = 1.0 / freq_hz
    times = np.array(cfg.default_times)
    link = LINK_PRESETS[args.link]
    unit_scale, unit_name = (1e12, "ps") if period_s < 1e-9 else (1e9, "ns")

    # ---------------------------------------------------------------- resource
    phases = random_phases(args.phase_seed)
    if args.resource == "prepared":
        prep = prepare_supersinglet(DISTANCES, phases, prep_config(link=args.link, t1=cfg.default_t1, t2=cfg.default_t2))
        rho, f_super, eps_injected = prep.rho, prep.fidelity, 0.0
        resource_note = (f"prepared in local frames (BBPSSW to F_link>={min(r.fidelity for r in prep.links.values()):.3f}, "
                         f"{prep.distillation.best_iteration} distillation steps)")
    else:
        rho, f_super = None, float(args.fidelity)
        eps_injected = float(np.arccos(np.sqrt(np.clip(f_super, 0.0, 1.0))))
        resource_note = "direct |S_4> in ONE shared phase convention (phase-assumption-dependent)"
    # Worst-case residual phase compatible with F_super (paper Eqs. 77-81): unknown sign/size,
    # so it is an error-budget term, never a correction.
    eps_wc = float(np.arccos(np.sqrt(np.clip(f_super, 0.0, 1.0))))
    bias_wc_s = 2 * eps_wc / omega

    skew_scale = period_s / 100.0e-9  # offsets defined at 10 MHz and scaled to the period
    clock_params = {
        "Bob": {"offset": 15.0e-9 * skew_scale, "drift": 1.2e-6, "jitter_std": 0.01 * period_s},
        "Charlie": {"offset": -25.0e-9 * skew_scale, "drift": -2.1e-6, "jitter_std": 0.015 * period_s},
        "Dave": {"offset": 8.0e-9 * skew_scale, "drift": 0.7e-6, "jitter_std": 0.008 * period_s},
    }
    gate_depol = 1e-3
    readout_rates = (0.01, 0.02)

    log(f"\n{'=' * 78}\n  COMPREHENSIVE QUANTUM CLOCK SYNCHRONIZATION EXPERIMENT\n{'=' * 78}")
    log(f"  Standard          : {standard_name}, f0 = {freq_hz / 1e9:.4f} GHz, T0 = {period_s * unit_scale:.3f} {unit_name}")
    log(f"  Resource          : {resource_note}")
    log(f"  F_super           : {f_super:.4f}  -> worst-case residual 2eps/w = {bias_wc_s * 1e12:.3f} ps (budget, not subtracted)")
    if eps_injected:
        log(f"  Injected eps      : {eps_injected:.4f} rad on Alice's qubit (worst-case model)")
    log(f"  Fibre preset      : {args.link} (dephasing length {link.dephasing_length_km:g} km)")
    log(f"  Device noise      : gate depol {gate_depol:g}, readout {readout_rates} (incl. Alice), memory T1={cfg.default_t1} s T2={cfg.default_t2} s")
    log(f"  Copies per step   : M = {args.shots} x {len(times)} steps")
    log("  Clock offsets at t=0 (the true offsets at the measurement instant include ppm drift and are reported below):")
    log("    " + "  ".join(f"{r}: {clock_params[r]['offset'] * unit_scale:+.3f} {unit_name}" for r in RECEIVERS))
    log(f"{'=' * 78}\n")

    vals = {r: [] for r in RECEIVERS}
    errs = {r: [] for r in RECEIVERS}
    thetas = {r: [] for r in RECEIVERS}
    herald = {r: 0 for r in RECEIVERS}
    if out_csv is not None:
        reset_csv(out_csv)

    for k, t in enumerate(times):
        tl = Timeline()
        topo = build_qcs_star_topology(tl, config=cfg, clock_params=clock_params, rng_stream=k)
        tl.init()
        res = QCSProtocol(topo, shots_per_round=args.shots, omega=omega).run_round(
            round_id=k, target_local_times={r: float(t) for r in RECEIVERS}, apply_noise=True,
            epsilon=eps_injected, gate_depolarizing_error=gate_depol, readout_error_rates=readout_rates,
            link_params=link, resource=args.resource, resource_state=rho,
        )
        for r in RECEIVERS:
            m, e = res["expectations"][r]
            vals[r].append(m)
            errs[r].append(e)
            thetas[r].append(res["true_clock_offsets_s"][r])
            herald[r] += res["heralded_shots"][r]
            if out_csv is not None:
              save_raw_row(out_csv, {
                "round_id": k, "node": r, "t_nominal": t, "resource": args.resource,
                "theta_true_s": res["true_clock_offsets_s"][r], "t_wait_memory": res["wait_times_s"][r],
                "exp_val_x": m, "std_err_x": e, "normalized_x": m / THEORETICAL_AMPLITUDES[r],
                "heralded": res["heralded_shots"][r], "F_super": f_super, "eps_injected": eps_injected,
                "link": args.link,
            })
        log(f"Step {k:2d} | t={t * unit_scale:8.3f} {unit_name}  " +
              "  ".join(f"{r}: {res['expectations'][r][0]:+.4f}" for r in RECEIVERS))
    if out_csv is not None:
        log(f"\nRaw telemetry saved -> {out_csv}")

    # ---------------------------------------------------------------- analysis
    theta = {r: float(np.mean(thetas[r])) for r in RECEIVERS}
    fits, err_s, sn_s = {}, {}, {}
    for r in RECEIVERS:
        coarse = np.round(theta[r] / (period_s / 4)) * (period_s / 4)  # classical prior, T0/8 accurate
        fits[r] = extract_clock_skew_from_oscillation(times, np.array(vals[r]), omega, node=r,
                                                      initial_phase_guess=omega * coarse,
                                                      sigma=np.maximum(np.array(errs[r]), 1e-4))
        err_s[r] = fits[r]["estimated_skew_s"] - theta[r]
        vis = fits[r]["fitted_amplitude"] / THEORETICAL_AMPLITUDES[r]
        sn_s[r] = single_node_phase_error(THEORETICAL_AMPLITUDES[r], vis, herald[r]) / omega

    log(f"\n{'=' * 78}\n  CLOCK OFFSET RECOVERY (estimate = theta + residual-phase bias + noise)\n{'=' * 78}")
    log(f"  {'Node':8s} {'km':>4s} {'true theta':>12s} {'estimate':>12s} {'error ps':>10s} {'fit 1s ps':>10s} "
          f"{'shot-noise ps':>13s} {'visib.':>7s}")
    for r in RECEIVERS:
        vis = fits[r]["fitted_amplitude"] / THEORETICAL_AMPLITUDES[r]
        log(f"  {r:8s} {DISTANCES[r]:4.0f} {theta[r] * unit_scale:12.4f} {fits[r]['estimated_skew_s'] * unit_scale:12.4f} "
              f"{err_s[r] * 1e12:+10.3f} {fits[r]['skew_err_s'] * 1e12:10.3f} {sn_s[r] * 1e12:13.3f} {vis:7.3f}")
    log(f"  (offsets in {unit_name}; worst-case residual-phase bias allowed by F_super: +-{bias_wc_s * 1e12:.3f} ps)")

    pairs = [("Bob", "Charlie"), ("Bob", "Dave"), ("Charlie", "Dave")]
    rel = {}
    log("\n  RELATIVE OFFSETS BETWEEN RECEIVERS (common-mode residual phase on Alice's side cancels)")
    for a, b in pairs:
        true_d = theta[b] - theta[a]
        est_d = fits[b]["estimated_skew_s"] - fits[a]["estimated_skew_s"]
        sig = float(np.hypot(fits[a]["skew_err_s"], fits[b]["skew_err_s"]))
        rel[f"{a}-{b}"] = ((est_d - true_d) * 1e12, sig * 1e12)
        log(f"  {a}-{b:9s} true {true_d * unit_scale:+10.4f} {unit_name}  est {est_d * unit_scale:+10.4f} {unit_name}  "
              f"error {(est_d - true_d) * 1e12:+8.3f} ps  (fit 1 sigma {sig * 1e12:.3f} ps)")
    log(f"{'=' * 78}\n")

    return dict(cfg=cfg, args=args, times=times, omega=omega, period_s=period_s, unit_scale=unit_scale,
                unit_name=unit_name, standard_name=standard_name, f_super=f_super, eps_injected=eps_injected,
                bias_wc_s=bias_wc_s, vals=vals, errs=errs, theta=theta, fits=fits, err_s=err_s, sn_s=sn_s,
                herald=herald, rel=rel)


def main() -> None:
    """Run the experiment, write qcs_comprehensive_experiment.csv and save the figures."""
    args = parse_args()
    cfg0 = get_physical_metrology_config()
    cfg0.ensure_directories()
    r = simulate(args, out_csv=cfg0.data_raw_dir / "qcs_comprehensive_experiment.csv")
    cfg, times, omega = r["cfg"], r["times"], r["omega"]
    unit_scale, unit_name, standard_name = r["unit_scale"], r["unit_name"], r["standard_name"]
    f_super, eps_injected, bias_wc_s = r["f_super"], r["eps_injected"], r["bias_wc_s"]
    vals, errs, theta, fits, rel = r["vals"], r["errs"], r["theta"], r["fits"], r["rel"]

    # ---------------------------------------------------------------- figure 1
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0])
    ax_osc, ax_norm, ax_bar = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    t_plot = times * unit_scale
    colors = {"Bob": "tab:blue", "Charlie": "tab:orange", "Dave": "tab:green"}
    t_fine = np.linspace(times[0], times[-1], 400)
    for r in RECEIVERS:
        a = THEORETICAL_AMPLITUDES[r]
        ax_osc.plot(t_fine * unit_scale, a * np.cos(omega * (t_fine - theta[r]) - 2 * eps_injected), "--",
                    color=colors[r], alpha=0.7, label=rf"{r} ideal ($\theta$={theta[r] * unit_scale:+.2f} {unit_name}, V=1)")
        ax_osc.errorbar(t_plot, vals[r], yerr=errs[r], fmt="o", color=colors[r], capsize=3,
                        label=rf"{r} sim (fit $\hat\theta$={fits[r]['estimated_skew_s'] * unit_scale:+.2f} {unit_name})")
    ax_osc.set_xlabel(f"nominal interrogation time ({unit_name})")
    ax_osc.set_ylabel(r"$\langle X_n\rangle$")
    ax_osc.set_title(f"(a) Receiver signals, {standard_name}, resource: {args.resource}, F_super={f_super:.3f}, "
                     f"link: {args.link}, M={args.shots}/step")
    ax_osc.grid(alpha=0.3)
    ax_osc.legend(fontsize=8, ncol=2, loc="upper right")

    # (b) each receiver's own normalised signal against its own clock offset (paper Eqs. 5, 8)
    for r in RECEIVERS:
        a = THEORETICAL_AMPLITUDES[r]
        ax_norm.plot(t_fine * unit_scale, np.cos(omega * (t_fine - theta[r]) - 2 * eps_injected), "-",
                     color=colors[r], alpha=0.5)
        ax_norm.errorbar(t_plot, np.array(vals[r]) / a, yerr=np.array(errs[r]) / abs(a), fmt="o", ms=4,
                         color=colors[r], capsize=2, label=rf"{r}: $\langle X\rangle/A_n$")
    ax_norm.set_xlabel(f"nominal time ({unit_name})")
    ax_norm.set_ylabel(r"$\langle X_n\rangle / A_n$")
    ax_norm.set_title(r"(b) Normalised signals vs $\cos(\omega(t-\theta_n)-2\epsilon)$ (per receiver)")
    ax_norm.grid(alpha=0.3)
    ax_norm.legend(fontsize=8)

    labels = list(rel)
    e_vals = np.array([rel[p][0] for p in labels])
    s_vals = np.array([rel[p][1] for p in labels])
    ax_bar.bar(labels, e_vals, yerr=s_vals, capsize=6, color="tab:cyan", edgecolor="black", width=0.5,
               label="error, fit $\\pm1\\sigma$")
    ax_bar.axhline(0, color="black", lw=1)
    span = max(1e-3, float(np.max(np.abs(e_vals) + s_vals))) * 1.4
    ax_bar.set_ylim(-span, span)
    for x, e, s in zip(range(len(labels)), e_vals, s_vals):
        ax_bar.text(x, e + np.sign(e or 1) * (s + 0.06 * span), f"{e:+.2f} ps", ha="center",
                    va="bottom" if e >= 0 else "top", fontsize=9, fontweight="bold")
    ax_bar.set_ylabel("relative offset error (ps)")
    ax_bar.set_title(r"(c) Receiver-receiver offsets $\Delta\hat\theta_{ij}-\Delta\theta_{ij}$")
    ax_bar.grid(alpha=0.3, axis="y")
    ax_bar.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    fig_path = cfg.data_figures_dir / "qcs_comprehensive_experiment.png"
    plt.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f"Figure saved -> {fig_path}")

    plot_all_clocks_comparison(cfg, theta, fits, unit_scale, unit_name, standard_name, f_super, bias_wc_s, args.resource)


def plot_all_clocks_comparison(cfg, theta, fits, unit_scale, unit_name, standard_name, f_super, bias_wc_s, resource):
    """All clocks relative to Alice: true vs estimated offsets and the pairwise error matrix."""
    nodes = ["Alice"] + RECEIVERS
    true = {"Alice": 0.0, **theta}
    est = {"Alice": 0.0, **{r: fits[r]["estimated_skew_s"] for r in RECEIVERS}}
    sig = {"Alice": 0.0, **{r: fits[r]["skew_err_s"] for r in RECEIVERS}}

    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.35, wspace=0.28)
    ax_b, ax_err, ax_m = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])

    x = np.arange(len(nodes))
    ax_b.bar(x - 0.18, [true[n] * unit_scale for n in nodes], 0.36, label=r"true offset $\theta$", color="steelblue",
             edgecolor="black")
    ax_b.bar(x + 0.18, [est[n] * unit_scale for n in nodes], 0.36, label=r"QCS estimate $\hat\theta$",
             color="mediumseagreen", edgecolor="black")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(nodes)
    ax_b.axhline(0, color="black", lw=1)
    ax_b.set_ylabel(f"offset relative to Alice ({unit_name})")
    ax_b.set_title("(a) Clock offsets relative to Alice")
    ax_b.legend(fontsize=9)
    ax_b.grid(alpha=0.3, axis="y")

    errs = [(est[n] - true[n]) * 1e12 for n in RECEIVERS]
    ax_err.errorbar(range(3), errs, yerr=[sig[n] * 1e12 for n in RECEIVERS], fmt="o", capsize=6, color="black",
                    label="estimate - truth, fit $\\pm1\\sigma$")
    ax_err.axhspan(-bias_wc_s * 1e12, bias_wc_s * 1e12, color="orange", alpha=0.2,
                   label=f"worst-case residual-phase bias (F={f_super:.3f})")
    ax_err.axhline(0, color="black", lw=1)
    ax_err.set_xticks(range(3))
    ax_err.set_xticklabels(RECEIVERS)
    ax_err.set_ylabel("error (ps)")
    ax_err.set_title("(b) Offset errors (no residual-phase calibration)")
    ax_err.legend(fontsize=8)
    ax_err.grid(alpha=0.3, axis="y")

    mat = np.array([[abs(((est[b] - est[a]) - (true[b] - true[a])) * 1e12) for b in nodes] for a in nodes])
    im = ax_m.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=max(1e-3, mat.max() * 1.2))
    ax_m.set_xticks(range(4))
    ax_m.set_yticks(range(4))
    ax_m.set_xticklabels(nodes)
    ax_m.set_yticklabels(nodes)
    ax_m.set_title(f"(c) Pairwise synchronisation error |Δθ̂ - Δθ| (ps) — {standard_name}, resource: {resource}, "
                   f"F_super={f_super:.3f}")
    plt.colorbar(im, ax=ax_m, pad=0.02, shrink=0.85).set_label("ps")
    for i in range(4):
        for j in range(4):
            ax_m.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center",
                      color="white" if mat[i, j] > 0.6 * mat.max() else "black", fontsize=10, fontweight="bold")
    path = cfg.data_figures_dir / "qcs_all_clocks_comparison.png"
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved -> {path}\n")


if __name__ == "__main__":
    main()
