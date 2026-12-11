#!/usr/bin/env python3
"""run_realistic_network_campaign.py — test Oujaa et al. on a realistic network.

Full pipeline per configuration:
    fibre links with independent lab phase conventions
      -> raw Bell pairs (loss, fibre dephasing/PMD, transduction)
      -> BBPSSW purification in the local frames to a common target fidelity
         + <ZZ> sector check (0, pi and, as a project extension, +-pi/2 rotations)
      -> Ahmad Step-2 twirl, supersinglet distillation with memory decoherence while waiting
      -> SeQUeNCe QCS rounds: local clocks (offset, ppm drift, jitter), fibre/classical latency,
         memory dwell, gate/readout error, detector efficiency, dark counts
      -> timing estimate vs ground truth (clock offset at the measurement instant)

Studies (each seeded; results in data/raw/campaign_*.csv, figures in data/figures/campaign_*.png):
    distance  : link length 1-100 km -> F_super, Bell-pair cost, wall-clock, timing error
                (single-node fits, several seeds, vs the single-node shot-noise expectation)
    standards : 10 MHz / Cs-133 / Sr-87 -> timing error vs M, jitter washout, 2pi ambiguity
    memory    : T2 x multiplexing -> where memory decoherence limits F_super
    preskill  : unpurified vs purified bias over random phase conventions
    tracking  : persistent timeline, drifting clocks; Bob's clock is steered (phase + frequency
                loop) by the QCS estimate each epoch -> disciplined vs free-running time error,
                Allan deviation; a synthetic 1 ns white-noise curve marks the classical level

Usage:
    python qcs_simulation/experiments/run_realistic_network_campaign.py --study all [--quick]
"""

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from sequence.kernel.timeline import Timeline

from qcs_simulation.core.analysis import (
    compute_allan_deviation, corrected_timing_error, preskill_error_bound, single_node_phase_error,
)
from qcs_simulation.core.measurement import extract_clock_skew_from_oscillation
from qcs_simulation.core.noise import LINK_PRESETS
from qcs_simulation.core.preparation import PreparationConfig, prepare_supersinglet
from qcs_simulation.network.protocol import QCSProtocol
from qcs_simulation.network.topology import build_qcs_star_topology
from qcs_simulation.utils.config import (
    FREQ_CESIUM_133, FREQ_RF_10MHZ, FREQ_STRONTIUM_87, get_physical_metrology_config,
)
from qcs_simulation.utils.io import save_raw_rows

RECEIVERS = ["Bob", "Charlie", "Dave"]
BASE_LENGTHS = {"Bob": 10.0, "Charlie": 20.0, "Dave": 15.0}
STANDARDS = {"10MHz": FREQ_RF_10MHZ, "Cs133": FREQ_CESIUM_133, "Sr87": FREQ_STRONTIUM_87}

# Documented realistic defaults
REALISTIC = dict(
    link="stabilized",          # actively compensated deployed fibre
    source_rate_hz=1.0e6,       # heralded pair source rate per link
    memory_multiplexing=1.0e6,  # parallel memory/source channels per link
    t1=10.0, t2=1.0,            # trapped-ion / NV-class memory
    bbpssw_rounds=30,           # maximum rounds per link (Oujaa Fig. 3 uses a fixed 10)
    bbpssw_target_fidelity=0.99,  # every link purified to the same fidelity (supersinglet symmetry)
    sector_angles=(0.0, np.pi, np.pi / 2, -np.pi / 2),  # paper Step 3 (0, pi) + extension (+-pi/2)
    distillation_iterations=6,
    cnot_error=1e-3, local_error_p=1e-3,
    gate_error=1e-3, readout=(0.01, 0.02),
    drift_ppm={"Bob": 1.2, "Charlie": -2.1, "Dave": 0.7},
    jitter_s=0.1e-12,           # trigger jitter of a good local oscillator
    classical_prior_s=1.0e-9,   # TWSTFT-class coarse synchronisation
)


def prep_config(**over):
    """PreparationConfig from the REALISTIC defaults, with keyword overrides applied."""
    p = dict(REALISTIC)
    p.update(over)
    return PreparationConfig(
        link_params=LINK_PRESETS[p["link"]], source_rate_hz=p["source_rate_hz"],
        memory_multiplexing=p["memory_multiplexing"], t1=p["t1"], t2=p["t2"],
        bbpssw_rounds=p["bbpssw_rounds"], distillation_iterations=p["distillation_iterations"],
        cnot_error=p["cnot_error"], local_error_p=p["local_error_p"],
        bbpssw_target_fidelity=p["bbpssw_target_fidelity"], sector_angles=tuple(p["sector_angles"]),
    )


def random_phases(seed):
    """Seeded uniform lab phase conventions in [-pi, pi) for Alice and every receiver."""
    rng = np.random.default_rng(seed)
    return {n: float(rng.uniform(-np.pi, np.pi)) for n in ["Alice"] + RECEIVERS}


def clock_params(period_s, seed, jitter_s=None, offsets_periods=(0.15, -0.25, 0.08)):
    """Offsets as fractions of a period (the estimator works modulo one period), ppm drift."""
    jitter_s = REALISTIC["jitter_s"] if jitter_s is None else jitter_s
    return {r: {"offset": f * period_s, "drift": REALISTIC["drift_ppm"][r] * 1e-6, "jitter_std": jitter_s}
            for r, f in zip(RECEIVERS, offsets_periods)}


def qcs_scan(freq_hz, rho, lengths, shots, num_steps, seed, resource="prepared", phases=None,
             jitter_s=None, apply_noise=True, storage_time_s=0.0):
    """One oscillation scan over a period on a SeQUeNCe network. Returns per-receiver metrics."""
    cfg = get_physical_metrology_config(freq_hz, num_shots=shots, num_steps=num_steps, seed=seed,
                                        channel_lengths_km=lengths, t1=REALISTIC["t1"], t2=REALISTIC["t2"])
    period = 1.0 / freq_hz
    clocks = clock_params(period, seed, jitter_s)
    times = np.array(cfg.default_times)
    vals = {r: [] for r in RECEIVERS}
    errs = {r: [] for r in RECEIVERS}
    theta = {r: [] for r in RECEIVERS}
    herald = {r: [] for r in RECEIVERS}
    amps = {"Bob": 1 / 3, "Charlie": -2 / 3, "Dave": -2 / 3}
    for k, t in enumerate(times):
        tl = Timeline()
        topo = build_qcs_star_topology(tl, config=cfg, clock_params=clocks, rng_stream=k)
        tl.init()
        rel = None
        if phases is not None:
            rel = {r: phases[r] - phases["Alice"] for r in RECEIVERS}
        res = QCSProtocol(topo, shots_per_round=shots, omega=cfg.omega).run_round(
            k, {r: float(t) for r in RECEIVERS}, apply_noise=apply_noise,
            gate_depolarizing_error=REALISTIC["gate_error"], readout_error_rates=REALISTIC["readout"],
            link_params=LINK_PRESETS[REALISTIC["link"]], resource=resource, resource_state=rho,
            receiver_phases=rel, storage_time_s=storage_time_s, seed=cfg.aer_seed(5, k),
        )
        for r in RECEIVERS:
            m, e = res["expectations"][r]
            vals[r].append(m)
            errs[r].append(e)
            theta[r].append(res["true_clock_offsets_s"][r])
            herald[r].append(res["heralded_shots"][r])
    out = {}
    for r in RECEIVERS:
        th = float(np.mean(theta[r]))
        # Coarse prior standing in for classical pre-synchronisation: the true offset rounded to
        # a quarter period (it only selects the 2pi branch; the 2pi ambiguity itself is studied
        # in `study_standards`).
        coarse = np.round(th / (period / 4)) * (period / 4)
        fit = extract_clock_skew_from_oscillation(times, np.array(vals[r]), cfg.omega, node=r,
                                                  initial_phase_guess=cfg.omega * coarse,
                                                  sigma=np.maximum(np.array(errs[r]), 1e-4))
        err = fit["estimated_skew_s"] - th
        err = (err + period / 2) % period - period / 2  # error modulo one period
        vis = fit["fitted_amplitude"] / amps[r]
        n_h = int(np.sum(herald[r]))
        out[r] = {"error_s": err, "stat_err_s": fit["skew_err_s"], "visibility": vis,
                  "heralded_total": n_h, "theta_s": th,
                  # expected shot-noise error of THIS single-node estimator
                  "expected_sn_s": single_node_phase_error(amps[r], vis, n_h) / cfg.omega}
    return out


# ------------------------------------------------------------------------------- studies

def study_distance(out_raw, out_fig, quick):
    """F_super, cost and timing error vs link length.

    The timing error is that of single-node cosine fits (one per receiver). Its expected
    shot-noise level is `single_node_phase_error` (per node: ~sqrt(2/((V A_n)^2 M))/omega), not
    the receiver-averaged Eq. (9) figure; each length is repeated over several seeds because a
    single realisation of 3 nodes says little about the rms.
    """
    print("\n=== DISTANCE STUDY (Cs-133, stabilized links, realistic memory) ===")
    dists = [1, 5, 10, 20, 50, 100] if not quick else [1, 10, 50]
    shots, steps = (4000, 16) if not quick else (1500, 12)
    seeds = [0, 1, 2, 3] if not quick else [0, 1]
    phases = random_phases(11)
    omega = 2 * np.pi * FREQ_CESIUM_133
    rows = []
    for L in dists:
        lengths = {r: float(L) for r in RECEIVERS}
        t0 = time.time()
        prep = prepare_supersinglet(lengths, phases, prep_config())
        s = prep.summary()
        m_total = shots * steps
        errs, stats, exps, viss = [], [], [], []
        if prep.fidelity > 0.3:
            for sd in seeds:
                q = qcs_scan(FREQ_CESIUM_133, prep.rho, lengths, shots, steps, seed=100 + L + 1000 * sd)
                errs += [q[r]["error_s"] for r in RECEIVERS]
                stats += [q[r]["stat_err_s"] for r in RECEIVERS]
                exps += [q[r]["expected_sn_s"] for r in RECEIVERS]
                viss += [q[r]["visibility"] for r in RECEIVERS]
        if errs:
            errs = np.array(errs)
            rms = float(np.sqrt(np.mean(errs ** 2)))
            rms_se = float(rms / np.sqrt(2 * errs.size))  # standard error of an rms (Gaussian)
            stat, exp_sn, vis = float(np.mean(stats)), float(np.sqrt(np.mean(np.square(exps)))), float(np.mean(viss))
        else:
            rms = rms_se = stat = exp_sn = vis = float("nan")
        row = {"L_km": L, **s, "visibility": vis, "timing_rms_ps": rms * 1e12, "timing_rms_se_ps": rms_se * 1e12,
               "n_estimates": int(np.size(errs)), "fit_stat_err_ps": stat * 1e12,
               "expected_single_node_ps": exp_sn * 1e12,
               "eq9_ps": preskill_error_bound(m_total, prep.fidelity, omega) * 1e12,
               "eq9_corrected_ps": corrected_timing_error(m_total, prep.fidelity, omega) * 1e12,
               "copies_M": m_total, "wall_clock_s": m_total * prep.time_per_supersinglet_s,
               "raw_pairs_total": m_total * prep.raw_pairs_per_supersinglet}
        rows.append(row)
        print(f"  L={L:5.0f} km  F_super={prep.fidelity:.3f} (it {s['distill_iterations']})  "
              f"pairs/ss={s['raw_pairs_per_supersinglet']:.2e}  t/ss={s['time_per_supersinglet_s']:.2e}s  "
              f"vis={vis:.3f}  timing rms={rms*1e12:.3f}+-{rms_se*1e12:.3f} ps over {np.size(errs)} fits "
              f"(expected single-node {exp_sn*1e12:.3f}, fit sigma {stat*1e12:.3f}; Eq.9 {row['eq9_ps']:.3f})  "
              f"wall-clock for M={m_total}: {row['wall_clock_s']:.2e} s  [{time.time()-t0:.0f}s]")
    save_raw_rows(out_raw / "campaign_distance.csv", rows)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    L = [r["L_km"] for r in rows]
    ax[0].plot(L, [r["F_super"] for r in rows], "o-", label="F_super")
    for k in ("F_link_02", "F_link_13", "F_link_03", "F_link_12"):
        ax[0].plot(L, [r[k] for r in rows], ":", alpha=0.6, label=k)
    ax[0].set_xscale("log"); ax[0].set_xlabel("link length (km)"); ax[0].set_ylabel("fidelity"); ax[0].legend(fontsize=7)
    ax[0].set_title("Prepared fidelities")
    ax[1].loglog(L, [r["raw_pairs_per_supersinglet"] for r in rows], "s-", label="raw pairs / supersinglet")
    ax[1].loglog(L, [r["time_per_supersinglet_s"] for r in rows], "^-", label="s / supersinglet (throughput)")
    ax[1].set_xlabel("link length (km)"); ax[1].legend(fontsize=8); ax[1].set_title("Resource cost")
    ax[2].errorbar(L, [r["timing_rms_ps"] for r in rows], yerr=[r["timing_rms_se_ps"] for r in rows], fmt="o-",
                   capsize=3, label="simulated rms error, single-node fits")
    ax[2].plot(L, [r["expected_single_node_ps"] for r in rows], "b--", label="expected single-node shot noise")
    ax[2].plot(L, [r["eq9_ps"] for r in rows], "k:", label="Eq. 9 (receiver-combined, optimistic)")
    ax[2].set_xscale("log")
    ax[2].set_xlabel("link length (km)"); ax[2].set_ylabel("ps"); ax[2].legend(fontsize=8)
    ax[2].set_title(f"Timing error, M = {shots*steps} copies per fit")
    plt.tight_layout(); plt.savefig(out_fig / "campaign_distance.png", dpi=160); plt.close()
    return rows


def study_standards(out_raw, out_fig, quick):
    """Timing error and visibility vs copies M for 10 MHz / Cs-133 / Sr-87 (Sr also at 1 fs
    jitter), plus the probability that a 1 ns classical prior resolves the 2pi ambiguity."""
    print("\n=== CLOCK STANDARD STUDY (baseline 10/20/15 km network) ===")
    prep = prepare_supersinglet(BASE_LENGTHS, random_phases(12), prep_config())
    print(f"  prepared F_super = {prep.fidelity:.4f}")
    shots_list = [250, 1000, 4000] if not quick else [500, 2000]
    steps = 12
    rows = []
    for name, f in STANDARDS.items():
        period = 1 / f
        omega = 2 * np.pi * f
        for jit in ([0.1e-12, 1e-15] if name == "Sr87" else [0.1e-12]):
            for shots in shots_list:
                q = qcs_scan(f, prep.rho, BASE_LENGTHS, shots, steps, seed=200 + shots, jitter_s=jit)
                rms = float(np.sqrt(np.mean([q[r]["error_s"] ** 2 for r in RECEIVERS])))
                vis = float(np.mean([q[r]["visibility"] for r in RECEIVERS]))
                m = shots * steps
                # Probability that a Gaussian coarse prior (classical) lands within +-T/2
                p_amb = float(2 * norm.cdf(period / 2 / REALISTIC["classical_prior_s"]) - 1)
                rows.append({"standard": name, "jitter_s": jit, "M": m, "timing_rms_s": rms,
                             "timing_rms_over_period": rms / period, "visibility": vis,
                             "eq9_s": preskill_error_bound(m, prep.fidelity, omega),
                             "eq9_corrected_s": corrected_timing_error(m, prep.fidelity, omega),
                             "p_ambiguity_resolved_1ns_prior": p_amb})
                print(f"  {name:6s} jitter={jit*1e15:7.1f} fs  M={m:6d}  vis={vis:+.3f}  rms={rms:.3e} s "
                      f"({rms/period*100:5.1f}% of period)  Eq.9={rows[-1]['eq9_s']:.2e}  "
                      f"P(1 ns prior resolves 2pi)={p_amb:.3f}")
    save_raw_rows(out_raw / "campaign_standards.csv", rows)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for name in STANDARDS:
        for jit in sorted({r["jitter_s"] for r in rows if r["standard"] == name}):
            sel = [r for r in rows if r["standard"] == name and r["jitter_s"] == jit]
            ax[0].loglog([r["M"] for r in sel], [r["timing_rms_s"] for r in sel], "o-", label=f"{name}, jitter {jit*1e15:g} fs")
            ax[0].loglog([r["M"] for r in sel], [r["eq9_s"] for r in sel], "--", color=ax[0].lines[-1].get_color(), alpha=0.6)
            ax[1].semilogx([r["M"] for r in sel], [r["visibility"] for r in sel], "o-", label=f"{name}, jitter {jit*1e15:g} fs")
    ax[0].set_xlabel("copies M"); ax[0].set_ylabel("timing error (s)"); ax[0].legend(fontsize=7)
    ax[0].set_title("Timing error vs M (dashed: Eq. 9)")
    ax[1].set_xlabel("copies M"); ax[1].set_ylabel("fitted visibility"); ax[1].legend(fontsize=7)
    ax[1].set_title("Visibility: trigger jitter vs clock period")
    plt.tight_layout(); plt.savefig(out_fig / "campaign_standards.png", dpi=160); plt.close()
    return rows


def study_memory(out_raw, out_fig, quick):
    """F_super vs memory T2 and multiplexing (preparation only), with a perfect-memory reference."""
    print("\n=== MEMORY / MULTIPLEXING STUDY (preparation only, 10/20/15 km) ===")
    t2s = [0.01, 0.1, 1.0, 10.0]
    muxes = [1, 1e2, 1e4, 1e6, 1e8] if not quick else [1, 1e4, 1e8]
    phases = random_phases(13)
    rows = []
    for t2 in t2s:
        for mux in muxes:
            prep = prepare_supersinglet(BASE_LENGTHS, phases, prep_config(t2=t2, t1=max(10 * t2, 1.0), memory_multiplexing=mux))
            s = prep.summary()
            rows.append({"T2_s": t2, "multiplexing": mux, **s})
            print(f"  T2={t2:6.2f}s  mux={mux:8.0e}  F_super={s['F_super']:.4f}  it={s['distill_iterations']}  "
                  f"t/ss={s['time_per_supersinglet_s']:.2e}s  links={[round(s[k],3) for k in s if k.startswith('F_link')]}")
    # Ideal-memory reference
    ref = prepare_supersinglet(BASE_LENGTHS, phases, replace(prep_config(), include_memory_decoherence=False))
    rows.append({"T2_s": float("inf"), "multiplexing": float("inf"), **ref.summary()})
    print(f"  perfect memory: F_super={ref.fidelity:.4f}")
    save_raw_rows(out_raw / "campaign_memory.csv", rows)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for t2 in t2s:
        sel = [r for r in rows if r["T2_s"] == t2]
        ax.semilogx([r["multiplexing"] for r in sel], [r["F_super"] for r in sel], "o-", label=f"T2 = {t2} s")
    ax.axhline(ref.fidelity, color="k", ls="--", label="perfect memory")
    ax.set_xlabel("memory/source multiplexing"); ax.set_ylabel("F_super"); ax.legend(fontsize=8)
    ax.set_title("Memory decoherence during preparation")
    plt.tight_layout(); plt.savefig(out_fig / "campaign_memory.png", dpi=160); plt.close()
    return rows


def study_preskill(out_raw, out_fig, quick):
    """Timing bias of unpurified vs purified resources over random lab phase conventions (Cs-133)."""
    print("\n=== PRESKILL STUDY: unpurified vs purified over random lab phase conventions (Cs-133) ===")
    draws = 12 if not quick else 4
    shots, steps = (2000, 12) if not quick else (1000, 10)
    period = 1 / FREQ_CESIUM_133
    rows = []
    for d in range(draws):
        phases = random_phases(1000 + d)
        prep = prepare_supersinglet(BASE_LENGTHS, phases, prep_config())
        qp = qcs_scan(FREQ_CESIUM_133, prep.rho, BASE_LENGTHS, shots, steps, seed=300 + d)
        qu = qcs_scan(FREQ_CESIUM_133, None, BASE_LENGTHS, shots, steps, seed=400 + d, resource="unpurified", phases=phases)
        for r in RECEIVERS:
            rows.append({"draw": d, "node": r, "phase_rad": (phases[r] - phases["Alice"] + np.pi) % (2 * np.pi) - np.pi,
                         "F_super": prep.fidelity,
                         "bias_purified_ps": qp[r]["error_s"] * 1e12, "stat_purified_ps": qp[r]["stat_err_s"] * 1e12,
                         "bias_unpurified_ps": qu[r]["error_s"] * 1e12})
        print(f"  draw {d:2d}: F_super={prep.fidelity:.3f}  purified |bias| = "
              f"{np.mean([abs(qp[r]['error_s']) for r in RECEIVERS])*1e12:5.2f} ps   "
              f"unpurified |bias| = {np.mean([abs(qu[r]['error_s']) for r in RECEIVERS])*1e12:6.2f} ps")
    save_raw_rows(out_raw / "campaign_preskill.csv", rows)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ph = np.array([r["phase_rad"] for r in rows])
    ax.plot(ph, [r["bias_unpurified_ps"] for r in rows], "rs", label="unpurified (no shared phase reference)")
    ax.plot(ph, [r["bias_purified_ps"] for r in rows], "bo", label="purified in local frames")
    xs = np.linspace(-np.pi, np.pi, 200)
    ax.plot(xs, -xs / (2 * np.pi) * period * 1e12, "r:", alpha=0.5, label="-phi/omega")
    ax.set_xlabel("receiver frame phase phi_n - phi_A (rad)"); ax.set_ylabel("timing bias (ps)"); ax.legend(fontsize=8)
    ax.set_title("Preskill phase problem on the network (Cs-133)")
    plt.tight_layout(); plt.savefig(out_fig / "campaign_preskill.png", dpi=160); plt.close()
    return rows


def tracking_allan_study(cfg=None, shots=1500, num_epochs=40, epoch_interval_s=5e-3, out_raw=None, out_fig=None,
                         freq_hz=FREQ_RF_10MHZ, steps=10, seed=21, round_spacing_s=250e-6, label=None,
                         phase_gain=1.0, freq_gain=0.5):
    """Persistent-timeline tracking: Bob's drifting, random-walk clock disciplined by QCS.

    Each epoch the receivers run `steps` QCS rounds across one period; Bob fits his offset
    x_e and steers his oscillator (type-2 loop):
        offset -> offset - phase_gain * x_e,   fractional frequency -> - freq_gain * x_e / tau0.
    Series (all at the epoch instants):
        free-running   : offset Bob's clock would have without steering (truth minus corrections);
        QCS-disciplined: true offset of the steered clock before the epoch's correction;
        QCS estimation : estimate - truth (single-epoch measurement error);
        classical ref. : synthetic 1 ns white noise, NOT simulated (marks the TWSTFT level).
    Lock condition: the offset change between epochs must stay below half a period (the
    estimator works modulo one period); with frequency steering this is needed only until the
    loop has learned the drift.

    Args:
        cfg: Optional QCSConfig (physical units); its omega, memory times, link lengths, seed and
            output folders are used. None: a physical config at `freq_hz` is built.
    """
    if cfg is None:
        cfg = get_physical_metrology_config(freq_hz, num_shots=shots, num_steps=steps, seed=seed,
                                            channel_lengths_km=BASE_LENGTHS, t1=REALISTIC["t1"], t2=REALISTIC["t2"])
    else:
        freq_hz = cfg.omega / (2 * np.pi)
        if freq_hz < 1e3:
            raise ValueError("tracking needs a physical-units config (omega in rad/s), not the normalized mode")
    label = label or f"{freq_hz/1e6:g}MHz"
    if steps * round_spacing_s > epoch_interval_s:
        raise ValueError("an epoch's rounds do not fit in the epoch interval")
    print(f"\n=== TRACKING / ALLAN STUDY ({label}, {num_epochs} epochs x {epoch_interval_s*1e3:g} ms, "
          f"{steps} rounds/epoch every {round_spacing_s*1e6:g} us, T1={cfg.default_t1} s, T2={cfg.default_t2} s) ===")
    period = 1 / freq_hz
    lengths = dict(cfg.channel_lengths_km)
    out_raw = out_raw or cfg.data_raw_dir
    out_fig = out_fig or cfg.data_figures_dir
    prep = prepare_supersinglet(lengths, random_phases(14), prep_config(t1=cfg.default_t1, t2=cfg.default_t2))
    print(f"  prepared F_super = {prep.fidelity:.4f}")
    node = "Bob"
    clocks = {r: {"offset": 0.1 * period, "drift": REALISTIC["drift_ppm"][r] * 1e-6,
                  "jitter_std": 2e-12, "jitter_model": "random_walk"} for r in RECEIVERS}
    tl = Timeline()
    topo = build_qcs_star_topology(tl, config=cfg, clock_params=clocks, rng_stream=seed)
    tl.init()
    proto = QCSProtocol(topo, shots_per_round=shots, omega=cfg.omega)
    bob_clock = topo.receivers[node].local_clock
    times = np.linspace(0.0, period, steps, endpoint=False)
    rng = cfg.rng(99)
    print(f"  free-running lock condition |drift| < T/(2 tau0) = {period / (2 * epoch_interval_s) * 1e6:.3g} ppm "
          f"(Bob drift {REALISTIC['drift_ppm'][node]} ppm); steering gains: phase {phase_gain}, frequency {freq_gain}")
    rows = []
    steps_applied = []  # (t_i, delta_offset_i, delta_drift_i)

    def correction_at(t):
        return sum(do + dd * (t - ti) for ti, do, dd in steps_applied if ti <= t)

    for e in range(num_epochs):
        t_epoch = (e + 1) * epoch_interval_s
        vals, thetas, tmeas = [], [], []
        for k, t in enumerate(times):
            res = proto.run_round(e * 1000 + k, {r: float(t) for r in RECEIVERS},
                                  gate_depolarizing_error=REALISTIC["gate_error"], readout_error_rates=REALISTIC["readout"],
                                  link_params=LINK_PRESETS[REALISTIC["link"]], resource="prepared",
                                  resource_state=prep.rho, start_time_s=t_epoch + k * round_spacing_s,
                                  seed=cfg.aer_seed(7, e, k))
            vals.append(res["expectations"][node][0])
            thetas.append(res["true_clock_offsets_s"][node])
            tmeas.append(res["alice_meas_true_s"])
        theta = float(np.mean(thetas))  # truth (reporting only)
        t_mid = float(np.mean(tmeas))
        if e == 0:
            # Acquisition: coarse classical prior (quarter-period grid) selects the 2pi branch
            guess = float(np.round(theta / (period / 4)) * (period / 4))
        else:
            guess = 0.0  # the steered clock is expected near zero offset
        fit = extract_clock_skew_from_oscillation(times, np.array(vals), cfg.omega, node=node,
                                                  initial_phase_guess=cfg.omega * guess)
        est = fit["estimated_skew_s"]
        free = theta - correction_at(t_mid)
        rows.append({"epoch": e, "t_s": t_mid, "theta_true_s": theta, "qcs_estimate_s": est,
                     "qcs_disciplined_s": theta, "qcs_estimation_error_s": est - theta,
                     "free_running_s": free - clocks[node]["offset"],
                     "classical_synthetic_s": float(rng.normal(0, REALISTIC["classical_prior_s"])),
                     "locked": abs(theta - est) < period / 4, "qcs_stat_err_s": fit["skew_err_s"],
                     "steered_drift": bob_clock.drift})
        # Steer Bob's oscillator (continuous reading: the frequency step pivots at t_mid)
        d_off = -phase_gain * est
        d_drift = -freq_gain * est / epoch_interval_s
        bob_clock.offset += d_off - d_drift * t_mid
        bob_clock.drift += d_drift
        steps_applied.append((t_mid, d_off, d_drift))
        if e % 10 == 0 or e == num_epochs - 1:
            print(f"  epoch {e:3d}: disciplined offset={theta*1e12:+10.2f} ps  estimate error={(est-theta)*1e12:+8.2f} ps  "
                  f"free-running={rows[-1]['free_running_s']*1e9:+9.3f} ns  residual drift={bob_clock.drift*1e6:+.4f} ppm  "
                  f"{'LOCKED' if rows[-1]['locked'] else 'LOST LOCK'}")
    save_raw_rows(out_raw / f"campaign_tracking_{label}.csv", rows)
    n_lock = sum(r["locked"] for r in rows)
    settle = min(5, len(rows) // 2)
    print(f"  locked epochs: {n_lock}/{len(rows)}; after {settle} settling epochs: disciplined rms = "
          f"{np.sqrt(np.mean([r['qcs_disciplined_s']**2 for r in rows[settle:]]))*1e12:.1f} ps, "
          f"estimation rms = {np.sqrt(np.mean([r['qcs_estimation_error_s']**2 for r in rows[settle:]]))*1e12:.1f} ps")
    sr = 1 / epoch_interval_s
    series = {"free-running": [r["free_running_s"] for r in rows],
              "QCS-disciplined (true offset)": [r["qcs_disciplined_s"] for r in rows],
              "QCS estimation error": [r["qcs_estimation_error_s"] for r in rows],
              "classical 1 ns white (synthetic)": [r["classical_synthetic_s"] for r in rows]}
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for lab, x in series.items():
        ls = ":" if "synthetic" in lab else "-"
        ax[0].plot([r["t_s"] * 1e3 for r in rows], np.array(x) * 1e9, ls, label=lab)
        if len(x) > settle + 4:
            taus, ad = compute_allan_deviation(np.array(x[settle:]), sr)
            ax[1].loglog(taus, ad, "o" + ls, label=lab)
    ax[0].set_xlabel("time (ms)"); ax[0].set_ylabel("time error (ns)"); ax[0].legend(fontsize=8)
    ax[0].set_yscale("symlog", linthresh=1e-3)
    ax[1].set_xlabel("tau (s)"); ax[1].set_ylabel("Allan deviation sigma_y"); ax[1].legend(fontsize=8)
    ax[0].set_title(f"Tracking at {label} (persistent timeline, steered clock)")
    ax[1].set_title(f"Overlapping Allan deviation (after {settle} settling epochs)")
    plt.tight_layout(); plt.savefig(out_fig / f"campaign_tracking_allan_{label}.png", dpi=160); plt.close()
    return rows


def main():
    """Run the study selected with --study (default: all) and write CSVs/figures to data/."""
    ap =argparse.ArgumentParser(description="Realistic-network test of Oujaa et al.")
    ap.add_argument("--study", default="all", choices=["distance", "standards", "memory", "preskill", "tracking", "all"])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    cfg = get_physical_metrology_config()
    cfg.ensure_directories()
    raw, fig = cfg.data_raw_dir, cfg.data_figures_dir
    print("Realistic defaults:", REALISTIC)
    if args.study in ("memory", "all"):
        study_memory(raw, fig, args.quick)
    if args.study in ("distance", "all"):
        study_distance(raw, fig, args.quick)
    if args.study in ("preskill", "all"):
        study_preskill(raw, fig, args.quick)
    if args.study in ("standards", "all"):
        study_standards(raw, fig, args.quick)
    if args.study in ("tracking", "all"):
        tracking_allan_study(num_epochs=12 if args.quick else 40, shots=800 if args.quick else 1500,
                             out_raw=raw, out_fig=fig, freq_hz=FREQ_RF_10MHZ, label="10MHz")
        # Cs-133: lock requires |drift| * tau0 < T/2 = 54 ps -> expected to lose lock at ppm drift
        tracking_allan_study(num_epochs=6 if args.quick else 12, shots=800 if args.quick else 1500,
                             out_raw=raw, out_fig=fig, freq_hz=FREQ_CESIUM_133, label="Cs133")


if __name__ == "__main__":
    main()
