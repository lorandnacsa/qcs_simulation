#!/usr/bin/env python3
"""validate_against_paper.py — check the simulation against the source papers.

Oujaa et al., "Phase assumption-free multiparty quantum clock synchronization", arXiv:2510.16895
Ahmad et al., "Distillation of supersinglet states", arXiv:2509.20962

Every check prints the paper's value, the simulated value and PASS / FAIL, and is written to
data/raw/paper_validation.csv. Figures: data/figures/paper_validation_*.png.

Usage:
    python qcs_simulation/experiments/validate_against_paper.py            # full
    python qcs_simulation/experiments/validate_against_paper.py --quick    # fewer trials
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

from qcs_simulation.core.analysis import corrected_timing_error, preskill_error_bound, simulate_eq9_timing_error
from qcs_simulation.core.circuit import simulate_qcs_shots
from qcs_simulation.core.distillation import distill_supersinglet, initial_symmetrised_state, werner_mix
from qcs_simulation.core.measurement import extract_clock_skew_from_oscillation
from qcs_simulation.core.noise import LINK_PRESETS
from qcs_simulation.core.preparation import PreparationConfig, prepare_supersinglet
from qcs_simulation.core.purification import P_SINGLET, phase_rotated_singlet, purify_link
from qcs_simulation.core.states import (
    correlation_amplitudes, receiver_names, supersinglet_fidelity, supersinglet_vector,
    theoretical_amplitudes, verify_su2_invariance,
)
from qcs_simulation.utils.config import DEFAULT_CONFIG, FREQ_CESIUM_133
from qcs_simulation.utils.io import save_raw_rows

AMPS4 = theoretical_amplitudes(4)
REC4 = receiver_names(4)
ROWS = []


def record(vid, claim, paper, sim, passed, note="", status=None):
    """status: PASS / FAIL, or DEVIATION = paper claim not reproduced, with an explanation."""
    status = status or ("PASS" if passed else "FAIL")
    ROWS.append({"id": vid, "claim": claim, "paper": paper, "simulation": sim, "status": status, "note": note})
    print(f"  [{status:9s}] {vid:4s} {claim:52s} paper: {paper:28s} sim: {sim}")
    if note and status != "PASS":
        print(f"              note: {note}")


def receiver_means(bits, names=REC4):
    """Receiver -> mean X-basis value <X_n> = mean(1 - 2 b) from a (shots, N) bit array."""
    return {r: float((1 - 2 * bits[:, k]).mean()) for k, r in enumerate(names, start=1)}


def unified(bits, amps=AMPS4):
    """Unified signal f_bar of Eq. (39): mean over shots and receivers of (1 - 2 b_n) / A_n."""
    names = list(amps)
    vals = np.stack([(1 - 2 * bits[:, k]) / amps[r] for k, r in enumerate(names, start=1)], axis=1)
    return vals.mean()


def fit_receivers(times, state=None, phases=None, epsilon=0.0, shots=20000, seed=0):
    """Simulate <X_n(t)> at each time and fit a cosine per receiver (N = 4, omega = 1).

    Returns receiver -> fit dict from `extract_clock_skew_from_oscillation`.
    """
    vals ={r: [] for r in REC4}
    for i, t in enumerate(times):
        bits = simulate_qcs_shots([t], shots, state=state, seed=seed + i,
                                  receiver_phases=phases, epsilon=epsilon)
        for r, m in receiver_means(bits).items():
            vals[r].append(m)
    return {r: extract_clock_skew_from_oscillation(times, np.array(v), 1.0, node=r) for r, v in vals.items()}


def wrap(x):
    """Wrap an angle (rad) into [-pi, pi)."""
    return (x + np.pi) % (2 * np.pi) - np.pi


# ------------------------------------------------------------------------------------------

def v1_v2_v9(fig_ax):
    """V1: supersinglet is a spin singlet; V2: amplitudes A_n (Eqs. 6, 8, Aer check);
    V9: |A_n| -> 1/3 with N (plotted on `fig_ax`)."""
    worst = max(
        max(np.linalg.norm(j @ supersinglet_vector(n)) for j in __import__(
            "qcs_simulation.core.states", fromlist=["x"]).build_total_angular_momentum_operators(n))
        for n in (4, 6, 8, 10))
    record("V1", "Eq.2/7 supersinglet is a total-spin singlet (N=4..10)", "S_k|S>=0",
           f"max ||S_k|S>|| = {worst:.1e}", worst < 1e-12)

    max_dev, sums = 0.0, []
    for n in (4, 6, 8, 10, 12):
        num = correlation_amplitudes(supersinglet_vector(n))
        th = theoretical_amplitudes(n)
        max_dev = max(max_dev, max(abs(num[k] - th[k]) for k in th))
        sums.append(sum(num.values()))
    record("V2a", "Eq.8 A_n = 1/3, -(N+4)/3N (exact, N=4..12)", "exact", f"max dev {max_dev:.1e}", max_dev < 1e-12)
    record("V2b", "Eq.6 sum_n A_n = -1", "-1", f"{min(sums):.12f}..{max(sums):.12f}",
           np.allclose(sums, -1, atol=1e-12))
    shots = 400_000
    means = receiver_means(simulate_qcs_shots([0.0], shots, seed=1))
    dev = max(abs(means[r] - AMPS4[r]) / np.sqrt((1 - AMPS4[r] ** 2) / shots) for r in REC4)
    record("V2c", "Aer: <X_n(0)> = A_n (N=4)", "+1/3,-2/3,-2/3",
           ", ".join(f"{means[r]:+.4f}" for r in REC4) + f" ({dev:.1f} sigma)", dev < 3)

    ns = np.arange(4, 42, 2)
    fig_ax.plot(ns, [1 / 3] * len(ns), "o-", label="Group I  (+1/3)")
    fig_ax.plot(ns, [abs(theoretical_amplitudes(int(n))[receiver_names(int(n))[-1]]) for n in ns], "s-",
                label="|Group II| = (N+4)/3N")
    fig_ax.plot(ns, [1 / (n - 1) for n in ns], "k:", label="W-state ~1/N (for contrast)")
    fig_ax.set_xlabel("N parties"); fig_ax.set_ylabel("|A_n|"); fig_ax.legend(fontsize=8)
    fig_ax.set_title("V9: signal amplitude vs N (Eq. 8)")
    excess = [abs(theoretical_amplitudes(int(n))[receiver_names(int(n))[-1]]) - 1 / 3 for n in ns]
    law = np.allclose(excess, 4 / (3 * ns), atol=1e-12)
    record("V9", "Signal does not vanish with N (|A_n| -> 1/3)", "-> 1/3 (not ~1/N)",
           f"|A_II| - 1/3 = 4/(3N) exactly; N=40: {1/3 + excess[-1]:.4f}; |A_I| = 1/3 for all N",
           law and all(np.diff(excess) < 0))


def v3_v4(fig_ax, shots):
    """V3: oscillation <X_n(t)> = A_n cos(wt) and unified signal (Eq. 39);
    V4: phase shift 2 eps from infidelity (plotted on `fig_ax`)."""
    times = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    fits = fit_receivers(times, shots=shots, seed=100)
    ok = all(abs(f["fitted_amplitude"] - AMPS4[r]) < 0.01 and abs(f["fitted_phase_rad"]) < 4 * f["phase_err_rad"] + 1e-3
             for r, f in fits.items())
    record("V3a", "Eq.5 <X_n(t)> = A_n cos(wt)", "A_n, phase 0",
           ", ".join(f"{r}: A={f['fitted_amplitude']:+.3f} phi={f['fitted_phase_rad']:+.4f}" for r, f in fits.items()), ok)

    eps = 0.15
    f_vals = [unified(simulate_qcs_shots([t], shots, seed=200 + i, epsilon=eps)) for i, t in enumerate(times)]
    fit = extract_clock_skew_from_oscillation(times, np.array(f_vals), 1.0, amplitude=1.0, initial_phase_guess=2 * eps)
    record("V3b", "Eq.39 f_bar(t) = cos(wt - 2eps)", f"amp 1, shift {2*eps:.3f}",
           f"amp {fit['fitted_amplitude']:.3f}, shift {fit['fitted_phase_rad']:.4f}",
           abs(fit["fitted_amplitude"] - 1) < 0.02 and abs(fit["fitted_phase_rad"] - 2 * eps) < 0.02)

    epss = [0.0, 0.05, 0.1, 0.2, 0.3]
    shifts = []
    for k, e in enumerate(epss):
        fv = [unified(simulate_qcs_shots([t], shots // 2, seed=300 + 50 * k + i, epsilon=e)) for i, t in enumerate(times)]
        shifts.append(extract_clock_skew_from_oscillation(times, np.array(fv), 1.0, amplitude=1.0,
                                                          initial_phase_guess=2 * e)["fitted_phase_rad"])
    dev = max(abs(s - 2 * e) for s, e in zip(shifts, epss))
    record("V4", "D9: F=cos^2(eps) shifts the phase by 2 eps", "slope 2", f"max |shift-2eps| = {dev:.4f} rad", dev < 0.02)
    fig_ax.plot(epss, shifts, "o", label="simulated")
    fig_ax.plot(epss, 2 * np.array(epss), "k--", label="2 eps")
    fig_ax.set_xlabel("eps (rad)"); fig_ax.set_ylabel("fitted phase shift (rad)"); fig_ax.legend()
    fig_ax.set_title("V4: Preskill residual phase shift")


def eq9_trials(fid, m, trials, seed, mixed=False):
    """(rms, bias) of omega*delta_t; see core.analysis.simulate_eq9_timing_error."""
    r = simulate_eq9_timing_error(fid, m, trials, seed, model="incoherent" if mixed else "worst_case")
    return r["rms"], r["bias"]


def v5_v6(fig_ax, trials):
    """V5: Eq. (9) timing error vs copies M (fidelity floor, shot noise, incoherent noise);
    V6: Cs-133 ~10 ps example. Error curves are plotted on `fig_ax`."""
    fids = [0.9, 0.99, 0.999, 1.0]
    ms = [10, 30, 100, 300, 1000, 3000, 10000]
    ratios, rows = [], []
    for fi, fid in enumerate(fids):
        sim = [eq9_trials(fid, m, trials, seed=1000 + 100 * fi + j)[0] for j, m in enumerate(ms)]
        th = [preskill_error_bound(m, fid, 1.0) for m in ms]
        ratios += [s / t for s, t in zip(sim, th)]
        fig_ax.loglog(ms, sim, "o", label=f"sim F={fid}")
        fig_ax.loglog(ms, th, "--", color=fig_ax.lines[-1].get_color())
    simmix = [eq9_trials(0.99, m, trials, seed=5000 + j, mixed=True)[0] for j, m in enumerate(ms)]
    fig_ax.loglog(ms, simmix, "kx", label="sim F=0.99, incoherent noise")
    fig_ax.set_xlabel("copies M"); fig_ax.set_ylabel("omega * delta t (rad)")
    fig_ax.set_title("V5: Eq. 9 (dashed) vs simulation"); fig_ax.legend(fontsize=7)
    r = np.array(ratios).reshape(len(fids), len(ms))
    # (a) fidelity floor: at the largest M the error is bias-dominated for F < 1
    floor = r[:-1, -1]
    record("V5a", "Eq.9 fidelity floor 2 sqrt(1-F)/omega", "ratio sim/Eq.9 = 1",
           ", ".join(f"F={f}: {x:.2f}" for f, x in zip(fids[:-1], floor)), np.all(np.abs(floor - 1) < 0.1))
    # (b) shot-noise term: per-copy variance of the Eq. (39) estimator at omega t = pi/2
    bits = simulate_qcs_shots([np.pi / 2], 400_000, seed=9)
    v = np.stack([(1 - 2 * bits[:, k]) / AMPS4[r_] for k, r_ in enumerate(REC4, start=1)], axis=1)
    var_fbar = float(v.mean(axis=1).var())
    c_inv = np.linalg.inv(np.cov(v.T))
    var_blue = float(1.0 / c_inv.sum())  # best linear unbiased combination of the receivers
    record("V5b", "Eq.9 shot-noise term delta x = 1/sqrt(2M)", "per-copy variance 1/2",
           f"Var(f_bar)={var_fbar:.2f} -> x{np.sqrt(var_fbar / 0.5):.2f} (F=1 sim/Eq.9 {np.median(r[-1]):.2f}); "
           f"best weighting {var_blue:.2f} -> x{np.sqrt(var_blue / 0.5):.2f}",
           False, status="DEVIATION",
           note=("Eq.9 omits the 1/|A_n| amplification and the receivers' positive correlation: "
                 "for Eq.39 Var = (1/9) sum_ij <X_iX_j>/(A_iA_j) = 3 exactly at omega t = pi/2"))
    rmix = simmix[-1] / preskill_error_bound(ms[-1], 0.99, 1.0)
    record("V5c", "Eq.9 floor is worst case (incoherent infidelity)", "floor 2 sqrt(1-F)",
           f"M=1e4: sim/Eq.9 = {rmix:.2f} (no systematic floor)", rmix < 0.5,
           "Eq.9 is an upper estimate; realistic depolarised infidelity reduces visibility, not phase")

    omega = 2 * np.pi * FREQ_CESIUM_133
    rms, _ = eq9_trials(0.99, 10, max(trials, 400), seed=7000)
    th = preskill_error_bound(10, 0.99, omega)
    record("V6", "Cs-133, M~10, F~0.99: ~10 ps timing error", "~10 ps (Eq.9: 5.2 ps)",
           f"{rms / omega * 1e12:.2f} ps (Eq.9 {th*1e12:.2f} ps)", rms / omega < 20e-12)


def v7(fig_ax, shots):
    """V7: Preskill phase bias with random local frames, unpurified vs purified resource."""
    rng = np.random.default_rng(DEFAULT_CONFIG.seed)
    times = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    phases = {n: float(rng.uniform(-np.pi, np.pi)) for n in ["Alice"] + REC4}
    rel = {r: wrap(phases[r] - phases["Alice"]) for r in REC4}

    fits_u = fit_receivers(times, phases=rel, shots=shots, seed=400)
    bias_u = {r: wrap(fits_u[r]["fitted_phase_rad"] + rel[r]) for r in REC4}  # expect phi_hat = -phi_n
    ok_u = all(abs(b) < 0.05 for b in bias_u.values())

    cfg = PreparationConfig(link_params=LINK_PRESETS["stabilized"], memory_multiplexing=1e6, t1=10.0, t2=1.0,
                            bbpssw_rounds=12, distillation_iterations=6)
    lengths = {"Bob": 10.0, "Charlie": 20.0, "Dave": 15.0}
    prep = prepare_supersinglet(lengths, phases, cfg)
    fits_p = fit_receivers(times, state=prep.rho, shots=shots, seed=500)
    bias_p = {r: wrap(fits_p[r]["fitted_phase_rad"]) for r in REC4}
    ok_p = all(abs(b) < 4 * fits_p[r]["phase_err_rad"] + 0.01 for r, b in bias_p.items())
    record("V7a", "Unpurified: independent frames bias each node", "bias = phi_n/omega",
           ", ".join(f"{r}: phi={rel[r]:+.2f} -> bias {-fits_u[r]['fitted_phase_rad']:+.2f}" for r in REC4), ok_u)
    record("V7b", "Purified in local frames: no Preskill bias", "bias ~ 0",
           ", ".join(f"{r}: {b:+.4f}+/-{fits_p[r]['phase_err_rad']:.4f}" for r, b in bias_p.items())
           + f" (F_super={prep.fidelity:.3f})", ok_p)
    x = np.arange(3)
    fig_ax.bar(x - 0.2, [abs(rel[r]) for r in REC4], 0.4, label="unpurified |bias| (rad)")
    fig_ax.bar(x + 0.2, [abs(bias_p[r]) for r in REC4], 0.4, label="purified |bias| (rad)")
    fig_ax.set_xticks(x); fig_ax.set_xticklabels(REC4); fig_ax.legend(fontsize=8)
    fig_ax.set_title("V7: Preskill phase, unpurified vs purified")


def v8(ax_link, ax_dist):
    """V8a: BBPSSW in local frames with/without sector check; V8b/c: Ahmad Fig. 2a/2b distillation."""
    phis = np.linspace(0, np.pi, 61)
    f_no = [purify_link(phase_rotated_singlet(p), rounds=10, sector_check=False).fidelity for p in phis]
    f_yes = [purify_link(phase_rotated_singlet(p), rounds=10, sector_check=True).fidelity for p in phis]
    ax_link.plot(phis, f_no, label="BBPSSW x10, no sector check")
    ax_link.plot(phis, f_yes, "--", label="+ <ZZ> check & pi rotation")
    ax_link.axvline(np.pi / 2, color="gray", ls=":")
    ax_link.set_xlabel("frame phase phi (rad)"); ax_link.set_ylabel("singlet fidelity"); ax_link.legend(fontsize=8)
    ax_link.set_title("V8a: purification in local frames")
    below = all(f > 0.9 for p, f in zip(phis, f_no) if p < 1.3)
    above = all(f < 0.5 for p, f in zip(phis, f_no) if p > np.pi / 2 + 0.05)
    fixed = all(f > 0.9 for p, f in zip(phis, f_yes) if abs(p - np.pi / 2) > 0.3)
    record("V8a", "Oujaa: BBPSSW fixes |phi|<pi/2; check fixes rest", "converge / fail / fixed",
           f"{below} / {above} / {fixed}", below and above and fixed)

    pairs = {k: P_SINGLET for k in [(0, 2), (1, 3), (0, 3), (1, 2)]}
    rho3 = initial_symmetrised_state(pairs)
    ideal = distill_supersinglet(rho3, 8, stop_at_peak=False)
    noisy = distill_supersinglet(werner_mix(rho3, 0.1), 10, stop_at_peak=False)
    ax_dist.plot(ideal.fidelity_history, "o-", label="F, ideal (Fig. 2a)")
    ax_dist.plot(noisy.fidelity_history, "s-", label="F, Werner eps=0.1 (Fig. 2b)")
    ax_dist.plot(range(1, 9), 10 * np.array(ideal.p_success_history), "^:", label="10 x p_suc (ideal)")
    ax_dist.set_xlabel("iteration"); ax_dist.legend(fontsize=8); ax_dist.set_title("V8b: supersinglet distillation")
    f = ideal.fidelity_history
    record("V8b", "Ahmad Fig.2a: F -> 1 within ~5 iterations", "F(5) ~ 1", f"F0={f[0]:.3f}, F5={f[5]:.4f}, F8={f[8]:.4f}",
           f[5] > 0.99)
    k = int(np.argmax(noisy.fidelity_history))
    record("V8c", "Ahmad Fig.2b: noisy F peaks then degrades", "peak then decay",
           f"peak F={noisy.fidelity_history[k]:.3f} @ it {k}, F10={noisy.fidelity_history[-1]:.3f}",
           0 < k < 10 and noisy.fidelity_history[-1] < noisy.fidelity_history[k])


def main():
    """Run all checks, save the summary figure and CSV; return 1 if any check FAILs."""
    ap =argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="fewer trials / shots")
    args = ap.parse_args()
    trials = 100 if args.quick else 300
    shots = 10_000 if args.quick else 40_000

    DEFAULT_CONFIG.ensure_directories()
    print("=" * 110)
    print("VALIDATION AGAINST Oujaa et al. (arXiv:2510.16895) and Ahmad et al. (arXiv:2509.20962)")
    print("=" * 110)
    fig, axs = plt.subplots(2, 3, figsize=(17, 10))
    v1_v2_v9(axs[1, 2])
    v3_v4(axs[0, 0], shots)
    v5_v6(axs[0, 1], trials)
    v7(axs[0, 2], shots)
    v8(axs[1, 0], axs[1, 1])
    plt.tight_layout()
    fig_path = DEFAULT_CONFIG.data_figures_dir / "paper_validation_summary.png"
    plt.savefig(fig_path, dpi=160)
    csv_path = DEFAULT_CONFIG.data_raw_dir / "paper_validation.csv"
    save_raw_rows(csv_path, ROWS)
    n_pass = sum(r["status"] == "PASS" for r in ROWS)
    n_dev = sum(r["status"] == "DEVIATION" for r in ROWS)
    n_fail = len(ROWS) - n_pass - n_dev
    print("=" * 110)
    print(f"{n_pass} PASS, {n_dev} DEVIATION (paper claim not reproduced, explained), {n_fail} FAIL"
          f"  ->  {csv_path}\n  figure -> {fig_path}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
