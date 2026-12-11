#!/usr/bin/env python3
"""reproduce_paper_figures.py — figures/equations of both papers not covered elsewhere.

    Oujaa et al. (arXiv:2510.16895)
        Fig. 3a  BBPSSW from e^{i phi Z_1/2}|Psi^->, |phi| = pi/8, pi/4, pi/2, pi (no sector check)
        Fig. 3b  supersinglet distillation from the 10-round BBPSSW output, |phi| = pi/8, pi/4, pi/2
        Fig. 5   A_n = Tr(rho X_1 X_n) after the dephasing channel (Eq. 76), N = 2, 4, 6, 8
        Eq. 65   homogeneous singlet: <Z_1 Z_n> = <X_1 X_n> = -1/(N-1) for every receiver
    Ahmad et al. (arXiv:2509.20962)
        Fig. 2a-d  N = 4: ideal start (Eq. 38), Werner eps = 0.1 (Eq. 46), threshold (Eq. 47,
                   delta = -0.1, 0, 0.1), modified GHZ start (Eq. 48) with twirling (Eq. 27)
        Fig. 3a-c  N = 6: ideal start (Eqs. 33, 37), threshold (Eq. 47), 1 - F on a log scale
                   (N = 8 added with the Appendix E spin-zero truncation as an extension)

Every panel also prints a numeric check of the corresponding statement in the paper.

Usage:
    PYTHONPATH=/workspace python qcs_simulation/experiments/reproduce_paper_figures.py
"""

import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

from qcs_simulation.core.distillation import (
    SpinZeroDistiller,
    cross_group_links,
    distill_supersinglet,
    initial_symmetrised_state,
    modified_ghz_vector,
    spin_zero_basis,
    spin_zero_projector,
    su2_twirl,
    werner_mix,
)
from qcs_simulation.core.purification import P_SINGLET, phase_rotated_singlet, purify_link
from qcs_simulation.core.states import (
    single_qubit_operator,
    supersinglet_vector,
    theoretical_amplitudes,
    verify_su2_invariance,
)
from qcs_simulation.utils.config import DEFAULT_CONFIG
from qcs_simulation.utils.io import save_raw_rows

X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1.0, -1.0]).astype(complex)
CHECKS = []


def check(name, ok, detail):
    """Record a paper check in CHECKS and print PASS/FAIL with `detail`."""
    CHECKS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def xx(rho, n, q=0):
    """<X_0 X_q> of an n-qubit state (q = 0 gives <X_0 X_1>)."""
    return float(np.real(np.trace(rho @ single_qubit_operator(X, q, n) @ single_qubit_operator(X, 0 if q else 1, n))))


def corr(rho, op, a, b, n):
    """Two-point correlator Tr(rho op_a op_b) of an n-qubit state."""
    return float(np.real(np.trace(rho @ single_qubit_operator(op, a, n) @ single_qubit_operator(op, b, n))))


# ------------------------------------------------------------------------- Oujaa Fig. 3

def oujaa_fig3(raw, figs):
    """Oujaa Fig. 3: (a) BBPSSW with Preskill phase |phi|, (b) supersinglet distillation of the
    10-round output. Writes paper_oujaa_fig3.png to `figs` and .csv to `raw`."""
    print("\n=== Oujaa Fig. 3: BBPSSW with the Preskill phase, then supersinglet distillation ===")
    phis = {"pi/8": np.pi / 8, "pi/4": np.pi / 4, "pi/2": np.pi / 2, "pi": np.pi}
    rows, links = [], {}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for lab, phi in phis.items():
        res = purify_link(phase_rotated_singlet(phi), rounds=10, sector_check=False)
        links[lab] = res.rho
        ax[0].plot(res.fidelity_history, "o-", label=rf"$|\phi|$={lab}")
        rows += [{"panel": "3a", "phi": lab, "iteration": k, "F": f} for k, f in enumerate(res.fidelity_history)]
    f_end = {lab: [r["F"] for r in rows if r["phi"] == lab][-1] for lab in phis}
    check("Fig3a |phi|<pi/2 purifies", f_end["pi/8"] > 0.99 and f_end["pi/4"] > 0.99,
          f"F_10 = {f_end['pi/8']:.4f}, {f_end['pi/4']:.4f}")
    check("Fig3a |phi|=pi/2 stalls, |phi|=pi fails", abs(f_end["pi/2"] - 0.5) < 1e-6 and f_end["pi"] < 0.3,
          f"F_10 = {f_end['pi/2']:.4f}, {f_end['pi']:.4f}")
    ax[0].set_xlabel("BBPSSW iterations"); ax[0].set_ylabel(r"$F_{singlet}$"); ax[0].legend()
    ax[0].set_title("(a) singlet purification, no sector check")
    f3b = {}
    for lab in ("pi/8", "pi/4", "pi/2"):
        rho3 = initial_symmetrised_state({k: links[lab] for k in cross_group_links(4)})
        d = distill_supersinglet(rho3, max_iterations=8, stop_at_peak=False, twirl=True)
        f3b[lab] = d.fidelity_history
        ax[1].plot(d.fidelity_history, "o-", label=rf"$|\phi|$={lab}")
        rows += [{"panel": "3b", "phi": lab, "iteration": k, "F": f} for k, f in enumerate(d.fidelity_history)]
    # Paper: imperfect singlets still give high F_super after ~5 iterations; the protocol then
    # degrades (population outside s = 0).
    peaks = {lab: int(np.argmax(f3b[lab])) for lab in ("pi/8", "pi/4")}
    check("Fig3b |phi|<pi/2: peak after ~5 iterations, then degrades",
          all(3 <= peaks[l] <= 7 and max(f3b[l]) > 0.97 and f3b[l][-1] < max(f3b[l]) for l in peaks)
          and max(f3b["pi/2"]) < 0.5,
          f"peaks: pi/8 F={max(f3b['pi/8']):.4f} @ {peaks['pi/8']}, pi/4 F={max(f3b['pi/4']):.4f} @ {peaks['pi/4']}; "
          f"|phi|=pi/2 max F={max(f3b['pi/2']):.4f}")
    ax[1].set_xlabel("distillation iterations"); ax[1].set_ylabel(r"$F_{super}$"); ax[1].legend()
    ax[1].set_title("(b) supersinglet distillation from the 10-round output (N=4)")
    plt.tight_layout(); plt.savefig(figs / "paper_oujaa_fig3.png", dpi=160); plt.close()
    save_raw_rows(raw / "paper_oujaa_fig3.csv", rows)


# ------------------------------------------------------------------------- Oujaa Fig. 5

def dephase(rho, p, n):
    """Apply the dephasing channel rho -> (1-p) rho + p Z rho Z to each of n qubits (Eq. 76)."""
    for q in range(n):
        zq = single_qubit_operator(Z, q, n)
        rho = (1 - p) * rho + p * zq @ rho @ zq
    return rho


def oujaa_fig5(raw, figs):
    """Oujaa Fig. 5: A_n(p) = (1-2p)^2 A_n under dephasing, N = 2, 4, 6, 8.
    Writes paper_oujaa_fig5.png to `figs` and .csv to `raw`."""
    print("\n=== Oujaa Fig. 5: amplitudes A_n = Tr(rho X_1 X_n) under dephasing (Eq. 76) ===")
    ps = np.linspace(0, 0.5, 11)
    rows = []
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    worst = 0.0
    for n in (2, 4, 6, 8):
        s = supersinglet_vector(n)
        rho0 = np.outer(s, s.conj())
        th = theoretical_amplitudes(n)
        groups = sorted(set([q for q in (1, n // 2) if q < n]))  # one Group I and one Group II receiver
        series = {q: [] for q in groups}
        for p in ps:
            rho = dephase(rho0, p, n)
            for q in groups:
                a = corr(rho, X, 0, q, n)
                series[q].append(a)
                name = list(th)[q - 1]
                worst = max(worst, abs(a - (1 - 2 * p) ** 2 * th[name]))
                rows.append({"N": n, "receiver": q + 1, "group": "I" if q < n // 2 else "II", "p": p, "A_n": a,
                             "zz_naive": corr(rho, Z, 0, q, n)})
        for q, vals in series.items():
            style = "-" if q < n // 2 else "--"
            if q < n // 2 and n != 4:
                continue  # Group I curve is N-independent: draw it once
            ax.plot(ps, vals, style, label=("Group I" if q < n // 2 else f"Group II, N={n}"))
    check("Fig5 A_n(p) = (1-2p)^2 A_n", worst < 1e-10, f"max deviation {worst:.1e}")
    zz = [r["zz_naive"] for r in rows if r["N"] == 4 and r["receiver"] == 2 and r["p"] == 0.25][0]
    a_true = [r["A_n"] for r in rows if r["N"] == 4 and r["receiver"] == 2 and r["p"] == 0.25][0]
    print(f"    note: at p = 0.25 <Z1Z2> = {zz:.4f} while the QCS amplitude <X1X2> = {a_true:.4f} "
          "(<ZZ> is not the signal amplitude for dephased states)")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("p"); ax.set_ylabel(r"$A_n$"); ax.legend(fontsize=8)
    ax.set_title("Oujaa Fig. 5: dephasing")
    plt.tight_layout(); plt.savefig(figs / "paper_oujaa_fig5.png", dpi=160); plt.close()
    save_raw_rows(raw / "paper_oujaa_fig5.csv", rows)


# ------------------------------------------------------------------------- Oujaa Eq. 65

def homogeneous_singlet(n, seed=0, starts=40):
    """Pure s = 0 state with |<tau|psi>|^2 = 1/C(N, N/2) on every balanced basis state (Eq. 24)."""
    if n == 4:
        w = np.exp(2j * np.pi / 3)
        v = np.zeros(16, dtype=complex)
        for b, c in ((0b0011, 1), (0b1100, 1), (0b0101, w), (0b1010, w), (0b0110, w ** 2), (0b1001, w ** 2)):
            v[b] = c
        return v / np.linalg.norm(v), 0.0
    from scipy.optimize import minimize
    basis = spin_zero_basis(n)
    taus = [sum(1 << q for q in c) for c in combinations(range(n), n // 2)]
    sub = basis[taus, :]
    target = 1.0 / len(taus)
    a = basis.shape[1]
    rng = np.random.default_rng(seed)

    def cost(x):
        c = x[:a] + 1j * x[a:]
        c = c / np.linalg.norm(c)
        return float(np.sum((np.abs(sub @ c) ** 2 - target) ** 2))
    best = None
    for _ in range(starts):
        r = minimize(cost, rng.normal(size=2 * a), method="BFGS", options={"gtol": 1e-12, "maxiter": 5000})
        if best is None or r.fun < best.fun:
            best = r
    c = best.x[:a] + 1j * best.x[a:]
    return basis @ (c / np.linalg.norm(c)), best.fun


def oujaa_eq65(raw):
    """Oujaa Eq. 65: homogeneous singlet has <Z1Zn> = <X1Xn> = -1/(N-1), N = 4, 6.
    Writes paper_oujaa_eq65.csv to `raw`."""
    print("\n=== Oujaa Eq. 65: homogeneous singlet amplitudes -1/(N-1) ===")
    rows = []
    for n in (4, 6):
        v, resid = homogeneous_singlet(n)
        rho = np.outer(v, v.conj())
        amps = [corr(rho, Z, 0, q, n) for q in range(1, n)]
        xamps = [corr(rho, X, 0, q, n) for q in range(1, n)]
        ok = verify_su2_invariance(v, 1e-6) and np.allclose(amps, -1 / (n - 1), atol=1e-4) and np.allclose(xamps, -1 / (n - 1), atol=1e-4)
        check(f"Eq65 N={n}", ok, f"<Z1Zn> = {np.round(amps, 4)}, <X1Xn> = {np.round(xamps, 4)}, -1/(N-1) = {-1/(n-1):.4f}"
              + (f", construction residual {resid:.1e}" if n > 4 else ""))
        rows += [{"N": n, "receiver": q + 1, "zz": a, "xx": b, "theory": -1 / (n - 1)} for q, (a, b) in enumerate(zip(amps, xamps), 1)]
        sup = abs(theoretical_amplitudes(n)[list(theoretical_amplitudes(n))[0]])
        print(f"    N={n}: homogeneous |A| = {1/(n-1):.4f} vs supersinglet Group I |A| = {sup:.4f}")
    save_raw_rows(raw / "paper_oujaa_eq65.csv", rows)


# ------------------------------------------------------------------------- Ahmad Figs. 2, 3

def threshold_state(n, delta):
    """Ahmad Eq. 47: (1 - delta) Pi_0 / A(N,0) + delta |S_N><S_N| (delta = 0 is the threshold)."""
    pi0 = spin_zero_projector(n)
    s = supersinglet_vector(n)
    a = int(round(np.real(np.trace(pi0))))
    return (1 - delta) * pi0 / a + delta * np.outer(s, s.conj())


def ahmad_fig2(raw, figs):
    """Ahmad Fig. 2a-d (N = 4): ideal, Werner, threshold and modified-GHZ starts.
    Writes paper_ahmad_fig2.png to `figs` and .csv to `raw`."""
    print("\n=== Ahmad Fig. 2 (N = 4) ===")
    rows = []
    rho3 = initial_symmetrised_state({k: P_SINGLET for k in cross_group_links(4)})
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.3))

    def panel(axis, res, label, key):
        axis.plot(res.fidelity_history, "o-", label=f"F {label}")
        axis.plot(range(1, len(res.p_success_history) + 1), 10 * np.array(res.p_success_history), "s--",
                  label=f"10 p_suc {label}")
        rows.extend({"panel": key, "label": label, "iteration": k, "F": f,
                     "p_suc": (res.p_success_history[k - 1] if k else float("nan"))}
                    for k, f in enumerate(res.fidelity_history))

    a = distill_supersinglet(rho3, 8, stop_at_peak=False)
    panel(ax[0], a, "", "2a")
    check("Fig2a ideal start converges", abs(a.fidelity_history[0] - 0.75) < 1e-12 and a.fidelity_history[-1] > 0.999,
          f"F: {np.round(a.fidelity_history, 4)}")
    b = distill_supersinglet(werner_mix(rho3, 0.1), 12, stop_at_peak=False)
    panel(ax[1], b, "", "2b")
    k = int(np.argmax(b.fidelity_history))
    check("Fig2b eps=0.1 peaks then degrades", 0 < k < 12 and b.fidelity_history[-1] < b.fidelity_history[k] - 0.05,
          f"peak F={b.fidelity_history[k]:.4f} at iteration {k}, final {b.fidelity_history[-1]:.4f}")
    finals = {}
    for d in (-0.1, 0.0, 0.1):
        r = distill_supersinglet(threshold_state(4, d), 8, stop_at_peak=False)
        ax[2].plot(r.fidelity_history, "o-", label=f"delta={d:+.1f}")
        rows.extend({"panel": "2c", "label": f"delta={d}", "iteration": i, "F": f} for i, f in enumerate(r.fidelity_history))
        finals[d] = r.fidelity_history
    check("Fig2c threshold at delta=0", finals[0.1][-1] > 0.99 and finals[-0.1][-1] < 0.05
          and np.allclose(finals[0.0], finals[0.0][0], atol=1e-9),
          f"delta=+0.1 -> {finals[0.1][-1]:.4f}, delta=0 stays {finals[0.0][0]:.4f}, delta=-0.1 -> {finals[-0.1][-1]:.4f}")
    g = modified_ghz_vector(4)
    rho_g = np.outer(g, g.conj())
    d = distill_supersinglet(rho_g, 8, stop_at_peak=False, twirl=True)
    panel(ax[3], d, "", "2d")
    check("Fig2d modified GHZ + twirl converges", d.fidelity_history[-1] > 0.99,
          f"F: {np.round(d.fidelity_history, 4)} (not s=0 before twirl: {not verify_su2_invariance(g, 1e-6)})")
    for axis, t in zip(ax, ["(a) ideal start, Eq. 38", "(b) Werner eps=0.1, Eq. 46", "(c) threshold, Eq. 47",
                            "(d) modified GHZ + twirl, Eq. 48"]):
        axis.set_title(t); axis.set_xlabel("iterations"); axis.legend(fontsize=8); axis.set_ylim(-0.02, 1.02)
    plt.tight_layout(); plt.savefig(figs / "paper_ahmad_fig2.png", dpi=160); plt.close()
    save_raw_rows(raw / "paper_ahmad_fig2.csv", rows)


def ahmad_fig3(raw, figs):
    """Ahmad Fig. 3a-c (N = 6, plus N = 8 extension) with the spin-zero truncation, and a
    check that the truncation equals the full N = 6 map. Writes paper_ahmad_fig3.png/.csv."""
    print("\n=== Ahmad Fig. 3 (N = 6, Appendix E truncation; N = 8 as an extension) ===")
    rows = []
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    hist = {}
    for n in (6, 8):
        z = SpinZeroDistiller(n)
        rho = initial_symmetrised_state({k: P_SINGLET for k in cross_group_links(n)}, n)
        f, p = z.run(z.to_sector(rho), 8)
        hist[n] = f
        ax[0].plot(f, "o-", label=f"F, N={n}" + (" (extension)" if n == 8 else ""))
        ax[0].plot(range(1, len(p) + 1), 10 * np.array(p), "s--", label=f"10 p_suc, N={n}")
        ax[2].semilogy(1 - np.array(f), "o-", label=f"symmetrised singlets, N={n}")
        rows += [{"panel": "3a", "N": n, "iteration": k, "F": fk, "p_suc": (p[k - 1] if k else float("nan"))}
                 for k, fk in enumerate(f)]
    check("Fig3a N=6 converges", hist[6][-1] > 0.999, f"F: {np.round(hist[6], 4)}")
    z = SpinZeroDistiller(6)
    finals = {}
    for d in (-0.1, 0.0, 0.1):
        f, _ = z.run(z.to_sector(threshold_state(6, d)), 8)
        finals[d] = f
        ax[1].plot(f, "o-", label=f"delta={d:+.1f}")
        if d > 0:
            ax[2].semilogy(1 - np.array(f), "s--", label=f"delta={d:+.1f}, N=6")
        rows += [{"panel": "3b", "N": 6, "delta": d, "iteration": k, "F": fk} for k, fk in enumerate(f)]
    check("Fig3b N=6 threshold at delta=0", finals[0.1][-1] > 0.99 and finals[-0.1][-1] < 0.05
          and np.allclose(finals[0.0], finals[0.0][0], atol=1e-9),
          f"delta=+0.1 -> {finals[0.1][-1]:.4f}, delta=0 stays {finals[0.0][0]:.4f} (=1/A(6,0)), delta=-0.1 -> {finals[-0.1][-1]:.4f}")
    # cross-check: truncation == full 64x64 map for one step
    from qcs_simulation.core.distillation import distillation_step
    rho = initial_symmetrised_state({k: P_SINGLET for k in cross_group_links(6)}, 6)
    full, p_full = distillation_step(rho)
    trunc, p_tr = z.step(z.to_sector(rho))
    check("Appendix E truncation == full N=6 map", np.allclose(z.from_sector(trunc), full, atol=1e-10) and abs(p_full - p_tr) < 1e-12,
          f"p_suc {p_full:.6f} vs {p_tr:.6f}")
    for axis, t in zip(ax, ["(a) N=6 symmetrised singlets (Eqs. 33, 37)", "(b) N=6 threshold (Eq. 47)", "(c) 1 - F"]):
        axis.set_title(t); axis.set_xlabel("iterations"); axis.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(figs / "paper_ahmad_fig3.png", dpi=160); plt.close()
    save_raw_rows(raw / "paper_ahmad_fig3.csv", rows)


def main():
    """Run every reproduction, save paper_figure_checks.csv; exit with status 1 if any check fails."""
    cfg =DEFAULT_CONFIG
    cfg.ensure_directories()
    raw, figs = cfg.data_raw_dir, cfg.data_figures_dir
    oujaa_fig3(raw, figs)
    oujaa_fig5(raw, figs)
    oujaa_eq65(raw)
    ahmad_fig2(raw, figs)
    ahmad_fig3(raw, figs)
    n_ok = sum(ok for _, ok, _ in CHECKS)
    print(f"\n{n_ok}/{len(CHECKS)} paper checks passed")
    save_raw_rows(raw / "paper_figure_checks.csv", [{"check": c, "pass": ok, "detail": d} for c, ok, d in CHECKS])
    if n_ok != len(CHECKS):
        sys.exit(1)


if __name__ == "__main__":
    main()
