#!/usr/bin/env python3
"""A szakdolgozat ábráinak előállítása magyar feliratokkal.

Lépések:

    python qcs_simulation/picture_script/make_figures.py runs    # 6. fejezet: máshol el nem mentett adatok (~5 perc)
    python qcs_simulation/picture_script/make_figures.py runs7   # 7.1 átfogó kísérlet, 21 seed x 2 erőforrás (~15 perc)
    python qcs_simulation/picture_script/make_figures.py figs    # minden ábra újrarajzolása a CSV-kből

A `runs` lépés a szál- és a hálózati szimulációt futtatja újra, ugyanazokkal a seedekkel és
függvényekkel, mint a run_noise_study.py, illetve a run_network_sim.py. Ezek a szkriptek nem
mentik el a kiértékelt másolatok számát és a valódi óraeltolódást, a hálózati szimuláció pedig
az ideális és a realisztikus futást ugyanabba a fájlba írja. A `runs7` lépés a
run_comprehensive_qcs_experiment.simulate() függvényt futtatja seedenként (1234 + 101 k).
Mindkét lépés eredménye a picture_script/data mappába kerül; a data/raw tartalma nem változik.

Bemenet:
    data/raw/qcs_preskill_scaling.csv   (experiments/run_preskill_benchmark.py)
    data/raw/qcs_noise_study.csv        (experiments/run_noise_study.py)
    data/raw/campaign_*.csv             (experiments/run_realistic_network_campaign.py --study all)
    data/raw/paper_*.csv                (experiments/reproduce_paper_figures.py)
    picture_script/data/fiber_distance*.csv, network_physical*.csv   (runs)
    picture_script/data/thesis_comprehensive_*.csv                   (runs7)
Kimenet (picture_script/figures), a szakdolgozat ábrái szerint:
    paper_reproduction.png              5.8,  a program ellenőrzése
    qcs_preskill_error_scaling_hu.png   6.1,  fig:timing_error_scaling
    qcs_noise_breakdown_hu.png          6.2,  fig:qcs_noise_breakdown
    qcs_distance_scaling_hu.png         6.3,  fig:qcs_distance_scaling
    qcs_network_physical_hu.png         6.4,  fig:qcs_network_oscillations
    qcs_comprehensive_cs.png            7.1,  fig:comprehensive
    campaign_preskill.png               7.2.1, fig:campaign_preskill
    campaign_memory.png                 7.2.2, fig:campaign_memory
    campaign_distance.png               7.2.3, fig:campaign_distance
    campaign_standards.png              7.2.4, fig:campaign_standards
    campaign_tracking.png               7.2.5, fig:campaign_tracking
"""

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd

HERE = Path(os.environ.get("QCS_PICTURE_DIR", Path(__file__).resolve().parent))
PKG = HERE.parent                      # .../qcs_simulation
sys.path.insert(0, str(PKG.parent))

RAW = PKG / "data" / "raw"
DATA = HERE / "data"
OUT = Path(os.environ.get("QCS_FIG_OUT", HERE / "figures"))

# Az ábrák a dolgozatbeli végső méretükben készülnek (szövegszélesség 150 mm), így a betűméret
# nyomtatásban is a beállított (8-9 pt). FULL: \textwidth, NARROW: 0.8\textwidth.
FULL, NARROW = 5.9, 4.7

RECEIVERS = ["Bob", "Charlie", "Dave"]
AMPS = {"Bob": 1 / 3, "Charlie": -2 / 3, "Dave": -2 / 3}

# Színek: Okabe–Ito paletta (színtévesztők számára is megkülönböztethető). A vevők színe minden ábrán azonos.
BLUE, ORANGE, GREEN, PURPLE, YELLOW, GRAY, DARK = "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D4A20B", "#666666", "#222222"
NODE_COL = {"Bob": BLUE, "Charlie": ORANGE, "Dave": GREEN}
NODE_COL7 = NODE_COL


def ordered_colors(n, lo=0.4, hi=1.0, cmap="Blues"):
    """Rendezett változó (pl. F, T2) értékeihez: egy színárnyalat világostól sötétig."""
    return [plt.get_cmap(cmap)(x) for x in np.linspace(lo, hi, n)]

NOTE = 7.5   # ábrán belüli megjegyzések betűmérete (pt)
DISTANCES_KM = (1.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0)
SCENARIOS = {"ideal": "ideális", "depolarizing": "depolarizáció", "thermal": "termikus relaxáció",
             "readout": "kiolvasási hiba", "all_1q": "kombinált"}


# --------------------------------------------------------------------------- formázás

def hu(x, fmt="{:g}", math=False):
    """Szám magyar írásmóddal: tizedesvessző, valódi mínuszjel.

    math=True: $...$ képletbe kerül, ott a vessző után nem lehet szóköz ({,}), a mínuszjelet a képlet adja.
    """
    s = fmt.format(x)
    return s.replace(".", "{,}") if math else s.replace("-", "−").replace(".", ",")


def comma_axis(ax, axis="both"):
    """Tizedesvessző a lineáris tengelyek feliratain."""
    f = mticker.FuncFormatter(lambda x, _: hu(round(x, 10)))
    if axis in ("x", "both") and ax.get_xscale() == "linear":
        ax.xaxis.set_major_formatter(f)
    if axis in ("y", "both") and ax.get_yscale() == "linear":
        ax.yaxis.set_major_formatter(f)


# Közös stílus mindkét fejezet ábráihoz (a korábbi 7. fejezeti stílus, végső méretre skálázva).
RC = {
        "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "axes.titlelocation": "left",
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY, "axes.linewidth": 0.7,
        "axes.grid": True, "axes.grid.which": "major", "grid.color": "#e3e3e3", "grid.linewidth": 0.6,
        "xtick.color": GRAY, "ytick.color": GRAY, "xtick.labelcolor": "black", "ytick.labelcolor": "black",
        "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
        "legend.frameon": False, "lines.linewidth": 1.4, "lines.markersize": 4, "errorbar.capsize": 0,
        "axes.formatter.use_mathtext": True,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
}
CH6_RC = CH7_RC = RC


# --------------------------------------------------------------------------- runs

def run_fiber_distance():
    """A run_noise_study.fiber_distance_scaling_study ciklusa, a hiányzó mennyiségek mentésével."""
    from qcs_simulation.utils.config import DEFAULT_CONFIG, FIBER_SPEED_M_PER_S
    from qcs_simulation.core.circuit import simulate_qcs_shots
    from qcs_simulation.core.noise import (FiberLinkNoiseParams, QCSNoiseSpec, compute_fiber_transmission,
                                           compute_overall_link_efficiency)
    from qcs_simulation.core.measurement import (NODE_INDEX_MAP, apply_detection_model,
                                                 expectations_from_detections, extract_clock_skew_from_oscillation)
    from qcs_simulation.core.analysis import preskill_error_bound, single_node_phase_error

    omega, shots, node = DEFAULT_CONFIG.omega, DEFAULT_CONFIG.num_shots, "Bob"
    params = FiberLinkNoiseParams()
    times = np.linspace(0, 2 * np.pi / omega, 16, endpoint=False)
    rows, pts = [], []
    for i, d in enumerate(DISTANCES_KM):
        wait_s = (d * 1000.0) / FIBER_SPEED_M_PER_S + 1e-6
        spec = QCSNoiseSpec(fiber_lengths_km={r: d for r in RECEIVERS}, wait_times_s={r: wait_s for r in RECEIVERS},
                            link_params=params, gate_error=1e-3)
        eff = spec.efficiencies(RECEIVERS)
        vals, errs, n_h = [], [], []
        for k, t in enumerate(times):
            bits = simulate_qcs_shots([t], shots, seed=DEFAULT_CONFIG.aer_seed(77, i, k), omega=omega, noise=spec)
            det = apply_detection_model(bits, [node], NODE_INDEX_MAP, efficiencies=eff,
                                        dark_count_prob=params.dark_count_rate, rng=DEFAULT_CONFIG.rng(78, i, k))
            m, e, n = expectations_from_detections(det)[node]
            vals.append(m); errs.append(e); n_h.append(n)
            pts.append({"L_km": d, "t": t, "exp_val_x": m, "std_err_x": e, "heralded": n})
        fit = extract_clock_skew_from_oscillation(times, np.array(vals), omega, node=node, sigma=np.array(errs))
        vis = fit["fitted_amplitude"] / AMPS[node]
        m_tot = int(np.sum(n_h))
        rows.append({"L_km": d, "eta_fiber": compute_fiber_transmission(d, params),
                     "eta": compute_overall_link_efficiency(d, params), "M_tot": m_tot, "V": vis,
                     "phi": fit["fitted_phase_rad"], "sigma_fit": fit["phase_err_rad"],
                     "sigma_node": single_node_phase_error(AMPS[node], vis, m_tot),
                     "sigma_sql": omega * preskill_error_bound(m_tot, 1.0, omega)})
        print(f"  L={d:4.0f} km  V={vis:.3f}  |phi|={abs(rows[-1]['phi']):.3f}  sigma={rows[-1]['sigma_fit']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(DATA / "fiber_distance.csv", index=False)
    pd.DataFrame(pts).to_csv(DATA / "fiber_distance_points.csv", index=False)


def run_network(noise, seed=1234, save=True):
    """A run_network_sim.py --mode physical pillanatfelvétele (snapshot), a hiányzó mennyiségek mentésével.

    seed: a konfiguráció fő seedje (a run_network_sim.py alapértéke 1234); save=False: csak visszaadja a sorokat.
    """
    from sequence.kernel.timeline import Timeline
    from qcs_simulation.utils.config import get_physical_metrology_config
    from qcs_simulation.network.topology import build_qcs_star_topology
    from qcs_simulation.network.protocol import QCSProtocol
    from qcs_simulation.core.measurement import extract_clock_skew_from_oscillation
    from qcs_simulation.core.analysis import preskill_error_bound, single_node_phase_error

    cfg = get_physical_metrology_config(frequency_hz=10e6, num_shots=4096, num_steps=25, seed=seed)
    clock_params = {
        "Bob": {"offset": 15.0e-9, "drift": 1.2e-6, "jitter_std": 25.0e-12},
        "Charlie": {"offset": -25.0e-9, "drift": -2.1e-6, "jitter_std": 35.0e-12},
        "Dave": {"offset": 8.0e-9, "drift": 0.7e-6, "jitter_std": 20.0e-12},
    }
    omega, times = cfg.omega, np.array(cfg.default_times)
    vals = {n: [] for n in RECEIVERS}; errs = {n: [] for n in RECEIVERS}
    truth = {n: [] for n in RECEIVERS}; herald = {n: 0 for n in RECEIVERS}
    for step, t in enumerate(times):
        tl = Timeline()
        topo = build_qcs_star_topology(tl, config=cfg, clock_params=clock_params, rng_stream=step)
        tl.init()
        res = QCSProtocol(topo, shots_per_round=4096, omega=omega).run_round(
            round_id=step, target_local_times={r: float(t) for r in RECEIVERS}, apply_noise=noise != "ideal")
        for n in RECEIVERS:
            m, e = res["expectations"][n]
            vals[n].append(m); errs[n].append(e)
            truth[n].append(res["true_clock_offsets_s"][n]); herald[n] += res["heralded_shots"][n]
    period = 2 * np.pi / omega
    rows, pts = [], []
    for n in RECEIVERS:
        theta = float(np.mean(truth[n]))
        coarse = np.round(theta / (period / 4)) * (period / 4)
        fit = extract_clock_skew_from_oscillation(times=times, exp_vals=np.array(vals[n]), omega=omega, node=n,
                                                  initial_phase_guess=omega * coarse,
                                                  sigma=np.maximum(np.array(errs[n]), 1e-6))
        vis = fit["fitted_amplitude"] / AMPS[n]
        rows.append({"noise": noise, "node": n, "omega": omega, "theta_s": theta, "theta_hat_s": fit["estimated_skew_s"],
                     "fit_amp": fit["fitted_amplitude"], "fit_phase": fit["fitted_phase_rad"], "V": vis,
                     "dt_fit_s": fit["skew_err_s"], "M_tot": herald[n],
                     "dt_node_s": single_node_phase_error(AMPS[n], vis, herald[n]) / omega,
                     "dt_sql_s": preskill_error_bound(max(1, herald[n]), 1.0, omega)})
        pts += [{"noise": noise, "node": n, "tau_s": t, "exp_val_x": m, "std_err_x": e}
                for t, m, e in zip(times, vals[n], errs[n])]
        r = rows[-1]
        print(f"  {noise:9s} {n:8s} theta={theta*1e9:+.3f} ns  hat={r['theta_hat_s']*1e9:+.3f} ns  "
              f"err={(r['theta_hat_s']-theta)*1e12:+.0f} ps  dt={r['dt_fit_s']*1e12:.0f} ps  V={vis:.3f}", flush=True)
    if save:
        pd.DataFrame(rows).to_csv(DATA / f"network_physical_{noise}.csv", index=False)
        pd.DataFrame(pts).to_csv(DATA / f"network_physical_{noise}_points.csv", index=False)
    return rows


def runs():
    """6. fejezet: a szál- és a hálózati szimuláció újrafuttatása -> picture_script/data."""
    DATA.mkdir(exist_ok=True)
    print("Száltávolság (run_noise_study.py --study distance):")
    run_fiber_distance()
    for noise in ("ideal", "realistic"):
        print(f"Hálózati szimuláció, {noise} (run_network_sim.py --mode physical --noise {noise}):")
        run_network(noise)


# --------------------------------------------------------------------------- 6. fejezet ábrái

def fig_timing_error_scaling():
    """fig:timing_error_scaling — az időzítési hiba a másolatok számának függvényében."""
    d = pd.read_csv(RAW / "qcs_preskill_scaling.csv")
    clip = 0.01
    fids = [0.9, 0.99, 0.999, 1.0]
    colors = dict(zip(fids, ordered_colors(len(fids), 0.45, 1.0)))
    m_dense = np.logspace(np.log10(d.M.min()) - 0.15, np.log10(d.M.max()) + 0.15, 300)
    # vízszintes eltolás sorozatonként (log-skálán), hogy kis M-nél a pontok ne takarják egymást
    shift = dict(zip(fids, 10 ** np.array([-0.045, -0.015, 0.015, 0.045])))
    fig, ax = plt.subplots(figsize=(FULL, 3.6))
    for F in fids:
        eps = np.arccos(np.sqrt(F))
        ax.plot(m_dense, np.sqrt(1 / (2 * m_dense) + 4 * (1 - F)), "--", color=colors[F], lw=0.9)
        ax.plot(m_dense, np.sqrt(3 / m_dense + (2 * eps) ** 2), "-", color=colors[F], lw=1.2)
    for F in fids:
        q = d[d.fidelity == F]
        for linear in (True, False):
            p = q[(q.clip_fraction <= clip) == linear]
            if len(p):
                ax.errorbar(p.M * shift[F], p.omega_dt_sim, yerr=p.omega_dt_sim_err, fmt="o", color=colors[F],
                            mfc=colors[F] if linear else "white", elinewidth=0.8,
                            label=f"szimuláció, $F={hu(F, math=True)}$" if linear else None)
    h, _ = ax.get_legend_handles_labels()
    h += [plt.Line2D([], [], color=GRAY, lw=0.9, ls="--", label=r"(4.1) becslés: $\sqrt{1/(2M)+4(1-F)}$"),
          plt.Line2D([], [], color=GRAY, lw=1.2, label=r"korrigált: $\sqrt{3/M+(2\epsilon)^2}$"),
          plt.Line2D([], [], color=GRAY, marker="o", mfc="white", ls="none",
                     label=r"üres jelölő: a becslések $>1\%$-a telítődött")]
    ax.legend(handles=h, loc="lower left")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("másolatok száma becslésenként, $M$")
    ax.set_ylabel(r"időzítési hiba (RMS), $\omega\,\delta t$ (rad)")
    fig.savefig(OUT / "qcs_preskill_error_scaling_hu.png")
    plt.close(fig)


def fig_noise_breakdown():
    """fig:qcs_noise_breakdown — Bob jele és eltérése az ideális jeltől az öt zajszcenárióban."""
    d = pd.read_csv(RAW / "qcs_noise_study.csv")
    node = "Bob"
    fig, axes = plt.subplots(len(SCENARIOS), 2, figsize=(FULL, 5.3), sharex=True,
                             gridspec_kw={"width_ratios": [1, 1.6]})
    for row, (key, name) in enumerate(SCENARIOS.items()):
        q = d[(d.noise_model == key) & (d.node == node)].sort_values("t_nominal")
        t, v, e = q.t_nominal.values, q.exp_val_x.values, q.std_err_x.values
        theory = AMPS[node] * np.cos(t)
        ax = axes[row, 0]
        ax.plot(t, theory, "--", color=DARK, lw=1.2, label="elméleti jel")
        ax.errorbar(t, v, yerr=e, fmt="o", ms=3, color=NODE_COL[node], elinewidth=0.8, label="szimuláció")
        ax.text(0.5, 0.95, name, transform=ax.transAxes, ha="center", va="top")
        ax.set_ylim(-0.42, 0.56); ax.set_ylabel(r"$\langle X\rangle$")
        ax.set_yticks([-1 / 3, 0, 1 / 3], [r"$-1/3$", "0", r"$1/3$"])
        # illesztett láthatóság (súlyozott legkisebb négyzetek, csak amplitúdó)
        V = np.sum(v * theory / e**2) / np.sum(theory**2 / e**2)
        tt = np.linspace(t.min(), t.max(), 200)
        axr = axes[row, 1]
        axr.axhline(0, ls="--", color=DARK, lw=0.8)
        axr.plot(tt, (V - 1) * AMPS[node] * np.cos(tt), color=GRAY, lw=1.2,
                 label="illesztett amplitúdóváltozás" if row == 0 else None)
        axr.errorbar(t, v - theory, yerr=e, fmt="o", ms=3, color=NODE_COL[node], elinewidth=0.8)
        axr.set_ylim(-0.095, 0.095)
        axr.set_ylabel(r"$\Delta\langle X\rangle$"); comma_axis(axr)
        if row == 0:
            h0, l0 = ax.get_legend_handles_labels(); h1, l1 = axr.get_legend_handles_labels()
            fig.legend(h0 + h1, l0 + l1, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    for ax in axes[-1]:
        ax.set_xlabel(r"$\omega t$")
    axes[0, 0].set_title(f"{node} jele"); axes[0, 1].set_title("Eltérés az ideális jeltől")
    fig.tight_layout(h_pad=0.4, rect=(0, 0, 1, 0.965))
    fig.savefig(OUT / "qcs_noise_breakdown_hu.png")
    plt.close(fig)


def fig_distance_scaling():
    """fig:qcs_distance_scaling — a száltávolság hatása Bob jelére."""
    d = pd.read_csv(DATA / "fiber_distance.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.7))
    a1.plot(d.L_km, d.eta, "o--", color=GRAY, label=r"hatásfok, $\eta$")
    a1.plot(d.L_km, d.V, "s-", color=NODE_COL["Bob"], label=r"láthatóság, $V$")
    a1.set_ylim(0, 1); a1.set_xlabel("szálhossz, $L$ (km)"); a1.set_ylabel(r"$\eta$, $V$")
    a1.set_title("(a) Hatásfok és láthatóság", loc="left"); a1.legend(); comma_axis(a1)
    sd = pd.read_csv(DATA / "check_ch6_distance_seeds.csv")
    g = sd.groupby("L_km").phi
    rms = g.apply(lambda x: np.sqrt(np.mean(x**2)))
    se = g.apply(lambda x: np.std(x**2, ddof=1) / np.sqrt(len(x))) / (2 * rms)
    a2.plot(d.L_km, d.sigma_node, "-", color=DARK, label=r"várható hiba, $\sqrt{2/\left((VA_n)^2M_{\mathrm{tot}}\right)}$")
    a2.plot(d.L_km, d.sigma_sql, ":", color=DARK, label=r"shot noise tag, $1/\sqrt{2M_{\mathrm{tot}}}$")
    a2.errorbar(rms.index, rms.values, yerr=se.values, fmt="o", color=NODE_COL["Bob"], elinewidth=0.9,
                label=rf"RMS$(\varphi)$, {sd.seed.nunique()} seed")
    a2.set_yscale("log"); a2.set_xlabel("szálhossz, $L$ (km)"); a2.set_ylabel(r"fázishiba, $\omega\,\delta t$ (rad)")
    a2.set_ylim(6e-4, 0.6)
    h, l = a2.get_legend_handles_labels()
    a2.set_title("(b) Fázishiba", loc="left"); a2.legend(h, l, loc="lower right")
    a2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: hu(x)))
    comma_axis(a2, "x")
    fig.tight_layout()
    fig.savefig(OUT / "qcs_distance_scaling_hu.png")
    plt.close(fig)


def fig_network():
    """fig:qcs_network_oscillations — a vevők jele, ideális és realisztikus csatornával."""
    fig, axes = plt.subplots(3, 2, figsize=(FULL, 5.1), sharex=True, sharey="row")
    for col, (noise, title) in enumerate((("ideal", "ideális csatorna"), ("realistic", "realisztikus csatorna"))):
        r = pd.read_csv(DATA / f"network_physical_{noise}.csv").set_index("node")
        p = pd.read_csv(DATA / f"network_physical_{noise}_points.csv")
        for row, n in enumerate(RECEIVERS):
            ax, q, s = axes[row, col], p[p.node == n], r.loc[n]
            tau = q.tau_s.values
            tt = np.linspace(tau.min(), tau.max(), 400)
            ax.plot(tt * 1e9, AMPS[n] * np.cos(s.omega * (tt - s.theta_s)), "--", color=DARK, lw=1.0)
            ax.plot(tt * 1e9, s.fit_amp * np.cos(s.omega * tt - s.fit_phase), "-", color=NODE_COL[n], lw=1.2)
            ax.errorbar(tau * 1e9, q.exp_val_x, yerr=q.std_err_x, fmt="o", ms=3, color=NODE_COL[n], elinewidth=0.8)
            ax.text(0.98, 0.96,
                    rf"$\theta_n={hu(s.theta_s * 1e9, '{:+.1f}', math=True)}$ ns" + "\n"
                    + rf"$\hat\theta_n={hu(s.theta_hat_s * 1e9, '{:+.1f}', math=True)}$ ns",
                    transform=ax.transAxes, ha="right", va="top", fontsize=NOTE, linespacing=1.4)
            comma_axis(ax)
            if col == 0:
                ax.set_ylabel(rf"{n}, $\langle X_n\rangle$")
            if row == 0:
                ax.set_title(title)
        axes[-1, col].set_xlabel(r"névleges mérési idő, $\tau$ (ns)")
    for row in range(3):
        lim = max(abs(np.array(axes[row, 0].get_ylim())))
        axes[row, 0].set_ylim(-1.1 * lim, 1.55 * lim)
        A = abs(AMPS[RECEIVERS[row]]); k = round(3 * A)
        axes[row, 0].set_yticks([-A, 0, A], [rf"$-{k}/3$", "0", rf"${k}/3$"])
    h = [plt.Line2D([], [], ls="--", color=DARK, lw=1.0),
         plt.Line2D([], [], ls="-", color=GRAY, lw=1.2),
         plt.Line2D([], [], ls="none", marker="o", ms=3, color=GRAY)]
    fig.legend(h, [r"elmélet ($V=1$, valódi $\theta_n$)", r"illesztés ($\hat\theta_n$)", "szimuláció"],
               ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(OUT / "qcs_network_physical_hu.png")
    plt.close(fig)


# --------------------------------------------------------------------------- 7. fejezet: közös elemek

def comma(ax, axis="both"):
    """Tizedesvessző a tengelyfeliratokon."""
    def fmt(x, _):
        s = f"{x:g}"
        return s.replace(".", ",").replace("-", "−")
    if axis in ("x", "both") and ax.get_xscale() == "linear":
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(fmt))
    if axis in ("y", "both") and ax.get_yscale() == "linear":
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt))


def logcomma(ax, axis="y"):
    """Tizedesvessző logaritmikus tengelyen; a nagyon kis/nagy tízhatványok 10^k alakban."""
    def fmt(x, _):
        if x <= 0:
            return ""
        e = np.log10(x)
        if abs(e - round(e)) < 1e-9 and (round(e) < -2 or round(e) > 4):
            return f"$10^{{{int(round(e))}}}$"
        s = f"{x:g}"
        return s.replace(".", ",")
    getattr(ax, f"{axis}axis").set_major_formatter(mticker.FuncFormatter(fmt))


def mark(x):
    """Egységes körjelölő fehér szegéllyel (az `x` argumentumot nem használja)."""
    return dict(marker="o", markeredgecolor="white", markeredgewidth=0.4)


def runs_comprehensive(n_seeds=21):
    """7.1 átfogó kísérlet: 21 seed x 2 erőforrás (~15 perc) -> picture_script/data."""
    from argparse import Namespace
    from qcs_simulation.experiments.run_comprehensive_qcs_experiment import simulate
    rows, sig_rows = [], []
    for mode in ("prepared", "direct"):
        for k in range(n_seeds):
            seed = 1234 + 101 * k
            args = Namespace(standard="cesium", shots=4096, resource=mode, fidelity=0.99, link="stabilized",
                             phase_seed=12, freq_mhz=None, num_steps=25, seed=seed)
            r = simulate(args, out_csv=None, verbose=False)
            for n in RECEIVERS:
                rows.append({"mode": mode, "seed": seed, "quantity": n, "error_ps": r["err_s"][n] * 1e12,
                             "fit_sigma_ps": r["fits"][n]["skew_err_s"] * 1e12, "sn_ps": r["sn_s"][n] * 1e12,
                             "visibility": r["fits"][n]["fitted_amplitude"] / AMPS[n], "heralded": r["herald"][n],
                             "theta_ps": r["theta"][n] * 1e12, "F_super": r["f_super"],
                             "bias_wc_ps": r["bias_wc_s"] * 1e12, "eps_injected": r["eps_injected"]})
            for pair, (e, s) in r["rel"].items():
                rows.append({"mode": mode, "seed": seed, "quantity": pair, "error_ps": e, "fit_sigma_ps": s,
                             "F_super": r["f_super"], "bias_wc_ps": r["bias_wc_s"] * 1e12,
                             "eps_injected": r["eps_injected"]})
            if k == 0:
                for n in RECEIVERS:
                    for t, v, e in zip(r["times"], r["vals"][n], r["errs"][n]):
                        sig_rows.append({"mode": mode, "node": n, "t_ps": t * 1e12, "x": v, "err": e,
                                         "theta_ps": r["theta"][n] * 1e12,
                                         "fit_amp": r["fits"][n]["fitted_amplitude"],
                                         "fit_phase": r["fits"][n]["fitted_phase_rad"], "omega": r["omega"]})
            print(f"{mode:8s} seed {seed}: F={r['f_super']:.3f} " +
                  " ".join(f"{n}:{r['err_s'][n]*1e12:+.2f}" for n in RECEIVERS), flush=True)
    pd.DataFrame(rows).to_csv(DATA / "thesis_comprehensive_runs.csv", index=False)
    pd.DataFrame(sig_rows).to_csv(DATA / "thesis_comprehensive_signal.csv", index=False)


# --------------------------------------------------------------------------- 7. fejezet és 5.8 ábrái

def fig_comprehensive():
    """fig:comprehensive (7.1) — a vevők jele és az eltolódás hibája a seedenkénti futásokban."""
    d =pd.read_csv(DATA / "thesis_comprehensive_runs.csv")
    sig = pd.read_csv(DATA / "thesis_comprehensive_signal.csv")
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 3.1), gridspec_kw={"width_ratios": [1, 1.45]})
    s = sig[sig["mode"] == "prepared"]
    tf = np.linspace(s.t_ps.min(), s.t_ps.max(), 300)
    for n in RECEIVERS:
        q = s[s.node == n]
        ax[0].errorbar(q.t_ps, q.x, yerr=q.err, fmt="o", ms=3, color=NODE_COL7[n], mec="white", mew=0.4,
                       elinewidth=0.8, label=n)
        a, ph, w = q.fit_amp.iloc[0], q.fit_phase.iloc[0], q.omega.iloc[0]
        ax[0].plot(tf, a * np.cos(w * tf * 1e-12 - ph), color=NODE_COL7[n], lw=1.2)
    ax[0].set_xlabel(r"névleges mérési idő $\tau$ (ps)")
    ax[0].set_ylabel(r"$\langle X_n\rangle$")
    ax[0].set_title("(a) A vevők jele (előkészített állapot)")
    ax[0].set_ylim(-0.62, 0.78)
    ax[0].legend(ncol=3, loc="upper center")
    comma(ax[0])

    groups = [("prepared", q) for q in RECEIVERS] + [("direct", q) for q in RECEIVERS] + \
             [("prepared", p) for p in ("Bob-Charlie", "Bob-Dave", "Charlie-Dave")]
    rng = np.random.default_rng(0)
    for i, (mode, q) in enumerate(groups):
        e = d[(d["mode"] == mode) & (d.quantity == q)].error_ps.values
        exp = d[(d["mode"] == mode) & (d.quantity == q)].fit_sigma_ps.mean()
        center = 0.0 if not (mode == "direct") else d[d["mode"] == "direct"].bias_wc_ps.iloc[0]
        col = NODE_COL7.get(q, GRAY)
        ax[1].add_patch(plt.Rectangle((i - 0.3, center - exp), 0.6, 2 * exp, color="#e4e2dd", zorder=1))
        ax[1].scatter(i + rng.uniform(-0.18, 0.18, e.size), e, s=9, color=col, edgecolor="white",
                      linewidth=0.4, zorder=3)
        ax[1].plot([i - 0.3, i + 0.3], [e.mean()] * 2, color=DARK, lw=1.6, zorder=4)
    bias = d[d["mode"] == "direct"].bias_wc_ps.iloc[0]
    ax[1].axhline(0, color=GRAY, lw=0.8)
    ax[1].plot([2.6, 5.5], [bias, bias], "k--", lw=1.0)
    ax[1].text(4, 2.35, rf"$2\epsilon/\omega={bias:.2f}$ ps".replace(".", "{,}"), ha="center", fontsize=NOTE)
    for x in (2.5, 5.5):
        ax[1].axvline(x, color="#d0d0d0", lw=0.8)
    ymin, ymax = -1.5, 4.6
    ax[1].set_ylim(ymin, ymax)
    short = {"Bob": "B", "Charlie": "C", "Dave": "D"}
    labels = [short[q] if q in short else "–".join(short[x] for x in q.split("-")) for _, q in groups]
    ax[1].set_xticks(range(len(groups)))
    ax[1].set_xticklabels(labels)
    for t, (_, q) in zip(ax[1].get_xticklabels(), groups):
        t.set_color(NODE_COL7.get(q, DARK))
    tr = mtransforms.blended_transform_factory(ax[1].transData, ax[1].transAxes)
    for x, t in ((1, "előkészített"), (4, "közös konvenció"), (7, "előkészített")):
        ax[1].text(x, -0.13, t, transform=tr, ha="center", va="top", fontsize=NOTE)
    ax[1].set_xlim(-0.6, len(groups) - 0.4)
    ax[1].grid(axis="x", visible=False)
    ax[1].set_ylabel(r"$\hat\theta-\theta$ (ps)")
    ax[1].set_title(f"(b) Az eltolódás hibája {d.seed.nunique()} futásban")
    comma(ax[1], "y")
    plt.tight_layout()
    plt.savefig(OUT / "qcs_comprehensive_cs.png")
    plt.close()


def fig_preskill():
    """fig:campaign_preskill (7.2.1) — torzítás purifikációval és anélkül a fáziskonvenció függvényében."""
    d =pd.read_csv(RAW / "campaign_preskill.csv")
    fig, (ax, az) = plt.subplots(2, 1, figsize=(NARROW, 3.9), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1]})
    xs = np.linspace(-np.pi, np.pi, 100)
    period_ps = 1e12 / 9.192631770e9
    ax.plot(xs, -xs / (2 * np.pi) * period_ps, "--", color=GRAY, lw=1.0)
    ax.text(-1.5, 36, r"$-\phi_n/\omega$", color=GRAY, fontsize=NOTE + 0.5)
    ax.plot(d.phase_rad, d.bias_unpurified_ps, "s", color=ORANGE, mec="white", mew=0.4, label="purifikáció nélkül")
    ax.plot(d.phase_rad, d.bias_purified_ps, "o", color=BLUE, mec="white", mew=0.4,
            label="purifikáció a lokális bázisokban")
    ax.set_ylim(-62, 62)
    ax.set_ylabel("torzítás (ps)")
    ax.legend(loc="upper right")
    ax.set_title("(a) Teljes tartomány", loc="left")
    az.axhline(0, color=GRAY, lw=0.8)
    az.errorbar(d.phase_rad, d.bias_purified_ps, yerr=d.stat_purified_ps, fmt="o", ms=3.5, color=BLUE,
                mec="white", mew=0.4, elinewidth=0.8, capsize=0)
    az.set_ylim(-3.2, 3.2)
    az.set_ylabel("torzítás (ps)")
    az.set_title("(b) Purifikáció után, nagyítva", loc="left")
    az.set_xlabel(r"a vevő fáziskonvenciója Alice-éhez képest, $\phi_n$ (rad)")
    az.set_xticks(np.pi * np.array([-1, -0.5, 0, 0.5, 1]),
                  [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
    az.set_xlim(-1.08 * np.pi, 1.08 * np.pi)
    comma(ax, "y"); comma(az, "y")
    fig.align_ylabels([ax, az])
    plt.tight_layout(h_pad=0.6)
    plt.savefig(OUT / "campaign_preskill.png")
    plt.close()


def fig_memory():
    """fig:campaign_memory (7.2.2) — F_super a multiplexálás és a T2 függvényében."""
    d =pd.read_csv(RAW / "campaign_memory.csv")
    fig, ax = plt.subplots(figsize=(NARROW, 2.8))
    ref = d[~np.isfinite(d.T2_s)].F_super.iloc[0]
    t2s = sorted(d[np.isfinite(d.T2_s)].T2_s.unique())
    for c, m, t2 in zip(ordered_colors(len(t2s), 0.4, 1.0), ("o", "s", "^", "D"), t2s):
        q = d[d.T2_s == t2]
        ax.plot(q.multiplexing, q.F_super, color=c, label=f"$T_2={t2:g}$ s".replace(".", "{,}"),
                **{**mark(c), "marker": m}, ms=4.5)
    ax.axhline(ref, ls="--", color=DARK, lw=1.0)
    ax.text(1.3, ref + 0.01, f"tökéletes memória: {ref:.3f}".replace(".", ","), fontsize=NOTE)
    ax.set_xscale("log")
    ax.set_xticks([1, 1e2, 1e4, 1e6, 1e8], ["1", r"$10^2$", r"$10^4$", r"$10^6$", r"$10^8$"])
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlim(0.3, 3e8)
    ax.set_xlabel("multiplexálás")
    ax.set_ylabel(r"$F_{\mathrm{super}}$")
    ax.set_ylim(0.55, 1)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.1))
    ax.legend(loc="lower right", ncol=2, columnspacing=1.2)
    comma(ax, "y")
    plt.savefig(OUT / "campaign_memory.png")
    plt.close()


def fig_distance():
    """fig:campaign_distance (7.2.3) — F_super és az időzítési hiba a szálhossz függvényében."""
    d =pd.read_csv(RAW / "campaign_distance.csv")
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.8), gridspec_kw={"width_ratios": [1, 1.55]})
    ax[0].plot(d.L_km, d.F_super, color=DARK, **mark(DARK))
    for x, y, it in zip(d.L_km, d.F_super, d.distill_iterations):
        ax[0].text(x * (0.86 if x == 50 else 1), y - 0.009, f"{int(it)}", ha="center", va="top", fontsize=NOTE, color=GRAY)
    ax[0].set_ylabel(r"$F_{\mathrm{super}}$"); ax[0].set_ylim(0.79, 0.95)
    ax[0].yaxis.set_major_locator(mticker.MultipleLocator(0.05))
    ax[0].set_title("(a) A supersinglet fidelityje", loc="left"); comma(ax[0], "y")
    ax[1].plot(d.L_km, d.expected_single_node_ps, color=BLUE,
               label=r"várható hiba, $\sqrt{2/\left((VA_n)^2M_{\mathrm{tot}}\right)}\,/\,\omega$", **mark(BLUE))
    ax[1].plot(d.L_km, d.eq9_ps, "--", color=DARK, lw=1.0,
               label=r"becslés, $\sqrt{1/(2M)+4(1-F_{\mathrm{super}})}\,/\,\omega$")
    ax[1].errorbar(d.L_km, d.timing_rms_ps, yerr=d.timing_rms_se_ps, fmt="o", color=GREEN, mec="white", mew=0.4,
                   elinewidth=0.8, capsize=1.5, label="megvalósult hiba, RMS (12 illesztés)")
    ax[1].set_yscale("log"); ax[1].set_ylim(0.1, 30)
    ax[1].set_ylabel("időzítési hiba (ps)"); ax[1].set_title(r"(b) Időzítési hiba, $M=64\,000$", loc="left")
    ax[1].legend(loc="center right")
    logcomma(ax[1])
    for a in ax:
        a.set_xscale("log")
        a.set_xticks([1, 5, 10, 20, 50, 100], ["1", "5", "10", "20", "50", "100"])
        a.xaxis.set_minor_locator(mticker.NullLocator())
        a.set_xlim(0.75, 135)
        a.set_xlabel("szálhossz (km)")
    plt.tight_layout(); plt.savefig(OUT / "campaign_distance.png"); plt.close()


def fig_standards():
    """fig:campaign_standards (7.2.4) — hiba/periódusidő és láthatóság az órastandardokra."""
    d =pd.read_csv(RAW / "campaign_standards.csv")
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.7))
    series = [("10MHz", 1e-13, BLUE, "10 MHz", "o"), ("Cs133", 1e-13, ORANGE, "Cs-133", "s"),
              ("Sr87", 1e-15, GREEN, "Sr-87, jitter 1 fs", "o"), ("Sr87", 1e-13, PURPLE, "Sr-87, jitter 100 fs", "o")]
    for st, j, c, lab, m in series:
        q = d[(d.standard == st) & np.isclose(d.jitter_s, j, rtol=1e-3, atol=0)]
        ax[0].plot(q.M, q.timing_rms_over_period, color=c, marker=m, mec="white", mew=0.4, label=lab)
        ax[1].plot(q.M, q.visibility, color=c, marker=m, mec="white", mew=0.4, label=lab)
    ax[0].axhline(1 / np.sqrt(12), ls="--", color=DARK, lw=1.0)
    ax[0].text(3200, 0.13, r"véletlen találgatás, $T_0/\sqrt{12}$", fontsize=NOTE)
    for a in ax:
        a.set_xscale("log"); a.set_xlabel("másolatok száma, $M$")
        a.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}".replace(",", " ")))
    ax[0].set_yscale("log"); ax[0].set_ylabel("időzítési hiba / $T_0$"); logcomma(ax[0])
    ax[0].set_title("(a) Hiba a periódusidőhöz viszonyítva")
    ax[1].set_ylabel(r"illesztett láthatóság, $V$"); ax[1].set_ylim(0, 1); ax[1].set_title("(b) Láthatóság")
    ax[1].legend(loc="center left", bbox_to_anchor=(0.02, 0.62)); comma(ax[1], "y")
    plt.tight_layout(); plt.savefig(OUT / "campaign_standards.png"); plt.close()


def fig_tracking():
    """fig:campaign_tracking (7.2.5) — követés 10 MHz-en és céziumórán (check_ch7_cs_tracking.csv)."""
    a =pd.read_csv(RAW / "campaign_tracking_10MHz.csv")
    c = pd.read_csv(RAW / "campaign_tracking_Cs133.csv")
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.7))
    t = a.t_s * 1e3
    ax[0].plot(t, a.qcs_disciplined_s * 1e9, color=BLUE, label="szabályozott óra eltolódása", **mark(BLUE))
    ax[0].plot(t, a.qcs_estimation_error_s * 1e9, color=GREEN, lw=1.0, label="egy epoch becslésének hibája")
    ax[0].axhline(0, color=GRAY, lw=0.8)
    ax[0].set_ylim(-6, 20)
    ax[0].set_xlabel("idő (ms)"); ax[0].set_ylabel("időhiba (ns)")
    ax[0].set_title(f"(a) 10 MHz: {int(a.locked.sum())}/{len(a)} epochban követve")
    ax[0].legend(loc="upper left", bbox_to_anchor=(0.06, 1.0)); comma(ax[0])
    # (b) Céziumóra céziumórára jellemző frekvenciaeltéréssel (check_numbers.py ch7cs):
    # a 10 MHz-es futással azonos seed és véletlen bolyongás (21, 2 ps/sqrt(s))
    cs = pd.read_csv(DATA / "check_ch7_cs_tracking.csv")
    c = cs[np.isclose(cs.jitter_rw_s_per_sqrt_s, 2e-12, rtol=1e-6, atol=0) & (cs.seed == 21)]
    tc = c.t_s * 1e3
    ax[1].plot(tc, c.qcs_disciplined_s * 1e12, color=BLUE, label="szabályozott óra eltolódása", **mark(BLUE))
    ax[1].plot(tc, c.qcs_estimation_error_s * 1e12, color=GREEN, lw=1.0, label="egy epoch becslésének hibája")
    ax[1].axhline(0, color=GRAY, lw=0.8)
    ax[1].set_ylim(-7, 13)
    ax[1].set_xlabel("idő (ms)"); ax[1].set_ylabel("időhiba (ps)")
    ax[1].set_title(f"(b) Cs-133: {int(c.locked.sum())}/{len(c)} epochban követve")
    ax[1].legend(loc="upper left", bbox_to_anchor=(0.06, 1.0)); comma(ax[1])
    plt.tight_layout(); plt.savefig(OUT / "campaign_tracking.png"); plt.close()


def fig_paper():
    """5.8, a program ellenőrzése — Oujaa Fig. 3 és Ahmad Fig. 2-3 reprodukciója."""
    f3 =pd.read_csv(RAW / "paper_oujaa_fig3.csv")
    f2 = pd.read_csv(RAW / "paper_ahmad_fig2.csv")
    g3 = pd.read_csv(RAW / "paper_ahmad_fig3.csv")
    fig = plt.figure(figsize=(FULL, 4.7))
    axd = fig.subplot_mosaic([["a", "b"], ["c", "c"]])
    ax = [axd["a"], axd["b"], axd["c"]]
    lab = {"pi/8": r"$|\phi|=\pi/8$", "pi/4": r"$|\phi|=\pi/4$", "pi/2": r"$|\phi|=\pi/2$", "pi": r"$|\phi|=\pi$"}
    cols = {"pi/8": BLUE, "pi/4": GREEN, "pi/2": PURPLE, "pi": ORANGE}
    for k in lab:
        q = f3[(f3.panel == "3a") & (f3.phi == k)]
        ax[0].plot(q.iteration, q.F, color=cols[k], label=lab[k], **mark(cols[k]))
        q = f3[(f3.panel == "3b") & (f3.phi == k)]
        if len(q):
            ax[1].plot(q.iteration, q.F, color=cols[k], label=lab[k], **mark(cols[k]))
    ax[0].set_title("(a) Bell-pár purifikáció (BBPSSW)"); ax[0].set_ylabel(r"$F_{\mathrm{singlet}}$")
    ax[1].set_title("(b) Desztilláció a 10 lépés utáni párokból"); ax[1].set_ylabel(r"$F_{\mathrm{super}}$")
    ax[0].set_xlabel("purifikációs lépés"); ax[1].set_xlabel("desztillációs lépés")
    for n, c in ((4, BLUE), (6, GREEN), (8, ORANGE)):
        q = f2[f2.panel == "2a"] if n == 4 else g3[(g3.panel == "3a") & (g3.N == n)]
        ax[2].plot(q.iteration, q.F, color=c, label=f"$N={n}$, ideális párok", **mark(c))
    for dlt, ls in ((0.1, "--"), (0.0, ":"), (-0.1, "-.")):
        q = g3[(g3.panel == "3b") & np.isclose(g3.delta, dlt)]
        ax[2].plot(q.iteration, q.F, ls, color=GRAY, lw=1.1)
    ax[2].text(3.08, 0.60, r"$N=6$, $\delta=+0{,}1$", color=GRAY, fontsize=NOTE)
    ax[2].text(8, 0.235, r"$N=6$, $\delta=0$", color=GRAY, fontsize=NOTE, ha="right")
    ax[2].text(8, 0.065, r"$N=6$, $\delta=-0{,}1$", color=GRAY, fontsize=NOTE, ha="right")
    ax[2].set_title("(c) Desztilláció több résztvevőre"); ax[2].set_xlabel("desztillációs lépés")
    ax[2].set_ylabel(r"$F_{\mathrm{super}}$")
    for a in ax:
        a.set_ylim(-0.02, 1.05); comma(a)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    ax[2].legend(loc="center right", bbox_to_anchor=(1.0, 0.55))
    plt.tight_layout(rect=(0, 0, 1, 0.95)); plt.savefig(OUT / "paper_reproduction.png"); plt.close()


CH6_FIGS = (fig_timing_error_scaling, fig_noise_breakdown, fig_distance_scaling, fig_network)
CH7_FIGS = (fig_comprehensive, fig_preskill, fig_memory, fig_distance, fig_standards, fig_tracking, fig_paper)


def figs():
    """Minden ábra újrarajzolása a CSV-kből a fejezetenkénti stílussal -> picture_script/figures."""
    OUT.mkdir(exist_ok=True)
    for group, rc in ((CH6_FIGS, CH6_RC), (CH7_FIGS, CH7_RC)):
        for f in group:
            with plt.rc_context(rc):
                f()
            print("kész:", f.__name__)


COMMANDS = {"runs": runs, "runs7": runs_comprehensive, "figs": figs}

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "figs"
    if what not in COMMANDS:
        raise SystemExit("használat: make_figures.py [runs|runs7|figs]")
    DATA.mkdir(exist_ok=True)
    COMMANDS[what]()
