#!/usr/bin/env python3
"""run_preskill_benchmark.py — Monte-Carlo benchmark of the timing-error estimate, Eq. (9).

Oujaa et al. Eq. (9) (derived in their Appendix, Eqs. 77-90):

    ω·δt ≈ √( 1/(2M) + 4(1 − F_super) )

What is simulated
-----------------
For each fidelity F and number of copies M, `trials` independent timing estimates are made
at the sensitivity point ωt = π/2 and their RMS error (truth: zero offset) is reported with
its standard error.

Infidelity is modelled as in the paper's Eq. (77): a coherent residual phase
e^{-iεZ_1}|S> with F = cos²ε (the worst case for timing). The offset 2ε is *injected*, so
the floor 2ε ≈ 2√(1−F) is reproduced by construction; the benchmark checks the shot-noise
term and the crossover between the two regimes.

The estimator
-------------
Each copy yields the receiver-averaged normalised outcome (1/3) Σ_n x_n / A_n. This average
is a construct of this project (the paper normalises each party's own signal by A_n and
never averages over receivers). Its shot noise is larger than the 1/(2M) term of Eq. (9),
so in the shot-noise regime the simulated points lie above the paper's curve; only the
paper's Eq. (9) is drawn for comparison.

Points where more than 1 % of the estimates saturate (|f̄| > 1, arcsin clipped) are drawn
hollow: there the estimator is non-linear and neither curve applies.

Outputs: data/raw/qcs_preskill_scaling.csv, data/figures/qcs_preskill_error_scaling.png

Usage:
    python qcs_simulation/experiments/run_preskill_benchmark.py
    python qcs_simulation/experiments/run_preskill_benchmark.py --trials 100 --shot-budget 300000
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

from qcs_simulation.utils.config import DEFAULT_CONFIG
from qcs_simulation.utils.io import save_raw_rows
from qcs_simulation.core.analysis import (
    preskill_error_bound,
    simulate_eq9_timing_error,
)

# ω⁻¹ for Cs-133 (Oujaa et al., p. 4), to quote the dimensionless error in picoseconds
CS_INV_OMEGA_PS = 17.3

FIDELITIES = [0.9, 0.99, 0.999, 1.0]  # top-to-bottom order of the curves in the figure
SHOT_COUNTS = [10, 30, 100, 300, 1000, 3000, 10000, 50000]
MIN_TRIALS = 30
CLIP_LIMIT = 0.01  # share of saturated estimates above which a point is flagged

COLORS = {1.0: "black", 0.999: "tab:green", 0.99: "tab:blue", 0.9: "tab:red"}


def trials_for(m: int, max_trials: int, shot_budget: int) -> int:
    """Trials for a point: as many as the shot budget allows, between MIN_TRIALS and max_trials."""
    return int(np.clip(shot_budget // m, min(MIN_TRIALS, max_trials), max_trials))


def run_scaling(max_trials: int, shot_budget: int) -> list[dict]:
    """Sweep fidelity × M and return one row per point."""
    print(f"\n{'=' * 104}")
    print("TIMING-ERROR SCALING   paper Eq. 9: ω·δt ≈ √(1/2M + 4(1−F))   [ω·δt in rad]")
    print(f"{'=' * 104}")
    rows = []
    for F in FIDELITIES:
        eps = float(np.arccos(np.sqrt(F)))
        print(f"\n  F = {F}  (injected 2ε = {2 * eps:.4f} rad)")
        print(f"  {'M':>6s} {'trials':>6s}  {'sim':>8s} {'± err':>7s}  {'Eq. 9':>8s}  "
              f"{'bias':>8s} {'std':>7s}  {'clipped':>7s}  {'δt(Cs)':>9s}")
        print("  " + "-" * 92)
        for j, M in enumerate(SHOT_COUNTS):
            n_trials = trials_for(M, max_trials, shot_budget)
            seed = DEFAULT_CONFIG.aer_seed(32, 0, j, int(round(F * 1e4)))
            mc = simulate_eq9_timing_error(F, M, n_trials, seed=seed, model="worst_case")
            row = {
                "fidelity": F, "epsilon_rad": eps, "M": M, "trials": n_trials,
                "omega_dt_sim": mc["rms"], "omega_dt_sim_err": mc["rms_err"],
                "bias_rad": mc["bias"], "std_rad": mc["std"], "clip_fraction": mc["clip_fraction"],
                "eq9_paper": preskill_error_bound(M, F, 1.0),
            }
            rows.append(row)
            flag = "*" if mc["clip_fraction"] > CLIP_LIMIT else " "
            print(f"  {M:>6d} {n_trials:>6d}  {mc['rms']:>8.4f} {mc['rms_err']:>7.4f}  {row['eq9_paper']:>8.4f} "
                  f"{mc['bias']:>+8.4f} {mc['std']:>7.4f}  "
                  f"{mc['clip_fraction'] * 100:>5.1f}%{flag}  {mc['rms'] * CS_INV_OMEGA_PS:>6.2f} ps")
    print(f"\n  * more than {CLIP_LIMIT:.0%} of the estimates saturate (|f̄| > 1): outside the linear error model")
    return rows


def plot_scaling(rows: list[dict], out_dir: Path) -> Path:
    """Timing error vs M: simulation (with standard errors) against the paper's Eq. (9)."""
    m_dense = np.logspace(np.log10(min(SHOT_COUNTS)) - 0.15, np.log10(max(SHOT_COUNTS)) + 0.15, 300)
    fig, ax = plt.subplots(figsize=(12.5, 6.5))

    for F in FIDELITIES:
        c = COLORS[F]
        ax.plot(m_dense, np.sqrt(1.0 / (2 * m_dense) + 4 * (1 - F)), "-", color=c, linewidth=1.6)

    for F in FIDELITIES:
        sel = [r for r in rows if r["fidelity"] == F]
        c = COLORS[F]
        for linear in (True, False):
            pts = [r for r in sel if (r["clip_fraction"] <= CLIP_LIMIT) == linear]
            if not pts:
                continue
            ax.errorbar([r["M"] for r in pts], [r["omega_dt_sim"] for r in pts],
                        yerr=[r["omega_dt_sim_err"] for r in pts], fmt="o", color=c, markersize=6,
                        markerfacecolor=c if linear else "none", capsize=3, linestyle="none",
                        label=f"simulation, F = {F}" if linear else None)

    handles, labels = ax.get_legend_handles_labels()
    extra = [
        plt.Line2D([], [], color="gray", linestyle="-", linewidth=1.6, label=r"Eq. 9: $\sqrt{1/2M + 4(1-F)}$"),
        plt.Line2D([], [], color="gray", marker="o", markerfacecolor="none", linestyle="none",
                   label=f"hollow: >{CLIP_LIMIT:.0%} of estimates saturated"),
    ]
    ax.legend(handles=handles + extra, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Copies $M$ per estimate")
    ax.set_ylabel(r"RMS timing error $\omega\,\delta t$ (rad)")
    ax.set_title("Eq. (9) benchmark: receiver-averaged estimator at $\\omega t = \\pi/2$\n"
                 "lines: paper Eq. (9), per fidelity; markers: simulation")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    fig_path = out_dir / "qcs_preskill_error_scaling.png"
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    return fig_path


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    p = argparse.ArgumentParser(description="Monte-Carlo benchmark of the timing-error estimate (Oujaa et al. Eq. 9)")
    p.add_argument("--trials", type=int, default=300,
                   help="Maximum independent estimates per point (default: %(default)s)")
    p.add_argument("--shot-budget", type=int, default=1_000_000,
                   help="Simulated copies per point; large M gets fewer trials, never below "
                        f"{MIN_TRIALS} (default: %(default)s)")
    args = p.parse_args()
    if args.trials < 2:
        p.error("--trials must be at least 2 (an RMS needs a spread)")
    return args


def main() -> None:
    """Run the sweep, write the CSV and the figure."""
    args = parse_args()
    cfg = DEFAULT_CONFIG
    cfg.ensure_directories()

    rows = run_scaling(args.trials, args.shot_budget)

    csv_path = cfg.data_raw_dir / "qcs_preskill_scaling.csv"
    save_raw_rows(csv_path, rows)
    print(f"\nSaved → {csv_path}")
    print(f"Saved → {plot_scaling(rows, cfg.data_figures_dir)}")


if __name__ == "__main__":
    main()
