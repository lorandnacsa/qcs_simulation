#!/usr/bin/env python3
"""A szakdolgozat azon számainak előállítása, amelyekhez a kísérleti szkriptek nem mentenek CSV-t.

    python qcs_simulation/picture_script/check_numbers.py ch6       # 6.2-6.4: több seedes ismétlések (~1 óra)
    python qcs_simulation/picture_script/check_numbers.py ch7prep   # 7.2: csak előkészítés (~2 perc)
    python qcs_simulation/picture_script/check_numbers.py ch7cs     # 7.2.5: céziumórás követés (~25 perc)
    python qcs_simulation/picture_script/check_numbers.py all

A futtatások ugyanazokat a függvényeket és seedeket használják, mint a kísérleti szkriptek és a
make_figures.py; az eredmény a picture_script/data/check_*.csv fájlokba kerül, a futás végén pedig
a szakdolgozatban idézett összesítések jelennek meg. A data/raw tartalma nem változik.

Kimenet (picture_script/data):
    check_ch6_readout_seeds.csv     6.2: láthatóság 20 seeden (kiolvasási hiba, kombinált)
    check_ch6_distance_seeds.csv    6.3: V(L) és fázishiba 12 seeden
    check_ch6_network_seeds.csv     6.4: óraeltolódás-hiba 12 seeden, ideális és realisztikus csatorna
    check_ch7_preskill_prep.csv     7.2.1: 12 sorsolás, a cikk eljárása és a közös célfidelity
    check_ch7_memory_paper.csv      7.2.2: memória a cikk eljárásával, multiplexálás nélkül
    check_ch7_standards_paper.csv   7.2.4: a 12-es sorsolás a cikk eljárásával
    check_ch7_resources.csv         7.2.3: nyers pár / purifikált pár, a desztilláció sikervalószínűsége
    check_ch7_cs_tracking.csv       7.2.5: követés céziumórán, 1e-12 drift, 3 jitter x 3 seed
"""

import contextlib
import inspect
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))

import make_figures as MF  # noqa: E402
import qcs_simulation.utils.config as C  # noqa: E402

DATA = HERE / "data"
SEEDS20 = [1234 + 101 * k for k in range(20)]
SEEDS12 = SEEDS20[:12]
PAPER = dict(bbpssw_rounds=10, bbpssw_target_fidelity=None, sector_angles=(0.0, np.pi))


@contextlib.contextmanager
def master_seed(seed):
    """A DEFAULT_CONFIG fő seedjének ideiglenes átállítása (a run_noise_study.py ebből származtatja a seedjeit)."""
    old = C.DEFAULT_CONFIG.seed
    object.__setattr__(C.DEFAULT_CONFIG, "seed", seed)
    try:
        yield
    finally:
        object.__setattr__(C.DEFAULT_CONFIG, "seed", old)


def save(rows, name):
    """A sorok mentése a picture_script/data/`name` CSV-be; a DataFrame-et adja vissza."""
    DATA.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(DATA / name, index=False)
    print(f"  -> {DATA / name}")
    return df


# --------------------------------------------------------------------------- 6. fejezet

def ch6_readout():
    """6.2: láthatóság 20 seeden a "readout" és az "all_1q" zajbeállítással (run_noise_study)."""
    import qcs_simulation.experiments.run_noise_study as NS
    rows = []
    for s in SEEDS20:
        with master_seed(s):
            NS._SWEEP_CACHE.clear()
            for lab in ("readout", "all_1q"):
                means, errs = NS.sweep_preset(lab, NS.NUM_SHOTS)
                for n in NS.RECEIVERS:
                    r = NS.fit_cosine(NS.TIMES, means[n], NS.OMEGA, NS.AMPLITUDES[n], sigma=np.maximum(errs[n], 1e-6))
                    rows.append({"seed": s, "scenario": lab, "node": n, "V": r["amplitude"] / NS.AMPLITUDES[n]})
        print(f"  6.2 seed {s} kész", flush=True)
    NS._SWEEP_CACHE.clear()
    d = save(rows, "check_ch6_readout_seeds.csv")
    for lab, q in d.groupby("scenario"):
        per_run = q.groupby("seed").V.mean()
        print(f"  6.2 {lab:8s}: V = {q.V.mean():.3f} ± {per_run.std(ddof=1):.3f} (a 3 vevő átlagának futásonkénti szórása)")


def ch6_distance():
    """6.3: a make_figures.run_fiber_distance 12 seeden, ideiglenes könyvtárba futtatva (V(L), fázis)."""
    rows = []
    for s in SEEDS12:
        with master_seed(s), tempfile.TemporaryDirectory() as tmp:
            old = MF.DATA
            MF.DATA = Path(tmp)
            try:
                MF.run_fiber_distance()
                d = pd.read_csv(Path(tmp) / "fiber_distance.csv")
            finally:
                MF.DATA = old
        for r in d.itertuples():
            rows.append({"seed": s, "L_km": r.L_km, "V": r.V, "phi": r.phi, "sigma_fit": r.sigma_fit, "M_tot": r.M_tot})
    d = save(rows, "check_ch6_distance_seeds.csv")
    for L, q in d.groupby("L_km"):
        print(f"  6.3 L={L:4.0f} km: V = {q.V.mean():.2f} ± {q.V.std(ddof=1):.2f}")


def ch6_network():
    """6.4: óraeltolódás-hiba / δt 12 seeden, ideális és realisztikus csatornával (make_figures.run_network)."""
    rows = []
    for noise in ("ideal", "realistic"):
        for s in SEEDS12:
            for r in MF.run_network(noise, seed=s, save=False):
                rows.append({"seed": s, **r, "err_over_dt": (r["theta_hat_s"] - r["theta_s"]) / r["dt_fit_s"]})
    d = save(rows, "check_ch6_network_seeds.csv")
    for (noise, n), q in d.groupby(["noise", "node"]):
        print(f"  6.4 {noise:9s} {n:8s}: RMS(hiba/δt) = {np.sqrt(np.mean(q.err_over_dt ** 2)):.2f}, "
              f"átlag = {q.err_over_dt.mean():+.2f} ± {q.err_over_dt.std(ddof=1) / np.sqrt(len(q)):.2f}")


# --------------------------------------------------------------------------- 7. fejezet

def ch7prep():
    """7.2.1-7.2.4: csak előkészítés (Preskill-sorsolások, memória, standardok, erőforrások)."""
    import qcs_simulation.experiments.run_realistic_network_campaign as K
    from qcs_simulation.core.preparation import prepare_supersinglet
    names = ["Alice"] + K.RECEIVERS

    rows = []
    for d in range(12):
        ph = K.random_phases(1000 + d)
        pp = prepare_supersinglet(K.BASE_LENGTHS, ph, K.prep_config(**PAPER))
        pt = prepare_supersinglet(K.BASE_LENGTHS, ph, K.prep_config())
        for (i, j), lp in pp.links.items():
            phi = (ph[names[i]] - ph[names[j]] + np.pi) % (2 * np.pi) - np.pi
            rows.append({"draw": d, "link": f"{names[i]}-{names[j]}", "phi_rad": phi,
                         "dist_from_half_pi": abs(abs(phi) - np.pi / 2),
                         "F_link_paper": lp.fidelity, "F_link_target": pt.links[(i, j)].fidelity,
                         "rounds_target": pt.links[(i, j)].rounds_used,
                         "F_super_paper": pp.fidelity, "F_super_target": pt.fidelity})
    d = save(rows, "check_ch7_preskill_prep.csv")
    per = d.groupby("draw").agg(Fp=("F_super_paper", "first"), Ft=("F_super_target", "first"), rmax=("rounds_target", "max"))
    print(f"  7.2.1 a cikk eljárása: {per.Fp.min():.2f}..{per.Fp.max():.2f}, átlag {per.Fp.mean():.2f}, "
          f"0,75 alatt: {sorted(per.Fp[per.Fp < 0.755].round(2))}")
    worst = d.loc[d.groupby("draw").F_link_paper.idxmin()].nsmallest(3, "F_link_paper")
    print(f"  7.2.1 legrosszabb linkek: távolság pi/2-től {worst.dist_from_half_pi.round(3).tolist()} rad, "
          f"fidelity {worst.F_link_paper.round(2).tolist()}")
    print(f"  7.2.1 közös célfidelity: {per.Ft.min():.3f}..{per.Ft.max():.3f}, átlag {per.Ft.mean():.3f}, "
          f"korreláció a leglassabb link lépésszámával: {np.corrcoef(per.Ft, per.rmax)[0, 1]:.2f}")

    rows = []
    for t2 in (0.01, 0.1, 1.0, 10.0):
        p = prepare_supersinglet(K.BASE_LENGTHS, K.random_phases(13),
                                 K.prep_config(**PAPER, t2=t2, t1=max(10 * t2, 1.0), memory_multiplexing=1))
        rows.append({"T2_s": t2, "multiplexing": 1, "F_super_paper": p.fidelity})
    d = save(rows, "check_ch7_memory_paper.csv")
    print(f"  7.2.2 a cikk eljárásával, multiplexálás nélkül: {d.F_super_paper.round(2).tolist()}")

    p = prepare_supersinglet(K.BASE_LENGTHS, K.random_phases(12), K.prep_config(**PAPER))
    save([{"phase_seed": 12, "F_super_paper": p.fidelity}], "check_ch7_standards_paper.csv")
    print(f"  7.2.4 a 12-es sorsolás a cikk eljárásával: {p.fidelity:.2f}")

    rows = []
    for L in (1, 5, 10, 20, 50, 100):
        p = prepare_supersinglet({r: float(L) for r in K.RECEIVERS}, K.random_phases(11), K.prep_config())
        row = {"L_km": L, "distill_iterations": p.distillation.best_iteration,
               "raw_pairs_per_supersinglet": p.raw_pairs_per_supersinglet}
        for (i, j), lp in p.links.items():
            row[f"raw_per_purified_{names[i]}-{names[j]}"] = lp.raw_pairs_per_output
        for k, ps in enumerate(p.distillation.p_success_history, 1):
            row[f"p_success_step{k}"] = ps
        rows.append(row)
    d = save(rows, "check_ch7_resources.csv")
    q = d[d.L_km <= 20]
    raw = q.filter(like="raw_per_purified").values
    used = [q[f"p_success_step{k}"] for k in (1, 2, 3)]
    print(f"  7.2.3 20 km-ig: nyers pár / purifikált pár {raw.min():.0f}..{raw.max():.0f}; "
          f"a desztilláció sikere lépésenként {min(u.min() for u in used):.3f}..{max(u.max() for u in used):.3f}; "
          f"három lépéshez {27 / (used[0] * used[1] * used[2]).max():.1e}..{27 / (used[0] * used[1] * used[2]).min():.1e} kiinduló másolat")


def ch7cs():
    """7.2.5: céziumórás követés 1e-12 drifttel, 3 random-walk jitter x 3 seed.

    A tracking_allan_study forrását módosított jitterrel futtatja (tracking_cs), a drift
    értékeket ideiglenesen átírja, majd visszaállítja.
    """
    import qcs_simulation.experiments.run_realistic_network_campaign as K
    src = inspect.getsource(K.tracking_allan_study)
    assert '"jitter_std": 2e-12' in src, "a tracking_allan_study megváltozott"
    src = src.replace('"jitter_std": 2e-12', '"jitter_std": JITTER_RW').replace("def tracking_allan_study(", "def tracking_cs(")
    ns = dict(vars(K))
    exec(src, ns)
    drift = dict(K.REALISTIC["drift_ppm"])
    K.REALISTIC["drift_ppm"] = {"Bob": 1.2e-6, "Charlie": -2.1e-6, "Dave": 0.7e-6}  # 1e-12 relatív eltérés
    rows = []
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for jit in (2e-12, 5e-12, 12e-12):
                for seed in (21, 22, 23):
                    ns["JITTER_RW"] = jit
                    res = ns["tracking_cs"](num_epochs=40, shots=1500, out_raw=Path(tmp), out_fig=Path(tmp),
                                            freq_hz=K.FREQ_CESIUM_133, label="cs", seed=seed)
                    rows += [{"jitter_rw_s_per_sqrt_s": jit, "seed": seed, **r} for r in res]
    finally:
        K.REALISTIC["drift_ppm"] = drift
    d = save(rows, "check_ch7_cs_tracking.csv")
    for jit, q in d.groupby("jitter_rw_s_per_sqrt_s"):
        settled = q[q.epoch >= 5]
        free = q.groupby("seed").free_running_s.agg(lambda x: abs(x.iloc[-1] - x.iloc[0]))
        print(f"  7.2.5 {jit*1e12:g} ps/sqrt(s): követve {int(q.locked.sum())}/{len(q)}, szabályozott RMS "
              f"{np.sqrt(np.mean(settled.qcs_disciplined_s ** 2))*1e12:.2f} ps (max {settled.qcs_disciplined_s.abs().max()*1e12:.2f}), "
              f"becslés RMS {np.sqrt(np.mean(q.qcs_estimation_error_s ** 2))*1e12:.2f} ps, "
              f"szabadon futó változás {free.min()*1e12:.1f}..{free.max()*1e12:.1f} ps, "
              f"frekvenciakorrekciók szórása {q.groupby('seed').steered_drift.apply(lambda x: np.diff(x).std()).mean():.1e}")


COMMANDS = {"ch6": (ch6_readout, ch6_distance, ch6_network), "ch7prep": (ch7prep,), "ch7cs": (ch7cs,)}
COMMANDS["all"] = COMMANDS["ch7prep"] + COMMANDS["ch7cs"] + COMMANDS["ch6"]

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what not in COMMANDS:
        raise SystemExit("használat: check_numbers.py [ch6|ch7prep|ch7cs|all]")
    for f in COMMANDS[what]:
        print(f"== {f.__name__}", flush=True)
        f()
