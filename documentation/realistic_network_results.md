---
title: Realistic-Network Test of Oujaa et al.
tags: [results, paper/oujaa-2025, campaign]
created: 2026-11-10
status: complete
type: report
---

# Testing the paper on a realistic network

**Question.** Do the claims of Oujaa et al. (arXiv:2510.16895) survive realistic conditions? Those conditions are fibre loss and noise, independent laboratory phase conventions, finite memories, drifting and jittery clocks, classical latency, and imperfect gates and detectors. The claims are a multiparty QCS protocol, phase-convention independence via purification, and the Eq. (9) timing error.

**How.** The pipeline below is run end to end and compared against ground truth. Ground truth is each clock's offset at the moment it measures.

fibre links → BBPSSW in local frames to a common target fidelity (0.99, ≤ 30 rounds, stop at the memory-limited peak) + sector check (rotations 0, π as in the paper; ±π/2 as a project extension) → Ahmad twirl → supersinglet distillation (Ahmad et al., arXiv:2509.20962) with memory decoherence → SeQUeNCe QCS rounds (memory and readout noise on every party, including Alice) → single-node cosine fits

The 2π branch of each fit is chosen with a coarse prior (true offset rounded to a quarter period, standing in for classical pre-synchronisation); the 2π ambiguity itself is quantified separately in §2.5.

Reproduce:
```bash
python qcs_simulation/experiments/validate_against_paper.py
python qcs_simulation/experiments/run_realistic_network_campaign.py --study all
```
Data: `data/raw/paper_validation.csv` and `data/raw/campaign_*.csv`. Figures: `data/figures/paper_validation_summary.png` and `data/figures/campaign_*.png`.

Realistic defaults:
- **Network:** star with Alice at the hub; Bob 10 km, Charlie 20 km, Dave 15 km.
- **Fibre:** SMF-28, 0.2 dB/km, 2.042×10⁸ m/s, actively stabilised (`LINK_PRESETS["stabilized"]`).
- **Pair source:** 1 MHz per link.
- **Detection:** 90% detectors, 1×10⁻⁵ dark counts, 80% transduction.
- **Memory:** T₁ = 10 s, T₂ = 1 s; 10⁶-fold source/memory multiplexing.
- **Gate errors:** 0.1% for local CNOTs and single-qubit gates.
- **Readout errors:** 1% and 2%.
- **Clocks:** drift of 1.2, −2.1 and 0.7 ppm; trigger jitter of 100 fs.
- **Coarse classical prior:** 1 ns (TWSTFT-class).

---

## 1. Validation against the paper (idealised checks)

| ID | Claim | Result |
|---|---|---|
| V1 | Eq. (2)/(7): the supersinglet is a total-spin singlet, N = 4…10 | PASS (residual 3×10⁻¹⁶) |
| V2 | Eq. (6)/(8): A_n = 1/3 and −(N+4)/3N, with ΣA_n = −1 | PASS (exact to 10⁻¹⁵; Aer within 2.1σ) |
| V3 | Eq. (5)/(39): local cosine signal and unified signal f̄ | PASS |
| V4 | D9: F = cos²ε gives a 2ε phase shift | PASS (error < 0.005 rad) |
| V5a | Eq. (9) fidelity floor 2√(1−F)/ω | PASS (ratio 1.02) |
| **V5b** | **Eq. (9) shot-noise term 1/√(2M)** | **DEVIATION:** the Eq. (39) estimator has per-copy variance **3**, not 1/2, so its error is **√6 ≈ 2.45×** larger. Optimal covariance weighting brings this to √2× |
| V5c | Eq. (9) floor is a worst case | PASS: incoherent infidelity produces no bias (sim/Eq. 9 = 0.09) |
| V6 | ~10 ps at Cs-133 with M≈10, F≈0.99 | PASS: 11.9 ps simulated (Eq. 9 gives 5.2 ps; the gap is the V5b factor) |
| V7 | Independent frames bias each receiver; purification removes the bias | PASS (bias = φ_n/ω unpurified; ≈ 0 purified) |
| V8 | BBPSSW works for \|φ\| < π/2, and the sector check fixes the rest; Ahmad Fig. 2a/b | PASS (F₅ = 0.995; with ε = 0.1 the noisy peak is 0.902 at iteration 4, then it decays) |
| V9 | The signal does not vanish with N | PASS: \|A_II\| − 1/3 = 4/(3N) exactly |

**What V5b means.** The receivers' outcomes are positively correlated, and dividing by \|A_n\| ≤ 2/3 amplifies the noise. Together these give Var(f̄) = (1/9) Σ_ij ⟨X_iX_j⟩/(A_iA_j) = 3 per copy at ωt = π/2. The corrected estimate is ωδt ≈ √(3/M + 4(1−F)), implemented as `core.analysis.corrected_timing_error`.

## 2. Realistic-network findings

### 2.1 Preskill phase problem: the paper's central claim holds
Twelve random draws of the laboratory phase conventions, on the 10/20/15 km network at Cs-133 (`campaign_preskill.png`):

| | Mean \|timing bias\| per draw |
|---|---|
| Unpurified (no shared phase reference) | **14.2 – 39.2 ps** (= \|φ_n\|/ω, up to half a Cs period) |
| Purified in local frames | **0.21 – 0.65 ps** (statistical) |

Purification in the local frames removes the systematic offset for any phase conventions, as claimed.

**Fidelity vs phase.** With the paper's fixed 10 BBPSSW rounds and its (0, π) sector check, F_super varied from 0.59 to 0.92 across these draws (earlier campaign run). BBPSSW stalls when a link's frame phase is near ±π/2: the twirled fidelity cos²(φ/2) is then ≈ 1/2 for both 0 and π, and ⟨ZZ⟩ cannot tell a stalled link from a purified one. Unequal links also break the supersinglet symmetry the distillation relies on (Ahmad Eqs. 18–19). Purifying every link to a common target, and trying ±π/2 when neither 0 nor π converges, removes the phase dependence: F_super = **0.835–0.928** over the 12 draws, with all links at F ≈ 0.99.

### 2.2 Achievable supersinglet fidelity: the paper's illustrative F = 0.99 is not reached
On the memory/multiplexing study (`campaign_memory.png`) at 10/20/15 km:
- **Ceiling:** with perfect memory, F_super ≈ **0.93–0.94**, set by 0.1% local gate errors and the stabilised links.
- **No multiplexing:** memories decohere during the ~100 s it takes BBPSSW to produce a purified pair. F_super = 0.05 at T₂ = 0.01 s, 0.12 at T₂ = 0.1 s, 0.62 at T₂ = 1 s.
- **Realistic regime (10⁴–10⁶ multiplexing, T₂ ≥ 1 s):** F_super = 0.90–0.94.
- **Distance (`campaign_distance.png`):** F_super = 0.932 at 1 km, 0.910 at 20 km, 0.896 at 50 km, 0.821 at 100 km.

### 2.3 Resource cost dominates
- **Raw Bell pairs per supersinglet:** ~10⁹, from about 10³ per BBPSSW output times about 10⁶ initial copies for 3 distillation steps, since distillation succeeds only 3–6% of the time.
- **Throughput:** 0.01–1.2 s per supersinglet even with 10⁶-fold multiplexing.
- **Wall-clock for M = 64,000 copies:** 8 min at 1 km, 2.5 h at 10 km, 11.5 h at 20 km, 10 h at 100 km (fewer distillation steps are worth doing at long distance, so the cost does not grow monotonically).
- **Raw pairs per estimate:** ~10¹³–10¹⁴.

Constant signal amplitude with N (V9) therefore does **not** mean constant cost. Knowledge-base question Q11 is the right figure of merit.

### 2.4 Timing error: much better than Eq. (9) predicts, because realistic infidelity is incoherent
At Cs-133 with M = 64,000 copies per fit, the rms error of the single-node fits (3 receivers × 4 seeds = 12 fits per distance) is **0.17–0.27 ps** (± ~0.05 ps) at every distance from 1 to 100 km. Eq. (9) predicts 9–15 ps.

Eq. (9) treats 1 − F as a coherent phase error (worst case). The realistic infidelity from depolarising, dephasing and distillation residue lowers the visibility (0.66–0.87) but does not shift the phase. The error is therefore statistical. The right reference is the shot noise of the estimator actually used — a cosine fit of one receiver's signal, σ_φ ≈ √(2/((V A_n)² M)) (`single_node_phase_error`), i.e. **0.25 ps at 1–20 km, 0.29 ps at 50 km, 0.46 ps at 100 km** — and the simulated errors agree with it (and with the fits' own 1σ, 0.23–0.38 ps) within the scatter of 12 fits. (An earlier version of this page quoted √(3/M)/ω ≈ 0.12 ps, which belongs to the receiver-averaged estimator, not the single-node fits used here.) Eq. (9)'s floor is a safe upper bound; it does not predict the error.

### 2.5 Clock standard: there is a 2π ambiguity, and a jitter requirement (`campaign_standards.png`)
QCS measures the offset **modulo one clock period**.

| Standard | Period | P(1 ns classical prior resolves the period) | Trigger-jitter requirement |
|---|---|---|---|
| 10 MHz | 100 ns | 1.00 | none (timing error 0.18–0.50 ns, visibility 0.87) |
| Cs-133 | 108.8 ps | **0.043** | 100 fs is fine (error 0.12–0.39 ps, visibility 0.86) |
| Sr-87 | 2.33 fs | **0** | **≲ 100 as** (vis 0.87, error 15 as). At 1 fs the signal is lost |

- **Cs:** the paper's ps-level Cs result needs a coarse synchronisation better than ±54 ps, which TWSTFT (~1 ns) does not give. A frequency ladder or an intermediate standard is needed.
- **Sr:** optical-clock QCS needs sub-100 as control of the measurement instant.

### 2.6 Continuous tracking (`campaign_tracking_allan_*.png`)
Persistent SeQUeNCe timeline, epochs every 5 ms, random-walk jitter, ppm drift:
Bob's oscillator is now actually **steered** each epoch by the QCS estimate (phase gain 1, frequency gain 0.5); the free-running series is reconstructed from the applied corrections. (Earlier versions labelled the per-epoch estimation residual "QCS-disciplined" without applying any correction.) The "classical 1 ns" curve is synthetic white noise, not a simulated TWSTFT link.
- **10 MHz:** lock is held (40/40 epochs). The loop learns the 1.2 ppm drift (residual ≲ 0.2 ppm) and holds the time error at **1.2 ns rms** (after 5 settling epochs), against 7 → 241 ns for the free-running clock. The per-epoch estimation error is 0.79 ns rms (15,000 copies per epoch at 10 MHz), so the steered clock's short-term stability (ADEV ~10⁻⁷ at 5 ms) is *worse* than the free-running oscillator's random-walk jitter alone (~10⁻¹¹): with this shot budget QCS fixes the time offset, not the short-term frequency stability, and is at the ~1 ns TWSTFT level. Lower loop gains or more copies per epoch would trade bandwidth for noise.
- **Cs-133:** lock is never obtained. Each epoch's 10 rounds span 2.25 ms, during which 1.2 ppm drift moves the offset by ~2.7 ns ≈ 25 periods, so even the first scan is incoherent; between epochs the drift adds 6 ns ≫ T/2 = 54 ps. Tracking at Cs needs a pre-disciplined oscillator (\|drift\| ≲ 0.01 ppm at τ₀ = 5 ms) or far shorter scans.

## 3. Verdict

| Paper claim | Under realistic conditions |
|---|---|
| Local cosine signal with amplitudes A_n; signal does not vanish with N | **Holds** (exact) |
| Purification in local frames resolves the Preskill phase problem | **Holds.** Bias drops from 14–39 ps to < 1 ps. With the paper's fixed 10 rounds and (0, π) check F_super depends on the phases (stalls near π/2); purifying all links to a common target with an extra ±π/2 sector rotation removes this (F_super 0.84–0.93) |
| ~10 ps timing at Cs with M≈10, F≈0.99 | **Holds numerically (11.9 ps)**, but the shot-noise term of Eq. (9) is 2.45× optimistic; F = 0.99 was not reached here (≤ 0.94) |
| Eq. (9) as the error model | Floor term exact for coherent phase error; **pessimistic** for realistic incoherent noise; shot term **optimistic** |
| Offline preparation is practical | **Main obstacle.** ~10⁹ raw pairs per supersinglet; needs ≥ 10⁴ multiplexing and T₂ ≳ 1 s |
| Usable for clock networks at Cs/optical frequencies | Needs extra infrastructure not in the paper: a coarse sync better than T/2, sub-period trigger jitter, and drift × epoch < T/2 |

## 4. Model limitations
- The campaign network is N = 4. Distillation itself is exact for any even N (full density matrices up to N = 6; Appendix E spin-zero truncation up to N = 8, used for Ahmad Fig. 3 in `reproduce_paper_figures.py`), but the realistic network pipeline has only been run at N = 4.
- Memory waits during preparation use a mean-wait approximation.
- Multiplexing is an idealised parallelisation factor.
- The local spin measurement (Schur transform) is modelled as ideal plus a depolarising error.
- Link noise presets are representative, not fitted to a specific testbed.
- In the tracking study the classical TWSTFT comparator is synthetic 1 ns white noise (not simulated).
- The purification stopping rule uses the exact link fidelity; a laboratory would estimate it from sacrificed pairs.
