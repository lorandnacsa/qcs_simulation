---
title: Experiments & Benchmarks Documentation
aliases:
  - Experiments Runner
  - Simulation Benchmarks
  - qcs_simulation.experiments
tags:
  - experiment
  - experiment/benchmark
  - scaling
  - noise
created: 2026-10-31
status: complete
type: experiment
---

> [!abstract] Navigation & Context
> 🏠 **[[README|Knowledge Vault Home]]** | 🧭 **Canvas:** [[qcs_architecture.canvas|Interactive Architecture Map]]  
> ⬅️ **Previous:** [[utils|Utilities Package]] | ➡️ **Next:** [[data_and_figures|Data & Figures Catalog]]  
> **Related:** [[paper_mapping|Theoretical Foundations]] | [[core|Core Quantum Package]]

# Experiments & Benchmarks Documentation (`qcs_simulation.experiments`)

The `experiments` package contains the high-level executable scripts that simulate the full protocol, reproduce the analytical bounds from Oujaa et al. (2025), and benchmark performance against realistic noise channels.

---

## 1. `run_comprehensive_qcs_experiment.py` — Unified End-to-End Simulation

### Theoretical Purpose
End-to-end run of Oujaa et al. Fig. 1, Steps 1–8, on a 4-node star network:
1. **Resource** (`--resource prepared`, default): fibre links with independent, unknown lab phase conventions → BBPSSW in the local frames to a common target fidelity + sector check → Ahmad twirl + supersinglet distillation with memory decoherence. No shared phase reference is assumed. `--resource direct` ships $|S_4\rangle$ in one shared convention (phase-assumption-*dependent*) and injects the worst-case residual phase $\epsilon=\arccos\sqrt{F}$ on Alice's qubit (`--fidelity`).
2. **SeQUeNCe network**: fibre flight and classical latency, quantum memories, local clocks with offset, ppm drift and jitter.
3. **Device noise**: memory dwell on every party including Alice, gate depolarisation (0.1 %), readout error (1 %/2 %, Alice's readout error flips the broadcast feed-forward bit), detector efficiency, dark counts; fibre preset `--link` (default `stabilized`).
4. **Analysis** (uses no knowledge of the residual phase):
   - **Offsets vs Alice**: each receiver fits $\langle X_n\rangle = V A_n\cos(\omega(t-\theta_n)-2\epsilon)$. The estimate is $\theta_n + 2\epsilon/\omega$ + noise; the residual-phase term is reported as an error-budget item ($\pm 2\epsilon_{wc}/\omega$ from $F_{\text{super}}$), **never subtracted** (its value is unknown in a real network).
   - **Relative offsets** between receivers: a residual phase on Alice's side is common-mode and cancels; independent per-lab phases would not (V7).
   - **Normalised signals**: each receiver's $\langle X_n\rangle/A_n$ is compared with its own $\cos(\omega(t-\theta_n)-2\epsilon)$. Receivers are not averaged, because their clock offsets differ.
   - The $2\pi$ branch is selected by a coarse prior (true offset rounded to a quarter period, standing in for classical pre-synchronisation).

> [!example] CLI Execution
> ```bash
> # 1. Default: Primary Cesium-133 Atomic Standard (9.192 GHz, period 108.78 ps)
> python /workspace/qcs_simulation/experiments/run_comprehensive_qcs_experiment.py
>
> # 2. Shared-convention resource with the worst-case residual phase of F_super = 0.99
> python /workspace/qcs_simulation/experiments/run_comprehensive_qcs_experiment.py --resource direct --fidelity 0.99
> ```

### Generated Artifacts
- **Raw Telemetry**: `data/raw/qcs_comprehensive_experiment.csv`
- **Output Plots**:
  ![[qcs_comprehensive_experiment.png|750]]
  *Figure 1: Comprehensive QCS experiment (Cs-133, prepared resource). (a) Receiver signals with ideal ($V=1$) curves at the true offsets. (b) Each receiver's normalised signal against its own $\cos(\omega(t-\theta_n)-2\epsilon)$. (c) Receiver–receiver offset errors with fit $\pm1\sigma$.*

  ![[qcs_all_clocks_comparison.png|750]]
  *Figure 2: True vs estimated offsets relative to Alice, errors with the worst-case residual-phase band, and the pairwise error matrix.*

---

## 2. `run_preskill_benchmark.py` — Eq. (9) Timing-Error Benchmark

### Purpose
Monte-Carlo benchmark of the timing-error estimate of Oujaa et al. Eq. (9):

$$
\omega \delta t \approx \sqrt{\frac{1}{2M} + 4(1 - F_{\text{super}})}
$$

For $F_{\text{super}} \in \{1.0, 0.999, 0.99, 0.90\}$ and $M \in [10, 5\times10^4]$ copies it makes up to 300 independent timing estimates per point at the sensitivity point $\omega t = \pi/2$ and reports their RMS error with a standard error.

> [!warning] What this does and does not test
> - **Coherent worst case** ($e^{-i\epsilon Z_1}|S\rangle$, $F=\cos^2\epsilon$, paper Eq. 77): the offset $2\epsilon$ is *injected*, so the floor $2\sqrt{1-F}$ is reproduced by construction. This series tests the shot-noise term and the crossover, not the floor.
> - **Estimator**: the receiver-averaged signal $\bar f = \frac{1}{N-1}\sum_n x_n/A_n$ is a construct of this project; the paper normalises each party's own signal. Its shot noise is larger than the $1/(2M)$ term of Eq. (9), so in the shot-noise regime the simulated points lie above the paper's curve.
> - Points where more than 1 % of the estimates saturate ($|\bar f|>1$) are drawn hollow; the linear error model does not apply there.
> - The script does not model independent laboratory phase conventions or purification. For that, see `run_realistic_network_campaign.py --study preskill`.

> [!example] CLI Execution
> ```bash
> python qcs_simulation/experiments/run_preskill_benchmark.py                       # full run, several minutes
> python qcs_simulation/experiments/run_preskill_benchmark.py --trials 100 --shot-budget 300000
> ```

### Generated Artifacts
- **Raw data**: `data/raw/qcs_preskill_scaling.csv` with columns `fidelity, epsilon_rad, M, trials, omega_dt_sim, omega_dt_sim_err, bias_rad, std_rad, clip_fraction, eq9_paper` (its own schema, not `STANDARD_COLUMNS`).
- **Output Plot**:
  ![[qcs_preskill_error_scaling.png|650]]
  *Figure 3: RMS timing error $\omega\delta t$ vs copies $M$. Lines: paper Eq. (9); circles: simulation (hollow where more than 1 % of the estimates saturate).*

---

## 3. `run_network_sim.py` — Discrete-Event Network Simulation

### Theoretical Purpose
Simulates the discrete-event SeQUeNCe network in isolation under realistic physical delays to verify clock skew recovery in both physical ($10\text{ MHz}$) and normalized ($\omega=1$) regimes.

> [!warning] Phase-assumption-dependent resource
> This script uses the `direct` resource: $|S_4\rangle$ distributed from Alice in one shared phase convention, without purification. It tests the network/clock/noise mechanics, not the paper's phase-assumption-free protocol (see `run_comprehensive_qcs_experiment.py` and the campaign). `--study tracking` requires `--mode physical`; it runs the campaign's tracking study with this run's frequency, memory times and link lengths.

> [!example] CLI Execution
> ```bash
> # Physical mode (10 MHz RF standard, period 100 ns)
> python /workspace/qcs_simulation/experiments/run_network_sim.py --mode physical --shots 4096 --noise realistic
> ```

### Generated Artifacts
- **Raw Telemetry**: `data/raw/qcs_network_physical.csv`
- **Output Plots**:
  ![[qcs_network_physical_oscillations.png|700]]
  *Figure 5: Physical mode oscillations across Bob, Charlie, and Dave with non-linear cosine fits extracting clock skews to sub-50 picosecond accuracy.*

---

## 4. `run_noise_study.py` — Hardware Noise Characterization

### Theoretical Purpose
Ablation study evaluating the protocol's sensitivity to isolated hardware error mechanisms using Qiskit Aer.

| Preset | Depolarizing | Thermal Relaxation | Readout Error | CX Error | Focus |
|:---|:---:|:---:|:---:|:---:|:---|
| `ideal` | Off | Off | Off | Off | Theoretical lossless baseline |
| `shots_only` | Off | Off | Off | Off | Pure shot-noise statistics |
| `depolarizing` | On ($10^{-3}$) | Off | Off | Off | Single-qubit decoherence |
| `thermal` | Off | On ($T_1=100\,\mu\text{s}, T_2=80\,\mu\text{s}$) | Off | Off | Memory dephasing |
| `readout` | Off | Off | On ($1\%, 2\%$) | Off | Asymmetric bit-flip confusion |
| `all_1q` | On | On | On | Off | Combined single-qubit errors |
| `full_device` | On | On | On | On ($10^{-2}$) | Full hardware noise budget |

> [!example] CLI Execution
> ```bash
> python /workspace/qcs_simulation/experiments/run_noise_study.py --shots 10000
> ```

### Generated Artifacts
- **Raw Telemetry**: `data/raw/qcs_noise_study.csv`
- **Output Plots**:
  ![[qcs_noise_breakdown.png|750]]
  *Figure 6: Dynamics and residuals across all 7 hardware noise configurations.*

  ![[qcs_fit_metrics.png|700]]
  *Figure 7: Fitted oscillation amplitude retention, phase stability, and RMSE across noise models.*

---

## v0.2 — validation and realistic-network campaign

### validate_against_paper.py
```bash
python qcs_simulation/experiments/validate_against_paper.py [--quick]
```
Checks V1–V9 against Oujaa et al. and Ahmad et al. and writes `data/raw/paper_validation.csv` and `data/figures/paper_validation_summary.png`. Statuses: **PASS**, **FAIL**, or **DEVIATION** (paper claim not reproduced, with an explanation). Exit code is non-zero only on FAIL.

### run_realistic_network_campaign.py
```bash
python qcs_simulation/experiments/run_realistic_network_campaign.py --study {memory,distance,preskill,standards,tracking,all} [--quick]
```
The full pipeline: fibre links with independent lab phases → BBPSSW to a common target fidelity (0.99, ≤30 rounds, stop at the memory-limited peak) + sector check with rotations $0,\pi$ (paper) and $\pm\pi/2$ (extension) → Ahmad twirl → supersinglet distillation with memory decoherence → SeQUeNCe QCS rounds (clocks, latency, loss, dark counts, gate/readout errors) → timing error against ground truth. The realistic defaults are in the `REALISTIC` dict at the top of the script. Outputs are `data/raw/campaign_*.csv` and `data/figures/campaign_*.png`. Results and their interpretation: [[realistic_network_results]].

### Changes to the existing scripts
- All CSVs are reset at start (one run per file), and all random streams are seeded.
- Network experiments use the clock offset **at the measurement instant** as ground truth.
- `run_network_sim.py --study tracking` delegates to the campaign's persistent-timeline tracking study, passing its own physical config. In the tracking study Bob's oscillator is steered each epoch by the QCS estimate (phase + frequency loop); the free-running series is reconstructed from the applied corrections. The "classical 1 ns" curve is synthetic white noise, not a simulated TWSTFT link.
- The distance study repeats every length over several seeds and compares the rms error of the single-node fits with the single-node shot-noise expectation (`single_node_phase_error`).
- `run_noise_study.py` distance study uses explicit channels and per-shot heralding (the old `id`-gate NoiseModel no longer acts on the circuit).
- `run_preskill_benchmark.py` uses `core.analysis.simulate_eq9_timing_error`: one seeded Aer run per point, split into trials. It plots the paper's Eq. (9) per fidelity and no longer contains the phase-dynamics study (the 2ε shift is covered by unit test T4 and validation check V4).

### reproduce_paper_figures.py
```bash
python qcs_simulation/experiments/reproduce_paper_figures.py
```
Reproduces Oujaa Fig. 3a/3b (BBPSSW with the Preskill phase, then distillation), Fig. 5 (dephasing, $A_n(p)=(1-2p)^2A_n$), Eq. 65 (homogeneous singlet, $-1/(N-1)$), and Ahmad Fig. 2a–d (N = 4: ideal, Werner $\epsilon=0.1$, threshold $\delta$, modified GHZ with twirl) and Fig. 3a–c (N = 6 via the Appendix E spin-zero truncation, checked against the full map; N = 8 as an extension). Every panel prints a PASS/FAIL check of the paper's statement; outputs `data/raw/paper_*.csv`, `data/figures/paper_*.png`.
