---
title: Quantum Clock Synchronization (QCS) Simulation — Knowledge Vault
aliases:
  - Vault Home
  - QCS Documentation
  - QCS Knowledge Base
  - Singlet QCS Map of Content
tags:
  - moc
  - quantum/qcs
  - quantum/singlet
  - metrology
  - simulation
created: 2026-10-31
status: complete
type: moc
---

> [!abstract] Obsidian Knowledge Vault Overview
> Welcome to the Obsidian knowledge vault for the **Singlet-Based Quantum Clock Synchronization (QCS)** simulation codebase (`/workspace/qcs_simulation`).
>
> 🧭 **Interactive Canvas:** Open **[[qcs_architecture.canvas|System Architecture Canvas]]** for a spatial visual map of the entire system!  
> 📄 **Source Paper:** Read **[[PhaseAssumptionFree.pdf|PhaseAssumptionFree.pdf]]** (*Oujaa et al., arXiv:2510.16895, 2025*).

# Quantum Clock Synchronization (QCS) Simulation

This codebase simulates and benchmarks the multiparty quantum clock synchronization protocol introduced in:
> **"Phase assumption-free multiparty quantum clock synchronization"**  
> *Hatim A. Oujaa, Qiao Liu, Ebubechukwu O. Ilo-Okeke, Valentin Ivannikov, Jonathan P. Dowling, and Tim Byrnes*  
> arXiv:2510.16895 (2025).

---

## 1. Vault Map of Content (MOC)

Explore the vault notes below, fully interlinked with Obsidian Wikilinks and rich media embeds:

| Note | Primary Focus | Obsidian Aliases |
|:---|:---|:---|
| **[[paper_mapping\|Theoretical Foundations & Paper Mapping]]** | The Preskill phase problem, $SU(2)$-singlet geometry, exact paper equations, and algebraic proofs. | `[[Paper Mapping]]`, `[[Preskill Phase Problem]]` |
| **[[core\|Core Quantum Package (`core/`)]]** | Supersinglet state preparation, dynamic Qiskit circuits, conditional feedforward, measurements, and noise. | `[[Core Package]]`, `[[Quantum Core]]` |
| **[[network\|Network Simulation Package (`network/`)]]** | SeQUeNCe discrete-event simulator integration, 4-node star topology, optical channel delays, and memory arrays. | `[[Network Package]]`, `[[SeQUeNCe Network]]` |
| **[[utils\|Utilities Package (`utils/`)]]** | Independent local clock drift models, Cesium-133 & Strontium-87 atomic standards, config, and CSV I/O. | `[[Utilities Package]]`, `[[Metrology & Clocks]]` |
| **[[experiments\|Experiments & Benchmarks (`experiments/`)]]** | Unified end-to-end experiment, error scaling benchmarks, network timing simulations, and noise ablation. | `[[Experiments Runner]]`, `[[Simulation Benchmarks]]` |
| **[[data_and_figures\|Data & Figures Catalog (`data/`)]]** | Visual gallery of generated publication plots (PNG) and raw telemetry datasets (CSV) with paper links. | `[[Data Catalog]]`, `[[Figures Catalog]]` |

---

## 2. Interactive System Architecture

```mermaid
graph TD
    subgraph Paper["Theoretical Foundation (Oujaa et al. 2025)"]
        P1["4-Qubit Supersinglet |S4><br/>Eq. (7) & (18)"]
        P2["Alice X-Basis Measurement & Feedforward<br/>Eq. (3) & (4)"]
        P3["Preskill Phase Problem<br/>Eq. (77) & (81)"]
        P4["Amplitudes A_n: +1/3, -2/3, -2/3<br/>Eq. (8)"]
        P5["Error Scaling: ω δt = √(1/2M + 4(1-F))<br/>Eq. (9)"]
    end

    subgraph Core["Core Package (core/)"]
        S["states.py<br/>four_qubit_supersinglet_vector()<br/>verify_su2_invariance()"]
        C["circuit.py<br/>build_qcs_circuit()<br/>Dynamic qc.if_test feedforward"]
        M["measurement.py<br/>compute_node_expectations()<br/>compute_normalized_qcs_signal()<br/>extract_clock_skew()"]
        N["noise.py<br/>build_aer_noise_model()<br/>Thermal relaxation & Depolarization"]
        A["analysis.py<br/>preskill_error_bound()<br/>fit_oscillation_curve()"]
    end

    subgraph Network["Network Package (network/)"]
        Top["topology.py<br/>build_qcs_star_topology()"]
        Nodes["node.py<br/>QCSAliceNode & QCSReceiverNode<br/>MemoryArray & LocalClock"]
        Ch["channels.py<br/>create_qcs_channel_pair()<br/>Fiber delay & loss"]
        Prot["protocol.py<br/>QCSProtocol (SeQUeNCe Timeline + AerSimulator)"]
    end

    subgraph Experiments["Experiments (experiments/)"]
        E1["run_comprehensive_qcs_experiment.py<br/>Cesium-133 end-to-end run"]
        E2["run_preskill_benchmark.py<br/>Benchmarks Eq. (9) / Fig. 2(b)"]
        E3["run_network_sim.py<br/>10 MHz RF standard simulation"]
        E4["run_noise_study.py<br/>Hardware noise breakdown"]
    end

    subgraph DataArtifacts["Data & Plots (data/)"]
        D1["qcs_comprehensive_experiment.png"]
        D2["qcs_preskill_error_scaling.png"]
        D3["qcs_network_physical_oscillations.png"]
        D4["qcs_noise_breakdown.png"]
    end

    P1 -.-> S
    P2 -.-> C
    P3 -.-> C
    P4 -.-> M
    P5 -.-> A

    S & C & M & N & A --> Prot
    Top & Nodes & Ch --> Prot

    Prot --> E1
    C & M & A --> E2
    Prot --> E3
    C & M & N --> E4

    E1 --> D1
    E2 --> D2
    E3 --> D3
    E4 --> D4
```

---

## 3. Paper-to-Code Mapping Summary

| Paper Goal | Mathematical Formulation | Code Location | Key Entity |
|:---|:---|:---|:---|
| **Phase Assumption-Free Resource** | $SU(2)$-invariant singlet: $S_j \|S_4\rangle = 0$ | [[core#1. core/states.py — Multipartite Supersinglet States\|core/states.py]] | `four_qubit_supersinglet_vector()`, `verify_su2_invariance()` |
| **Residual-phase worst case** | $e^{-i\epsilon Z_1}$ with $\epsilon = \arccos(\sqrt{F_{\text{super}}})$ (direct mode only; an error-budget term, never subtracted) | [[core#2. core/circuit.py — Quantum Circuit Builder\|core/circuit.py]] | `qc.rz(2.0 * epsilon, qr[0])` |
| **Deterministic Feedforward** | Applying $\prod_{n=2}^N (i Z_n)$ conditionally when Alice measures $1$ | [[core#2. core/circuit.py — Quantum Circuit Builder\|core/circuit.py]] | `with qc.if_test((cr[0], 1)): qc.z(...)` |
| **Precession Evolution** | $e^{-i H_n t_n / \hbar} = \exp\left(-i \frac{\omega t_n}{2} Z_n\right)$ | [[core#2. core/circuit.py — Quantum Circuit Builder\|core/circuit.py]] | `qc.rz(omega * t_i, qr[i])` |
| **Expectation Oscillations** | $\langle X_n(t)\rangle = A_n \cos(\omega t)$ with $A_{\text{Bob}}=1/3, A_{\text{Charlie,Dave}}=-2/3$ | [[core#3. core/measurement.py — Observables & Skew Estimators\|core/measurement.py]] | `THEORETICAL_AMPLITUDES`, `compute_node_expectations_from_counts()` |
| **Normalised signals** | Each party's $\langle X_n\rangle/A_n = \cos(\omega(t-\theta_n)-2\epsilon)$; a receiver average $\bar f$ is only meaningful when all $\theta_n$ agree | [[core#3. core/measurement.py — Observables & Skew Estimators\|core/measurement.py]] | `compute_normalized_qcs_signal()` |
| **Preskill Cancellation** | $\Delta\theta_{jk} = \frac{\Phi_k - \Phi_j}{\omega} = \theta_k - \theta_j$ (phase shift $2\epsilon$ cancels) | [[experiments#1. run_comprehensive_qcs_experiment.py — Unified End-to-End Simulation\|experiments/run_comprehensive_qcs_experiment.py]] | Section "Relative Synchronization Between Receivers" |
| **Timing Uncertainty Bound** | $\omega \delta t = \sqrt{\frac{1}{2M\eta} + 4(1 - F_{\text{super}})}$ | [[core#5. core/analysis.py — Fitting, Allan Deviation & Error Bounds\|core/analysis.py]] | `preskill_error_bound()` |
| **Phase-assumption-free resource preparation** | BBPSSW in local frames + sector check, Ahmad twirl and distillation, any even N | `core/purification.py`, `core/distillation.py`, `core/preparation.py` | `purify_link()`, `su2_twirl()`, `distill_supersinglet()`, `prepare_supersinglet()` |
| **Discrete-Event Spatial Network** | Star topology: Alice to Bob (10 km), Charlie (20 km), Dave (15 km) | [[network#4. network/topology.py — Star Topology Builder\|network/topology.py]] | `build_qcs_star_topology()` |
| **Local Oscillator Drift & Skew** | $t_{\text{local}} = (1 + \alpha) t_{\text{true}} + \theta_0 + \mathcal{N}(0, \sigma^2)$ | [[utils#1. utils/clocks.py — Local Oscillator Model\|utils/clocks.py]] | `LocalClock.true_to_local_time()` |
| **Atomic Standards Metrology** | Cesium-133 hyperfine transition ($9.192631770\text{ GHz}$, period $108.78\text{ ps}$) | [[utils#2. utils/config.py — Configuration & Metrology Standards\|utils/config.py]] | `FREQ_CESIUM_133`, `get_cesium_metrology_config()` |

---

## 4. Key Takeaways & Physical Insights

> [!warning] Superseded (v0.2): the cancellation below holds only for a common-mode residual phase; independent lab phase conventions are removed by purification instead — see [[paper_mapping]] Sec. 4 and `documentation/realistic_network_results.md`.

> [!theory] 1. Preskill Cancellation in Relative Synchronization (common-mode model only)
> While estimating absolute clock skew relative to Alice contains an uncalibrated bias $2\epsilon/\omega$ proportional to supersinglet distillation error $\epsilon = \arccos(\sqrt{F_{\text{super}}})$, **relative clock synchronization between any two receivers cancels the Preskill phase shift identically**. Relative timing precision between receivers is bounded strictly by the Standard Quantum Limit ($\sim 1\text{ ps}$ for Cesium-133).

> [!tip] 2. Constant Signal Scaling (No $1/N$ Degradation)
> Standard W-state or Greenberger-Horne-Zeilinger (GHZ) broadcasting protocols suffer from signal degradation where the observable decays as $\propto 1/N$. In contrast, supersinglet state broadcasting maintains constant amplitude magnitude ($|A_n| = 1/3$ for Group I, $\frac{N+4}{3N} \to 1/3$ for Group II as $N \to \infty$), preserving signal-to-noise ratio across large networks.

> [!important] 3. Dynamic Circuit Execution
> The implementation uses Qiskit's dynamic circuit engine (`qc.if_test`) to apply per-shot conditional feedforward. This accurately reflects laboratory implementation where FPGA-driven classical feedforward adjusts quantum memory states in real-time based on Alice's detection event.

---

## 5. Quick CLI Execution

All simulation experiments can be executed directly from the workspace:

```bash
# 1. Run comprehensive Cesium-133 atomic standard simulation (Fig. 1 & 2)
python /workspace/qcs_simulation/experiments/run_comprehensive_qcs_experiment.py

# 2. Benchmark the Eq. (9) timing-error estimate across copies M & fidelities (cf. Fig. 2b)
python /workspace/qcs_simulation/experiments/run_preskill_benchmark.py

# 3. Simulate discrete-event network under 10 MHz RF standard (Fig. 5)
python /workspace/qcs_simulation/experiments/run_network_sim.py --mode physical

# 4. Perform hardware noise breakdown and characterization (Fig. 6 & 7)
python /workspace/qcs_simulation/experiments/run_noise_study.py

# 5. Reproduce the remaining paper figures (Oujaa Fig. 3, 5, Eq. 65; Ahmad Fig. 2, 3)
python /workspace/qcs_simulation/experiments/reproduce_paper_figures.py
```
