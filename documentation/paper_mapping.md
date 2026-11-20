---
title: Theoretical Foundations & Paper Mapping
aliases:
  - Paper Mapping
  - Theoretical Foundations
  - Oujaa 2025 Theory
  - Preskill Phase Problem
tags:
  - paper
  - paper/oujaa-2025
  - quantum/singlet
  - quantum/metrology
  - theory
created: 2026-10-31
status: complete
type: reference
---

> [!abstract] Navigation & Context
> 🏠 **[[README|Knowledge Vault Home]]** | 🧭 **Canvas:** [[qcs_architecture.canvas|Interactive Architecture Map]]  
> ⬅️ **Previous:** [[README|Vault Index]] | ➡️ **Next:** [[core|Core Quantum Package]]  
> **Source PDF:** [[PhaseAssumptionFree.pdf|Oujaa et al. (2025) PDF]]

# Theoretical Foundations & Paper Mapping

This document provides a comprehensive theoretical reference linking the research paper **"Phase assumption-free multiparty quantum clock synchronization"** (*Hatim A. Oujaa, Qiao Liu, Ebubechukwu O. Ilo-Okeke, Valentin Ivannikov, Jonathan P. Dowling, and Tim Byrnes*, arXiv:2510.16895, 2025) to the `qcs_simulation` codebase.

---

## 1. The Preskill Phase Problem

> [!quote] Paper Context (Oujaa et al. Page 2)
> *"In all these works, the Preskill phase problem has not been addressed, which is a critical component of a realistic protocol where phase conventions are independent. Without resolving this issue, the timing information has a systematic offset, rendering the QCS protocol ineffective."*

### 1.1 Physical Origin
In conventional Quantum Clock Synchronization (QCS) protocols (e.g., Jozsa et al., 2000), distant parties share an entangled state to synchronize their clock offsets without transmitting a physical time tick across the medium.

However, distant nodes operated by independent parties inevitably define their coordinate systems with respect to **independent local phase conventions**. If an entangled state is prepared in one laboratory and distributed across long-distance fibers to remote sites, the unknown phase offset $\epsilon$ transforms the shared state by an uncontrolled local rotation:

$$
|\Psi'\rangle = \exp\left( -i\frac{\epsilon}{2} Z_1 \right) \exp\left( i\frac{\epsilon}{2} \sum_{n=2}^N Z_n \right) |\Psi\rangle \quad \text{[Paper Eq. (77)]}
$$

Because the Hamiltonian of the clock is $H = \hbar\omega S_z$, this uncontrolled frame rotation induces an unknown phase shift $\Delta\Phi = 2\epsilon$ in the measured signal, causing an undetectable timing error:

$$
\delta t_\epsilon = \frac{2\epsilon}{\omega}
$$

> [!warning] Metrological Impact
> For high-frequency atomic transitions such as Cesium-133 ($f_0 \approx 9.192\text{ GHz}$, period $T_0 \approx 108.78\text{ ps}$) or optical lattice clocks ($f_0 \approx 429\text{ THz}$, period $T_0 \approx 2.33\text{ fs}$), even a minuscule phase discrepancy $\epsilon \sim 0.1\text{ rad}$ produces a devastating multi-picosecond or femtosecond synchronization bias.

### 1.2 The Supersinglet Resolution
The protocol of Oujaa et al. overcomes this fundamental barrier through a four-part mechanism:
1. **Entanglement Purification in Local Frames**: Purifying singlet Bell pairs $|\Psi^-\rangle$ using bilateral twirling. Singlet states are invariant under arbitrary collective rotations ($U \otimes U |\Psi^-\rangle = |\Psi^-\rangle$), removing the relative phase ambiguity locally without requiring an external reference beam.
2. **Supersinglet Distillation**: Combining purified Bell pairs into a 4-qubit (or $N$-qubit) total-spin singlet $|S_N\rangle$.
3. **Multiparty Broadcast with Single-Party Feedforward**: Alice performs a single projective measurement on her qubit in the $X$-basis and broadcasts a 1-bit classical message. Receivers apply a deterministic conditional feedforward $Z$-rotation.
4. **Relative synchronization (project interpretation, not a paper claim)**: in the *worst-case model* where the residual phase $\epsilon = \arccos(\sqrt{F_{\text{super}}})$ acts as a common rotation on Alice's qubit, every receiver sees the same $2\epsilon$ shift, so it cancels in receiver-receiver differences:

$$
\Delta\theta_{jk} = \theta_k - \theta_j = \frac{\Phi_k - \Phi_j}{\omega} = \frac{(\omega\theta_k + 2\epsilon) - (\omega\theta_j + 2\epsilon)}{\omega}
$$

> [!warning] Scope of the cancellation
> This holds **only for a common-mode phase**. With independent laboratory phase conventions $\phi_n$ (the actual Preskill problem), receiver $n$ is biased by $\phi_n/\omega$ and the differences do **not** cancel. The paper's resolution is purification in the local frames (Sec. 4 below), verified by checks V7a/V7b in `experiments/validate_against_paper.py`.

---

## 2. Mathematical Formalism & Paper Equations

### 2.1 Local Hamiltonian & Clock Evolution
Each node $n \in \{1, \dots, N\}$ possesses a qubit with energy separation $\hbar\omega$ governed by the local Hamiltonian:

$$
H_n = \frac{\hbar\omega}{2} Z_n \implies H = \sum_{n=1}^N \frac{\hbar\omega}{2} Z_n = \hbar\omega S_z \quad \text{[Paper Eq. (1)]}
$$

where $Z_n = |0\rangle\langle 0|_n - |1\rangle\langle 1|_n$ is the Pauli-$Z$ operator on node $n$, and $S_z = \sum_{n=1}^N \frac{Z_n}{2}$ is the total angular momentum $z$-component.

### 2.2 Total-Spin Singlet Invariance
> [!theory] Total-Spin Singlet Definition (Paper Eq. 2)
> An $N$-qubit state $|S\rangle$ is an $SU(2)$-invariant singlet if:
> $$S^2 |S\rangle = 0, \quad S_x |S\rangle = 0, \quad S_y |S\rangle = 0, \quad S_z |S\rangle = 0$$

Because $S_z |S\rangle = 0$, the state $|S\rangle$ is an eigenstate of the system Hamiltonian $H$ with eigenvalue $0$:
$$e^{-iHt/\hbar} |S\rangle = |S\rangle$$
**The entangled resource does not precess or dephase collectively prior to Alice's measurement.**

### 2.3 The 4-Qubit Supersinglet State $|S_4\rangle$
For $N=4$ parties (Alice $n=1$, Bob $n=2$, Charlie $n=3$, Dave $n=4$), the supersinglet state $|S_4\rangle$ is formed by coupling each half of the $N$ qubits into a maximal spin $s = N/4 = 1$, then coupling those two spins into total spin $S=0$:

$$
|S_N\rangle = \sum_{k=0}^{N/2} \frac{(-1)^k}{\sqrt{N/2 + 1}} |D^{N/2}_k\rangle |D^{N/2}_{N/2-k}\rangle \quad \text{[Paper Eq. (7)]}
$$

> [!math] Statevector Expansion in Computational Basis
> In the computational basis $\{|q_0 q_1 q_2 q_3\rangle\}$ (Alice $q_0$, Bob $q_1$, Charlie $q_2$, Dave $q_3$):
> $$
> |S_4\rangle = \frac{1}{\sqrt{3}} \left[ |0011\rangle + |1100\rangle - \frac{1}{2}\Big(|0101\rangle + |1010\rangle + |0110\rangle + |1001\rangle\Big) \right]
> $$
> Implemented in: `four_qubit_supersinglet_vector()` in [[core#1. core/states.py — Multipartite Supersinglet States|core/states.py]].

### 2.4 Basis Decomposition & Alice's Measurement
Decomposing the supersinglet along the $X$-basis for Alice ($n=1$):

$$
|S\rangle = \frac{1}{\sqrt{2}} \left[ |+\rangle_1 |s=1/2, m=-1/2\rangle^{(x)}_{N-1} - |-\rangle_1 |s=1/2, m=1/2\rangle^{(x)}_{N-1} \right] \quad \text{[Paper Eq. (3)]}
$$

When Alice measures qubit 1 in the $X$-basis ($H + \text{Measure}$):
- **Outcome $|+\rangle_1$ (bit 0):** The remaining 3 qubits collapse to $|s=1/2, m=-1/2\rangle^{(x)}_3$.
- **Outcome $|-\rangle_1$ (bit 1):** The remaining 3 qubits collapse to $|s=1/2, m=+1/2\rangle^{(x)}_3$.

> [!tip] Feedforward Z Correction
> To unify the state deterministically, when Alice measures bit 1, receivers apply:
> $$\exp(i\pi S_z) = \prod_{n=2}^N \exp(i\pi Z_n / 2) = \prod_{n=2}^N (i Z_n)$$
> Yielding deterministically:
> $$|\psi(t)\rangle = \exp\left(-\frac{iHt}{\hbar}\right) |s=1/2, m=-1/2\rangle^{(x)}_{N-1} \quad \text{[Paper Eq. (4)]}$$
> Implemented dynamically via `qc.if_test((cr[0], 1))` in [[core#2. core/circuit.py — Quantum Circuit Builder|core/circuit.py]].

### 2.5 Theoretical Oscillation Amplitudes $A_n$
Under local free precession for duration $t$, the expectation value of the $X$-observable on the $n$-th receiver is:

$$
\langle X_n(t)\rangle = A_n \cos(\omega t) \quad \text{[Paper Eq. (5)]}
$$

with the fundamental constraint:
$$
\sum_{n=2}^N A_n = -1 \quad \text{[Paper Eq. (6)]}
$$

The theoretical amplitudes depend on the group partition:
$$
A_n = \begin{cases}
+\frac{1}{3}, & n \in [2, N/2] \quad (\text{Group I}) \\
-\frac{N+4}{3N}, & n \in [N/2+1, N] \quad (\text{Group II})
\end{cases} \quad \text{[Paper Eq. (8)]}
$$

For $N=4$:
- **Group I (Bob, $n=2$):** $A_{\text{Bob}} = +\frac{1}{3} \approx +0.3333$
- **Group II (Charlie, $n=3$):** $A_{\text{Charlie}} = -\frac{4+4}{3\times 4} = -\frac{2}{3} \approx -0.6667$
- **Group II (Dave, $n=4$):** $A_{\text{Dave}} = -\frac{2}{3} \approx -0.6667$

Note the exact balance: $\frac{1}{3} - \frac{2}{3} - \frac{2}{3} = -1$.

### 2.6 Multi-Party Unified Signal $\bar{f}(t)$
By scaling each receiver's signal by $A_n$, the network computes the unified ensemble signal:

$$
\bar{f}(t) = \frac{1}{N-1} \sum_{n=2}^N \frac{\langle X_n(t)\rangle}{A_n} = \cos(\omega t - 2\epsilon) \quad \text{[Paper Eq. (39)]}
$$

Implemented in `compute_normalized_qcs_signal()` in [[core#3. core/measurement.py — Observables & Skew Estimators|core/measurement.py]].

### 2.7 Theoretical Timing Uncertainty Bound
The total standard timing error $\delta t$ across $M$ copies of the state with fidelity $F_{\text{super}}$ and memory dephasing $\eta = \exp(-2 t_{\text{wait}} / T_2)$ is:

$$
\omega \delta t \approx \sqrt{\frac{1}{2M} + 4(1 - F_{\text{super}})} \quad \text{[Paper Eq. (9), derived in Appendix Eq. (90)]}
$$

> [!note] Project extension
> `preskill_error_bound(..., t2=..., wait_time=...)` optionally replaces $M$ by $M\eta$ with $\eta = e^{-2t_{\text{wait}}/T_2}$. This memory-dephasing factor is **not** in the paper.

> [!warning] Simulation finding (V5b)
> The fidelity floor $2\sqrt{1-F}/\omega$ is reproduced exactly (ratio 1.02). The shot-noise term is **not**: the paper's own unified estimator $\bar f$ (Eq. 39) has per-copy variance exactly $\tfrac19\sum_{ij}\langle X_iX_j\rangle/(A_iA_j) = 3$ at $\omega t=\pi/2$, not $1/2$, so its statistical error is $\sqrt6\approx2.45\times$ Eq. (9). Optimal covariance weighting reaches variance 1 ($\sqrt2\times$). `corrected_timing_error()` implements $\omega\delta t\approx\sqrt{3/M + 4(1-F)}$.

- $\delta t_{\text{SQL}} = \frac{1}{\omega\sqrt{2M\eta}}$: Standard Quantum Limit shot-noise scaling ($\propto 1/\sqrt{M}$).
- $\delta t_F = \frac{2\sqrt{1 - F_{\text{super}}}}{\omega}$: Systematic Preskill phase uncertainty.

Implemented in `preskill_error_bound()` in [[core#5. core/analysis.py — Fitting, Allan Deviation & Error Bounds|core/analysis.py]].

---

## 3. Paper-to-Code Traceability Matrix

| Oujaa et al. Concept | Paper Reference | Implementation Module | Code Entity / Symbol |
|:---|:---|:---|:---|
| **Clock Hamiltonian** | Eq. (1) | [[core#2. core/circuit.py — Quantum Circuit Builder\|core/circuit.py]], [[utils#2. utils/config.py — Configuration & Metrology Standards\|utils/config.py]] | `omega`, `qc.rz(omega * t, qr[i])` |
| **Singlet Invariance** | Eq. (2) | [[core#1. core/states.py — Multipartite Supersinglet States\|core/states.py]] | `build_total_angular_momentum_operators()`, `verify_su2_invariance()` |
| **Alice Basis Measure** | Eq. (3) | [[core#2. core/circuit.py — Quantum Circuit Builder\|core/circuit.py]] | `qc.h(0)`, `qc.measure(0, 0)` |
| **Feedforward Z** | Below Eq. (3) | [[core#2. core/circuit.py — Quantum Circuit Builder\|core/circuit.py]] | `qc.if_test((cr[0], 1)): qc.z(1); qc.z(2); qc.z(3)` |
| **Precession State** | Eq. (4) | [[core#2. core/circuit.py — Quantum Circuit Builder\|core/circuit.py]] | `qc.rz(omega * t_i, qr[i])` |
| **Receiver Observables** | Eq. (5) | [[core#3. core/measurement.py — Observables & Skew Estimators\|core/measurement.py]] | `compute_node_expectations_from_counts()` |
| **Sum Constraint** | Eq. (6) | [[core#3. core/measurement.py — Observables & Skew Estimators\|core/measurement.py]] | `THEORETICAL_AMPLITUDES` |
| **Supersinglet State** | Eq. (7), (18) | [[core#1. core/states.py — Multipartite Supersinglet States\|core/states.py]] | `four_qubit_supersinglet_vector()` |
| **Amplitudes $A_n$** | Eq. (8) | [[core#3. core/measurement.py — Observables & Skew Estimators\|core/measurement.py]] | `THEORETICAL_AMPLITUDES = {"Bob": 1/3, "Charlie": -2/3, "Dave": -2/3}` |
| **Unified Signal** | Eq. (39) | [[core#3. core/measurement.py — Observables & Skew Estimators\|core/measurement.py]] | `compute_normalized_qcs_signal()` |
| **Remnant Preskill** | Eq. (77), (81) | `core/circuit.py` (`epsilon=`), `core/analysis.py` | `Rz(2 eps)` on Alice; `simulate_eq9_timing_error(model="worst_case")` |
| **Error Bound** | Eq. (9), (90) | [[core#5. core/analysis.py — Fitting, Allan Deviation & Error Bounds\|core/analysis.py]] | `preskill_error_bound()`, `corrected_timing_error()` |
| **Supersinglet, any even N** | Eq. (7) | `core/states.py` | `supersinglet_vector(N)`, `theoretical_amplitudes(N)`, `correlation_amplitudes()` |
| **Local phase conventions** | Sec. 7.1 | `core/purification.py`, `core/circuit.py` | `phase_rotated_singlet(phi)`, `receiver_phases=` (unpurified mode) |
| **BBPSSW in local frames** | Sec. 7.2 (P2-P3) | `core/purification.py` | `bbpssw_round()`, `purify_link()` |
| **Sector check + pi rotation** | Fig. 1 Step 3 | `core/purification.py` | `purify_link(sector_check=True)`; extension: `sector_angles=(0, pi, pi/2, -pi/2)` |
| **Common link fidelity** | Ahmad Eqs. (18)-(19) (symmetry) | `core/purification.py` | `purify_link(target_fidelity=...)` |
| **Twirl / symmetriser** | Ahmad Eqs. (26)-(27), (32) | `core/distillation.py` | `su2_twirl()`, `supersinglet_symmetrize()` |
| **Supersinglet distillation, any even N** | Ref. [30] = Ahmad et al. Eqs. (25), (33), (37), (38), (42)-(44); App. E | `core/distillation.py` | `initial_symmetrised_state()`, `distillation_step()`, `distill_supersinglet()`, `SpinZeroDistiller` |
| **Paper figures** | Oujaa Fig. 3, 5, Eq. 65; Ahmad Fig. 2, 3 | `experiments/reproduce_paper_figures.py` | 13 numeric checks |
| **End-to-end preparation** | Sec. 7.2 + 9 | `core/preparation.py` | `prepare_supersinglet()` |
| **Validation of all of the above** | — | `experiments/validate_against_paper.py` | V1-V9 |

---

## 4. Preparation Pipeline (implemented in v0.2)

1. **Raw link pair** in the two labs' conventions: $e^{i\phi_{ij}Z_1/2}|\Psi^-\rangle$, $\phi_{ij}=\phi_j-\phi_i$, through the fibre channels of both photons (Alice is the hub, so a Bob-Dave pair crosses $L_B + L_D$).
2. **BBPSSW** with exact $U\otimes U$ twirl: the unknown phase becomes isotropic noise with $F=\cos^2(\phi/2)$. Converges to the local-frame singlet iff $|\phi|<\pi/2$. Verified to $10^{-12}$ against the analytic Werner recurrence.
3. **Sector check**: $\langle Z_1Z_2\rangle\to-1$ (good) or $\to 0$ (bad, $|\phi|>\pi/2$); then $e^{i\pi Z_1/2}$ on fresh pairs. Near $|\phi|=\pi/2$ neither $0$ nor $\pi$ gives a twirled fidelity clearly above $1/2$ (exactly $1/2$ at $\pi/2$), so purification stalls. The campaign therefore also tries $\pm\pi/2$ (a project extension; any local Z rotation is LOCC in the local frame).
3b. **Common target**: every link is purified to the same fidelity (default in the campaign: 0.99, at most 30 rounds, stopping at the memory-limited peak if 0.99 is out of reach). With a fixed 10 rounds, links near $|\phi|=\pi/2$ ended at $F=0.56$–$0.73$ while others reached 0.99; this broke the supersinglet symmetry and pulled $F_{\text{super}}$ down to 0.52 in some phase draws. With common targets $F_{\text{super}}$ no longer depends on the phases (0.83–0.93 over 16 draws). In a lab the stopping rule uses a fidelity estimate from sacrificed pairs; the simulation uses the exact value.
4. **Supersinglet distillation** (Ahmad et al.): initial state from all Group I–Group II links (Eqs. 33, 37; N = 4: Eq. 38, $F_0 = 0.75$), **twirl** (Step 2, Eq. 27; exact projection onto the span of qubit permutations), optional full permutation symmetriser (Step 3, Eq. 32; not LOCC, so off by default; the distribution geometry provides the symmetry), local $j=1/2,\alpha=1$ projection with Schur transform (Eq. 25), recurrence Eq. (42). The supersinglet is an exact fixed point (Eq. 44). Any even N: full density matrices via a superket contraction (N ≤ 6), or the Appendix E spin-zero truncation (N ≤ 8, exact for s = 0 states).
5. **Memory decoherence** while copies wait for partners, with per-round classical latency and optional multiplexing.

## 5. Operational Time Model (implemented in v0.2)

Alice measures at master time $T_0$; receiver $n$ measures when its **local** clock reads $T_0 + t_k$. The precession is $t_n^{\text{true}} - T_0 = t_k - \Theta_n$, where $\Theta_n = \theta_0 + \alpha t + \text{jitter}$ is the clock's true offset at the measurement instant (ground truth). Times are kept as floats: the integer-ps SeQUeNCe timeline only orders events. QCS measures $\Theta_n$ **modulo one clock period**, so a coarse prior better than $\pm T/2$ is required (54 ps for Cs-133).

> [!example] Experimental Verification in Vault
> See [[data_and_figures#2.3 Eq. (9) Timing-Error Benchmark (cf. Paper Figure 2(b))|qcs_preskill_error_scaling.png]] for the Monte-Carlo benchmark of Eq. (9) (cf. Fig. 2(b) of Oujaa et al.): the fidelity floor is reproduced for the paper's coherent worst case, and in the shot-noise regime the simulated estimator lies above the paper's curve.
