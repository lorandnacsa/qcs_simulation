---
title: Core Package Documentation
aliases:
  - Core Package
  - Quantum Core
  - qcs_simulation.core
tags:
  - core
  - quantum/qiskit
  - quantum/circuits
  - metrology
created: 2026-10-31
status: complete
type: module
---

> [!abstract] Navigation & Context
> 🏠 **[[README|Knowledge Vault Home]]** | 🧭 **Canvas:** [[qcs_architecture.canvas|Interactive Architecture Map]]  
> ⬅️ **Previous:** [[paper_mapping|Theoretical Foundations]] | ➡️ **Next:** [[network|Network Package]]  
> **Related:** [[experiments|Experiments Runner]] | [[data_and_figures|Generated Figures]]

# Core Package Documentation (`qcs_simulation.core`)

The `core` package provides the quantum information processing foundation of the simulation. It implements quantum state preparation, dynamic Qiskit circuits with runtime conditional feedforward, measurement expectation values, realistic noise channels, and statistical metrology analysis.

---

## 1. `core/states.py` — Multipartite Supersinglet States

### Theoretical Purpose
Implements the 4-qubit total-spin supersinglet state $|S_4\rangle$ as defined in Oujaa et al. Eq. (7) and provides algebraic verification of its $SU(2)$ rotational invariance (Eq. 2).

> [!theory] Mathematical Definition
> In the 4-qubit Hilbert space $\mathcal{H} = (\mathbb{C}^2)^{\otimes 4}$, the state $|S_4\rangle$ is given in the computational basis $\{|q_0 q_1 q_2 q_3\rangle\}$ by:
> $$
> |S_4\rangle = \frac{1}{\sqrt{3}} \left[ |0011\rangle + |1100\rangle - \frac{1}{2}\Big(|0101\rangle + |1010\rangle + |0110\rangle + |1001\rangle\Big) \right]
> $$
> Qubit allocation:
> - $q_0 \leftrightarrow \text{Alice}$ (Transmitter / Node 1)
> - $q_1 \leftrightarrow \text{Bob}$ (Receiver 1 / Node 2, Group I)
> - $q_2 \leftrightarrow \text{Charlie}$ (Receiver 2 / Node 3, Group II)
> - $q_3 \leftrightarrow \text{Dave}$ (Receiver 3 / Node 4, Group II)

### Key Functions
| Function | Return Type | Description |
|:---|:---|:---|
| `four_qubit_supersinglet_vector()` | `np.ndarray` (length 16, complex) | Computes and normalizes the exact state vector of $|S_4\rangle$. Non-zero computational basis indices: 3, 12 (amplitude $1.0/\sqrt{3}$); 5, 6, 9, 10 (amplitude $-0.5/\sqrt{3}$). |
| `get_supersinglet_statevector()` | `qiskit.quantum_info.Statevector` | Wraps the state vector in Qiskit's `Statevector` class for circuit initialization. |
| `get_supersinglet_density_matrix()` | `qiskit.quantum_info.DensityMatrix` | Returns the pure density matrix $\rho = |S_4\rangle\langle S_4|$. |
| `build_total_angular_momentum_operators()` | `tuple[np.ndarray, np.ndarray, np.ndarray]` | Constructs the 16x16 total angular momentum matrices $J_x, J_y, J_z$ where $J_k = \frac{1}{2}\sum_{i=0}^3 \sigma_k^{(i)}$. |
| `verify_su2_invariance(state, tolerance=1e-9)` | `bool` | Verifies that the state is an exact spin-0 singlet by checking $\|J_k|\psi\rangle\| < \text{tol}$ or $\|[J_k, \rho]\| < \text{tol}$ for all $k \in \{x, y, z\}$. |

> [!tip] Verification Code Example
> ```python
> from qcs_simulation.core.states import get_supersinglet_statevector, verify_su2_invariance
>
> psi = get_supersinglet_statevector()
> assert verify_su2_invariance(psi) == True  # Confirms exact SU(2) invariance
> ```

---

## 2. `core/circuit.py` — Quantum Circuit Builder

### Theoretical Purpose
Builds the dynamic 4-qubit Qiskit quantum circuit that executes the 6-step physical protocol outlined in Fig. 1 of Oujaa et al.

### Protocol Steps Flowchart
```mermaid
sequenceDiagram
    autonumber
    participant Alice as Qubit 0 (Alice)
    participant Channel as Quantum & Classical Links
    participant Receivers as Qubits 1,2,3 (Bob, Charlie, Dave)

    Note over Alice,Receivers: 1. State Prep: Initialize |S4>
    Note over Alice: 2. Preskill Phase Injection: Rz(2ε)
    Alice->>Alice: 3. Alice Measurement in X-Basis (H + Measure -> c[0])
    Alice->>Channel: Broadcast Classical Feedforward Bit (c[0])
    Channel->>Receivers: Transit with Channel Delay & Memory Holding
    Note over Receivers: 4. Dynamic Z-Correction: if c[0] == 1 apply Z_1, Z_2, Z_3
    Note over Receivers: 5. Free Precession: Rz(ω * t_i) under local H_i
    Receivers->>Receivers: 6. Receiver Measurements in X-Basis (H + Measure -> c[1,2,3])
```

### Signature & Arguments
```python
def build_qcs_circuit(
    times: Union[Dict[str, float], List[float]],
    omega: float = 1.0,
    epsilon: float = 0.0,
    alice_outcome: Optional[int] = None,
    measure_receivers: bool = True,
    measure_alice: bool = True,
) -> QuantumCircuit:
```

> [!math] Circuit Implementation Details
> 1. **State Initialization**: Prepares `qr` in $|S_4\rangle$ via `qc.initialize(psi, qr)`.
> 2. **Preskill Phase Injection**: When $\epsilon \ne 0$, applies `qc.rz(2.0 * epsilon, qr[0])` on Alice's qubit, modeling the uncalibrated reference frame discrepancy $e^{-i\epsilon Z_1}$ (Oujaa et al. Eq. 77).
> 3. **Alice $X$-Basis Measurement**: Applies `qc.h(qr[0])` followed by `qc.measure(qr[0], cr[0])`.
> 4. **Dynamic Feedforward $Z$-Correction**:
>    - When `alice_outcome is None`: Uses Qiskit's dynamic circuit instruction `with qc.if_test((cr[0], 1)): qc.z(qr[1]); qc.z(qr[2]); qc.z(qr[3])`. Evaluated dynamically per shot by `AerSimulator`.
>    - When `alice_outcome == 1`: Statically inserts Pauli-$Z$ gates on qubits 1, 2, 3.
> 5. **Free Precession Evolution**: Applies local oscillator rotations `qc.rz(omega * t_i, qr[i])` for $i \in \{1, 2, 3\}$.
> 6. **Receiver $X$-Basis Measurements**: Applies Hadamard gates and measurements to `cr[1], cr[2], cr[3]`.

---

## 3. `core/measurement.py` — Observables & Skew Estimators

### Theoretical Purpose
Translates raw bitstring counts from Qiskit Aer into expectation values $\langle X_n\rangle$, inverts sinusoidal oscillations to recover clock phase offsets, computes relative clock skews, and synthesizes the unified signal $\bar{f}(t)$.

### Constants & Amplitudes
- `NODE_INDEX_MAP = {"Alice": 0, "Bob": 1, "Charlie": 2, "Dave": 3}`
- `THEORETICAL_AMPLITUDES = {"Bob": 1.0/3.0, "Charlie": -2.0/3.0, "Dave": -2.0/3.0}`
  - Group I (Bob): $A_2 = +1/3$ (Paper Eq. 8)
  - Group II (Charlie, Dave): $A_3 = A_4 = -2/3$ (Paper Eq. 8)
  - Sum constraint: $A_2 + A_3 + A_4 = 1/3 - 2/3 - 2/3 = -1$ (Paper Eq. 6)

### Key Functions
| Function | Inputs | Outputs | Purpose |
|:---|:---|:---|:---|
| `_get_bit_for_qubit(bitstring, qubit_idx)` | `str, int` | `int` (0 or 1) | Reverses Qiskit's big-endian bitstring ordering (`bitstring[::-1]`) to extract the bit for `qubit_idx`. |
| `compute_node_expectations_from_counts(counts, nodes)` | `dict, tuple` | `dict[str, (float, float)]` | Computes mean $\langle X_n\rangle = \frac{N_0 - N_1}{N_{\text{shots}}}$ and standard error $\sigma_X = \sqrt{\frac{1 - \langle X\rangle^2}{N_{\text{shots}}}}$. |
| `compute_correlations_from_counts(counts, node_pairs)` | `dict, tuple` | `dict[str, float]` | Evaluates 2-qubit parity correlations $\langle X_i X_j\rangle = \frac{1}{M}\sum (-1)^{b_i \oplus b_j}$. |
| `estimate_phase_from_expectation(exp_val, amplitude)` | `float, float` | `float` (radians) | Inverts $\langle X\rangle = A \cos(\phi) \implies \phi = \arccos\left(\text{clip}\left(\frac{\langle X\rangle}{A}, -1, 1\right)\right)$. |
| `compute_clock_offset_estimate(phase_i, phase_j, omega)` | `float, float, float` | `float` (seconds) | Calculates relative clock skew $\Delta t_{ij} = \frac{\phi_j - \phi_i}{\omega}$. |
| `extract_clock_skew_from_oscillation(times, exp_vals, omega, node)` | `ndarray, ndarray, float, str` | `dict` | Robust non-linear fit to $f(t) = A_n \cos(\omega t - \Phi)$. Preserves the theoretical sign of $A_n$ to eliminate $\pm\pi$ branch ambiguity, extracting clock skew $\hat{\theta} = \frac{\Phi}{\omega}$. |
| `compute_normalized_qcs_signal(expectations)` | `dict[str, (mean, err)]` | `tuple[float, float]` | Synthesizes multi-party unified signal per Eq. (39): $\bar{f}(t) = \frac{1}{N-1}\sum_{n=2}^N \frac{\langle X_n\rangle}{A_n}$. |

---

## 4. `core/noise.py` — Realistic Quantum Noise Models

### Theoretical Purpose
Simulates environmental and hardware imperfections using Qiskit Aer's `NoiseModel`. Accounts for fiber attenuation and depolarization, memory dephasing during transit delays, gate depolarization, and measurement readout errors.

> [!warning] Physical Coherence Constraint
> Transverse dephasing time $T_2$ is fundamentally bounded by longitudinal relaxation time $T_1$:
> $$T_2 \le 2 T_1$$
> Handled automatically in `build_thermal_relaxation_error()` by setting `effective_t2 = min(t2, 2.0 * t1)`.

### Noise Channels
1. **Memory Thermal Relaxation**:
   Simulates decoherence while qubits dwell in quantum memory awaiting photon arrival and classical feedforward:
   $$t_{\text{wait}} = t_{\text{meas}} - t_{\text{photon\_arr}}$$
   (v0.2) Channels are now inserted explicitly in the circuit via `QCSNoiseSpec` (fibre transit before Alice's measurement, memory dwell before precession, depolarizing after each local gate); loss, dark counts and readout errors are applied per shot by `apply_detection_model`. The 'id'-based NoiseModel builders are deprecated.
2. **Fiber Channel Depolarizing Error**:
   Photon transmission over fiber distance $L$ (km) suffers depolarization at rate $\lambda$:
   $$p_{\text{depol}} = 1 - (1 - \lambda)^L$$
3. **Gate Depolarizing Noise**:
   Single-qubit depolarizing error added to gates `['h', 'rz', 'z']` across all qubits.
4. **Readout Measurement Misclassification**:
   Asymmetric readout confusion matrix parameterized by $P(0\to 1)$ and $P(1\to 0)$.

### Presets Dictionary: `EXPERIMENTS`
Defined for the hardware ablation study in [[experiments#4. run_noise_study.py — Hardware Noise Characterization|run_noise_study.py]]:
- `"ideal"`: Noise-free baseline.
- `"depolarizing"`: Gate depolarizing only.
- `"thermal"`: Thermal relaxation only ($T_1=100\,\mu\text{s}, T_2=80\,\mu\text{s}$).
- `"readout"`: Readout error only ($P(0\to 1)=1\%, P(1\to 0)=2\%$).
- `"all_1q"`: All single-qubit error mechanisms.
- `"full_device"`: Single-qubit errors + two-qubit CX depolarizing error ($1\%$) + readout errors.

`run_noise_study.py` skips `"shots_only"` (same flags as `"ideal"`) and `"full_device"` (the QCS circuit has no CX gate, so it equals `"all_1q"`).

---

## 5. `core/analysis.py` — Fitting, Allan Deviation & Error Bounds

### Theoretical Purpose
Provides mathematical fitting functions, overlapping Allan deviation for clock stability, and analytical error bounds matching Oujaa et al. Section "ERROR ANALYSIS".

### Key Functions
| Function | Mathematical Formulation | Description |
|:---|:---|:---|
| `cosine_model(t, A, omega, phi, C)` | $f(t) = A \cos(\omega t + \phi) + C$ | Undamped model for oscillation fitting. |
| `damped_cosine(t, A, phi, Tc, omega)` | $f(t) = A \exp\left(-\frac{t}{T_c}\right) \cos(\omega t + \phi)$ | Damped model capturing memory coherence decay $T_c$. |
| `fit_oscillation_curve(times, exp_vals, ...)` | SciPy `curve_fit` with bounded Levenberg-Marquardt | Extracts fitted amplitude, frequency, phase shift, offset, and RMSE. |
| `compute_allan_deviation(phase_or_freq, rate)` | $\sigma_y^2(\tau) = \frac{1}{2 m^2 (N - 2m)} \sum_{k=1}^{N - 2m} (y_{k + 2m} - 2 y_{k+m} + y_k)^2$ | Overlapping Allan deviation characterizing frequency stability across averaging intervals $\tau$. |
| `preskill_error_bound(n_shots, fidelity, omega, t2, wait_time)` | $\delta t = \frac{1}{\omega} \sqrt{\frac{1}{2M\eta} + 4(1 - F_{\text{super}})}$ | Theoretical timing uncertainty bound per Oujaa et al. Eq. (9). |

> [!math] Equation (9) Verification
> The theoretical bound combines SQL shot-noise and the Preskill phase offset:
> $$\delta t \approx \sqrt{\delta t_{\text{SQL}}^2 + \delta t_F^2}$$
> Benchmarked in [[experiments#2. run_preskill_benchmark.py — Eq. (9) Timing-Error Benchmark|run_preskill_benchmark.py]] and plotted in [[data_and_figures#2.3 qcs_preskill_error_scaling.png|qcs_preskill_error_scaling.png]].
