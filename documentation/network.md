---
title: Network Package Documentation
aliases:
  - Network Package
  - SeQUeNCe Network Simulation
  - qcs_simulation.network
tags:
  - network
  - network/sequence
  - simulation/discrete-event
  - topology
created: 2026-10-31
status: complete
type: module
---

> [!abstract] Navigation & Context
> 🏠 **[[README|Knowledge Vault Home]]** | 🧭 **Canvas:** [[qcs_architecture.canvas|Interactive Architecture Map]]  
> ⬅️ **Previous:** [[core|Core Quantum Package]] | ➡️ **Next:** [[utils|Utilities Package]]  
> **Related:** [[experiments|Experiments Runner]] | [[data_and_figures|Generated Figures]]

# Network Package Documentation (`qcs_simulation.network`)

The `network` package bridges the **SeQUeNCe** discrete-event quantum network simulator with the quantum computational circuit execution in **Qiskit Aer**. It simulates spatial node separations, optical fiber transit delays, classical signaling latency, quantum memory holding decoherence, and independent asynchronous clock offsets.

---

## 1. Network Topology & Spatial Architecture

The network simulates a metropolitan-scale 4-node quantum star network centered at Alice:

```mermaid
graph TD
    Alice["Alice (Master Node / Node 1)<br/>Quantum Transmitter & Classical Master"]
    
    Bob["Bob (Receiver 1 / Node 2)<br/>Distance: 10 km (Delay: ~49 µs)<br/>Group I (A = +1/3)"]
    Charlie["Charlie (Receiver 2 / Node 3)<br/>Distance: 20 km (Delay: ~98 µs)<br/>Group II (A = -2/3)"]
    Dave["Dave (Receiver 3 / Node 4)<br/>Distance: 15 km (Delay: ~73 µs)<br/>Group II (A = -2/3)"]

    Alice == "Quantum Channel (10 km)" ==> Bob
    Alice -. "Classical Feedforward (10 km)" .-> Bob

    Alice == "Quantum Channel (20 km)" ==> Charlie
    Alice -. "Classical Feedforward (20 km)" .-> Charlie

    Alice == "Quantum Channel (15 km)" ==> Dave
    Alice -. "Classical Feedforward (15 km)" .-> Dave
```

> [!tip] Physical Channel Transit
> Speed of light in standard silica optical fiber (SMF-28, refractive index $n \approx 1.4682$) is:
> $$v_{\text{fiber}} = \frac{c}{n} \approx 2.042 \times 10^8\text{ m/s} \quad (\approx 4.90\,\mu\text{s/km})$$
> Flight delays across the star network:
> - **Bob ($10\text{ km}$)**: $\tau_{\text{flight}} \approx 48.97\,\mu\text{s}$
> - **Charlie ($20\text{ km}$)**: $\tau_{\text{flight}} \approx 97.94\,\mu\text{s}$
> - **Dave ($15\text{ km}$)**: $\tau_{\text{flight}} \approx 73.45\,\mu\text{s}$

---

## 2. `network/channels.py` — Optical Channel Factory

### Channel Models
- **`QuantumChannel`**: Simulates photon propagation delay and optical attenuation ($\alpha = 0.2\text{ dB/km}$ standard at $1550\text{ nm}$).
- **`ClassicalChannel`**: Simulates classical control and feedforward packet propagation speed.

### Factory Function
```python
def create_qcs_channel_pair(
    timeline: Timeline,
    sender_name: str,
    receiver_name: str,
    distance_km: float,
    fiber_attenuation_db_per_km: float = 0.2,
) -> Tuple[QuantumChannel, ClassicalChannel]:
```

> [!math] Attenuation Unit Conversion
> Converts fiber attenuation from engineering units ($\text{dB/km}$) to SeQUeNCe linear attenuation loss per meter:
> $$\alpha_{\text{linear}} = \frac{\alpha_{\text{dB/km}}}{1000}$$
> Returned paired channels share identical lengths and endpoints.

---

## 3. `network/node.py` — Network Node Implementations

### Messaging Protocols
1. **`QCSMessageType` (Enum)**:
   - `FEEDFORWARD`: Message tag identifying packets carrying Alice's measurement bit.
2. **`QCSFeedForwardMessage(Message)`**:
   - SeQUeNCe classical message subclass carrying:
     - `receiver`: Name of recipient node.
     - `alice_outcome`: Measurement bit ($0$ or $1$).
     - `round_id`: Simulation round identifier.
     - `emission_time_ps`: Timeline picosecond epoch when Alice transmitted.

### `QCSAliceNode(Node)`
The central master transmitter node:
- **`broadcast_feedforward(receivers, alice_outcome, round_id)`**:
  Transmits `QCSFeedForwardMessage` across classical channels to all receiver nodes and logs timing in `round_history`.

### `QCSReceiverNode(Node)`
Receiver nodes (Bob, Charlie, Dave) representing remote clocks:
- **Independent Local Oscillator**: Houses a [`LocalClock`](utils.md#1-utilsclockspy) instance exhibiting initial bias $\theta_0$, frequency drift $\alpha$ (ppm), and Gaussian jitter $\sigma$.
- **Quantum Memory**: Houses a SeQUeNCe `MemoryArray` with dephasing coherence time $T_2$ (`coherence_time_s = 0.1 s`).
- **Discrete-Event Scheduling**:
  - `on_qubit_arrived(round_id)`: Records the exact timeline picosecond epoch when the photon reaches the receiver detector.
  - `receive_message(src, msg)`: Records classical feedforward arrival.
  - `schedule_local_measurement(round_id, local_target_time_s, base_arrival_ps)`:
    Converts receiver's nominal local target time into true physical simulation time:
    $$t_{\text{true}} = \frac{t_{\text{local}} - \theta_0}{1 + \alpha}$$
    Schedules discrete-event callback `execute_local_measurement` on SeQUeNCe timeline.
  - `execute_local_measurement(round_id, true_precession_s)`:
    Fires at the measurement epoch. Computes the memory dwell time:
    $$t_{\text{wait}} = t_{\text{meas}} - t_{\text{qubit\_arr}}$$
    Logs telemetry records (`t_meas_ps`, `t_meas_true_s`, `t_meas_local_s`, `memory_wait_s`).

---

## 4. `network/topology.py` — Star Topology Builder

### Class: `QCSTopology`
Encapsulates:
- `timeline`: Shared SeQUeNCe discrete-event `Timeline`.
- `alice`: Master transmitter node.
- `receivers`: Dict of `QCSReceiverNode` instances (`Bob`, `Charlie`, `Dave`).
- `quantum_channels` / `classical_channels`: Connected channel pairs.
- `config`: Topology configuration [[utils#2. utils/config.py — Configuration & Metrology Standards|QCSConfig]].

### Factory Function
```python
def build_qcs_star_topology(
    timeline: Timeline,
    config: Optional[QCSConfig] = None,
    clock_params: Optional[Dict[str, Dict]] = None,
) -> QCSTopology:
```
- Instantiates Alice and all 3 receivers.
- Configures default channel lengths: Bob ($10\text{ km}$), Charlie ($20\text{ km}$), Dave ($15\text{ km}$).
- Attaches independent clocks and connects channel endpoints via `set_ends(alice, receiver.name)`.

---

## 5. `network/protocol.py` — Protocol Orchestrator

### Class: `QCSProtocol`
Coordinates discrete-event network simulation on SeQUeNCe and dynamic quantum circuit execution on Qiskit Aer.

### Execution Workflow (`run_round`)
```mermaid
flowchart TD
    A["Start Round (round_id, target_local_times)"] --> B["1. Emit Photons on Timeline (t_emit)"]
    B --> C["2. Schedule Photon Arrivals at Receivers<br/>Flight time = distance / c_fiber"]
    B --> D["3. Alice Classical Broadcast<br/>Packet transit + 1 µs FPGA latency"]
    C & D --> E["4. Receivers Schedule Local Measurements<br/>t_true = local_to_true(t_target)"]
    E --> F["5. Timeline.run()<br/>Advances SeQUeNCe discrete events until resolved"]
    F --> G["6. Harvest Telemetry<br/>Extract memory dwell times & true precession durations"]
    G --> H["7. Synthesize Dynamic Circuit<br/>build_qcs_circuit(times=true_precessions, alice_outcome=None)"]
    H --> I["8. Build Dynamic Aer NoiseModel<br/>thermal_relaxation(t_wait), depolarizing(L_fiber)"]
    I --> J["9. AerSimulator.run(qc, shots)<br/>Dynamic per-shot if_test conditional feedforward"]
    J --> K["10. Return Round Telemetry & Measured Expectations"]
```

> [!theory] Dynamic Quantum Execution
> By setting `alice_outcome=None` in `build_qcs_circuit()`, Qiskit Aer evaluates Alice's measurement for each individual shot and conditionally branches (`qc.if_test`) to apply the receiver $Z$-correction.
> Furthermore, the memory dwell duration $t_{\text{wait}}$ harvested from SeQUeNCe directly sets the thermal relaxation decoherence error in Qiskit Aer, faithfully bridging discrete-event network latency with quantum noise physics.

---

## v0.2 changes — realistic timing

> [!bug] Fixed: picosecond unit error
> SeQUeNCe's `light_speed` is in **m/ps**. The old protocol computed `(distance / light_speed) * 1e12`, putting events at ~5×10¹⁹ ps; under a finite `Timeline(stop_time)` no measurement event ever fired (the old test passed vacuously).

- **Channels** (`channels.py`): quantum channel with `light_speed = 2.042e-4 m/ps` (SMF-28); classical delay = same fibre flight time + 1 µs processing (SeQUeNCe's default used vacuum speed + 10 µs).
- **Round timeline** (`protocol.py`): Alice measures at master time $T_0 = t_{\text{emit}} + $ margin (> longest flight); receiver $n$ triggers when its *local* clock reads $T_0 + t_k$ (`QCSReceiverNode.schedule_local_measurement`), so the trigger inherits offset, drift and jitter. Precession fed to the circuit $= t_n^{\text{true}} - T_0$ (float seconds; the integer-ps timeline only orders events).
- **Ground truth**: `true_clock_offsets_s` = clock offset at the measurement instant ($\theta_0 + \alpha t$ + jitter).
- **Feed-forward**: Alice's broadcast travels over the SeQUeNCe classical channel; `result_latency_s` reports when each receiver's result becomes usable (≈ 50–100 µs on the 10/20/15 km star). Per-copy correction is applied in the circuit (`if_test`), equivalent to the paper's classical sign correction.
- **Resource modes**: `direct` (|S⟩ prepared at Alice, receivers' qubits cross the fibres), `prepared` (density matrix from `core.preparation`, in local frames), `unpurified` (|S⟩ in Alice's frame read in independent receiver frames).
- **Detection**: per-shot heralding with η = fibre × transduction × detector, dark counts as random clicks, readout flips; expectations use heralded shots only.
- **N parties**: `build_qcs_star_topology(num_parties=N)`.
- **Persistent timelines**: `run_round(start_time_s=...)` schedules rounds at chosen epochs for tracking studies.
