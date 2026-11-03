"""Quantum circuit builder for Singlet-based Quantum Clock Synchronization."""

from typing import Dict, List, Optional, Union
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qcs_simulation.core.states import four_qubit_supersinglet_vector


def build_qcs_circuit(
    times: Union[Dict[str, float], List[float]],
    omega: float = 1.0,
    epsilon: float = 0.0,
    alice_outcome: Optional[int] = None,
    measure_receivers: bool = True,
    measure_alice: bool = True,
    include_channel_step: bool = True,
) -> QuantumCircuit:
    """Construct the 4-party QCS quantum circuit.

    Qubit mapping:
        - Qubit 0: Alice (Master node)
        - Qubit 1: Bob (Receiver 1)
        - Qubit 2: Charlie (Receiver 2)
        - Qubit 3: Dave (Receiver 3)

    Protocol flow:
        1. Initialize 4 qubits in the |ψ0⟩ supersinglet state.
        2. Optical fiber transit step (single-pass channel marker for receivers).
        3. Optional Preskill phase injection Rz(2*epsilon) on Alice (uncalibrated frame).
        4. Alice measures in the X basis (H + Measure).
        5. Conditional Z correction applied to receivers based on Alice outcome.
        6. Receivers undergo free precession under local Hamiltonians H_i = (ħω/2) Z_i.
        7. Receivers measure in the X basis (H + Measure).

    Args:
        times: Precession durations for [Bob, Charlie, Dave] as a list of 3 floats,
            or a dictionary mapping node names to durations.
        omega: Nominal angular frequency (rad/s).
        epsilon: Controlled Preskill phase injection angle (radians).
        alice_outcome: If pre-determined (0 or 1), applies feed-forward Z statically.
            If None (default), dynamic if_test is used based on Alice measurement.
        measure_receivers: Whether to add Hadamard and measurement gates on receivers.
        measure_alice: Whether to measure Alice in the X basis.
        include_channel_step: Whether to insert identity channel markers for receivers
            to undergo single-pass fiber transit noise.

    Returns:
        QuantumCircuit: Constructed Qiskit circuit.

    Raises:
        ValueError: If times list does not contain 1, 3, or 4 elements.
    """
    if isinstance(times, dict):
        t_b = times.get("Bob", 0.0)
        t_c = times.get("Charlie", 0.0)
        t_d = times.get("Dave", 0.0)
    elif isinstance(times, (list, tuple)):
        if len(times) == 1:
            t_b = t_c = t_d = float(times[0])
        elif len(times) == 3:
            t_b, t_c, t_d = [float(t) for t in times]
        elif len(times) == 4:
            # First element is Alice (no precession), then B, C, D
            _, t_b, t_c, t_d = [float(t) for t in times]
        else:
            raise ValueError("times list must contain 1, 3, or 4 elements.")
    else:
        t_b = t_c = t_d = float(times)

    qr = QuantumRegister(4, name="q")
    cr = ClassicalRegister(4, name="c")
    qc = QuantumCircuit(qr, cr)

    # 1. State preparation in total-spin singlet
    psi = four_qubit_supersinglet_vector()
    qc.initialize(psi, qr)

    # 1b. Single-pass optical fiber transit and memory interface (receiver qubits)
    if include_channel_step:
        for q_idx in [1, 2, 3]:
            qc.id(qr[q_idx])

    # 2. Controlled Preskill phase injection (uncalibrated reference frame)
    if epsilon != 0.0:
        qc.rz(2.0 * epsilon, qr[0])

    # 3. Alice measurement in X basis (Hadamard -> computational basis)
    if measure_alice:
        qc.h(qr[0])
        qc.measure(qr[0], cr[0])

    # 4. Feed-forward conditional Z correction:
    # If Alice obtained |-> (bit = 1), applying Z on receivers restores the + phase
    if alice_outcome is not None:
        if alice_outcome == 1:
            for q_idx in [1, 2, 3]:
                qc.z(qr[q_idx])
    elif measure_alice:
        # Dynamic circuit condition in Qiskit evaluated per shot by AerSimulator
        with qc.if_test((cr[0], 1)):
            qc.z(qr[1])
            qc.z(qr[2])
            qc.z(qr[3])

    # 5. Free precession under local oscillators: Rz(omega * t)
    # Note: Rz(phi) = exp(-i phi/2 Z)
    if t_b != 0.0:
        qc.rz(omega * t_b, qr[1])
    if t_c != 0.0:
        qc.rz(omega * t_c, qr[2])
    if t_d != 0.0:
        qc.rz(omega * t_d, qr[3])

    # 6. Receiver measurements in X basis
    if measure_receivers:
        for q_idx in [1, 2, 3]:
            qc.h(qr[q_idx])
            qc.measure(qr[q_idx], cr[q_idx])

    return qc
