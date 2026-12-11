"""Quantum circuit builder and shot runner for supersinglet Quantum Clock Synchronization.

Protocol (Oujaa et al. Fig. 1, Steps 5-8), for N parties with Alice = qubit 0:
    1. Prepare the N-qubit resource (|S_N> by default, or any eigenvector of a mixed state).
    2. Fibre transit noise on receiver qubits (only when the resource is distributed directly).
    3. Optional common-mode Preskill phase Rz(2 eps) on Alice ("worst_case_eps" model, D9).
    4. Memory dwell noise on Alice's qubit; Alice measures X (H + measure) and broadcasts her bit
       (her readout error is applied per shot by the network protocol).
    5. Feed-forward: receivers apply Z if Alice's bit is 1 (equivalent to a classical sign flip).
    6. Memory dwell noise; free precession Rz(omega * t_n) on each receiver, where t_n is the
       true elapsed time between Alice's and receiver n's measurement.
    7. Optional receiver frame rotation Rz(phi_n): an *unpurified* resource seen in receiver
       n's independent local phase convention (the Preskill phase problem).
    8. Receivers measure X.
"""

from typing import Dict, List, Optional, Sequence, Union

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit_aer import AerSimulator

from qcs_simulation.core.states import party_names, supersinglet_vector

TimesLike = Union[float, Sequence[float], Dict[str, float]]


def _resolve_times(times: TimesLike, receivers: List[str]) -> Dict[str, float]:
    """Normalise a `times` argument to one precession time per receiver.

    Accepts a scalar (same time for everyone), a dict keyed by receiver name (missing
    receivers default to 0), or a sequence with 1, len(receivers) or len(receivers) + 1
    entries (in the last case the first entry belongs to Alice and is dropped).
    """
    if isinstance(times, dict):
        return {r: float(times.get(r, 0.0)) for r in receivers}
    if isinstance(times, (list, tuple, np.ndarray)):
        vals = [float(t) for t in times]
        if len(vals) == 1:
            return {r: vals[0] for r in receivers}
        if len(vals) == len(receivers):
            return dict(zip(receivers, vals))
        if len(vals) == len(receivers) + 1:  # first entry is Alice (no precession)
            return dict(zip(receivers, vals[1:]))
        raise ValueError(f"times list must contain 1, {len(receivers)} or {len(receivers) + 1} elements.")
    return {r: float(times) for r in receivers}


def build_qcs_circuit(
    times: TimesLike,
    omega: float = 1.0,
    epsilon: float = 0.0,
    alice_outcome: Optional[int] = None,
    measure_receivers: bool = True,
    measure_alice: bool = True,
    include_channel_step: bool = True,
    num_parties: int = 4,
    receiver_phases: Optional[Dict[str, float]] = None,
    initial_state: Optional[np.ndarray] = None,
    noise=None,
) -> QuantumCircuit:
    """Construct the N-party QCS circuit.

    Args:
        times: Precession durations t_n per receiver (dict, list or scalar).
        omega: Clock transition angular frequency (rad/s).
        epsilon: Common-mode Preskill phase (D9 worst-case model); signal -> cos(wt - 2 eps).
        alice_outcome: If 0/1, apply feed-forward statically; None -> dynamic `if_test`.
        measure_receivers: Add H + measurement on receivers.
        measure_alice: Measure Alice in the X basis.
        include_channel_step: Insert fibre transit noise (when `noise` is given).
        num_parties: Even number of parties N.
        receiver_phases: Receiver -> local phase-convention offset phi_n (rad).
        initial_state: Pure statevector (length 2^N). Defaults to |S_N>.
        noise: Optional `QCSNoiseSpec` with explicit quantum channels.

    Returns:
        QuantumCircuit with N qubits and N classical bits (clbit k = party k).
    """
    names = party_names(num_parties)
    receivers = names[1:]
    t_n = _resolve_times(times, receivers)
    phases = receiver_phases or {}

    qr = QuantumRegister(num_parties, name="q")
    cr = ClassicalRegister(num_parties, name="c")
    qc = QuantumCircuit(qr, cr)

    gate_err = None
    if noise is not None and noise.gate_error > 0:
        from qcs_simulation.core.noise import build_gate_error
        gate_err = build_gate_error(noise.gate_error)

    def gate(name: str, q: int, *params):
        getattr(qc, name)(*params, qr[q])
        if gate_err is not None:
            qc.append(gate_err, [qr[q]])

    psi = supersinglet_vector(num_parties) if initial_state is None else np.asarray(initial_state)
    qc.initialize(psi, qr)

    # Fibre transit of the receivers' flying qubits
    if noise is not None and include_channel_step:
        for k, r in enumerate(receivers, start=1):
            err = noise.transit_error(r)
            if err is not None:
                qc.append(err, [qr[k]])

    # Worst-case common-mode Preskill phase (Appendix D9)
    if epsilon != 0.0:
        qc.rz(2.0 * epsilon, qr[0])

    # Alice's own memory: she stores her qubit until her measurement at T0
    if noise is not None:
        err = noise.dwell_error(names[0])
        if err is not None:
            qc.append(err, [qr[0]])

    if measure_alice:
        gate("h", 0)
        qc.measure(qr[0], cr[0])

    # Feed-forward Z correction (equivalent to a classical sign correction)
    if alice_outcome is not None:
        if alice_outcome == 1:
            for k in range(1, num_parties):
                gate("z", k)
    elif measure_alice:
        with qc.if_test((cr[0], 1)):
            for k in range(1, num_parties):
                qc.z(qr[k])
        if gate_err is not None:
            for k in range(1, num_parties):  # error of the (possibly applied) local Z gate
                qc.append(gate_err, [qr[k]])

    for k, r in enumerate(receivers, start=1):
        if noise is not None:
            err = noise.dwell_error(r)
            if err is not None:
                qc.append(err, [qr[k]])
        angle = omega * t_n[r] + phases.get(r, 0.0)
        if angle != 0.0:
            gate("rz", k, angle)

    if measure_receivers:
        for k in range(1, num_parties):
            gate("h", k)
            qc.measure(qr[k], cr[k])
    return qc


def simulate_qcs_shots(
    times: TimesLike,
    shots: int,
    state: Optional[np.ndarray] = None,
    seed: Optional[int] = None,
    num_parties: int = 4,
    **circuit_kwargs,
) -> np.ndarray:
    """Run the QCS circuit and return per-shot bits, shape (shots, N) with column k = party k.

    A mixed resource state rho (2-D array) is simulated exactly by eigendecomposition
    rho = sum_i p_i |v_i><v_i|: shots are split multinomially over the eigenvectors and each
    eigenvector runs as a pure-state circuit (keeps the statevector method and `if_test`).

    Args:
        times: Precession durations per receiver.
        shots: Number of copies M.
        state: None (|S_N>), a statevector, or a density matrix.
        seed: Seed for the multinomial split, the simulator and the shuffle.
        num_parties: N.
        **circuit_kwargs: Passed to `build_qcs_circuit`.
    """
    rng = np.random.default_rng(seed)
    if state is None or np.asarray(state).ndim == 1:
        components = [(1.0, state)]
    else:
        rho = np.asarray(state)
        rho = 0.5 * (rho + rho.conj().T)
        evals, evecs = np.linalg.eigh(rho)
        keep = evals > 1e-12
        probs = evals[keep] / evals[keep].sum()
        components = list(zip(probs, evecs[:, keep].T))
    counts = rng.multinomial(shots, [p for p, _ in components])
    sim = AerSimulator(seed_simulator=int(rng.integers(0, 2**31 - 1)))
    blocks = []
    for (p, vec), n in zip(components, counts):
        if n == 0:
            continue
        qc = build_qcs_circuit(times, num_parties=num_parties, initial_state=vec, **circuit_kwargs)
        mem = sim.run(qc, shots=int(n), memory=True).result().get_memory()
        arr = np.array([list(s.replace(" ", "")) for s in mem], dtype=np.int8)[:, ::-1]
        blocks.append(arr[:, :num_parties])
    bits = np.concatenate(blocks, axis=0)
    rng.shuffle(bits, axis=0)
    return bits
