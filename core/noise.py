"""Noise models for QCS simulation using Qiskit Aer with realistic fiber network physics."""

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple, Union
import numpy as np
from qiskit_aer.noise import (
    NoiseModel,
    ReadoutError,
    depolarizing_error,
    pauli_error,
    thermal_relaxation_error,
)

# Mapping of node names to qubit indices (single source of truth: core.measurement)
from qcs_simulation.core.measurement import NODE_INDEX_MAP as NODE_QUBIT_MAP  # noqa: E402


@dataclass
class FiberLinkNoiseParams:
    """Physical parameters governing photon propagation through optical fiber and memory interface.

    Attributes:
        attenuation_db_per_km: Optical fiber loss rate at 1550 nm (dB/km). Standard SMF-28 is ~0.18-0.20 dB/km.
        dephasing_length_km: Characteristic fiber phase dephasing length L_dephase (km).
        depolarizing_rate_per_km: Depolarizing probability rate per km from polarization mode dispersion (PMD).
        transduction_fidelity: Insertion / transduction fidelity when storing photon into stationary matter memory.
        transduction_efficiency: Probability of successfully coupling photon into matter memory.
        detector_efficiency: Quantum efficiency of single-photon detector (e.g. SNSPD).
        dark_count_rate: Probability of detector dark count per detection gate window.
    """
    attenuation_db_per_km: float = 0.20
    dephasing_length_km: float = 40.0
    depolarizing_rate_per_km: float = 0.0005
    transduction_fidelity: float = 0.98
    transduction_efficiency: float = 0.80
    detector_efficiency: float = 0.90
    dark_count_rate: float = 1e-5


# Link presets. "uncompensated": passive fibre, 40 km phase-dephasing length (original
# project default). "stabilized": active polarisation/phase compensation as in deployed
# entanglement-distribution testbeds (raw pair fidelity ~0.95-0.98 over tens of km).
LINK_PRESETS = {
    "uncompensated": FiberLinkNoiseParams(),
    "stabilized": FiberLinkNoiseParams(dephasing_length_km=400.0, depolarizing_rate_per_km=0.0002,
                                       transduction_fidelity=0.99),
}


def compute_fiber_transmission(
    distance_km: float,
    params: Optional[FiberLinkNoiseParams] = None,
) -> float:
    """Calculate optical fiber power transmission fraction eta_fiber = 10^(-alpha * L / 10).

    Args:
        distance_km: Physical fiber distance in kilometers.
        params: Optional FiberLinkNoiseParams specification.

    Returns:
        float: Transmission fraction in [0, 1].
    """
    if params is None:
        params = FiberLinkNoiseParams()
    return float(10.0 ** (-params.attenuation_db_per_km * distance_km / 10.0))


def compute_overall_link_efficiency(
    distance_km: float,
    params: Optional[FiberLinkNoiseParams] = None,
) -> float:
    """Calculate end-to-end photon transmission probability:
    eta_total = eta_fiber * eta_transduction * eta_detector.

    Args:
        distance_km: Physical fiber distance in kilometers.
        params: Optional FiberLinkNoiseParams specification.

    Returns:
        float: Overall transmission and detection probability.
    """
    if params is None:
        params = FiberLinkNoiseParams()
    eta_fiber = compute_fiber_transmission(distance_km, params)
    return float(eta_fiber * params.transduction_efficiency * params.detector_efficiency)


def build_fiber_transit_error(
    distance_km: float,
    params: Optional[FiberLinkNoiseParams] = None,
):
    """Build single-pass quantum error channel experienced by a flying qubit over fiber distance L.

    Combines:
        1. Fiber phase dephasing (Pauli-Z dephasing channel) from acoustic/thermal optical path variations.
        2. Fiber polarization mode dispersion (PMD) depolarization.
        3. Quantum memory interface insertion infidelity (photonic to matter qubit transduction).

    Detector dark counts are NOT a quantum channel: they are handled per shot in the
    detection model (`core.measurement.apply_detection_model`), where a dark click yields a
    uniformly random bit on an otherwise lost shot.

    Args:
        distance_km: Physical fiber distance in kilometers.
        params: Optional FiberLinkNoiseParams specification.

    Returns:
        QuantumError or None: Composite single-qubit channel error.
    """
    if distance_km <= 0.0:
        return None
    if params is None:
        params = FiberLinkNoiseParams()

    # 1. Phase dephasing Z-channel: p_Z = 0.5 * (1 - exp(-L / L_dephase))
    p_z = 0.5 * (1.0 - float(np.exp(-distance_km / params.dephasing_length_km)))
    p_z = float(np.clip(p_z, 0.0, 0.5))
    err_z = pauli_error([("Z", p_z), ("I", 1.0 - p_z)])

    # 2. PMD depolarization: p_depol = 1 - exp(-rate * L)
    p_depol = 1.0 - float(np.exp(-params.depolarizing_rate_per_km * distance_km))
    p_depol = float(np.clip(p_depol, 0.0, 0.75))

    # 3. Transduction insertion error: p_insert = 4/3 * (1 - F_transduction)
    p_insert = (4.0 / 3.0) * max(0.0, 1.0 - params.transduction_fidelity)
    p_insert = float(np.clip(p_insert, 0.0, 0.75))

    # Combine depolarizing terms (independent channels compose to 1-(1-p1)(1-p2))
    p_total_depol = min(0.75, 1.0 - (1.0 - p_depol) * (1.0 - p_insert))
    err_depol = depolarizing_error(p_total_depol, 1)

    return err_z.compose(err_depol)


def build_gate_error(p: float):
    """Single-qubit depolarizing channel applied after each local gate (None if p <= 0)."""
    return depolarizing_error(p, 1) if p > 0.0 else None


@dataclass
class QCSNoiseSpec:
    """Physical noise configuration consumed by `build_qcs_circuit` and the detection model.

    Channels are inserted *explicitly* in the circuit at the point where they physically
    act (fibre transit before Alice's measurement, memory dwell before the receiver's
    measurement, depolarisation after each local gate). Loss, dark counts and readout
    error are applied per shot in post-processing.

    Attributes:
        fiber_lengths_km: Receiver -> fibre length the receiver's qubit travels (km).
            Use 0 / omit when the resource was prepared in advance (stored in memory).
        wait_times_s: Receiver -> memory dwell time before measurement (s).
        link_params: Fibre / transduction / detector parameters.
        t1, t2: Memory relaxation times (s).
        gate_error: Single-qubit depolarizing probability per local gate.
        readout_error: (P(0->1), P(1->0)).
        include_loss: Whether to herald shots with the link efficiency (photon loss).
    """
    fiber_lengths_km: Dict[str, float] = field(default_factory=dict)
    wait_times_s: Dict[str, float] = field(default_factory=dict)
    link_params: FiberLinkNoiseParams = field(default_factory=FiberLinkNoiseParams)
    t1: float = 1.0
    t2: float = 0.1
    gate_error: float = 0.0
    readout_error: Optional[Tuple[float, float]] = None
    include_loss: bool = True

    def transit_error(self, node: str):
        """Fibre-transit channel for `node`'s qubit (length from `fiber_lengths_km`, 0 if absent)."""
        return build_fiber_transit_error(self.fiber_lengths_km.get(node, 0.0), self.link_params)

    def dwell_error(self, node: str):
        """Memory-dwell (T1/T2) channel for `node` (wait from `wait_times_s`, 0 if absent)."""
        return build_memory_dwell_error(self.wait_times_s.get(node, 0.0), t1=self.t1, t2=self.t2)

    def efficiencies(self, nodes) -> Dict[str, float]:
        """Per-node heralding efficiency eta_n = eta_fiber * eta_transduction * eta_detector."""
        if not self.include_loss:
            return {n: 1.0 for n in nodes}
        p = self.link_params
        out = {}
        for n in nodes:
            length = self.fiber_lengths_km.get(n, 0.0)
            eta_f = compute_fiber_transmission(length, p) if length > 0 else 1.0
            eta_t = p.transduction_efficiency if length > 0 else 1.0
            out[n] = eta_f * eta_t * p.detector_efficiency
        return out


def build_memory_dwell_error(wait_time: float, t1: float = 1.0, t2: float = 0.1):
    """Construct thermal relaxation error for quantum memory dwell time bounded by T2 <= 2*T1.

    Args:
        wait_time: Dwell duration spent in memory (seconds).
        t1: Longitudinal relaxation time (seconds).
        t2: Pure dephasing / coherence time (seconds).

    Returns:
        QuantumError or None: Qiskit thermal relaxation error, or None if wait_time <= 0.
    """
    if wait_time <= 0.0:
        return None
    effective_t2 = min(t2, 2.0 * t1)
    return thermal_relaxation_error(t1=t1, t2=effective_t2, time=wait_time)


def build_thermal_relaxation_error(t1: float, t2: float, wait_time: float):
    """Backward-compatible alias for build_memory_dwell_error."""
    return build_memory_dwell_error(wait_time=wait_time, t1=t1, t2=t2)


def build_realistic_network_noise_model(  # legacy: noise attached to 'id' markers
    fiber_lengths_km: Dict[str, float],
    wait_times: Optional[Dict[str, float]] = None,
    link_params: Optional[FiberLinkNoiseParams] = None,
    t1: float = 1.0,
    t2: float = 0.1,
    gate_depolarizing_error: float = 1e-3,
    readout_error_rates: Optional[Tuple[float, float]] = (0.01, 0.02),
) -> NoiseModel:
    """DEPRECATED (legacy): attaches link noise to 'id' gates.

    `build_qcs_circuit` no longer emits 'id' markers; channels are inserted explicitly via
    `QCSNoiseSpec`. This NoiseModel therefore only contributes its gate and readout errors to
    current circuits. Kept for backwards compatibility.

    Build a Qiskit Aer NoiseModel for the QCS network.

    Features:
        1. Single-pass fiber transit error (dephasing + PMD + transduction) attached to 'id'
           for each receiver qubit according to its link distance.
        2. True quantum memory holding dwell error (T1, T2) attached to 'id' for each receiver.
        3. Local gate depolarizing error (e.g. 0.1%) attached only to local gates ('h', 'rz', 'z').
        4. Realistic readout measurement error.

    Args:
        fiber_lengths_km: Dictionary mapping node names to link distance in km.
        wait_times: Optional dictionary mapping node names to memory dwell duration in seconds.
        link_params: Optional FiberLinkNoiseParams configuration.
        t1: Quantum memory T1 relaxation time in seconds.
        t2: Quantum memory T2 coherence time in seconds.
        gate_depolarizing_error: Single-qubit local gate error rate.
        readout_error_rates: Tuple (P(0->1), P(1->0)) for readout error.

    Returns:
        NoiseModel: Configured Aer noise model.
    """
    if link_params is None:
        link_params = FiberLinkNoiseParams()

    noise_model = NoiseModel()

    # 1 & 2: Single-pass fiber channel transit + memory holding dwell on 'id'
    for node_name, length_km in fiber_lengths_km.items():
        if node_name not in NODE_QUBIT_MAP:
            continue
        qubit_idx = NODE_QUBIT_MAP[node_name]

        transit_err = build_fiber_transit_error(length_km, link_params)

        wait_s = wait_times.get(node_name, 0.0) if wait_times else 0.0
        dwell_err = build_memory_dwell_error(wait_s, t1=t1, t2=t2)

        if transit_err is not None and dwell_err is not None:
            link_err = transit_err.compose(dwell_err)
        elif transit_err is not None:
            link_err = transit_err
        elif dwell_err is not None:
            link_err = dwell_err
        else:
            link_err = None

        if link_err is not None:
            noise_model.add_quantum_error(link_err, ["id"], [qubit_idx])

    # 3: Local gate depolarizing error
    if gate_depolarizing_error > 0.0:
        gate_err = depolarizing_error(gate_depolarizing_error, 1)
        noise_model.add_all_qubit_quantum_error(gate_err, ["h", "rz", "z"])

    # 4: Measurement readout errors
    if readout_error_rates is not None:
        p01, p10 = readout_error_rates
        if p01 > 0.0 or p10 > 0.0:
            ro_error = ReadoutError([
                [1.0 - p01, p01],
                [p10, 1.0 - p10],
            ])
            noise_model.add_all_qubit_readout_error(ro_error)

    return noise_model


def build_aer_noise_model(
    wait_times: Optional[Dict[str, float]] = None,
    t1: float = 1.0,
    t2: float = 0.1,
    fiber_lengths_km: Optional[Dict[str, float]] = None,
    depolarizing_rate_per_km: float = 0.001,
    gate_depolarizing_error: float = 0.0,
    readout_error_rates: Optional[Tuple[float, float]] = None,
) -> NoiseModel:
    """DEPRECATED (legacy, see build_realistic_network_noise_model): use QCSNoiseSpec instead."""
    lengths = fiber_lengths_km or {"Bob": 10.0, "Charlie": 20.0, "Dave": 15.0}
    link_params = FiberLinkNoiseParams(depolarizing_rate_per_km=depolarizing_rate_per_km)
    return build_realistic_network_noise_model(
        fiber_lengths_km=lengths,
        wait_times=wait_times,
        link_params=link_params,
        t1=t1,
        t2=t2,
        gate_depolarizing_error=gate_depolarizing_error,
        readout_error_rates=readout_error_rates,
    )


def build_hardware_noise_model(
    depol: bool = False,
    thermal: bool = False,
    readout: bool = False,
    cx: bool = False,
    gate_error: float = 1e-3,
    cx_error: float = 1e-2,
    t1: float = 100e3,
    t2: float = 80e3,
    single_qubit_gate_time: float = 50,
    readout_p0to1: float = 0.01,
    readout_p1to0: float = 0.02,
) -> NoiseModel:
    """Exact device hardware noise model generator matching qcs_noise_study.py.

    Args:
        depol: Enable depolarizing error on single-qubit gates.
        thermal: Enable thermal relaxation on single-qubit gates.
        readout: Enable readout measurement errors.
        cx: Enable two-qubit CX depolarizing error.
        gate_error: Single-qubit depolarizing error probability.
        cx_error: Two-qubit depolarizing error probability.
        t1: T1 relaxation time (nanoseconds).
        t2: T2 dephasing time (nanoseconds).
        single_qubit_gate_time: Single-qubit gate duration (nanoseconds).
        readout_p0to1: Probability of 0 being misidentified as 1.
        readout_p1to0: Probability of 1 being misidentified as 0.

    Returns:
        NoiseModel: Configured hardware noise model.
    """
    noise_model = NoiseModel()
    depol_1q = depolarizing_error(gate_error, 1) if depol else None
    thermal_1q = thermal_relaxation_error(t1, t2, single_qubit_gate_time) if thermal else None

    if depol_1q and thermal_1q:
        total_1q = depol_1q.compose(thermal_1q)
    elif depol_1q:
        total_1q = depol_1q
    elif thermal_1q:
        total_1q = thermal_1q
    else:
        total_1q = None

    if total_1q:
        for g in ["x", "z", "h", "rz", "p"]:
            noise_model.add_all_qubit_quantum_error(total_1q, [g])

    if cx:
        depol_2q = depolarizing_error(cx_error, 2)
        noise_model.add_all_qubit_quantum_error(depol_2q, ["cx"])

    if readout:
        ro_error = ReadoutError([
            [1 - readout_p0to1, readout_p0to1],
            [readout_p1to0, 1 - readout_p1to0],
        ])
        noise_model.add_all_qubit_readout_error(ro_error)

    return noise_model


# Preset configurations for hardware noise study comparison
EXPERIMENTS = {
    "ideal": {},
    "shots_only": {},
    "depolarizing": {"depol": True},
    "thermal": {"thermal": True},
    "readout": {"readout": True},
    "all_1q": {"depol": True, "thermal": True, "readout": True},
    "full_device": {"depol": True, "thermal": True, "readout": True, "cx": True},
}


# High-level presets for quick simulation setup
NOISE_PRESETS = {
    "ideal": lambda: NoiseModel(),
    "low_noise": lambda: build_aer_noise_model(
        wait_times={"Bob": 1e-4, "Charlie": 2e-4, "Dave": 1.5e-4},
        t1=10.0,
        t2=1.0,
        depolarizing_rate_per_km=0.0001,
    ),
    "realistic": lambda: build_aer_noise_model(
        wait_times={"Bob": 5e-4, "Charlie": 1e-3, "Dave": 7.5e-4},
        t1=1.0,
        t2=0.1,
        fiber_lengths_km={"Bob": 10.0, "Charlie": 20.0, "Dave": 15.0},
        depolarizing_rate_per_km=0.001,
    ),
}
