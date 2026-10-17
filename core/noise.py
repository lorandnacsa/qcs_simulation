"""Noise models for QCS simulation using Qiskit Aer."""

from typing import Dict, Optional, Tuple
from qiskit_aer.noise import (
    NoiseModel,
    ReadoutError,
    depolarizing_error,
    thermal_relaxation_error,
)

# Mapping of QCS network node names to qubit indices in the quantum register
NODE_QUBIT_MAP = {
    "Alice": 0,
    "Bob": 1,
    "Charlie": 2,
    "Dave": 3,
}


def build_thermal_relaxation_error(t1: float, t2: float, wait_time: float):
    """Construct thermal relaxation error bounded by physical limit T2 <= 2*T1.

    Args:
        t1: Longitudinal relaxation time (seconds).
        t2: Pure dephasing / coherence time (seconds).
        wait_time: Dwell duration spent in memory (seconds).

    Returns:
        QuantumError or None: Qiskit thermal relaxation error, or None if wait_time <= 0.
    """
    if wait_time <= 0.0:
        return None
    # Physical validity: T2 cannot exceed 2 * T1
    effective_t2 = min(t2, 2.0 * t1)
    return thermal_relaxation_error(t1=t1, t2=effective_t2, time=wait_time)


def build_aer_noise_model(
    wait_times: Optional[Dict[str, float]] = None,
    t1: float = 1.0,
    t2: float = 0.1,
    fiber_lengths_km: Optional[Dict[str, float]] = None,
    depolarizing_rate_per_km: float = 0.001,
    gate_depolarizing_error: float = 0.0,
    readout_error_rates: Optional[Tuple[float, float]] = None,
) -> NoiseModel:
    """Build a comprehensive Qiskit Aer NoiseModel parameterized by SeQUeNCe timings.

    Args:
        wait_times: Dictionary mapping node names ('Bob', 'Charlie', 'Dave') to
            dwell duration (seconds) spent in quantum memory.
        t1: Longitudinal relaxation time (seconds).
        t2: Pure dephasing / coherence time (seconds).
        fiber_lengths_km: Optional dictionary of channel lengths for each node.
        depolarizing_rate_per_km: Depolarizing error rate per kilometer of fiber.
        gate_depolarizing_error: Error rate for single-qubit gates.
        readout_error_rates: Optional tuple (P(0->1), P(1->0)) for readout errors.

    Returns:
        NoiseModel: Configured Aer noise model.
    """
    noise_model = NoiseModel()

    # 1. Thermal relaxation (memory holding noise)
    if wait_times is not None:
        for node_name, wait_time in wait_times.items():
            if node_name not in NODE_QUBIT_MAP:
                continue
            qubit_idx = NODE_QUBIT_MAP[node_name]
            err = build_thermal_relaxation_error(t1=t1, t2=t2, wait_time=wait_time)
            if err is not None:
                # Add error to single-qubit gates and identity operations on this qubit
                noise_model.add_quantum_error(err, ["id", "rz", "h", "z"], [qubit_idx])

    # 2. Channel depolarizing noise based on distance
    if fiber_lengths_km is not None and depolarizing_rate_per_km > 0.0:
        for node_name, length_km in fiber_lengths_km.items():
            if node_name not in NODE_QUBIT_MAP:
                continue
            qubit_idx = NODE_QUBIT_MAP[node_name]
            # Probabilistic depolarizing channel: p = 1 - exp(-rate * L)
            p_depol = min(1.0 - (1.0 - depolarizing_rate_per_km) ** length_km, 0.75)
            if p_depol > 0.0:
                channel_err = depolarizing_error(p_depol, 1)
                noise_model.add_quantum_error(channel_err, ["id", "h", "rz"], [qubit_idx])

    # 3. Gate depolarizing error (if non-zero)
    if gate_depolarizing_error > 0.0:
        gate_err = depolarizing_error(gate_depolarizing_error, 1)
        noise_model.add_all_qubit_quantum_error(gate_err, ["h", "rz", "z"])

    # 4. Measurement readout errors (if non-zero)
    if readout_error_rates is not None:
        p01, p10 = readout_error_rates
        if p01 > 0.0 or p10 > 0.0:
            ro_error = ReadoutError([
                [1.0 - p01, p01],
                [p10, 1.0 - p10],
            ])
            noise_model.add_all_qubit_readout_error(ro_error)

    return noise_model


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
