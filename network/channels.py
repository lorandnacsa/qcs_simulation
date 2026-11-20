"""Channel factory for the QCS network (SeQUeNCe units: metres and picoseconds)."""

from typing import Tuple

from sequence.kernel.timeline import Timeline
from sequence.components.optical_channel import ClassicalChannel, QuantumChannel

from qcs_simulation.utils.config import FIBER_SPEED_M_PER_S

# Default classical processing latency (FPGA / NIC) added to the fibre flight time
DEFAULT_PROCESSING_LATENCY_PS = 1_000_000  # 1 µs


def fiber_delay_ps(distance_m: float, fiber_speed_m_per_s: float = FIBER_SPEED_M_PER_S) -> int:
    """Fibre flight time in integer picoseconds."""
    return int(round(distance_m / (fiber_speed_m_per_s * 1e-12)))


def create_qcs_channel_pair(
    timeline: Timeline,
    sender_name: str,
    receiver_name: str,
    distance_km: float,
    fiber_attenuation_db_per_km: float = 0.2,
    fiber_speed_m_per_s: float = FIBER_SPEED_M_PER_S,
    processing_latency_ps: int = DEFAULT_PROCESSING_LATENCY_PS,
) -> Tuple[QuantumChannel, ClassicalChannel]:
    """Create a quantum + classical fibre channel pair between two nodes.

    SeQUeNCe conventions: `distance` in metres, `light_speed` in m/ps, `attenuation` in
    dB/m, classical `delay` in ps. The classical delay is the same fibre's flight time plus
    a processing latency (SeQUeNCe's default would use the vacuum speed of light + 10 µs).

    Args:
        timeline: SeQUeNCe Timeline.
        sender_name: Sender node name.
        receiver_name: Receiver node name.
        distance_km: Fibre length (km).
        fiber_attenuation_db_per_km: Loss (dB/km).
        fiber_speed_m_per_s: Group velocity in the fibre (m/s).
        processing_latency_ps: Classical processing latency (ps).

    Returns:
        (QuantumChannel, ClassicalChannel).
    """
    distance_m = distance_km * 1000.0
    light_speed_m_per_ps = fiber_speed_m_per_s * 1e-12
    qc = QuantumChannel(
        name=f"qc_{sender_name}_{receiver_name}",
        timeline=timeline,
        attenuation=fiber_attenuation_db_per_km / 1000.0,
        distance=distance_m,
        light_speed=light_speed_m_per_ps,
    )
    cc = ClassicalChannel(
        name=f"cc_{sender_name}_{receiver_name}",
        timeline=timeline,
        distance=distance_m,
        delay=fiber_delay_ps(distance_m, fiber_speed_m_per_s) + int(processing_latency_ps),
    )
    return qc, cc
