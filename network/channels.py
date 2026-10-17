"""Channel factory and configurations for QCS network simulation."""

from typing import Dict, Tuple
from sequence.kernel.timeline import Timeline
from sequence.components.optical_channel import ClassicalChannel, QuantumChannel


def create_qcs_channel_pair(
    timeline: Timeline,
    sender_name: str,
    receiver_name: str,
    distance_km: float,
    fiber_attenuation_db_per_km: float = 0.2,
) -> Tuple[QuantumChannel, ClassicalChannel]:
    """Create paired Quantum and Classical channels between two nodes.

    Args:
        timeline: SeQUeNCe Timeline instance.
        sender_name: Name of the sender node (e.g. 'Alice').
        receiver_name: Name of the receiver node (e.g. 'Bob').
        distance_km: Fiber distance in kilometers.
        fiber_attenuation_db_per_km: Optical loss rate in dB/km.

    Returns:
        Tuple of (QuantumChannel, ClassicalChannel).
    """
    distance_m = distance_km * 1000.0
    # Convert dB/km to linear loss per meter for SeQUeNCe attenuation
    attenuation = fiber_attenuation_db_per_km / 1000.0

    qc_name = f"qc_{sender_name}_{receiver_name}"
    cc_name = f"cc_{sender_name}_{receiver_name}"

    qc = QuantumChannel(
        name=qc_name,
        timeline=timeline,
        distance=distance_m,
        attenuation=attenuation,
    )
    cc = ClassicalChannel(
        name=cc_name,
        timeline=timeline,
        distance=distance_m,
    )

    return qc, cc
