"""N-node star topology builder for Quantum Clock Synchronization (Alice at the hub)."""

from typing import Dict, Optional

from sequence.kernel.timeline import Timeline
from sequence.components.optical_channel import ClassicalChannel, QuantumChannel

from qcs_simulation.core.states import party_names
from qcs_simulation.network.node import QCSAliceNode, QCSReceiverNode
from qcs_simulation.network.channels import DEFAULT_PROCESSING_LATENCY_PS, create_qcs_channel_pair
from qcs_simulation.utils.clocks import LocalClock
from qcs_simulation.utils.config import QCSConfig, DEFAULT_CONFIG

DEFAULT_CLOCK_PARAMS = {
    "Bob": {"offset": 1.5e-9, "drift": 1e-6, "jitter_std": 1e-12},
    "Charlie": {"offset": -2.3e-9, "drift": -2e-6, "jitter_std": 1e-12},
    "Dave": {"offset": 0.8e-9, "drift": 0.5e-6, "jitter_std": 1e-12},
}


class QCSTopology:
    """Star topology: nodes, channels, timeline and configuration."""

    def __init__(self, timeline, alice, receivers, quantum_channels, classical_channels, config):
        """Store the built network (use `build_qcs_star_topology` to construct one).

        Args:
            timeline: Shared SeQUeNCe Timeline.
            alice: The hub node (QCSAliceNode).
            receivers: Receiver name -> QCSReceiverNode.
            quantum_channels: Receiver name -> Alice-receiver quantum channel.
            classical_channels: Receiver name -> Alice-receiver classical channel.
            config: QCSConfig used to build the network.
        """
        self.timeline = timeline
        self.alice = alice
        self.receivers: Dict[str, QCSReceiverNode] = receivers
        self.quantum_channels: Dict[str, QuantumChannel] = quantum_channels
        self.classical_channels: Dict[str, ClassicalChannel] = classical_channels
        self.config = config

    @property
    def nodes(self) -> Dict[str, object]:
        """All nodes by name, Alice first."""
        res = {"Alice": self.alice}
        res.update(self.receivers)
        return res

    @property
    def num_parties(self) -> int:
        """Number of parties N (Alice plus receivers)."""
        return 1 + len(self.receivers)

    def link_length_km(self, receiver: str) -> float:
        """Fibre length of the Alice-`receiver` quantum channel (km)."""
        return self.quantum_channels[receiver].distance / 1000.0


def build_qcs_star_topology(
    timeline: Timeline,
    config: Optional[QCSConfig] = None,
    clock_params: Optional[Dict[str, Dict]] = None,
    num_parties: Optional[int] = None,
    rng_stream: int = 0,
    processing_latency_ps: int = DEFAULT_PROCESSING_LATENCY_PS,
    jitter_model: str = "white",
) -> QCSTopology:
    """Build the star network on a SeQUeNCe Timeline.

    Args:
        timeline: Shared SeQUeNCe Timeline.
        config: Parameters (channel lengths, fibre speed, memory T2, seed).
        clock_params: Per-receiver {offset, drift, jitter_std}; missing receivers get an
            ideal clock.
        num_parties: N (defaults to config.num_parties).
        rng_stream: Label for the clocks' random streams (use a different value per
            independent repetition so jitter realisations differ).
        processing_latency_ps: Classical processing latency.
        jitter_model: "white" or "random_walk".
    """
    config = config or DEFAULT_CONFIG
    n = num_parties or config.num_parties
    clock_params = DEFAULT_CLOCK_PARAMS if clock_params is None else clock_params
    names = party_names(n)

    alice = QCSAliceNode("Alice", timeline)
    receivers, q_channels, c_channels = {}, {}, {}
    for idx, r_name in enumerate(names[1:], start=1):
        params = dict(clock_params.get(r_name, {}))
        params.setdefault("jitter_model", jitter_model)
        clock = LocalClock(**params, rng=config.rng(rng_stream, idx))
        rec = QCSReceiverNode(r_name, timeline, local_clock=clock, coherence_time_s=config.default_t2)
        receivers[r_name] = rec
        qc, cc = create_qcs_channel_pair(
            timeline, "Alice", r_name,
            distance_km=config.channel_lengths_km.get(r_name, 10.0),
            fiber_speed_m_per_s=config.fiber_speed,
            processing_latency_ps=processing_latency_ps,
        )
        qc.set_ends(alice, r_name)
        cc.set_ends(alice, r_name)
        q_channels[r_name] = qc
        c_channels[r_name] = cc
    return QCSTopology(timeline, alice, receivers, q_channels, c_channels, config)
