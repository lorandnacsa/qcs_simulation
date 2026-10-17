"""4-Node Star Topology Builder for Quantum Clock Synchronization."""

from typing import Dict, Optional
from sequence.kernel.timeline import Timeline
from sequence.components.optical_channel import ClassicalChannel, QuantumChannel

from qcs_simulation.network.node import QCSAliceNode, QCSReceiverNode
from qcs_simulation.network.channels import create_qcs_channel_pair
from qcs_simulation.utils.clocks import LocalClock
from qcs_simulation.utils.config import QCSConfig, DEFAULT_CONFIG


class QCSTopology:
    """Encapsulates the 4-node star topology, channels, and timeline."""

    def __init__(
        self,
        timeline: Timeline,
        alice: QCSAliceNode,
        receivers: Dict[str, QCSReceiverNode],
        quantum_channels: Dict[str, QuantumChannel],
        classical_channels: Dict[str, ClassicalChannel],
        config: QCSConfig,
    ):
        """Initialize the QCS network topology instance.

        Args:
            timeline: SeQUeNCe simulation timeline.
            alice: Central master transmitter node.
            receivers: Dict mapping receiver node names to node instances.
            quantum_channels: Dict mapping receiver names to quantum channels.
            classical_channels: Dict mapping receiver names to classical channels.
            config: Topology and simulation configuration.
        """
        self.timeline = timeline
        self.alice = alice
        self.receivers = receivers
        self.quantum_channels = quantum_channels
        self.classical_channels = classical_channels
        self.config = config

    @property
    def nodes(self) -> Dict[str, QCSReceiverNode]:
        """Return dictionary containing all nodes (Alice and receivers)."""
        res = {"Alice": self.alice}
        res.update(self.receivers)
        return res


def build_qcs_star_topology(
    timeline: Timeline,
    config: Optional[QCSConfig] = None,
    clock_params: Optional[Dict[str, Dict]] = None,
) -> QCSTopology:
    """Build the 4-node star topology on a SeQUeNCe Timeline.

    Star layout:
        Alice (Center)
          ├── Bob (default 10 km)
          ├── Charlie (default 20 km)
          └── Dave (default 15 km)

    Args:
        timeline: Shared SeQUeNCe Timeline.
        config: Simulation parameters and channel lengths.
        clock_params: Optional per-receiver clock settings (offset, drift, jitter).

    Returns:
        QCSTopology instance with initialized nodes and connected channels.
    """
    if config is None:
        config = DEFAULT_CONFIG

    if clock_params is None:
        clock_params = {
            "Bob": {"offset": 1.5e-9, "drift": 1e-6, "jitter_std": 1e-12},
            "Charlie": {"offset": -2.3e-9, "drift": -2e-6, "jitter_std": 1e-12},
            "Dave": {"offset": 0.8e-9, "drift": 0.5e-6, "jitter_std": 1e-12},
        }

    # 1. Instantiate Alice (master transmitter)
    alice = QCSAliceNode("Alice", timeline)

    # 2. Instantiate Receivers with local clocks and quantum memory
    receivers = {}
    for r_name in ["Bob", "Charlie", "Dave"]:
        params = clock_params.get(r_name, {})
        clock = LocalClock(**params)
        rec = QCSReceiverNode(
            name=r_name,
            timeline=timeline,
            local_clock=clock,
            coherence_time_s=config.default_t2,
        )
        receivers[r_name] = rec

    # 3. Create and connect quantum and classical channel pairs
    q_channels = {}
    c_channels = {}

    for r_name, receiver in receivers.items():
        dist_km = config.channel_lengths_km.get(r_name, 10.0)
        qc, cc = create_qcs_channel_pair(
            timeline=timeline,
            sender_name="Alice",
            receiver_name=r_name,
            distance_km=dist_km,
        )
        # Connect channel endpoints
        qc.set_ends(alice, receiver.name)
        cc.set_ends(alice, receiver.name)

        q_channels[r_name] = qc
        c_channels[r_name] = cc

    return QCSTopology(
        timeline=timeline,
        alice=alice,
        receivers=receivers,
        quantum_channels=q_channels,
        classical_channels=c_channels,
        config=config,
    )
