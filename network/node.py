"""QCS Node implementations (Alice master node and Receiver nodes) for SeQUeNCe."""

from enum import Enum
from typing import Dict, List, Optional
from sequence.kernel.event import Event
from sequence.kernel.process import Process
from sequence.kernel.timeline import Timeline
from sequence.message import Message
from sequence.topology.node import Node
from sequence.components.memory import MemoryArray

from qcs_simulation.utils.clocks import LocalClock


class QCSMessageType(Enum):
    """Message types for QCS classical signaling."""
    FEEDFORWARD = "FEEDFORWARD"


class QCSFeedForwardMessage(Message):
    """Classical message carrying Alice's measurement bit to a receiver."""

    def __init__(
        self,
        receiver: str,
        alice_outcome: int,
        round_id: int,
        emission_time_ps: int,
    ):
        """Initialize the feedforward message.

        Args:
            receiver: Name of target receiver node.
            alice_outcome: Alice's measurement bit (0 or 1).
            round_id: Sequence round identifier.
            emission_time_ps: Timeline epoch when signal was emitted (picoseconds).
        """
        super().__init__(QCSMessageType.FEEDFORWARD, receiver)
        self.alice_outcome = int(alice_outcome)
        self.round_id = int(round_id)
        self.emission_time_ps = int(emission_time_ps)

    def __repr__(self) -> str:
        return (
            f"QCSFeedForwardMessage(receiver={self.receiver}, "
            f"outcome={self.alice_outcome}, round={self.round_id})"
        )


class QCSAliceNode(Node):
    """Master node (Alice) responsible for state distribution and reference measurement."""

    def __init__(self, name: str, timeline: Timeline):
        """Initialize Alice master node.

        Args:
            name: Node name identifier.
            timeline: SeQUeNCe simulation timeline.
        """
        super().__init__(name, timeline)
        self.round_history: Dict[int, Dict] = {}

    def broadcast_feedforward(
        self,
        receivers: List[str],
        alice_outcome: int,
        round_id: int,
    ) -> None:
        """Broadcast Alice's classical measurement result to all receivers.

        Args:
            receivers: List of receiver node names.
            alice_outcome: Alice's measurement bit result (0 or 1).
            round_id: Current simulation round index.
        """
        emission_time = self.timeline.now()
        for r_name in receivers:
            msg = QCSFeedForwardMessage(
                receiver=r_name,
                alice_outcome=alice_outcome,
                round_id=round_id,
                emission_time_ps=emission_time,
            )
            self.send_message(r_name, msg)

        self.round_history[round_id] = {
            "outcome": alice_outcome,
            "emission_time_ps": emission_time,
        }


class QCSReceiverNode(Node):
    """Receiver node (Bob, Charlie, Dave) with local clock and quantum memory."""

    def __init__(
        self,
        name: str,
        timeline: Timeline,
        local_clock: Optional[LocalClock] = None,
        coherence_time_s: float = 0.1,
    ):
        """Initialize receiver node with local oscillator and quantum memory.

        Args:
            name: Receiver node name identifier.
            timeline: SeQUeNCe simulation timeline.
            local_clock: Node's independent local clock oscillator.
            coherence_time_s: Quantum memory dephasing coherence time T2 (seconds).
        """
        super().__init__(name, timeline)
        self.local_clock = local_clock or LocalClock()

        # Attach single-qubit quantum memory component
        self.memory_array = MemoryArray(f"{name}_mem_array", timeline, num_memories=1)
        self.memory_array.update_memory_params("coherence_time", coherence_time_s)
        self.add_component(self.memory_array)

        # Telemetry records per round
        self.round_data: Dict[int, Dict] = {}
        # Callback hook for protocol completion notifications
        self.on_measurement_callback = None

    def on_qubit_arrived(self, round_id: int) -> None:
        """Record timestamp when photon arrives at the receiver's detector/memory.

        Args:
            round_id: Simulation round index.
        """
        arrival_ps = self.timeline.now()
        if round_id not in self.round_data:
            self.round_data[round_id] = {}
        self.round_data[round_id]["qubit_arrival_ps"] = arrival_ps

    def receive_message(self, src: str, msg: Message) -> None:
        """Handle incoming classical messages from Alice.

        Args:
            src: Source node identifier.
            msg: Incoming classical message object.
        """
        if msg.msg_type == QCSMessageType.FEEDFORWARD:
            assert isinstance(msg, QCSFeedForwardMessage)
            round_id = msg.round_id
            if round_id not in self.round_data:
                self.round_data[round_id] = {}
            self.round_data[round_id]["feedforward_outcome"] = msg.alice_outcome
            self.round_data[round_id]["classical_arrival_ps"] = self.timeline.now()

    def schedule_local_measurement(
        self,
        round_id: int,
        local_target_time_s: float,
        base_arrival_ps: int = 0,
    ) -> None:
        """Schedule a measurement event based on this node's internal oscillator.

        Args:
            round_id: Current simulation round.
            local_target_time_s: Nominal precession duration on local clock.
            base_arrival_ps: Timeline time when classical signal arrives.
        """
        # Convert local target duration to physical true duration (preserve signed offset)
        t_true_s = float(self.local_clock.local_to_true_time(local_target_time_s))
        delay_ps = max(0, int(t_true_s * 1e12))
        scheduled_ps = base_arrival_ps + delay_ps

        process = Process(self, "execute_local_measurement", [round_id, t_true_s])
        event = Event(time=scheduled_ps, process=process)
        self.timeline.schedule(event)

    def execute_local_measurement(
        self,
        round_id: int,
        true_precession_s: float,
    ) -> None:
        """Execute local measurement when the discrete timeline event fires.

        Args:
            round_id: Current simulation round.
            true_precession_s: Evaluated true physical precession time (seconds).
        """
        t_meas_ps = self.timeline.now()
        if round_id not in self.round_data:
            self.round_data[round_id] = {}
        data = self.round_data[round_id]

        # Calculate how long the qubit resided in memory from arrival to measurement
        t_qubit_arr = data.get("qubit_arrival_ps", t_meas_ps)
        t_wait_s = max(0.0, (t_meas_ps - t_qubit_arr) * 1e-12)

        local_reading = self.local_clock.true_to_local_time(true_precession_s)

        data["t_meas_ps"] = t_meas_ps
        data["t_meas_true_s"] = float(true_precession_s)
        data["t_meas_local_s"] = float(local_reading)
        data["memory_wait_s"] = float(t_wait_s)
        data["measured"] = True

        if self.on_measurement_callback:
            self.on_measurement_callback(self.name, round_id, data)
