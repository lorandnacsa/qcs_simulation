"""QCS node implementations (Alice master node and receiver nodes) for SeQUeNCe.

Time bookkeeping: SeQUeNCe events are scheduled on an integer-picosecond timeline, which is
far too coarse for a 108.78 ps (Cs) or 2.33 fs (Sr) clock period. Each node therefore keeps
the exact *float* true time (seconds) of its actions; the integer timeline is used only to
order events causally.
"""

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
    """Message types for QCS classical signalling."""
    FEEDFORWARD = "FEEDFORWARD"


class QCSFeedForwardMessage(Message):
    """Classical message carrying Alice's round record (measurement bits) to a receiver."""

    def __init__(self, receiver: str, alice_outcome, round_id: int, emission_time_ps: int):
        """Args:
            receiver: Target receiver node.
            alice_outcome: Alice's X-basis outcome(s) for this round (one bit per copy, or a
                placeholder until the quantum simulation of the round has run).
            round_id: Round identifier.
            emission_time_ps: Timeline time of emission (ps).
        """
        super().__init__(QCSMessageType.FEEDFORWARD, receiver)
        self.alice_outcome = alice_outcome
        self.round_id = int(round_id)
        self.emission_time_ps = int(emission_time_ps)

    def __repr__(self) -> str:
        """Short representation showing the receiver and round."""
        return f"QCSFeedForwardMessage(receiver={self.receiver}, round={self.round_id})"


class QCSAliceNode(Node):
    """Master node (Alice): the reference clock; measures her qubit and broadcasts the bit."""

    def __init__(self, name: str, timeline: Timeline):
        """Create Alice's node; `round_history` maps round_id -> measurement/broadcast record.

        Args:
            name: Node name (normally "Alice").
            timeline: Shared SeQUeNCe Timeline.
        """
        super().__init__(name, timeline)
        self.round_history: Dict[int, Dict] = {}

    def schedule_measurement(self, round_id: int, t_true_s: float, receivers: List[str]) -> None:
        """Schedule Alice's X measurement at master time t_true_s, followed by the broadcast."""
        proc = Process(self, "execute_measurement", [round_id, float(t_true_s), list(receivers)])
        self.timeline.schedule(Event(time=int(round(t_true_s * 1e12)), process=proc))

    def execute_measurement(self, round_id: int, t_true_s: float, receivers: List[str]) -> None:
        """Timeline callback: record the measurement time and broadcast the round record.

        The outcome is sent as None; the quantum outcomes are filled in later by the protocol.
        """
        self.round_history[round_id] = {"t_meas_true_s": t_true_s, "t_meas_ps": self.timeline.now()}
        self.broadcast_feedforward(receivers, alice_outcome=None, round_id=round_id)

    def broadcast_feedforward(self, receivers: List[str], alice_outcome, round_id: int) -> None:
        """Send the round record to every receiver over its classical channel."""
        emission_time = self.timeline.now()
        for r_name in receivers:
            self.send_message(r_name, QCSFeedForwardMessage(r_name, alice_outcome, round_id, emission_time))
        self.round_history.setdefault(round_id, {}).update(
            {"outcome": alice_outcome, "emission_time_ps": emission_time})


class QCSReceiverNode(Node):
    """Receiver node with an independent local clock and a quantum memory."""

    def __init__(
        self,
        name: str,
        timeline: Timeline,
        local_clock: Optional[LocalClock] = None,
        coherence_time_s: float = 0.1,
    ):
        """Create a receiver with a one-slot memory array.

        Args:
            name: Node name.
            timeline: Shared SeQUeNCe Timeline.
            local_clock: The node's oscillator model (ideal clock if omitted).
            coherence_time_s: Memory coherence time passed to SeQUeNCe (s).
        """
        super().__init__(name, timeline)
        self.local_clock = local_clock or LocalClock()
        self.memory_array = MemoryArray(f"{name}_mem_array", timeline, num_memories=1)
        self.memory_array.update_memory_params("coherence_time", coherence_time_s)
        self.add_component(self.memory_array)
        self.round_data: Dict[int, Dict] = {}
        self.on_measurement_callback = None

    def _rec(self, round_id: int) -> Dict:
        """Per-round record dict for `round_id` (created empty on first access)."""
        return self.round_data.setdefault(round_id, {})

    def on_qubit_arrived(self, round_id: int) -> None:
        """Record when the qubit is stored in memory (timeline ps)."""
        self._rec(round_id)["qubit_arrival_ps"] = self.timeline.now()

    def receive_message(self, src: str, msg: Message) -> None:
        """Record Alice's feed-forward record and its arrival time."""
        if msg.msg_type == QCSMessageType.FEEDFORWARD:
            rec = self._rec(msg.round_id)
            rec["feedforward_outcome"] = msg.alice_outcome
            rec["classical_arrival_ps"] = self.timeline.now()

    def schedule_local_measurement(self, round_id: int, local_epoch_s: float) -> float:
        """Schedule a measurement for when this node's *local clock* reads `local_epoch_s`.

        The true trigger instant inherits the clock's offset, drift and jitter.

        Returns:
            The exact true trigger time (s).
        """
        t_true_s = float(self.local_clock.local_to_true_time(local_epoch_s))
        rec = self._rec(round_id)
        rec["t_meas_true_s"] = t_true_s
        rec["t_meas_local_s"] = float(local_epoch_s)
        proc = Process(self, "execute_local_measurement", [round_id, t_true_s])
        self.timeline.schedule(Event(time=int(round(t_true_s * 1e12)), process=proc))
        return t_true_s

    def execute_local_measurement(self, round_id: int, t_true_s: float) -> None:
        """Fire the X measurement; the qubit must already be stored in memory."""
        rec = self._rec(round_id)
        arrival_ps = rec.get("qubit_arrival_ps")
        if arrival_ps is None or arrival_ps > self.timeline.now():
            raise RuntimeError(
                f"{self.name}: measurement at {self.timeline.now()} ps before the qubit "
                f"arrived (round {round_id}); increase the schedule margin.")
        rec["t_meas_ps"] = self.timeline.now()
        rec["memory_wait_s"] = float(t_true_s - arrival_ps * 1e-12)
        rec["measured"] = True
        if self.on_measurement_callback:
            self.on_measurement_callback(self.name, round_id, rec)
