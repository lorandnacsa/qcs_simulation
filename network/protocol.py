"""Discrete-event QCS Protocol orchestrator bridging SeQUeNCe timeline and AerSimulator."""

from typing import Dict, List, Optional, Tuple
import numpy as np
from qiskit_aer import AerSimulator

from sequence.kernel.timeline import Timeline
from sequence.kernel.event import Event
from sequence.kernel.process import Process

from qcs_simulation.network.topology import QCSTopology
from qcs_simulation.core.circuit import build_qcs_circuit
from qcs_simulation.core.noise import build_aer_noise_model, compute_overall_link_efficiency
from qcs_simulation.core.measurement import compute_node_expectations_from_counts


class QCSProtocol:
    """Orchestrates asynchronous QCS rounds across the SeQUeNCe 4-node star network.

    Coordinates the discrete-event timeline:
        1. Alice state emission & photon channel propagation.
        2. Alice measurement & classical feed-forward broadcast.
        3. Receiver memory storage & independent measurement schedules.
        4. Dynamic circuit execution on Qiskit Aer with dynamic per-shot feedforward.
    """

    def __init__(
        self,
        topology: QCSTopology,
        shots_per_round: int = 1024,
        omega: float = 1.0,
    ):
        """Initialize the QCS protocol runner.

        Args:
            topology: 4-node network topology instance.
            shots_per_round: Measurement shots per simulation round.
            omega: Carrier angular frequency standard (rad/s).
        """
        self.topology = topology
        self.timeline = topology.timeline
        self.shots_per_round = shots_per_round
        self.omega = omega
        self.simulator = AerSimulator()

        # Telemetry logs
        self.results_by_round: Dict[int, Dict] = {}
        self._current_round = 0

    def run_round(
        self,
        round_id: int,
        target_local_times: Dict[str, float],
        apply_noise: bool = True,
        epsilon: float = 0.0,
        gate_depolarizing_error: float = 0.0,
        readout_error_rates: Optional[Tuple[float, float]] = None,
        depolarizing_rate_per_km: float = 0.001,
    ) -> Dict:
        """Execute a single discrete-event QCS protocol round.

        Args:
            round_id: Identifier for the round.
            target_local_times: Mapping of receiver names to local nominal precession durations.
            apply_noise: Whether to construct Aer NoiseModel based on memory wait times.
            epsilon: Optional Preskill phase injection angle.
            gate_depolarizing_error: Optional gate depolarizing error rate.
            readout_error_rates: Optional (P(0->1), P(1->0)) readout errors.
            depolarizing_rate_per_km: Fiber depolarizing error rate per km.

        Returns:
            Dict containing telemetry, expectations, and measured timestamps.
        """
        self._current_round = round_id
        alice = self.topology.alice
        receivers = self.topology.receivers
        receiver_names = list(receivers.keys())

        # 1. State emission time on timeline
        t_emit_ps = self.timeline.now()

        # 2. Simulate photon arrival times at receivers
        for r_name, rec in receivers.items():
            qc_ch = self.topology.quantum_channels[r_name]
            delay_ps = int((qc_ch.distance / qc_ch.light_speed) * 1e12)
            arrival_ps = t_emit_ps + delay_ps

            # Schedule photon arrival event on timeline
            proc = Process(rec, "on_qubit_arrived", [round_id])
            self.timeline.schedule(Event(time=arrival_ps, process=proc))

        # 3. Alice classical feedforward broadcast over classical channels
        # (models network message transit with processing overhead)
        alice.broadcast_feedforward(
            receivers=receiver_names,
            alice_outcome=0,  # message envelope marker
            round_id=round_id,
        )

        # 4. Schedule independent receiver measurements
        for r_name, rec in receivers.items():
            cc_ch = self.topology.classical_channels[r_name]
            # Flight time of classical control packet + 1 microsecond processing
            c_delay_ps = int((cc_ch.distance / cc_ch.light_speed) * 1e12) + 1_000_000
            c_arrival_ps = t_emit_ps + c_delay_ps

            target_t = target_local_times.get(r_name, 0.0)
            rec.schedule_local_measurement(
                round_id=round_id,
                local_target_time_s=target_t,
                base_arrival_ps=c_arrival_ps,
            )

        # 5. Advance timeline until all events for this round resolve
        self.timeline.run()

        # 6. Harvest timing telemetry from nodes
        wait_times_s = {}
        true_precessions_s = {}
        for r_name, rec in receivers.items():
            node_round = rec.round_data.get(round_id, {})
            wait_times_s[r_name] = node_round.get("memory_wait_s", 0.0)
            true_precessions_s[r_name] = node_round.get("t_meas_true_s", 0.0)

        # 7. Construct dynamic quantum circuit
        # alice_outcome=None enables dynamic per-shot feedforward via qc.if_test
        qc = build_qcs_circuit(
            times=true_precessions_s,
            omega=self.omega,
            epsilon=epsilon,
            alice_outcome=None,
        )

        # 8. Build Aer NoiseModel dynamically from SeQUeNCe memory wait times
        if apply_noise:
            cfg = self.topology.config
            noise_model = build_aer_noise_model(
                wait_times=wait_times_s,
                t1=cfg.default_t1,
                t2=cfg.default_t2,
                fiber_lengths_km=cfg.channel_lengths_km,
                depolarizing_rate_per_km=depolarizing_rate_per_km,
                gate_depolarizing_error=gate_depolarizing_error,
                readout_error_rates=readout_error_rates,
            )
            sim = AerSimulator(noise_model=noise_model)
        else:
            sim = self.simulator

        # 9. Execute on AerSimulator
        res = sim.run(qc, shots=self.shots_per_round).result()
        counts = res.get_counts()

        # Compute realistic heralded shot statistics based on link distance
        cfg = self.topology.config
        eff_shots = {}
        for r_name in ["Bob", "Charlie", "Dave"]:
            dist_km = cfg.channel_lengths_km.get(r_name, 10.0) if hasattr(cfg, "channel_lengths_km") else 10.0
            eta = compute_overall_link_efficiency(dist_km)
            eff_shots[r_name] = max(10, int(self.shots_per_round * eta))

        expectations = compute_node_expectations_from_counts(counts, effective_shots=eff_shots)

        round_record = {
            "round_id": round_id,
            "wait_times_s": wait_times_s,
            "true_precessions_s": true_precessions_s,
            "target_local_times": target_local_times,
            "expectations": expectations,
            "effective_shots": eff_shots,
            "counts": counts,
        }
        self.results_by_round[round_id] = round_record
        return round_record
