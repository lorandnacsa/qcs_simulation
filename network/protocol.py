"""Discrete-event QCS protocol bridging the SeQUeNCe timeline and Qiskit Aer.

Operational definition of time (one round):
    t_emit   : round start (timeline "now"); in `direct` mode Alice emits the receivers'
               qubits into the fibres, in `prepared`/`unpurified` mode they already sit in memory.
    T0       : Alice measures at master time T0 = t_emit + margin (margin > longest flight).
    receiver : node n measures when its *local* clock reads T0 + t_k. Its true trigger time
               t_n inherits offset, drift and jitter, so the precession it experiences is
               t_n - T0 = t_k - Theta_n, with Theta_n the clock's true offset at t_n.
    feedback : Alice's bit travels over the classical channel; a receiver's result becomes
               usable at max(t_n, classical arrival). The latency is reported.

Resource modes:
    direct     : |S_N> prepared at Alice, receiver qubits cross the fibres (transit noise, loss).
    prepared   : a density matrix from the purification/distillation pipeline, already
                 expressed in the local phase conventions (Oujaa et al. Sec. 7.2).
    unpurified : |S_N> in Alice's convention, read in each receiver's own convention:
                 Rz(phi_n) frame mismatch -> the Preskill phase problem.
"""

from typing import Dict, Optional, Tuple

import numpy as np
from sequence.kernel.event import Event
from sequence.kernel.process import Process

from qcs_simulation.core.circuit import simulate_qcs_shots
from qcs_simulation.core.measurement import (
    apply_detection_model,
    expectations_from_detections,
    node_index_map,
    normalized_signal_from_detections,
)
from qcs_simulation.core.noise import FiberLinkNoiseParams, QCSNoiseSpec
from qcs_simulation.core.states import party_names, theoretical_amplitudes
from qcs_simulation.network.channels import fiber_delay_ps
from qcs_simulation.network.topology import QCSTopology

RESOURCE_MODES = ("direct", "prepared", "unpurified")


class QCSProtocol:
    """Runs QCS rounds over a star topology."""

    def __init__(self, topology: QCSTopology, shots_per_round: int = 1024, omega: float = 1.0):
        """Args:
            topology: Star network to run on.
            shots_per_round: Circuit shots simulated per round.
            omega: Qubit angular frequency used for the precession phase (rad/s).
        """
        self.topology = topology
        self.timeline = topology.timeline
        self.shots_per_round = int(shots_per_round)
        self.omega = float(omega)
        self.results_by_round: Dict[int, Dict] = {}

    def run_round(
        self,
        round_id: int,
        target_local_times: Dict[str, float],
        apply_noise: bool = True,
        epsilon: float = 0.0,
        gate_depolarizing_error: float = 0.0,
        readout_error_rates: Optional[Tuple[float, float]] = None,
        depolarizing_rate_per_km: Optional[float] = None,
        resource: str = "direct",
        resource_state: Optional[np.ndarray] = None,
        receiver_phases: Optional[Dict[str, float]] = None,
        link_params: Optional[FiberLinkNoiseParams] = None,
        include_loss: bool = True,
        storage_time_s: float = 0.0,
        schedule_margin_s: Optional[float] = None,
        seed: Optional[int] = None,
        start_time_s: Optional[float] = None,
    ) -> Dict:
        """Execute one discrete-event QCS round.

        Args:
            round_id: Round identifier.
            target_local_times: Receiver -> nominal interrogation time t_k on its local clock.
            apply_noise: Insert quantum channels (fibre, memory, gates) and detector effects.
            epsilon: Worst-case common-mode Preskill phase (D9 model).
            gate_depolarizing_error: Local single-qubit gate error.
            readout_error_rates: (P01, P10).
            depolarizing_rate_per_km: Overrides the fibre PMD depolarizing rate.
            resource: "direct", "prepared" or "unpurified" (see module docstring).
            resource_state: Density matrix / statevector for the "prepared" mode.
            receiver_phases: Receiver -> local phase-convention offset (unpurified mode).
            link_params: Fibre/transduction/detector parameters.
            include_loss: Herald shots with the link efficiency.
            storage_time_s: Memory time already spent before the round (prepared resources).
            schedule_margin_s: T0 - t_emit (defaults to longest flight + 1 µs).
            seed: Seed for this round (defaults to config-derived stream).
            start_time_s: Absolute round start (master time); defaults to "now". Lets a
                persistent timeline host rounds at chosen epochs (clock tracking).

        Returns:
            Round record with telemetry, expectations and per-shot detections.
        """
        if resource not in RESOURCE_MODES:
            raise ValueError(f"resource must be one of {RESOURCE_MODES}")
        topo = self.topology
        cfg = topo.config
        alice, receivers = topo.alice, topo.receivers
        names = list(receivers)
        n_parties = topo.num_parties
        seed = cfg.aer_seed(10_000 + round_id) if seed is None else seed
        rng = np.random.default_rng(seed)

        t_emit_ps = self.timeline.now()
        if start_time_s is not None:
            t_emit_ps = max(t_emit_ps, int(round(start_time_s * 1e12)))
        flights = {r: fiber_delay_ps(topo.quantum_channels[r].distance, cfg.fiber_speed) for r in names}

        # 1. Qubits reach (or already sit in) the receivers' memories
        for r, rec in receivers.items():
            arrival = t_emit_ps + (flights[r] if resource == "direct" else 0)
            self.timeline.schedule(Event(time=arrival, process=Process(rec, "on_qubit_arrived", [round_id])))

        # 2. Alice measures at master time T0 and broadcasts
        if schedule_margin_s is None:
            schedule_margin_s = (max(flights.values()) * 1e-12 if resource == "direct" else 0.0) + 1e-6
            # A receiver whose clock runs ahead triggers early: the margin must also cover the
            # largest (noise-free) clock lead plus a 5-sigma jitter allowance, so every receiver
            # measures after its qubit is stored and after the round starts.
            t_emit_s = t_emit_ps * 1e-12
            lead = 0.0
            for r, rec in receivers.items():
                c = rec.local_clock
                trig_offset = c.deterministic_offset(t_emit_s + schedule_margin_s) + 5 * c.jitter_std
                arrival_s = (flights[r] * 1e-12 if resource == "direct" else 0.0)
                lead = max(lead, trig_offset - float(target_local_times.get(r, 0.0))
                           + arrival_s - schedule_margin_s)
            schedule_margin_s += max(0.0, lead) * 1.01
        t0_s = t_emit_ps * 1e-12 + schedule_margin_s
        alice.schedule_measurement(round_id, t0_s, names)

        # 3. Receivers trigger on their local clocks at T0 + t_k
        for r, rec in receivers.items():
            rec.schedule_local_measurement(round_id, t0_s + float(target_local_times.get(r, 0.0)))

        self.timeline.run()

        # 4. Harvest timing telemetry
        wait_s, prec_s, theta_s, cc_arrival, latency_s = {}, {}, {}, {}, {}
        for r, rec in receivers.items():
            d = rec.round_data[round_id]
            if not d.get("measured"):
                raise RuntimeError(f"{r} did not measure in round {round_id} (timeline stop time?)")
            prec_s[r] = d["t_meas_true_s"] - t0_s
            wait_s[r] = d["memory_wait_s"] + storage_time_s
            # Ground truth: clock offset at the measurement instant (incl. jitter realisation)
            theta_s[r] = d["t_meas_local_s"] - d["t_meas_true_s"]
            cc_arrival[r] = d.get("classical_arrival_ps")
            latency_s[r] = (max(cc_arrival[r] * 1e-12, d["t_meas_true_s"]) - t0_s) if cc_arrival[r] else float("nan")

        # Alice holds her half from the round start (emission / storage) until T0
        # (keyed by the canonical party name used by the circuit builder)
        wait_s[party_names(n_parties)[0]] = schedule_margin_s + storage_time_s

        # 5. Quantum simulation of the round
        link_params = link_params or FiberLinkNoiseParams()
        if depolarizing_rate_per_km is not None:
            from dataclasses import replace
            link_params = replace(link_params, depolarizing_rate_per_km=depolarizing_rate_per_km)
        noise = None
        if apply_noise:
            noise = QCSNoiseSpec(
                fiber_lengths_km={r: topo.link_length_km(r) for r in names} if resource == "direct" else {},
                wait_times_s=wait_s, link_params=link_params,
                t1=cfg.default_t1, t2=cfg.default_t2,
                gate_error=gate_depolarizing_error, readout_error=readout_error_rates,
                include_loss=include_loss,
            )
        state = resource_state if resource == "prepared" else None
        phases = receiver_phases if resource == "unpurified" else None
        bits = simulate_qcs_shots(
            prec_s, self.shots_per_round, state=state, seed=int(rng.integers(2**31 - 1)),
            num_parties=n_parties, omega=self.omega, epsilon=epsilon,
            receiver_phases=phases, noise=noise,
        )

        # Alice's readout error: she broadcasts a wrong bit, so every receiver applies the wrong
        # feed-forward correction (Z before an X measurement == flipping the receiver's bit).
        if apply_noise and readout_error_rates is not None:
            p01, p10 = readout_error_rates
            u = rng.random(bits.shape[0])
            flip = np.where(bits[:, 0] == 0, u < p01, u < p10).astype(np.int8)
            bits = bits ^ flip[:, None]

        # 6. Detection: loss heralding, dark counts, readout error
        imap = node_index_map(n_parties)
        if noise is not None:
            if resource == "direct":
                eff = noise.efficiencies(names)
            else:  # resource already stored: only the local detector efficiency matters
                eff = {r: (link_params.detector_efficiency if include_loss else 1.0) for r in names}
            det = apply_detection_model(bits, names, imap, efficiencies=eff,
                                        dark_count_prob=link_params.dark_count_rate,
                                        readout_error=readout_error_rates, rng=rng)
        else:
            eff = {r: 1.0 for r in names}
            det = apply_detection_model(bits, names, imap, rng=rng)
        exp3 = expectations_from_detections(det)
        amps = theoretical_amplitudes(n_parties)
        f_bar = normalized_signal_from_detections(det, amps)

        # Feed-forward record (Alice's actual per-copy bits) delivered with the message
        for r, rec in receivers.items():
            rec.round_data[round_id]["feedforward_outcome"] = bits[:, 0].copy()

        counts: Dict[str, int] = {}
        for row in bits:
            key = "".join(str(int(b)) for b in row[::-1])
            counts[key] = counts.get(key, 0) + 1

        record = {
            "round_id": round_id,
            "resource": resource,
            "t_emit_ps": t_emit_ps,
            "alice_meas_true_s": t0_s,
            "wait_times_s": wait_s,
            "true_precessions_s": prec_s,
            "true_clock_offsets_s": theta_s,
            "target_local_times": dict(target_local_times),
            "classical_arrival_ps": cc_arrival,
            "result_latency_s": latency_s,
            "expectations": {r: (m, e) for r, (m, e, _) in exp3.items()},
            "heralded_shots": {r: h for r, (_, _, h) in exp3.items()},
            "effective_shots": {r: h for r, (_, _, h) in exp3.items()},
            "link_efficiency": eff,
            "normalized_signal": f_bar,
            "detections": det,
            "counts": counts,
        }
        self.results_by_round[round_id] = record
        return record
