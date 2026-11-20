"""Test suite for the QCS network package (SeQUeNCe discrete-event layer)."""

import numpy as np
import pytest
from sequence.kernel.timeline import Timeline

from qcs_simulation.utils.clocks import LocalClock
from qcs_simulation.network.channels import create_qcs_channel_pair
from qcs_simulation.network.topology import build_qcs_star_topology
from qcs_simulation.network.protocol import QCSProtocol


class TestClocks:
    """Local clock oscillator conversions, drift and jitter."""

    def test_local_clock_conversions(self):
        clock = LocalClock(offset=1.5e-9, drift=1e-6, jitter_std=0.0)
        t_true = 0.5
        t_local = clock.true_to_local_time(t_true)
        assert np.isclose(t_local, (1.0 + 1e-6) * 0.5 + 1.5e-9, atol=1e-15)
        assert np.isclose(clock.local_to_true_time(t_local), t_true, atol=1e-15)

    def test_jitter_moves_trigger_instant(self):
        """Jitter must affect when a node acts (local -> true), not only telemetry."""
        clock = LocalClock(jitter_std=1e-12, seed=3)
        samples = np.array([clock.local_to_true_time(1e-3) for _ in range(4000)])
        assert np.isclose(samples.std(), 1e-12, rtol=0.1)

    def test_random_walk_jitter_grows(self):
        clock = LocalClock(jitter_std=1e-9, seed=4, jitter_model="random_walk")
        early = clock.true_to_local_time(1.0) - 1.0
        assert clock._rw_last_t == 1.0
        late = clock.true_to_local_time(100.0) - 100.0
        assert late != early


class TestChannelsAndTopology:
    def test_channel_creation(self):
        tl = Timeline(1e12)
        qc, cc = create_qcs_channel_pair(tl, "Alice", "Bob", distance_km=10.0)
        assert qc.distance == 10000.0
        assert cc.distance == 10000.0

    def test_star_topology_structure(self):
        tl = Timeline(1e12)
        topo = build_qcs_star_topology(tl)
        tl.init()
        assert topo.alice.name == "Alice"
        assert set(topo.receivers.keys()) == {"Bob", "Charlie", "Dave"}
        assert len(topo.quantum_channels) == 3
        assert len(topo.classical_channels) == 3


class TestProtocol:
    """End-to-end discrete-event execution: events must actually fire."""

    @pytest.mark.parametrize("stop_time", [1e12, None])
    def test_events_fire_and_timing_is_physical(self, stop_time):
        tl = Timeline(stop_time) if stop_time else Timeline()
        topo = build_qcs_star_topology(tl)
        tl.init()

        protocol = QCSProtocol(topo, shots_per_round=500, omega=1.0)
        res = protocol.run_round(
            round_id=1,
            target_local_times={"Bob": 0.05, "Charlie": 0.05, "Dave": 0.05},
            apply_noise=True,
        )
        assert res["round_id"] == 1
        assert set(res["expectations"].keys()) == {"Bob", "Charlie", "Dave"}

        bob = topo.receivers["Bob"].round_data[1]
        assert bob["measured"] is True
        # 10 km of SMF-28 fibre: 10_000 m / 2.042e-4 m/ps ≈ 4.897e7 ps (≈ 49 µs)
        flight_ps = bob["qubit_arrival_ps"] - res["t_emit_ps"]
        assert abs(flight_ps - 10_000 / 2.042e-4) <= 1
        for node, wait_t in res["wait_times_s"].items():
            assert wait_t > 0.0, node
        # Precession is measured from Alice's measurement, close to the requested 50 ms
        for node, prec in res["true_precessions_s"].items():
            assert abs(prec - 0.05) < 1e-6, node
