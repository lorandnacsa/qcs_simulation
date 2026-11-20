"""Realistic channel / detector model checks against analytic predictions."""

import numpy as np
import pytest

from qcs_simulation.core.circuit import simulate_qcs_shots
from qcs_simulation.core.measurement import (
    apply_detection_model,
    expectations_from_detections,
    node_index_map,
    normalized_signal_from_detections,
)
from qcs_simulation.core.noise import FiberLinkNoiseParams, QCSNoiseSpec, compute_fiber_transmission
from qcs_simulation.core.states import supersinglet_vector, theoretical_amplitudes

AMPS = theoretical_amplitudes(4)
RECEIVERS = ["Bob", "Charlie", "Dave"]


def test_heralded_counts_are_binomial():
    rng = np.random.default_rng(0)
    shots, eta = 100_000, 0.287
    bits = rng.integers(0, 2, size=(shots, 4)).astype(np.int8)
    det = apply_detection_model(bits, ["Bob"], node_index_map(4), efficiencies={"Bob": eta}, rng=rng)
    n = det["Bob"]["heralded"].sum()
    assert abs(n - shots * eta) < 4 * np.sqrt(shots * eta * (1 - eta))


@pytest.mark.parametrize("length_km", [5.0, 20.0, 50.0])
def test_transit_visibility_matches_analytic_channel(length_km):
    """X visibility after fibre = (1 - 2 p_Z)(1 - p_depol) for the composed channel."""
    p = FiberLinkNoiseParams()
    spec = QCSNoiseSpec(fiber_lengths_km={r: length_km for r in RECEIVERS}, link_params=p, include_loss=False)
    bits = simulate_qcs_shots([0.0], 200_000, seed=11, noise=spec)
    p_z = 0.5 * (1 - np.exp(-length_km / p.dephasing_length_km))
    p_pmd = 1 - np.exp(-p.depolarizing_rate_per_km * length_km)
    p_ins = 4 / 3 * (1 - p.transduction_fidelity)
    vis = (1 - 2 * p_z) * (1 - (1 - (1 - p_pmd) * (1 - p_ins)))
    for k, r in enumerate(RECEIVERS, start=1):
        mean = (1 - 2 * bits[:, k]).mean()
        assert abs(mean - AMPS[r] * vis) < 4 / np.sqrt(200_000), (r, mean, AMPS[r] * vis)


def test_dark_counts_reduce_visibility():
    """Fraction of dark-count clicks among heralded shots = p_dc / (eta + p_dc - eta p_dc)."""
    rng = np.random.default_rng(5)
    shots, eta, p_dc = 400_000, 0.01, 0.002
    bits = np.zeros((shots, 4), dtype=np.int8)  # true outcome always +1
    det = apply_detection_model(bits, ["Bob"], node_index_map(4), efficiencies={"Bob": eta},
                                dark_count_prob=p_dc, rng=rng)
    mean, err, n = expectations_from_detections(det)["Bob"]
    p_dark_only = p_dc * (1 - eta) + 0.5 * eta * p_dc
    expected = 1 - p_dark_only / (eta + p_dc - eta * p_dc)  # dark clicks give <X> = 0
    assert abs(mean - expected) < 4 * err


def test_density_matrix_input_reproduces_pure_state():
    psi = supersinglet_vector(4)
    rho = np.outer(psi, psi.conj())
    t = 0.9
    bits = simulate_qcs_shots([t], 200_000, state=rho, seed=21)
    for k, r in enumerate(RECEIVERS, start=1):
        assert abs((1 - 2 * bits[:, k]).mean() - AMPS[r] * np.cos(t)) < 4 / np.sqrt(200_000)


def test_unified_signal_error_uses_covariance():
    """Covariance-correct error matches the empirical scatter over repetitions."""
    t, shots, reps = 1.2, 4000, 60
    vals, errs = [], []
    for i in range(reps):
        bits = simulate_qcs_shots([t], shots, seed=100 + i)
        det = apply_detection_model(bits, RECEIVERS, node_index_map(4), rng=np.random.default_rng(i))
        f, e = normalized_signal_from_detections(det, AMPS)
        vals.append(f)
        errs.append(e)
    assert abs(np.mean(vals) - np.cos(t)) < 4 * np.std(vals) / np.sqrt(reps)
    assert 0.75 < np.mean(errs) / np.std(vals) < 1.3


def test_loss_efficiency_uses_fiber_attenuation():
    p = FiberLinkNoiseParams()
    spec = QCSNoiseSpec(fiber_lengths_km={"Bob": 10.0}, link_params=p)
    eta = spec.efficiencies(["Bob"])["Bob"]
    assert np.isclose(eta, compute_fiber_transmission(10.0, p) * p.transduction_efficiency * p.detector_efficiency)
