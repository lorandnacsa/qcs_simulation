"""Physics tests anchored to equations of Oujaa et al., arXiv:2510.16895.

Each test cites the paper equation it checks. Aer runs are seeded; statistical tolerances
are 3 sigma (or better) of the shot noise.
"""

import numpy as np
import pytest
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer import AerSimulator

from qcs_simulation.core.states import four_qubit_supersinglet_vector, verify_su2_invariance
from qcs_simulation.core.circuit import build_qcs_circuit
from qcs_simulation.core.measurement import (
    THEORETICAL_AMPLITUDES,
    compute_node_expectations_from_counts,
    compute_normalized_qcs_signal,
    extract_clock_skew_from_oscillation,
)
from qcs_simulation.core.analysis import preskill_error_bound

SHOTS = 200_000
RECEIVERS = ("Bob", "Charlie", "Dave")


def _run(qc, shots=SHOTS, seed=7):
    return AerSimulator(seed_simulator=seed).run(qc, shots=shots).result().get_counts()


def _zz(n: int, num_qubits: int = 4) -> SparsePauliOp:
    label = ["I"] * num_qubits
    label[num_qubits - 1 - 0] = "Z"
    label[num_qubits - 1 - n] = "Z"
    return SparsePauliOp("".join(label))


def test_T1_singlet_invariance_eq2():
    """Eq. (2): S_x|S> = S_y|S> = S_z|S> = 0."""
    assert verify_su2_invariance(four_qubit_supersinglet_vector(), tolerance=1e-12)


def test_T2_amplitudes_eq6_eq8():
    """Eq. (8): A_n = <Z_1 Z_n> = (+1/3, -2/3, -2/3); Eq. (6): sum A_n = -1."""
    sv = Statevector(four_qubit_supersinglet_vector())
    amps = [sv.expectation_value(_zz(n)).real for n in (1, 2, 3)]
    assert np.allclose(amps, [1 / 3, -2 / 3, -2 / 3], atol=1e-12)
    assert np.isclose(sum(amps), -1.0, atol=1e-12)
    assert np.allclose(amps, [THEORETICAL_AMPLITUDES[r] for r in RECEIVERS])


@pytest.mark.parametrize("t", [0.0, np.pi / 4, np.pi / 2, np.pi])
def test_T3_local_oscillation_eq5(t):
    """Eq. (5): <X_n(t)> = A_n cos(omega t)."""
    exps = compute_node_expectations_from_counts(_run(build_qcs_circuit([t, t, t], omega=1.0)))
    for r in RECEIVERS:
        mean, _ = exps[r]
        expected = THEORETICAL_AMPLITUDES[r] * np.cos(t)
        assert abs(mean - expected) < 3.0 / np.sqrt(SHOTS) + 1e-3, (r, t, mean, expected)


@pytest.mark.parametrize("eps", [0.15, 0.4])
def test_T4_preskill_shift_sign_D9(eps):
    """Appendix D9: residual phase eps shifts the signal to A_n cos(omega t - 2 eps)."""
    for t in (0.5, 1.0):
        exps = compute_node_expectations_from_counts(_run(build_qcs_circuit([t] * 3, epsilon=eps)))
        for r in RECEIVERS:
            expected = THEORETICAL_AMPLITUDES[r] * np.cos(t - 2 * eps)
            assert abs(exps[r][0] - expected) < 3.0 / np.sqrt(SHOTS) + 1e-3


def test_T5_unified_signal_eq39():
    """Eq. (39): f_bar(t) = (1/(N-1)) sum <X_n>/A_n = cos(omega t - 2 eps)."""
    eps, t = 0.2, 0.7
    exps = compute_node_expectations_from_counts(_run(build_qcs_circuit([t] * 3, epsilon=eps)))
    f_bar, err = compute_normalized_qcs_signal(exps)
    assert abs(f_bar - np.cos(t - 2 * eps)) < max(4 * err, 0.01)


def test_T6_skew_recovery_within_eq9():
    """A known receiver offset theta is recovered within 3x the Eq. (9) error estimate."""
    omega, theta, shots = 1.0, 0.37, 20_000
    times = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    vals = []
    for i, t in enumerate(times):
        counts = _run(build_qcs_circuit([t - theta] * 3, omega=omega), shots=shots, seed=100 + i)
        vals.append(compute_node_expectations_from_counts(counts)["Bob"][0])
    fit = extract_clock_skew_from_oscillation(times, np.array(vals), omega, node="Bob",
                                              initial_phase_guess=omega * theta)
    bound = preskill_error_bound(n_shots=shots * len(times), fidelity=1.0, omega=omega)
    assert abs(fit["estimated_skew_s"] - theta) < 3 * bound * 3  # amplitude 1/3 -> x3 noise


# --- N-party generalisation (Phase 6) ------------------------------------------------

@pytest.mark.parametrize("n_parties", [4, 6, 8, 10])
def test_eq8_amplitudes_for_N(n_parties):
    """Eq. (7)/(8): Group I -> 1/3, Group II -> -(N+4)/(3N); Eq. (6): sum = -1; Eq. (2)."""
    from qcs_simulation.core.states import (
        correlation_amplitudes, supersinglet_vector, theoretical_amplitudes)
    psi = supersinglet_vector(n_parties)
    assert verify_su2_invariance(psi, tolerance=1e-10)
    num = correlation_amplitudes(psi)
    th = theoretical_amplitudes(n_parties)
    assert np.allclose([num[k] for k in th], list(th.values()), atol=1e-12)
    assert np.isclose(sum(num.values()), -1.0, atol=1e-12)


def test_N6_network_oscillation():
    """Eq. (5) on a 6-party SeQUeNCe star (noise-free, ideal clocks)."""
    from sequence.kernel.timeline import Timeline
    from qcs_simulation.core.states import theoretical_amplitudes
    from qcs_simulation.network.topology import build_qcs_star_topology
    from qcs_simulation.network.protocol import QCSProtocol

    tl = Timeline()
    topo = build_qcs_star_topology(tl, num_parties=6, clock_params={})
    tl.init()
    t, shots = 0.8, 100_000
    res = QCSProtocol(topo, shots_per_round=shots).run_round(
        0, {r: t for r in topo.receivers}, apply_noise=False)
    amps = theoretical_amplitudes(6)
    for r, (mean, err) in res["expectations"].items():
        assert abs(mean - amps[r] * np.cos(t)) < 4 * err + 1e-3, r
