"""Regression tests for the protocol fixes: twirl, general-N distillation, link targets, Alice noise."""

import numpy as np
import pytest
from scipy.stats import unitary_group

from qcs_simulation.core.distillation import (
    SpinZeroDistiller,
    _distillation_map_general,
    _global_operator,
    apply_to_pure,
    cross_group_links,
    distillation_step,
    initial_symmetrised_state,
    su2_twirl,
    supersinglet_symmetrize,
)
from qcs_simulation.core.purification import P_SINGLET, phase_rotated_singlet, purify_link, twirl_to_werner
from qcs_simulation.core.states import supersinglet_fidelity, supersinglet_vector, verify_su2_invariance


def _rand_rho(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(2 ** n, 2 ** n)) + 1j * rng.normal(size=(2 ** n, 2 ** n))
    r = a @ a.conj().T
    return r / np.trace(r)


def test_general_map_equals_n4_map():
    r = _rand_rho(4, 0)
    m = _global_operator()
    y = np.einsum("oabc,ax,by,cz->oxyz", m, r, r, r)
    ref = np.einsum("oxyz,pxyz->op", y, m.conj())
    assert np.allclose(_distillation_map_general(r), ref)


def test_twirl_is_haar_average():
    r = _rand_rho(2, 1)
    assert np.allclose(su2_twirl(r), twirl_to_werner(r))  # N = 2: Werner state
    r4 = _rand_rho(4, 2)
    t = su2_twirl(r4)
    u = unitary_group.rvs(2, random_state=5)
    u4 = np.kron(np.kron(np.kron(u, u), u), u)
    assert np.allclose(u4 @ t @ u4.conj().T, t)
    assert np.allclose(su2_twirl(t), t)
    assert np.isclose(np.trace(t).real, 1.0)


@pytest.mark.parametrize("n", [4, 6])
def test_supersinglet_fixed_point_any_n(n):
    s = supersinglet_vector(n)
    v = apply_to_pure(s)
    p = np.vdot(v, v).real
    assert abs(np.vdot(s, v)) ** 2 / p == pytest.approx(1.0, abs=1e-12)


def test_initial_state_n6_is_symmetric_spin_zero():
    rho = initial_symmetrised_state({k: P_SINGLET for k in cross_group_links(6)}, 6)
    assert verify_su2_invariance(rho, 1e-8)
    assert np.allclose(supersinglet_symmetrize(rho), rho)
    assert supersinglet_fidelity(rho, 6) == pytest.approx(0.5)


def test_spin_zero_truncation_matches_full_n6():
    rho = initial_symmetrised_state({k: P_SINGLET for k in cross_group_links(6)}, 6)
    full, p = distillation_step(rho)
    z = SpinZeroDistiller(6)
    tr, p2 = z.step(z.to_sector(rho))
    assert p == pytest.approx(p2, abs=1e-12)
    assert np.allclose(z.from_sector(tr), full, atol=1e-10)


def test_target_fidelity_and_quarter_turn_sector_check():
    phi = np.pi / 2 - 0.05  # twirled F just above 1/2: the paper's (0, pi) check barely helps
    paper = purify_link(phase_rotated_singlet(phi), rounds=10)
    ext = purify_link(phase_rotated_singlet(phi), rounds=30, target_fidelity=0.99,
                      sector_angles=(0.0, np.pi, np.pi / 2, -np.pi / 2))
    assert paper.fidelity < 0.9
    assert ext.fidelity >= 0.99 and ext.reached_target
    easy = purify_link(phase_rotated_singlet(0.1), rounds=30, target_fidelity=0.99)
    assert easy.rounds_used < 30 and easy.fidelity >= 0.99


def test_alice_readout_error_reduces_visibility():
    from sequence.kernel.timeline import Timeline
    from qcs_simulation.network.protocol import QCSProtocol
    from qcs_simulation.network.topology import build_qcs_star_topology
    from qcs_simulation.utils.config import DEFAULT_CONFIG

    def run(readout):
        tl = Timeline()
        topo = build_qcs_star_topology(tl, config=DEFAULT_CONFIG,
                                       clock_params={r: {"offset": 0.0, "drift": 0.0, "jitter_std": 0.0}
                                                     for r in ("Bob", "Charlie", "Dave")})
        tl.init()
        res = QCSProtocol(topo, shots_per_round=20000, omega=1.0).run_round(
            0, {r: 0.0 for r in ("Bob", "Charlie", "Dave")}, apply_noise=True, readout_error_rates=readout,
            resource="prepared", resource_state=np.outer(supersinglet_vector(4), supersinglet_vector(4).conj()),
            include_loss=False, seed=3)
        return res["expectations"]["Bob"][0]

    clean = run(None)
    flipped = run((0.2, 0.2))
    # Bob's own readout error (0.2) and Alice's (0.2) each shrink <X> by (1 - 2 * 0.2)
    assert clean == pytest.approx(1 / 3, abs=0.02)
    assert flipped == pytest.approx(clean * 0.6 * 0.6, abs=0.02)
