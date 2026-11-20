"""Purification / distillation checks against Oujaa et al. Sec. 7.2 and Ahmad et al. (2509.20962)."""

import numpy as np
import pytest

from qcs_simulation.core.distillation import (
    apply_to_pure,
    distill_supersinglet,
    initial_symmetrised_state,
    werner_mix,
)
from qcs_simulation.core.preparation import PreparationConfig, prepare_supersinglet
from qcs_simulation.core.purification import (
    P_SINGLET,
    bbpssw_round,
    bbpssw_werner_recurrence,
    phase_rotated_singlet,
    purify_link,
    singlet_fidelity,
    twirl_to_werner,
)
from qcs_simulation.core.states import supersinglet_fidelity, supersinglet_vector, verify_su2_invariance

IDEAL_PAIRS = {k: P_SINGLET for k in [(0, 2), (1, 3), (0, 3), (1, 2)]}


def test_explicit_bbpssw_matches_werner_recurrence():
    rho = twirl_to_werner(phase_rotated_singlet(1.0))
    f = singlet_fidelity(rho)
    for _ in range(4):
        rho, p = bbpssw_round(rho)
        f, p_an = bbpssw_werner_recurrence(f)
        assert np.isclose(singlet_fidelity(rho), f, atol=1e-12)
        assert np.isclose(p, p_an, atol=1e-12)


@pytest.mark.parametrize("phi", [0.2, 0.8, 1.3])
def test_purification_removes_phase_below_pi_over_2(phi):
    """Oujaa: BBPSSW in the local frame converges to the singlet for |phi| < pi/2."""
    res = purify_link(phase_rotated_singlet(phi), rounds=10, sector_check=False)
    assert res.fidelity > 0.95
    assert res.zz_after < -0.95


@pytest.mark.parametrize("phi", [1.8, 2.5, 3.1, -2.2])
def test_sector_diagnostic_and_correction(phi):
    """Oujaa P4: for |phi| >= pi/2, <Z1Z2> -> 0 (not -1); a pi Z rotation restores convergence."""
    bad = purify_link(phase_rotated_singlet(phi), rounds=10, sector_check=False)
    assert abs(bad.zz_after) < 0.2 and bad.fidelity < 0.5
    fixed = purify_link(phase_rotated_singlet(phi), rounds=10, sector_check=True)
    assert fixed.sector_corrected and fixed.fidelity > 0.8


def test_supersinglet_is_fixed_point_eq44():
    s = supersinglet_vector(4)
    v = apply_to_pure(s)
    assert np.isclose(abs(np.vdot(s, v)) ** 2 / np.vdot(v, v).real, 1.0, atol=1e-12)


def test_initial_state_eq38_is_spin_zero():
    rho3 = initial_symmetrised_state(IDEAL_PAIRS)
    assert np.isclose(np.trace(rho3).real, 1.0)
    assert verify_su2_invariance(rho3, 1e-9)
    assert np.isclose(supersinglet_fidelity(rho3), 0.75, atol=1e-12)


def test_ideal_distillation_converges_fig2a():
    """Ahmad Fig. 2a / Oujaa Fig. 3: F -> 1 within ~5 iterations from ideal singlets."""
    res = distill_supersinglet(initial_symmetrised_state(IDEAL_PAIRS), max_iterations=8, stop_at_peak=False)
    f = res.fidelity_history
    assert all(b > a for a, b in zip(f, f[1:]))
    assert f[5] > 0.99 and f[8] > 0.999


def test_noisy_distillation_peaks_then_degrades_fig2b():
    """Ahmad Fig. 2b: with Werner eps = 0.1 the fidelity reaches a maximum and then falls."""
    res = distill_supersinglet(werner_mix(initial_symmetrised_state(IDEAL_PAIRS), 0.1),
                               max_iterations=10, stop_at_peak=False)
    f = np.array(res.fidelity_history)
    k = int(np.argmax(f))
    assert 0 < k < len(f) - 1 and f[-1] < f[k] - 0.1


def test_pipeline_independent_of_lab_phases():
    """With perfect links the pipeline converges to the same (local-frame) supersinglet for any
    phase conventions; phases only change the convergence speed (slow near |phi| = pi/2)."""
    cfg = PreparationConfig(include_memory_decoherence=False, bbpssw_rounds=20, distillation_iterations=6)
    lengths = {"Bob": 1e-3, "Charlie": 1e-3, "Dave": 1e-3}
    from qcs_simulation.core.noise import FiberLinkNoiseParams
    cfg.link_params = FiberLinkNoiseParams(dephasing_length_km=1e12, depolarizing_rate_per_km=0.0,
                                           transduction_fidelity=1.0)
    a = prepare_supersinglet(lengths, {"Bob": 0.4, "Charlie": -0.9, "Dave": 0.2}, cfg)
    b = prepare_supersinglet(lengths, {"Bob": 2.6, "Charlie": -2.9, "Dave": 2.0}, cfg)
    assert any(r.sector_corrected for r in b.links.values())
    assert a.fidelity > 0.99 and b.fidelity > 0.99
