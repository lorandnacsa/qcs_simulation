"""End-to-end resource preparation on a star network (Oujaa et al. Fig. 1 Steps 1-4 + Ahmad et al.).

    fibre links with independent lab phase conventions
      -> raw Bell pairs  e^{i phi_ij Z/2}|Psi^-> through the fibre channels         (Step 1)
      -> BBPSSW purification in the local frames to a common target fidelity      (Step 2)
         + <ZZ> sector check and corrective rotation                              (Step 3)
      -> symmetrised initial state from all Group I - Group II links
         (Ahmad Eqs. 33, 37; N = 4: Eq. 38 from pairs AC, BD, AD, BC)
      -> twirl (Ahmad Step 2, Eq. 27), optional permutation symmetriser (Step 3, Eq. 32)
      -> supersinglet distillation (Ahmad Eq. 42), with memory decoherence while waiting (Step 4)
      -> rho_super, expressed in the local phase conventions, ready for QCS.

Any even N is supported (N = 6 costs ~10 s and ~1 GB per distillation step).

Geometry: Alice is the hub. A pair between sites i and j is emitted by a source at the hub,
so its photons travel L_i and L_j (L_Alice = 0). Raw heralded pair rate:
    R_pair = R_source * eta_i * eta_j,   eta_n = T_fibre(L_n) * eta_transduction * eta_detector.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

from qcs_simulation.core.distillation import (
    cross_group_links,
    distill_supersinglet,
    initial_symmetrised_state,
    su2_twirl,
    supersinglet_symmetrize,
    werner_mix,
)
from qcs_simulation.core.noise import (
    FiberLinkNoiseParams,
    build_fiber_transit_error,
    build_memory_dwell_error,
    compute_fiber_transmission,
)
from qcs_simulation.core.purification import LinkPurificationResult, apply_channel, phase_rotated_singlet, purify_link
from qcs_simulation.core.states import party_names, supersinglet_fidelity

# Link pairs needed by Ahmad Eq. (38) for N = 4 (0-indexed parties); general N: cross_group_links(N)
SUPERSINGLET_LINKS = tuple(cross_group_links(4))


@dataclass
class PreparationConfig:
    """Parameters of the preparation stage."""
    link_params: FiberLinkNoiseParams = field(default_factory=FiberLinkNoiseParams)
    source_rate_hz: float = 1.0e6
    bbpssw_rounds: int = 10                 # maximum rounds when bbpssw_target_fidelity is set
    # Purify every link to the same fidelity (keeps the supersinglet symmetry, Ahmad Eqs. 18-19).
    # None reproduces the paper's fixed-round Fig. 3 setting.
    bbpssw_target_fidelity: Optional[float] = None
    # Rotations tried by the sector check; (0, pi) is the paper's Step 3, +-pi/2 is an extension.
    sector_angles: Tuple[float, ...] = (0.0, np.pi)
    # Ahmad Step 2 (twirl of the initial state) and Step 3 (full permutation symmetriser,
    # not LOCC: off by default, the distribution geometry of Eq. 37 provides the symmetry).
    twirl_initial: bool = True
    symmetrize_initial: bool = False
    distillation_iterations: int = 6
    stop_at_peak: bool = True
    twirl: bool = True
    sector_check: bool = True
    cnot_error: float = 0.0
    local_error_p: float = 0.0
    t1: float = 1.0
    t2: float = 0.1
    # Number of parallel source/memory channels per link (multiplexing). It shortens the
    # time copies wait in memory and raises throughput; it does not change the pair cost.
    include_memory_decoherence: bool = True
    residual_werner_eps: float = 0.0
    memory_multiplexing: float = 1.0
    fiber_speed_m_per_s: float = 2.042e8
    classical_processing_s: float = 1e-6


@dataclass
class PreparedResource:
    """Supersinglet resource produced by `prepare_supersinglet`.

    Attributes:
        rho: Final N-party density matrix after distillation (in the parties' local frames).
        fidelity: Supersinglet fidelity of `rho`.
        links: (i, j) -> purification result of each Bell-pair link.
        distillation: The `DistillationResult` of the supersinglet distillation stage.
        raw_pairs_per_supersinglet: Raw Bell pairs consumed per output supersinglet.
        time_per_supersinglet_s: Expected production time of one supersinglet (s).
        calibration_raw_pairs: Raw pairs spent on sector calibration (summed over links).
        phases: Party -> local phase-convention offset used (rad).
    """

    rho: np.ndarray
    fidelity: float
    links: Dict[Tuple[int, int], LinkPurificationResult]
    distillation: object
    raw_pairs_per_supersinglet: float
    time_per_supersinglet_s: float
    calibration_raw_pairs: float
    phases: Dict[str, float]

    def summary(self) -> Dict[str, float]:
        """Flat dict of the key figures of merit (fidelities, iterations, costs) for CSV output."""
        out = {
            "F_super": self.fidelity,
            "F_initial": self.distillation.fidelity_history[0],
            "distill_iterations": self.distillation.best_iteration,
            "raw_pairs_per_supersinglet": self.raw_pairs_per_supersinglet,
            "time_per_supersinglet_s": self.time_per_supersinglet_s,
            "calibration_raw_pairs": self.calibration_raw_pairs,
        }
        for (i, j), r in self.links.items():
            out[f"F_link_{i}{j}"] = r.fidelity
            out[f"sector_corrected_{i}{j}"] = float(r.sector_corrected)
            out[f"bbpssw_rounds_{i}{j}"] = r.rounds_used
        return out


def site_efficiency(length_km: float, p: FiberLinkNoiseParams) -> float:
    """Heralding efficiency of one site: fibre transmission x transduction x detector.

    A site at length 0 (the hub) has unit fibre transmission.
    """
    eta_f = compute_fiber_transmission(length_km, p) if length_km > 0 else 1.0
    return eta_f * p.transduction_efficiency * p.detector_efficiency


def raw_link_state(phi_ij: float, len_i: float, len_j: float, p: FiberLinkNoiseParams) -> np.ndarray:
    """Raw pair in the local frames after both photons cross their fibres."""
    rho = phase_rotated_singlet(phi_ij)
    rho = apply_channel(rho, build_fiber_transit_error(len_i, p), [0])
    rho = apply_channel(rho, build_fiber_transit_error(len_j, p), [1])
    return rho


def prepare_supersinglet(
    lengths_km: Dict[str, float],
    phases: Optional[Dict[str, float]] = None,
    cfg: Optional[PreparationConfig] = None,
    num_parties: int = 4,
) -> PreparedResource:
    """Run the full preparation pipeline for the N-party star.

    Args:
        lengths_km: Receiver -> hub distance (km). Alice is at the hub.
        phases: Party -> local phase-convention offset (rad). Missing parties: 0.
        cfg: PreparationConfig.
        num_parties: N (even).

    Returns:
        PreparedResource with the final density matrix (local frames) and cost accounting.
    """
    cfg = cfg or PreparationConfig()
    names = party_names(num_parties)
    phases = {n: float((phases or {}).get(n, 0.0)) for n in names}
    length = {n: (0.0 if n == "Alice" else float(lengths_km.get(n, 10.0))) for n in names}
    p = cfg.link_params

    def mem_fn(wait_s):
        return build_memory_dwell_error(wait_s, t1=cfg.t1, t2=cfg.t2) if cfg.include_memory_decoherence else None

    links: Dict[Tuple[int, int], LinkPurificationResult] = {}
    for (i, j) in cross_group_links(num_parties):
        a, b = names[i], names[j]
        rate = cfg.source_rate_hz * site_efficiency(length[a], p) * site_efficiency(length[b], p)
        rho_raw = raw_link_state(phases[b] - phases[a], length[a], length[b], p)
        rtt = 2 * (length[a] + length[b]) * 1e3 / cfg.fiber_speed_m_per_s + cfg.classical_processing_s
        links[(i, j)] = purify_link(
            rho_raw, rounds=cfg.bbpssw_rounds, twirl=cfg.twirl, sector_check=cfg.sector_check,
            gate_error=cfg.cnot_error, raw_pair_time_s=1.0 / rate,
            memory_error_fn=mem_fn if cfg.include_memory_decoherence else None,
            multiplexing=cfg.memory_multiplexing, classical_latency_s=rtt,
            target_fidelity=cfg.bbpssw_target_fidelity, sector_angles=cfg.sector_angles,
        )

    rho3 = initial_symmetrised_state({k: r.rho for k, r in links.items()}, num_parties)
    if cfg.symmetrize_initial:
        rho3 = supersinglet_symmetrize(rho3)
    if cfg.residual_werner_eps > 0:
        rho3 = werner_mix(rho3, cfg.residual_werner_eps)
    # One initial copy uses one pair from each link of a Group-II permutation (Eq. 37); links
    # work in parallel, so the copy time is set by the slowest link.
    copy_time = max(r.time_per_output_s for r in links.values())
    h = num_parties // 2
    from itertools import permutations
    perms = list(permutations(range(h, num_parties)))
    pairs_per_copy = sum(sum(links[(k, sig[k])].raw_pairs_per_output for k in range(h)) for sig in perms) / len(perms)
    local_err = None
    if cfg.local_error_p > 0:
        from qiskit_aer.noise import depolarizing_error
        local_err = depolarizing_error(cfg.local_error_p, 1)
    dist = distill_supersinglet(
        rho3, max_iterations=cfg.distillation_iterations, stop_at_peak=cfg.stop_at_peak,
        local_error=local_err, copy_time_s=copy_time,
        memory_error_fn=mem_fn if cfg.include_memory_decoherence else None,
        multiplexing=cfg.memory_multiplexing,
        classical_latency_s=2 * max(length.values()) * 1e3 / cfg.fiber_speed_m_per_s + cfg.classical_processing_s,
        twirl=cfg.twirl_initial,
    )
    return PreparedResource(
        rho=dist.rho,
        fidelity=supersinglet_fidelity(dist.rho, num_parties),
        links=links,
        distillation=dist,
        raw_pairs_per_supersinglet=dist.copies_per_output * pairs_per_copy,
        # Sequential production time divided by the number of parallel channels (throughput)
        time_per_supersinglet_s=dist.time_per_output_s / cfg.memory_multiplexing,
        calibration_raw_pairs=sum(r.calibration_raw_pairs for r in links.values()),
        phases=phases,
    )
