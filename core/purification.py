"""Bell-pair purification in the *local* phase conventions (Oujaa et al. Fig. 1, Steps 1-3).

Model
-----
A link pair between sites i and j is produced in the global frame as |Psi^->. Expressed in
the two laboratories' *independent* phase conventions it reads e^{i phi_ij Z_1 / 2}|Psi^->,
with phi_ij = phi_j - phi_i, and it is degraded by the fibre channels its photons cross.

BBPSSW (Bennett et al. 1996) is simulated with explicit density matrices:
    twirl (bilateral U (x) U, singlet is a fixed point) -> Werner state of the LOCAL singlet
    unilateral Y: Psi^- -> Phi^+, bilateral CNOT, Z-measure the target pair, keep if equal,
    unilateral Y back.
The twirl turns the unknown phase into isotropic noise with F = cos^2(phi/2); purification
then converges to the *local-frame* singlet iff F > 1/2, i.e. |phi| < pi/2.

Sector check (Step 3): after purification <Z_1 Z_2> -> -1 in the good sector and -> 0 otherwise.
In the latter case a pi rotation e^{i pi Z_1 / 2} on fresh pairs maps phi -> phi + pi.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
from qiskit.quantum_info import DensityMatrix

from qcs_simulation.core.states import singlet_pair_vector

_I2 = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)

PSI_MINUS = singlet_pair_vector()
P_SINGLET = np.outer(PSI_MINUS, PSI_MINUS.conj())


def _op_on(op: np.ndarray, qubit: int, n: int) -> np.ndarray:
    """Embed a 2x2 operator on `qubit` (little-endian) into the n-qubit space."""
    out = np.array([[1.0 + 0j]])
    for q in reversed(range(n)):
        out = np.kron(out, op if q == qubit else _I2)
    return out


def _cnot(control: int, target: int, n: int) -> np.ndarray:
    """2^n x 2^n CNOT unitary on n qubits (little-endian bit order)."""
    dim = 2 ** n
    u = np.zeros((dim, dim), dtype=complex)
    for b in range(dim):
        out = b ^ (1 << target) if (b >> control) & 1 else b
        u[out, b] = 1.0
    return u


def phase_rotated_singlet(phi: float) -> np.ndarray:
    """rho = e^{i phi Z_1/2} |Psi^-><Psi^-| e^{-i phi Z_1/2} (qubit 0 = site i)."""
    u = np.diag(np.exp(1j * phi / 2 * np.array([1, -1])))
    full = _op_on(u, 0, 2)
    psi = full @ PSI_MINUS
    return np.outer(psi, psi.conj())


def singlet_fidelity(rho: np.ndarray) -> float:
    """F = <Psi^-| rho |Psi^->."""
    return float(np.real(PSI_MINUS.conj() @ rho @ PSI_MINUS))


def zz_correlation(rho: np.ndarray) -> float:
    """<Z_1 Z_2> (the paper's sector diagnostic)."""
    return float(np.real(np.trace(rho @ np.kron(_Z, _Z))))


def twirl_to_werner(rho: np.ndarray) -> np.ndarray:
    """Exact bilateral U (x) U twirl: F |Psi-><Psi-| + (1-F)/3 (I - |Psi-><Psi-|)."""
    f = singlet_fidelity(rho)
    return f * P_SINGLET + (1 - f) / 3 * (np.eye(4) - P_SINGLET)


def apply_channel(rho: np.ndarray, channel, qubits: Sequence[int]) -> np.ndarray:
    """Apply a Qiskit/Aer channel (QuantumError or QuantumChannel) to qubits of rho."""
    if channel is None:
        return rho
    if hasattr(channel, "to_quantumchannel"):
        channel = channel.to_quantumchannel()
    dm = DensityMatrix(rho)
    for q in qubits:
        dm = dm.evolve(channel, qargs=[q])
    return dm.data


def bbpssw_round(rho: np.ndarray, twirl: bool = True, gate_error: float = 0.0):
    """One BBPSSW recurrence step on two copies of rho.

    Args:
        rho: 4x4 pair state (singlet target).
        twirl: Apply the U (x) U twirl first (standard BBPSSW).
        gate_error: Two-qubit depolarizing probability of each local CNOT
            (modelled as single-qubit depolarizing p on both qubits after the gate).

    Returns:
        (rho_out, p_success)
    """
    if twirl:
        rho = twirl_to_werner(rho)
    # Psi^- -> Phi^+ by Y on site j (qubit 1)
    y1 = _op_on(_Y, 1, 2)
    phi_rho = y1 @ rho @ y1.conj().T
    # Qubits: 0=A1, 1=B1 (source pair), 2=A2, 3=B2 (target pair)
    big = np.kron(phi_rho, phi_rho)
    u = _cnot(1, 3, 4) @ _cnot(0, 2, 4)
    big = u @ big @ u.conj().T
    if gate_error > 0:
        from qiskit_aer.noise import depolarizing_error
        big = apply_channel(big, depolarizing_error(gate_error, 1), range(4))
    # Keep outcomes with equal Z results on A2, B2
    dim = 16
    idx = np.arange(dim)
    keep = (((idx >> 2) & 1) == ((idx >> 3) & 1))
    proj = np.diag(keep.astype(float))
    big = proj @ big @ proj
    p_succ = float(np.real(np.trace(big)))
    # Trace out qubits 2, 3
    t = big.reshape(2, 2, 2, 2, 2, 2, 2, 2)  # (q3,q2,q1,q0 ; q3',q2',q1',q0')
    out = np.einsum("abijabkl->ijkl", t).reshape(4, 4) / p_succ
    out = y1.conj().T @ out @ y1
    return out, p_succ


def bbpssw_werner_recurrence(f: float) -> tuple:
    """Analytic BBPSSW map for Werner states: (F', p_success)."""
    g = (1 - f) / 3
    p = f**2 + 2 * f * g + 5 * g**2
    return (f**2 + g**2) / p, p


@dataclass
class LinkPurificationResult:
    """Outcome of purifying one link."""
    rho: np.ndarray
    fidelity: float
    fidelity_history: List[float] = field(default_factory=list)
    p_success_history: List[float] = field(default_factory=list)
    raw_pairs_per_output: float = 1.0
    time_per_output_s: float = 0.0
    sector_corrected: bool = False
    zz_after: float = -1.0
    calibration_raw_pairs: float = 0.0
    sector_angle: float = 0.0
    rounds_used: int = 0
    reached_target: bool = True
    plateaued: bool = False


def purify_link(
    rho_raw: np.ndarray,
    rounds: int = 10,
    twirl: bool = True,
    sector_check: bool = True,
    zz_threshold: float = -0.5,
    gate_error: float = 0.0,
    raw_pair_time_s: float = 0.0,
    memory_error_fn=None,
    multiplexing: float = 1.0,
    classical_latency_s: float = 0.0,
    target_fidelity: Optional[float] = None,
    sector_angles: Sequence[float] = (0.0, np.pi),
) -> LinkPurificationResult:
    """Purify a link with BBPSSW and the Step-3 sector check of Oujaa et al. (Fig. 1).

    Args:
        rho_raw: Raw pair state in the local frames.
        rounds: Number of BBPSSW rounds; with `target_fidelity` it is the *maximum* number.
        twirl: Use twirling (required for the phase-independence argument).
        sector_check: Apply the <Z1Z2> diagnostic and the corrective rotations.
        zz_threshold: Diagnostic threshold: <ZZ> above it flags the wrong sector.
        gate_error: Local CNOT depolarizing error.
        raw_pair_time_s: Mean time to obtain one raw heralded pair (s).
        memory_error_fn: Callable wait_s -> single-qubit channel (memory decoherence) applied
            to the waiting copy before each round (None: perfect memory).
        multiplexing: Parallel memory/source channels; the waiting copy waits
            production_time / multiplexing (+ classical latency).
        classical_latency_s: Round-trip time to compare the parity outcomes (per round).
        target_fidelity: Stop as soon as the singlet fidelity reaches this value (all links of a
            network purified to a *common* target keep the supersinglet symmetry, Ahmad
            Eqs. 18-19). In a laboratory the stopping rule uses a fidelity estimate from
            sacrificed pairs; the simulation uses the exact value. If memory decoherence or
            gate errors cap the fidelity below the target, purification stops at its peak
            (further rounds only make the waits longer). An attempt is accepted at once only if
            it reaches the target; otherwise every sector rotation is tried and the attempt with
            the highest fidelity is kept (<ZZ> alone cannot tell a low plateau from success).
            None: fixed `rounds` (the paper's Fig. 3 setting).
        sector_angles: Rotations e^{i a Z_1/2} tried in turn on fresh pairs while the sector
            check fails. The paper's Step 3 uses (0, pi). Adding +-pi/2 (a project extension)
            rescues links whose Preskill phase is close to +-pi/2, where neither 0 nor pi
            brings the twirled fidelity cos^2(phi/2) clearly above 1/2.

    Returns:
        LinkPurificationResult (the first attempt that passed, else the highest-fidelity attempt;
        `calibration_raw_pairs` counts the raw pairs spent on the other attempts).
    """

    def run(rho0):
        rho = rho0.copy()
        f_hist = [singlet_fidelity(twirl_to_werner(rho) if twirl else rho)]
        p_hist = []
        pairs = 1.0
        t_unit = raw_pair_time_s
        plateau = False
        for _ in range(rounds):
            if target_fidelity is not None and f_hist[-1] >= target_fidelity:
                break
            prev = (rho, pairs, t_unit)
            wait = t_unit / multiplexing
            if memory_error_fn is not None and wait > 0:
                # One copy waits ~one production time for its partner (the other is fresh):
                # the BBPSSW inputs are taken as identical copies of their average state.
                rho = 0.5 * (rho + apply_channel(rho, memory_error_fn(wait), [0, 1]))
            if memory_error_fn is not None and classical_latency_s > 0:
                # Both pairs wait for the classical parity comparison
                rho = apply_channel(rho, memory_error_fn(classical_latency_s), [0, 1])
            rho, p = bbpssw_round(rho, twirl=twirl, gate_error=gate_error)
            f_new = singlet_fidelity(rho)
            if target_fidelity is not None and f_new <= f_hist[-1] and f_hist[-1] > 0.5:
                rho, pairs, t_unit = prev  # past the peak: keep the previous round's pairs
                plateau = True
                break
            p_hist.append(p)
            f_hist.append(f_new)
            pairs = 2 * pairs / p
            t_unit = (2 * t_unit / p) + classical_latency_s
        return rho, f_hist, p_hist, pairs, t_unit, plateau

    def passes(res):
        ok_sector = res.zz_after <= zz_threshold
        ok_target = target_fidelity is None or res.fidelity >= target_fidelity
        return ok_sector and ok_target

    angles = list(sector_angles) if sector_check else [0.0]
    attempts = []
    spent = 0.0  # raw pairs consumed by failed attempts (sector calibration)
    for a in angles:
        u = _op_on(np.diag(np.exp(1j * a / 2 * np.array([1, -1]))), 0, 2)
        rho, f, p, pairs, t, plateau = run(u @ rho_raw @ u.conj().T)
        res = LinkPurificationResult(rho, f[-1], f, p, pairs, t, sector_corrected=bool(a != 0.0),
                                     zz_after=zz_correlation(rho), calibration_raw_pairs=spent,
                                     sector_angle=float(a), rounds_used=len(p), plateaued=plateau)
        attempts.append(res)
        if not sector_check or passes(res):
            break
        spent += pairs
    best = attempts[-1]
    if sector_check and not passes(best):
        best = max(attempts, key=lambda r: r.fidelity)
        best.calibration_raw_pairs = spent - best.raw_pairs_per_output
    best.reached_target = target_fidelity is None or best.fidelity >= target_fidelity
    return best
