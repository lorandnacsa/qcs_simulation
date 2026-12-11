"""Supersinglet distillation for any even N (Ahmad et al., arXiv:2509.20962).

Protocol (their Sec. V A):
    1. Initial spin-zero state from purified Bell pairs |Psi^->_{k, N/2+k} (Eq. 33), each pair
       linking Group I and Group II.
    2. Twirl T(rho) = int dU U^{(x)N} rho U^{dagger (x)N} (Eq. 26-27): removes coherences between
       spin sectors. Implemented exactly as the Hilbert-Schmidt projection onto the commutant
       of U^{(x)N}, i.e. the span of the qubit permutation operators (Schur-Weyl duality).
    3. Permutation symmetrisation (Eq. 32) with the supersinglet symmetry (Eqs. 18-19); for the
       Bell-pair start it reduces to permuting Group II only (Eq. 37), which is realised in the
       distribution geometry (e.g. N = 4: half the pairs as (1,3)(2,4), half as (1,4)(2,3),
       Eq. 38). `supersinglet_symmetrize` implements the full Eq. (32) (not LOCC).
    4-5. Each party holds 3 copies; it measures the local total spin and post-selects the
       j = 1/2, alpha = 1 sector, mapped by the Schur transform onto one qubit:
           M_{1/2,1} = |0><0^(3)| + |1><1^(3)|                                [Eq. (25)]
           |0^(3)> = (-2|001> + |010> + |100>)/sqrt(6)
           |1^(3)> = (-2|110> + |101> + |011>)/sqrt(6)                         [Eq. (9)]
       rho -> M rho^{(x)3} M^dagger / p_suc                               [Eqs. (42)-(43)]
    6. Iterate.

Numerics
--------
* Full density matrices, any N (practical up to N = 6): Eq. (42) is evaluated as a trilinear map
  on the vectorised state ("superket", 4 values per party), contracting one party at a time.
  The 2^{3N} x 2^{3N} three-copy matrix is never formed; memory ~ 16^N complex numbers.
* States entirely in the s = 0 sector, N <= 8: Appendix E truncation (`SpinZeroDistiller`), where
  rho is an A(N,0) x A(N,0) matrix and M maps the s = 0 sector onto itself (Eq. E5).
"""

from dataclasses import dataclass, field
from functools import lru_cache
from itertools import permutations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from qcs_simulation.core.purification import apply_channel
from qcs_simulation.core.states import (
    build_total_angular_momentum_operators,
    supersinglet_fidelity,
    supersinglet_vector,
)

N_PARTIES = 4  # default network size (backwards compatibility)


def num_qubits_of(rho: np.ndarray) -> int:
    """Number of qubits n of a 2^n-dimensional state vector or density matrix.

    Raises:
        ValueError: If the dimension is not a power of 2.
    """
    n = int(round(np.log2(np.asarray(rho).shape[0])))
    if 2 ** n != np.asarray(rho).shape[0]:
        raise ValueError("state dimension is not a power of 2")
    return n


# ------------------------------------------------------------------ local measurement operator

def _local_measurement_operator() -> np.ndarray:
    """2 x 8 matrix of M_{1/2,1}; column index j = b1 + 2 b2 + 4 b3 (b_d = bit of copy d)."""
    def ket(b1, b2, b3):
        v = np.zeros(8)
        v[b1 + 2 * b2 + 4 * b3] = 1.0
        return v
    # |d1 d2 d3> notation of the paper
    zero3 = (-2 * ket(0, 0, 1) + ket(0, 1, 0) + ket(1, 0, 0)) / np.sqrt(6)
    one3 = (-2 * ket(1, 1, 0) + ket(1, 0, 1) + ket(0, 1, 1)) / np.sqrt(6)
    return np.vstack([zero3, one3]).astype(complex)


@lru_cache(maxsize=None)
def _local_tensor() -> np.ndarray:
    """m3[o, b1, b2, b3] (copy bits b1, b2, b3)."""
    m = _local_measurement_operator().reshape(2, 2, 2, 2)  # (o, b3, b2, b1)
    out = np.ascontiguousarray(m.transpose(0, 3, 2, 1))
    out.setflags(write=False)
    return out


@lru_cache(maxsize=None)
def _local_superop_tensor() -> np.ndarray:
    """T[O, A, B, C] = m3[o,a,b,c] m3*[o',a',b',c'] with combined indices X = 2 x + x'."""
    m3 = _local_tensor()
    t = np.einsum("oabc,pxyz->opaxbycz", m3, m3.conj()).reshape(4, 4, 4, 4)
    t.setflags(write=False)
    return t


@lru_cache(maxsize=None)
def _global_operator() -> np.ndarray:
    """N = 4 only: M[o, c1, c2, c3] = prod_n m[o_n, j_n], j_n = bit_n(c1) + 2 bit_n(c2) + 4 bit_n(c3)."""
    m = _local_measurement_operator()
    dim = 2 ** N_PARTIES
    bits = (np.arange(dim)[:, None] >> np.arange(N_PARTIES)[None, :]) & 1  # (16, 4)
    big = np.ones((dim, dim, dim, dim), dtype=complex)
    for n in range(N_PARTIES):
        j = bits[:, n][:, None, None] + 2 * bits[:, n][None, :, None] + 4 * bits[:, n][None, None, :]
        o_n = bits[:, n]
        big *= m[o_n[:, None, None, None], j[None]]
    big.setflags(write=False)
    return big


def _contract_parties(x: np.ndarray, labels: List, local: np.ndarray, n: int) -> Tuple[np.ndarray, List]:
    """Contract axes ('a',k), ('b',k) of x with local[o, a, b, c] for every party k.

    Leading axes of x that are not party axes (batch axes) are carried along. Returns the
    tensor and its axis labels, with ('o',k) and ('c',k) replacing ('a',k), ('b',k).
    """
    for k in range(n):
        ia, ib = labels.index(("a", k)), labels.index(("b", k))
        x = np.tensordot(x, local, axes=([ia, ib], [1, 2]))  # new axes (o, c) at the end
        labels = [l for i, l in enumerate(labels) if i not in (ia, ib)] + [("o", k), ("c", k)]
    return x, labels


# ------------------------------------------------------------------ superket representation

def _to_superket(rho: np.ndarray, n: int) -> np.ndarray:
    """rho (2^n x 2^n, little-endian) -> tensor (4,)*n, axis k = party k, index 2 row + col."""
    t = np.asarray(rho).reshape((2,) * (2 * n))  # rows q_{n-1}..q_0, cols q_{n-1}..q_0
    axes = []
    for k in range(n):
        axes += [n - 1 - k, 2 * n - 1 - k]
    return t.transpose(axes).reshape((4,) * n)


def _from_superket(r: np.ndarray, n: int) -> np.ndarray:
    """Inverse of `_to_superket`: tensor (4,)*n -> 2^n x 2^n little-endian density matrix."""
    t = r.reshape((2,) * (2 * n))  # (row0, col0, row1, col1, ...)
    rows = [2 * (n - 1 - q) for q in range(n)]  # row of party n-1 first
    cols = [2 * (n - 1 - q) + 1 for q in range(n)]
    return t.transpose(rows + cols).reshape(2 ** n, 2 ** n)


def _distillation_map_general(rho: np.ndarray) -> np.ndarray:
    """Unnormalised M rho^{(x)3} M^dagger for any N (exact, superket contraction)."""
    n = num_qubits_of(rho)
    r = _to_superket(rho, n)
    x = np.multiply.outer(r, r)
    labels = [("a", k) for k in range(n)] + [("b", k) for k in range(n)]
    x, labels = _contract_parties(x, labels, _local_superop_tensor(), n)
    c_axes = [labels.index(("c", k)) for k in range(n)]
    x = np.tensordot(x, r, axes=(c_axes, list(range(n))))
    labels = [l for i, l in enumerate(labels) if i not in c_axes]
    x = x.transpose([labels.index(("o", k)) for k in range(n)])
    return _from_superket(x, n)


def distillation_step(rho: np.ndarray) -> Tuple[np.ndarray, float]:
    """One recurrence step rho -> M rho^{(x)3} M^dagger / p_suc (Eqs. 42-43), any even N.

    Returns (rho', p_suc).
    """
    rho = np.asarray(rho)
    if num_qubits_of(rho) == N_PARTIES:
        m = _global_operator()
        y = np.einsum("oabc,ax,by,cz->oxyz", m, rho, rho, rho, optimize=True)
        out = np.einsum("oxyz,pxyz->op", y, m.conj(), optimize=True)
    else:
        out = _distillation_map_general(rho)
    p = float(np.real(np.trace(out)))
    return (out / p if p > 0 else out), p


def apply_to_pure(psi: np.ndarray) -> np.ndarray:
    """M |psi>^{(x)3} (unnormalised), for the fixed-point check of Eq. (44). Any even N."""
    psi = np.asarray(psi)
    n = num_qubits_of(psi)
    v = psi.reshape((2,) * n).transpose(list(range(n))[::-1])  # axis k = party k
    x = np.multiply.outer(v, v)
    labels = [("a", k) for k in range(n)] + [("b", k) for k in range(n)]
    x, labels = _contract_parties(x, labels, _local_tensor(), n)
    c_axes = [labels.index(("c", k)) for k in range(n)]
    x = np.tensordot(x, v, axes=(c_axes, list(range(n))))
    labels = [l for i, l in enumerate(labels) if i not in c_axes]
    x = x.transpose([labels.index(("o", k)) for k in range(n)][::-1])
    return x.reshape(-1)


# ------------------------------------------------------------------ permutations, twirl

@lru_cache(maxsize=None)
def _perm_index(perm: Tuple[int, ...]) -> np.ndarray:
    """Index map of P_sigma |k_1..k_N> = |k_sigma(1)..k_sigma(N)> (Ahmad Eq. 14): out[b] = P b."""
    n = len(perm)
    b = np.arange(2 ** n)
    bits = (b[:, None] >> np.arange(n)[None, :]) & 1
    new_bits = bits[:, list(perm)]  # new bit q = old bit sigma(q)
    out = (new_bits << np.arange(n)[None, :]).sum(axis=1)
    out.setflags(write=False)
    return out


def permute_qubits(rho: np.ndarray, perm: Sequence[int]) -> np.ndarray:
    """P_sigma rho P_sigma^dagger."""
    idx = _perm_index(tuple(perm))
    out = np.empty_like(rho)
    out[np.ix_(idx, idx)] = rho
    return out


@lru_cache(maxsize=None)
def _twirl_data(n: int):
    """Cached data for `su2_twirl`: permutation index maps and the Gram pseudo-inverse.

    Returns (idx, gram_pinv), where idx[i] is the index map of the i-th of the n! qubit
    permutations and gram_pinv is the pseudo-inverse of the Gram matrix Tr(P_i^T P_j).
    """
    perms = list(permutations(range(n)))
    idx = np.array([_perm_index(p) for p in perms])  # (n!, 2^n)
    gram = (idx[:, None, :] == idx[None, :, :]).sum(axis=2).astype(float)  # Tr(P_i^T P_j)
    return idx, np.linalg.pinv(gram, rcond=1e-10, hermitian=True)


def su2_twirl(rho: np.ndarray) -> np.ndarray:
    """Exact twirl T(rho) = int dU U^{(x)N} rho U^{dagger (x)N} (Ahmad Eqs. 26-27).

    The twirl is the Hilbert-Schmidt orthogonal projection onto the commutant of U^{(x)N},
    which by Schur-Weyl duality is the span of the qubit permutation operators.
    Practical for N <= 6 (720 permutations).
    """
    rho = np.asarray(rho)
    n = num_qubits_of(rho)
    idx, gram_pinv = _twirl_data(n)
    cols = np.arange(2 ** n)
    c = np.array([rho[i, cols].sum() for i in idx])  # Tr(P_i^T rho)
    coef = gram_pinv @ c
    out = np.zeros_like(rho, dtype=complex)
    for k, i in zip(coef, idx):
        out[i, cols] += k
    return out


def supersinglet_symmetry_group(n: int) -> List[Tuple[int, ...]]:
    """Q of Eq. (32): permutations within Group I and within Group II, and the I <-> II swap."""
    h = n // 2
    out = []
    for p1 in permutations(range(h)):
        for p2 in permutations(range(h, n)):
            base = tuple(p1) + tuple(p2)
            out.append(base)
            out.append(tuple(base[(q + h) % n] for q in range(n)))
    return out


def supersinglet_symmetrize(rho: np.ndarray) -> np.ndarray:
    """Permutation symmetriser W(rho) = 1/|Q| sum_Q P rho P^dagger (Ahmad Eq. 32). Not LOCC."""
    n = num_qubits_of(rho)
    q = supersinglet_symmetry_group(n)
    return sum(permute_qubits(rho, p) for p in q) / len(q)


# ------------------------------------------------------------------ initial states

def cross_group_links(n: int) -> List[Tuple[int, int]]:
    """All Group I - Group II pairs (k, l) used by the symmetrised Bell-pair start (Eq. 37)."""
    h = n // 2
    return [(k, l) for k in range(h) for l in range(h, n)]


def embed_pairs(pair_states: Sequence[Tuple[np.ndarray, Tuple[int, int]]], n: int) -> np.ndarray:
    """Tensor product of 2-qubit states placed on disjoint qubit pairs of an n-qubit register.

    Within each pair, the pair state's qubit 0 maps to the first listed party.
    """
    big = np.array([[1.0 + 0j]])
    slots: List[int] = []
    for rho, (i, j) in pair_states:
        big = np.kron(rho, big)  # new pair occupies the next two (higher) slots
        slots += [i, j]
    if sorted(slots) != list(range(n)):
        raise ValueError("pairs must cover every qubit exactly once")
    t = big.reshape([2] * (2 * n))  # axes: slot n-1..0 (rows), then columns
    slot_of = {q: s for s, q in enumerate(slots)}
    row_axes = [n - 1 - slot_of[q] for q in range(n - 1, -1, -1)]
    return t.transpose(row_axes + [a + n for a in row_axes]).reshape(2 ** n, 2 ** n)


def embed_two_pairs(rho_p: np.ndarray, pair_p: Tuple[int, int],
                    rho_q: np.ndarray, pair_q: Tuple[int, int]) -> np.ndarray:
    """N = 4 helper: place two 2-qubit states on qubit pairs pair_p and pair_q."""
    return embed_pairs([(rho_p, pair_p), (rho_q, pair_q)], 4)


def initial_symmetrised_state(pairs: Dict[Tuple[int, int], np.ndarray],
                              num_parties: Optional[int] = None) -> np.ndarray:
    """Ahmad et al. Eqs. (33), (37): rho_3 = 1/(N/2)! sum_{sigma_II} (x)_k rho_{k, N/2 + sigma(k)}.

    N = 4 gives Eq. (38): 1/2 (rho_13 (x) rho_24 + rho_14 (x) rho_23).

    Args:
        pairs: {(k, l): rho_kl} for every cross-group link (0-indexed, k in Group I).
        num_parties: N (inferred from the links if omitted).
    """
    n = num_parties or (max(max(k) for k in pairs) + 1)
    h = n // 2
    terms = []
    for sigma in permutations(range(h, n)):
        terms.append(embed_pairs([(pairs[(k, sigma[k])], (k, sigma[k])) for k in range(h)], n))
    return sum(terms) / len(terms)


def werner_mix(rho: np.ndarray, eps: float) -> np.ndarray:
    """Ahmad et al. Eq. (46): (1 - eps) rho + eps I / 2^N."""
    return (1 - eps) * rho + eps * np.eye(rho.shape[0]) / rho.shape[0]


def modified_ghz_vector(n: int) -> np.ndarray:
    """Ahmad et al. Eq. (48): (X on Group I) (|0..0> + (-1)^{N/2} |1..1>)/sqrt(2)."""
    v = np.zeros(2 ** n, dtype=complex)
    v[0] = 1.0
    v[-1] = (-1) ** (n // 2)
    flip = sum(1 << q for q in range(n // 2))
    out = np.zeros_like(v)
    out[np.arange(2 ** n) ^ flip] = v
    return out / np.sqrt(2)


# ------------------------------------------------------------------ spin-zero sector (Appendix E)

@lru_cache(maxsize=None)
def spin_zero_basis(n: int) -> np.ndarray:
    """Orthonormal basis (columns) of the s = 0 sector, dimension A(N, 0)."""
    sx, sy, sz = build_total_angular_momentum_operators(n)
    s2 = sx @ sx + sy @ sy + sz @ sz
    w, v = np.linalg.eigh(s2)
    basis = v[:, np.abs(w) < 1e-8]
    basis.setflags(write=False)
    return basis


def spin_zero_projector(n: int) -> np.ndarray:
    """Projector Pi_0 onto the total-spin s = 0 sector of n qubits (2^n x 2^n)."""
    b =spin_zero_basis(n)
    return b @ b.conj().T


class SpinZeroDistiller:
    """Eq. (42) restricted to the s = 0 sector (Ahmad et al. Appendix E, Eqs. E4-E6).

    rho (A x A, in the basis `spin_zero_basis(N)`) -> G rho^{(x)3} G^dagger, with
    G[alpha, a1, a2, a3] = <alpha| M |a1, a2, a3>. Exact for states with rho = Pi_0 rho Pi_0.
    Practical up to N = 8.
    """

    def __init__(self, n: int):
        """Precompute the sector map G and the supersinglet vector for n parties.

        Args:
            n: Number of parties N (even).
        """
        self.n = n
        self.basis = spin_zero_basis(n)
        a = self.basis.shape[1]
        vecs = [self.basis[:, i].reshape((2,) * n).transpose(list(range(n))[::-1]) for i in range(a)]
        v = np.stack(vecs)  # (A, 2,..,2), axis 1+k = party k
        flat = v.reshape(a, -1)
        x = (flat[:, None, :, None] * flat[None, :, None, :]).reshape((a, a) + (2,) * (2 * n))
        labels = ["i", "j"] + [("a", k) for k in range(n)] + [("b", k) for k in range(n)]
        x, labels = _contract_parties(x, labels, _local_tensor(), n)
        c_axes = [labels.index(("c", k)) for k in range(n)]
        x = np.tensordot(x, v, axes=(c_axes, list(range(1, n + 1))))  # last axis: a3
        labels = [l for i, l in enumerate(labels) if i not in c_axes] + ["k"]
        x = x.transpose([labels.index("i"), labels.index("j"), labels.index("k")]
                        + [labels.index(("o", k)) for k in range(n)][::-1])
        out_vecs = x.reshape(a, a, a, 2 ** n)
        self.g = np.einsum("pa,ijka->pijk", self.basis.conj().T, out_vecs)  # (A, A, A, A)
        self.supersinglet = self.basis.conj().T @ supersinglet_vector(n)

    def to_sector(self, rho: np.ndarray) -> np.ndarray:
        """Restrict a full 2^N x 2^N density matrix to the s = 0 sector (A x A)."""
        return self.basis.conj().T @ rho @ self.basis

    def from_sector(self, r: np.ndarray) -> np.ndarray:
        """Embed an A x A sector matrix back into the full 2^N x 2^N space."""
        return self.basis @ r @ self.basis.conj().T

    def step(self, r: np.ndarray) -> Tuple[np.ndarray, float]:
        """One recurrence step r -> G r^{(x)3} G^dagger / p_suc in the sector.

        Returns (r', p_suc).
        """
        g = self.g
        y = np.einsum("pijk,ix,jy,kz->pxyz", g, r, r, r, optimize=True)
        out = np.einsum("pxyz,qxyz->pq", y, g.conj(), optimize=True)
        p = float(np.real(np.trace(out)))
        return (out / p if p > 0 else out), p

    def fidelity(self, r: np.ndarray) -> float:
        """Supersinglet fidelity <S_N| r |S_N> of a sector matrix."""
        s = self.supersinglet
        return float(np.real(s.conj() @ r @ s))

    def run(self, r: np.ndarray, iterations: int) -> Tuple[List[float], List[float]]:
        """Apply `step` `iterations` times.

        Returns (fidelity_history, p_success_history); the fidelity history includes the
        initial state, so it has one more entry than the success history.
        """
        f, p_hist = [self.fidelity(r)], []
        for _ in range(iterations):
            r, p = self.step(r)
            f.append(self.fidelity(r))
            p_hist.append(p)
        return f, p_hist


# ------------------------------------------------------------------ iteration driver

@dataclass
class DistillationResult:
    """Output of `distill_supersinglet` (values refer to the selected iteration).

    Attributes:
        rho: Distilled density matrix.
        fidelity: Supersinglet fidelity of `rho`.
        best_iteration: Index of the selected iteration (0 = initial state).
        fidelity_history: Fidelity after every iteration, starting with the initial state.
        p_success_history: Post-selection success probability of every step.
        copies_per_output: Expected number of initial copies consumed per output state.
        time_per_output_s: Expected production time of one output state (s).
    """

    rho: np.ndarray
    fidelity: float
    best_iteration: int
    fidelity_history: List[float] = field(default_factory=list)
    p_success_history: List[float] = field(default_factory=list)
    copies_per_output: float = 1.0
    time_per_output_s: float = 0.0


def distill_supersinglet(
    rho0: np.ndarray,
    max_iterations: int = 8,
    stop_at_peak: bool = True,
    local_error=None,
    copy_time_s: float = 0.0,
    memory_error_fn=None,
    multiplexing: float = 1.0,
    classical_latency_s: float = 0.0,
    twirl: bool = False,
) -> DistillationResult:
    """Iterate the supersinglet distillation map and keep the best iteration.

    Args:
        rho0: Initial 2^N x 2^N state (any even N; N = 6 needs ~1 GB per step).
        max_iterations: Maximum recurrence steps.
        stop_at_peak: Return the iteration with maximum fidelity (noise makes F peak then fall,
            Ahmad et al. Fig. 2b) instead of the last one.
        local_error: Optional single-qubit channel applied to each qubit before every local
            spin measurement (imperfect local operations).
        copy_time_s: Mean production time of one initial copy (s).
        memory_error_fn: wait_s -> single-qubit memory channel, applied to copies waiting for
            the other two. Wait = production time / multiplexing + classical latency.
        multiplexing: Number of parallel memory/source channels (shortens waits, not cost).
        classical_latency_s: Broadcast latency of the post-selection results per step.
        twirl: Apply the Step-2 twirl (Eq. 27) to rho0 before iterating.

    Returns:
        DistillationResult.
    """
    n = num_qubits_of(rho0)
    if twirl:
        rho0 = su2_twirl(rho0)
    states = [rho0]
    f_hist = [supersinglet_fidelity(rho0, n)]
    p_hist, copies, times = [], [1.0], [copy_time_s]
    rho = rho0
    for _ in range(max_iterations):
        wait = times[-1] / multiplexing + classical_latency_s
        if memory_error_fn is not None and wait > 0:
            rho = apply_channel(rho, memory_error_fn(wait), range(n))
        if local_error is not None:
            rho = apply_channel(rho, local_error, range(n))
        rho_next, p = distillation_step(rho)
        if not np.isfinite(p) or p < 1e-15:
            break  # resource fully decohered: no supersinglet component left to distil
        rho = rho_next
        states.append(rho)
        p_hist.append(p)
        f_hist.append(supersinglet_fidelity(rho, n))
        copies.append(3 * copies[-1] / p)
        # Each step waits for 3 input copies and for the broadcast of the outcomes
        times.append(3 * times[-1] / p + classical_latency_s)
    k = int(np.argmax(f_hist)) if stop_at_peak else len(f_hist) - 1
    return DistillationResult(states[k], f_hist[k], k, f_hist, p_hist, copies[k], times[k])
