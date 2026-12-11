"""Multipartite supersinglet states, amplitudes and rotation-invariance checks (any even N).

Qubit/party convention (Qiskit little-endian): qubit k belongs to party k, with
Alice = qubit 0 (Group I), parties 0..N/2-1 form Group I and N/2..N-1 form Group II,
exactly as in Oujaa et al. Eq. (7) / Ahmad et al. Eq. (12).
"""

from functools import lru_cache
from itertools import combinations
from math import comb
from typing import Dict, List, Union

import numpy as np
from qiskit.quantum_info import DensityMatrix, Statevector

_BASE_NAMES = ["Alice", "Bob", "Charlie", "Dave", "Eve", "Frank", "Grace", "Heidi", "Ivan", "Judy"]


def party_names(num_parties: int = 4) -> List[str]:
    """Return the canonical party names for an N-party network (Alice first)."""
    if num_parties < 2 or num_parties % 2:
        raise ValueError("Supersinglets exist only for even N >= 2.")
    return [(_BASE_NAMES[k] if k < len(_BASE_NAMES) else f"P{k}") for k in range(num_parties)]


def receiver_names(num_parties: int = 4) -> List[str]:
    """Names of the N-1 receivers (all parties except Alice)."""
    return party_names(num_parties)[1:]


def _dicke_indices(qubits: List[int], k: int) -> List[int]:
    """Bitmasks of all states with exactly k excitations on the given qubits."""
    return [sum(1 << q for q in combo) for combo in combinations(qubits, k)]


@lru_cache(maxsize=None)
def _supersinglet_cached(num_parties: int) -> np.ndarray:
    """Build |S_N> (Eq. 7) once per N; returns a read-only cached array (callers must copy)."""
    n_half = num_parties // 2
    group_1 = list(range(n_half))
    group_2 = list(range(n_half, num_parties))
    psi = np.zeros(2 ** num_parties, dtype=complex)
    for k in range(n_half + 1):
        coeff = (-1) ** k / np.sqrt(n_half + 1)
        norm_1 = 1.0 / np.sqrt(comb(n_half, k))
        norm_2 = 1.0 / np.sqrt(comb(n_half, n_half - k))
        for m1 in _dicke_indices(group_1, k):
            for m2 in _dicke_indices(group_2, n_half - k):
                psi[m1 | m2] += coeff * norm_1 * norm_2
    psi /= np.linalg.norm(psi)
    psi.setflags(write=False)
    return psi


def supersinglet_vector(num_parties: int = 4) -> np.ndarray:
    """Supersinglet |S_N> of Oujaa et al. Eq. (7):

        |S_N> = 1/sqrt(N/2+1) * sum_k (-1)^k |D^{N/2}_k>_I |D^{N/2}_{N/2-k}>_II

    Args:
        num_parties: Even number of qubits N.

    Returns:
        Normalised statevector of length 2^N (Qiskit ordering).
    """
    party_names(num_parties)  # validates N
    return _supersinglet_cached(num_parties).copy()


def four_qubit_supersinglet_vector() -> np.ndarray:
    """The 4-qubit supersinglet:

        |S_4> = ( |0011> + |1100> - 0.5 (|0101> + |1010> + |0110> + |1001>) ) / sqrt(3)

    Equal (up to a global phase -1) to Ahmad et al. Eq. (16).
    """
    return supersinglet_vector(4)


def get_supersinglet_statevector(num_parties: int = 4) -> Statevector:
    """Return |S_N> as a Qiskit Statevector."""
    return Statevector(supersinglet_vector(num_parties))


def get_supersinglet_density_matrix(num_parties: int = 4) -> DensityMatrix:
    """Return |S_N><S_N| as a Qiskit DensityMatrix."""
    return DensityMatrix(get_supersinglet_statevector(num_parties))


def singlet_pair_vector() -> np.ndarray:
    """Bell singlet |Psi^-> = (|01> - |10>)/sqrt(2) on 2 qubits."""
    psi = np.zeros(4, dtype=complex)
    psi[0b01] = 1 / np.sqrt(2)  # qubit0 = 1, qubit1 = 0
    psi[0b10] = -1 / np.sqrt(2)
    return psi


# --- angular momentum ---------------------------------------------------------------

_PAULI = {
    "x": np.array([[0, 1], [1, 0]], dtype=complex),
    "y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def single_qubit_operator(op: np.ndarray, qubit: int, num_qubits: int) -> np.ndarray:
    """Embed a 2x2 operator on `qubit` (Qiskit little-endian) into the N-qubit space."""
    out = np.array([[1.0 + 0j]])
    for q in reversed(range(num_qubits)):
        out = np.kron(out, op if q == qubit else np.eye(2, dtype=complex))
    return out


@lru_cache(maxsize=None)
def _total_spin(num_qubits: int):
    """Cached tuple (S_x, S_y, S_z) of total spin operators on `num_qubits` qubits."""
    ops = []
    for axis in ("x", "y", "z"):
        j_k = sum(0.5 * single_qubit_operator(_PAULI[axis], q, num_qubits) for q in range(num_qubits))
        ops.append(j_k)
    return tuple(ops)


def build_total_angular_momentum_operators(num_qubits: int = 4):
    """Total spin operators S_k = (1/2) sum_i sigma_k^(i), k = x, y, z."""
    return _total_spin(num_qubits)


def verify_su2_invariance(
    state: Union[np.ndarray, Statevector, DensityMatrix],
    tolerance: float = 1e-9,
) -> bool:
    """Check the singlet conditions of Oujaa et al. Eq. (2).

    For a statevector: ||S_k |psi>|| < tol for k = x, y, z.
    For a density matrix: ||[S_k, rho]|| < tol.
    """
    vec = state.data if isinstance(state, (Statevector, DensityMatrix)) else np.asarray(state)
    dim = vec.shape[0]
    num_qubits = int(round(np.log2(dim)))
    jx, jy, jz = build_total_angular_momentum_operators(num_qubits)
    if vec.ndim == 1:
        return bool(all(np.linalg.norm(j @ vec) < tolerance for j in (jx, jy, jz)))
    if vec.ndim == 2:
        return bool(all(np.linalg.norm(j @ vec - vec @ j) < tolerance for j in (jx, jy, jz)))
    raise ValueError(f"Unsupported array dimension {vec.ndim} for quantum state.")


# --- amplitudes ------------------------------------------------------------------------

def theoretical_amplitudes(num_parties: int = 4) -> Dict[str, float]:
    """Oujaa et al. Eq. (8): A_n = 1/3 (Group I receivers), -(N+4)/(3N) (Group II)."""
    names = party_names(num_parties)
    n_half = num_parties // 2
    amps = {}
    for idx in range(1, num_parties):
        amps[names[idx]] = 1.0 / 3.0 if idx < n_half else -(num_parties + 4) / (3.0 * num_parties)
    return amps


def correlation_amplitudes(state: Union[np.ndarray, DensityMatrix]) -> Dict[str, float]:
    """Numerically evaluate A_n = <Z_1 Z_n> (Oujaa Sec. 5.2) for a pure or mixed state."""
    data = state.data if isinstance(state, (Statevector, DensityMatrix)) else np.asarray(state)
    dim = data.shape[0]
    num_qubits = int(round(np.log2(dim)))
    idx = np.arange(dim)
    z = 1 - 2 * ((idx[:, None] >> np.arange(num_qubits)[None, :]) & 1)  # (dim, N) of +/-1
    probs = np.abs(data) ** 2 if data.ndim == 1 else np.real(np.diag(data))
    names = party_names(num_qubits)
    return {names[n]: float(np.sum(probs * z[:, 0] * z[:, n])) for n in range(1, num_qubits)}


def supersinglet_fidelity(rho: np.ndarray, num_parties: int = 4) -> float:
    """F = <S_N| rho |S_N> (Ahmad et al. Eq. 45)."""
    psi = supersinglet_vector(num_parties)
    rho = np.asarray(rho)
    if rho.ndim == 1:
        return float(abs(np.vdot(psi, rho)) ** 2)
    return float(np.real(np.vdot(psi, rho @ psi)))
