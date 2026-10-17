"""Multipartite entangled supersinglet states and rotation-invariance verification."""

from typing import Union
import numpy as np
from qiskit.quantum_info import DensityMatrix, Statevector, Operator


def four_qubit_supersinglet_vector() -> np.ndarray:
    """Generate the exact 4-qubit total-spin singlet statevector.

    The state is defined on parties A, B, C, D in the computational basis:
        |ψ0⟩ = ( |0011⟩ + |1100⟩ - 0.5 * (|0101⟩ + |1010⟩ + |0110⟩ + |1001⟩) ) / √3

    Returns:
        np.ndarray: Normalized complex statevector of length 16.
    """
    psi = np.zeros(16, dtype=complex)

    # In Qiskit big-endian indexing (or standard binary):
    # |0011> -> index 3, |1100> -> index 12
    # |0101> -> index 5, |1010> -> index 10
    # |0110> -> index 6, |1001> -> index 9
    psi[3] = 1.0
    psi[12] = 1.0
    psi[5] = -0.5
    psi[10] = -0.5
    psi[6] = -0.5
    psi[9] = -0.5

    norm = np.linalg.norm(psi)
    return psi / norm


def get_supersinglet_statevector() -> Statevector:
    """Return the 4-qubit supersinglet as a Qiskit Statevector.

    Note:
        Qiskit ordering convention is |q3 q2 q1 q0>. When initializing from an
        array, statevector element i corresponds to binary(i).

    Returns:
        Statevector: Qiskit Statevector representation of |ψ0⟩.
    """
    return Statevector(four_qubit_supersinglet_vector())


def get_supersinglet_density_matrix() -> DensityMatrix:
    """Return the 4-qubit supersinglet as a Qiskit DensityMatrix.

    Returns:
        DensityMatrix: Density matrix ρ = |ψ0⟩⟨ψ0|.
    """
    return DensityMatrix(get_supersinglet_statevector())


def build_total_angular_momentum_operators() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct total angular momentum operators J_x, J_y, J_z for 4 spin-1/2 particles.

    Defined as:
        J_k = (1/2) * sum_{i=0}^3 sigma_k^(i)

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: Matrices for (J_x, J_y, J_z) of size 16x16.
    """
    pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pauli_z = np.array([[1, 0], [0, -1]], dtype=complex)
    identity = np.eye(2, dtype=complex)

    paulis = [pauli_x, pauli_y, pauli_z]
    j_ops = []

    for p in paulis:
        j_k = np.zeros((16, 16), dtype=complex)
        for i in range(4):
            # Tensor product: I x ... x sigma x ... x I
            terms = [identity] * 4
            terms[i] = p
            term_mat = terms[0]
            for m in terms[1:]:
                term_mat = np.kron(term_mat, m)
            j_k += 0.5 * term_mat
        j_ops.append(j_k)

    return j_ops[0], j_ops[1], j_ops[2]


def verify_su2_invariance(
    state: Union[np.ndarray, Statevector, DensityMatrix],
    tolerance: float = 1e-9,
) -> bool:
    """Verify that the state is a total spin singlet (J_x|ψ⟩ = J_y|ψ⟩ = J_z|ψ⟩ = 0).

    Args:
        state: Statevector, DensityMatrix, or 1D complex numpy array.
        tolerance: Numerical threshold for residual norms.

    Returns:
        bool: True if state is an invariant singlet within tolerance.

    Raises:
        ValueError: If state array has unsupported dimensions.
    """
    if isinstance(state, Statevector):
        vec = state.data
    elif isinstance(state, DensityMatrix):
        vec = state.data
    else:
        vec = np.asarray(state)

    jx, jy, jz = build_total_angular_momentum_operators()

    if vec.ndim == 1:
        # Statevector case: check ||J_k |psi>|| ~ 0
        norm_x = np.linalg.norm(jx @ vec)
        norm_y = np.linalg.norm(jy @ vec)
        norm_z = np.linalg.norm(jz @ vec)
        return bool(norm_x < tolerance and norm_y < tolerance and norm_z < tolerance)
    elif vec.ndim == 2:
        # Density matrix case: check commutators [J_k, rho] ~ 0
        comm_x = np.linalg.norm(jx @ vec - vec @ jx)
        comm_y = np.linalg.norm(jy @ vec - vec @ jy)
        comm_z = np.linalg.norm(jz @ vec - vec @ jz)
        return bool(comm_x < tolerance and comm_y < tolerance and comm_z < tolerance)
    else:
        raise ValueError(f"Unsupported array dimension {vec.ndim} for quantum state.")
