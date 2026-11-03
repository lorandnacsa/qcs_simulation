"""Measurement observables, expectation values, and clock skew estimators."""

from typing import Dict, Optional, Tuple, Union
import numpy as np

# Mapping of node names to classical bit index (and qubit index)
NODE_INDEX_MAP = {
    "Alice": 0,
    "Bob": 1,
    "Charlie": 2,
    "Dave": 3,
}

# Theoretical oscillation amplitudes for N=4 singlet protocol (Oujaa et al.)
THEORETICAL_AMPLITUDES = {
    "Bob": 1.0 / 3.0,
    "Charlie": -2.0 / 3.0,
    "Dave": -2.0 / 3.0,
}


def _get_bit_for_qubit(bitstring: str, qubit_idx: int) -> int:
    """Extract bit value for a specific qubit index from a Qiskit bitstring.

    In Qiskit, bitstrings are ordered with the highest index first:
    e.g. 'c[3] c[2] c[1] c[0]'.

    Args:
        bitstring: Space-separated or continuous classical bitstring.
        qubit_idx: Index of the qubit/clbit of interest.

    Returns:
        int: Bit value (0 or 1).
    """
    cleaned = bitstring.replace(" ", "")
    pos = len(cleaned) - 1 - qubit_idx
    return int(cleaned[pos])


def compute_node_expectations_from_counts(
    counts: Dict[str, int],
    nodes: Tuple[str, ...] = ("Bob", "Charlie", "Dave"),
    effective_shots: Optional[Dict[str, int]] = None,
) -> Dict[str, Tuple[float, float]]:
    """Compute single-qubit expectation values <X_i> and standard errors from shot counts.

    Eigenvalue convention:
        bit 0 -> eigenvalue +1
        bit 1 -> eigenvalue -1

    Args:
        counts: Qiskit Aer measurement counts dict (e.g. {'0010': 450, ...}).
        nodes: Tuple of node names to evaluate.
        effective_shots: Optional dictionary of effective heralded shot counts per node
            accounting for distance-dependent fiber attenuation and detector efficiency.

    Returns:
        Dict mapping node name to (mean_expectation, standard_error).
    """
    total_shots = sum(counts.values())
    if total_shots == 0:
        return {node: (0.0, 0.0) for node in nodes}

    results = {}
    for node in nodes:
        qubit_idx = NODE_INDEX_MAP[node]
        weighted_sum = 0
        for bitstring, count in counts.items():
            bit = _get_bit_for_qubit(bitstring, qubit_idx)
            val = 1 if bit == 0 else -1
            weighted_sum += val * count

        exp_val = weighted_sum / total_shots
        # Variance = 1 - <X>^2 for Pauli eigenvalues ±1
        variance = max(0.0, 1.0 - exp_val**2)
        shots_for_err = effective_shots.get(node, total_shots) if effective_shots else total_shots
        shots_for_err = max(1, shots_for_err)
        std_err = np.sqrt(variance / shots_for_err)
        results[node] = (float(exp_val), float(std_err))

    return results


def compute_correlations_from_counts(
    counts: Dict[str, int],
    node_pairs: Tuple[Tuple[str, str], ...] = (("Bob", "Charlie"), ("Bob", "Dave"), ("Charlie", "Dave")),
) -> Dict[str, float]:
    """Compute two-qubit correlation expectation values <X_i X_j> from counts.

    Args:
        counts: Qiskit Aer measurement counts dict.
        node_pairs: Tuple of node pairs (node_i, node_j) to compute.

    Returns:
        Dict[str, float]: Mapping of 'NodeA_NodeB' to expectation value <X_i X_j>.
    """
    total_shots = sum(counts.values())
    if total_shots == 0:
        return {f"{n1}_{n2}": 0.0 for n1, n2 in node_pairs}

    correlations = {}
    for n1, n2 in node_pairs:
        q1 = NODE_INDEX_MAP[n1]
        q2 = NODE_INDEX_MAP[n2]
        weighted_sum = 0
        for bitstring, count in counts.items():
            b1 = _get_bit_for_qubit(bitstring, q1)
            b2 = _get_bit_for_qubit(bitstring, q2)
            val1 = 1 if b1 == 0 else -1
            val2 = 1 if b2 == 0 else -1
            weighted_sum += (val1 * val2) * count

        correlations[f"{n1}_{n2}"] = float(weighted_sum / total_shots)

    return correlations


def estimate_phase_from_expectation(
    exp_val: float,
    amplitude: float = 1.0 / 3.0,
) -> float:
    """Invert single-qubit expectation value <X> = A * cos(phi) to estimate phase phi.

    Bounds the argument into [-1, 1] to avoid numerical domain errors.

    Args:
        exp_val: Measured expectation value <X>.
        amplitude: Expected oscillation amplitude A.

    Returns:
        float: Estimated phase in radians.
    """
    ratio = np.clip(exp_val / amplitude, -1.0, 1.0)
    return float(np.arccos(ratio))


def compute_clock_offset_estimate(
    phase_i: float,
    phase_j: float,
    omega: float = 1.0,
) -> float:
    """Compute relative clock skew estimate between node i and node j.

    Formula:
        Δt_ij = (phi_j - phi_i) / omega

    Args:
        phase_i: Estimated phase of node i (radians).
        phase_j: Estimated phase of node j (radians).
        omega: Angular frequency of the carrier standard (rad/s).

    Returns:
        float: Relative clock offset Δt_ij (seconds).

    Raises:
        ValueError: If omega is zero.
    """
    if omega == 0.0:
        raise ValueError("Angular frequency omega cannot be zero.")
    return float((phase_j - phase_i) / omega)


def extract_clock_skew_from_oscillation(
    times: np.ndarray,
    exp_vals: np.ndarray,
    omega: float,
    node: str = "Bob",
    initial_phase_guess: float = 0.0,
    fit_frequency: bool = False,
) -> Dict[str, float]:
    """Fit local expectation values f(t) = A * cos(omega * t - phi) and extract clock skew Δt = phi / omega.

    Preserves the correct sign of amplitude (+1/3 for Bob, -2/3 for Charlie/Dave)
    to eliminate the +/- pi phase ambiguity. If fit_frequency is True, simultaneously
    fits the local carrier frequency omega_local to estimate frequency detuning.

    Args:
        times: Array of precession durations (seconds).
        exp_vals: Array of measured expectation values <X>.
        omega: Nominal angular frequency (rad/s).
        node: Node name ('Bob', 'Charlie', or 'Dave').
        initial_phase_guess: Starting guess for phase parameter.
        fit_frequency: Whether to fit local oscillator frequency alongside phase.

    Returns:
        Dict with 'fitted_amplitude', 'fitted_phase_rad', 'estimated_skew_s', 'rmse',
        and optionally 'fitted_omega', 'delta_omega', 'fractional_offset'.
    """
    from scipy.optimize import curve_fit

    times = np.asarray(times, dtype=float)
    exp_vals = np.asarray(exp_vals, dtype=float)
    expected_amp = THEORETICAL_AMPLITUDES.get(node, 1.0 / 3.0)
    # Wrap initial guess into [-pi, pi] to ensure it stays within fit bounds
    wrapped_guess = float((initial_phase_guess + np.pi) % (2.0 * np.pi) - np.pi)

    if fit_frequency:
        def model_fn(t, A, w, phi):
            return A * np.cos(w * t - phi)

        if expected_amp > 0:
            bounds = ([0.05, 0.5 * omega, -np.pi], [1.0, 1.5 * omega, np.pi])
            p0 = [expected_amp, omega, wrapped_guess]
        else:
            bounds = ([-1.0, 0.5 * omega, -np.pi], [-0.05, 1.5 * omega, np.pi])
            p0 = [expected_amp, omega, wrapped_guess]

        try:
            popt, _ = curve_fit(model_fn, times, exp_vals, p0=p0, bounds=bounds, maxfev=10000)
            fit_amp, fit_omega, fit_phi = float(popt[0]), float(popt[1]), float(popt[2])
            fitted_curve = model_fn(times, fit_amp, fit_omega, fit_phi)
            rmse = float(np.sqrt(np.mean((exp_vals - fitted_curve) ** 2)))
            cycle_k = round((initial_phase_guess - fit_phi) / (2.0 * np.pi))
            unwrapped_phi = fit_phi + 2.0 * np.pi * cycle_k
            estimated_skew = float(unwrapped_phi / fit_omega)
            return {
                "node": node,
                "fitted_amplitude": fit_amp,
                "fitted_omega": fit_omega,
                "delta_omega": float(fit_omega - omega),
                "fractional_offset": float((fit_omega - omega) / omega),
                "fitted_phase_rad": fit_phi,
                "estimated_skew_s": estimated_skew,
                "rmse": rmse,
            }
        except Exception as e:
            return {
                "node": node,
                "fitted_amplitude": expected_amp,
                "fitted_omega": omega,
                "delta_omega": 0.0,
                "fractional_offset": 0.0,
                "fitted_phase_rad": 0.0,
                "estimated_skew_s": 0.0,
                "rmse": float(np.std(exp_vals)),
                "error": str(e),
            }
    else:
        def model_fn(t, A, phi):
            return A * np.cos(omega * t - phi)

        if expected_amp > 0:
            bounds = ([0.05, -np.pi], [1.0, np.pi])
            p0 = [expected_amp, wrapped_guess]
        else:
            bounds = ([-1.0, -np.pi], [-0.05, np.pi])
            p0 = [expected_amp, wrapped_guess]

        try:
            popt, _ = curve_fit(model_fn, times, exp_vals, p0=p0, bounds=bounds, maxfev=10000)
            fit_amp, fit_phi = float(popt[0]), float(popt[1])
            fitted_curve = model_fn(times, fit_amp, fit_phi)
            rmse = float(np.sqrt(np.mean((exp_vals - fitted_curve) ** 2)))
            cycle_k = round((initial_phase_guess - fit_phi) / (2.0 * np.pi))
            unwrapped_phi = fit_phi + 2.0 * np.pi * cycle_k
            estimated_skew = float(unwrapped_phi / omega)
            return {
                "node": node,
                "fitted_amplitude": fit_amp,
                "fitted_phase_rad": fit_phi,
                "estimated_skew_s": estimated_skew,
                "rmse": rmse,
            }
        except Exception as e:
            return {
                "node": node,
                "fitted_amplitude": expected_amp,
                "fitted_phase_rad": 0.0,
                "estimated_skew_s": 0.0,
                "rmse": float(np.std(exp_vals)),
                "error": str(e),
            }


def compute_normalized_qcs_signal(
    expectations: Dict[str, Tuple[float, float]],
) -> Tuple[float, float]:
    """Compute the multi-party normalized QCS signal per Oujaa et al. Eq. (39).

    Formula:
        f_bar(t) = 1/(N-1) * sum_{n=2}^N ( <X_n(t)> / A_n ) = cos(omega * t - 2*epsilon)

    where N=4, A_Bob = +1/3, A_Charlie = -2/3, A_Dave = -2/3.

    Args:
        expectations: Dict mapping node names to (mean_val, std_err).

    Returns:
        Tuple[float, float]: (normalized_mean, combined_std_err).
    """
    scaled_vals = []
    variance_terms = []
    parties = [p for p in ["Bob", "Charlie", "Dave"] if p in expectations]
    num_parties = len(parties)
    if num_parties == 0:
        return 0.0, 0.0

    for p in parties:
        mean, err = expectations[p]
        amp = THEORETICAL_AMPLITUDES[p]
        scaled_vals.append(mean / amp)
        variance_terms.append((err / abs(amp)) ** 2)

    norm_mean = float(np.mean(scaled_vals))
    norm_err = float(np.sqrt(np.sum(variance_terms)) / num_parties)
    return norm_mean, norm_err
