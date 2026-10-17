"""Statistical analysis, curve fitting, Allan deviation, and Preskill scaling."""

from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import curve_fit


def cosine_model(t: np.ndarray, amplitude: float, omega: float, phase: float, offset: float) -> np.ndarray:
    """Cosine model function for QCS oscillation fitting: f(t) = A * cos(omega * t + phi) + C.

    Args:
        t: Independent time variable array.
        amplitude: Peak amplitude A.
        omega: Angular frequency ω (rad/s).
        phase: Phase shift φ (radians).
        offset: Baseline offset C.

    Returns:
        np.ndarray: Model values at times t.
    """
    return amplitude * np.cos(omega * t + phase) + offset


def damped_cosine(t: np.ndarray, amplitude: float, phase: float, tc: float, omega: float = 1.0) -> np.ndarray:
    """Damped cosine model function for QCS decay fitting: f(t) = A * exp(-t / Tc) * cos(omega * t + phi).

    Args:
        t: Independent time variable array.
        amplitude: Initial peak amplitude A.
        phase: Phase shift φ (radians).
        tc: Characteristic coherence decay time Tc (seconds).
        omega: Angular frequency ω (rad/s).

    Returns:
        np.ndarray: Model values at times t.
    """
    return amplitude * np.exp(-t / tc) * np.cos(omega * t + phase)


def fit_oscillation_curve(
    times: np.ndarray,
    exp_vals: np.ndarray,
    initial_omega: float = 1.0,
    initial_amplitude: float = 0.333,
) -> Dict[str, float]:
    """Fit local expectation values to cosine_model to extract amplitude, omega, and phase.

    Args:
        times: 1D array of precession times.
        exp_vals: 1D array of measured expectation values <X>.
        initial_omega: Initial guess for angular frequency.
        initial_amplitude: Initial guess for amplitude (theoretical is 1/3 for N=4).

    Returns:
        Dict containing 'amplitude', 'omega', 'phase', 'offset', and 'rmse'.
    """
    times = np.asarray(times, dtype=float)
    exp_vals = np.asarray(exp_vals, dtype=float)

    # Initial parameter guess [amplitude, omega, phase, offset]
    p0 = [initial_amplitude, initial_omega, 0.0, 0.0]
    bounds = ([-2.0, 0.0, -2 * np.pi, -1.0], [2.0, 10.0 * initial_omega, 2 * np.pi, 1.0])

    try:
        popt, _ = curve_fit(cosine_model, times, exp_vals, p0=p0, bounds=bounds, maxfev=10000)
        fitted_curve = cosine_model(times, *popt)
        rmse = float(np.sqrt(np.mean((exp_vals - fitted_curve) ** 2)))
        return {
            "amplitude": float(popt[0]),
            "omega": float(popt[1]),
            "phase": float(popt[2]),
            "offset": float(popt[3]),
            "rmse": rmse,
        }
    except Exception as e:
        # Fallback in case of fit divergence
        return {
            "amplitude": float(initial_amplitude),
            "omega": float(initial_omega),
            "phase": 0.0,
            "offset": 0.0,
            "rmse": float(np.std(exp_vals)),
            "error": str(e),
        }


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Root Mean Squared Error (RMSE) between true and estimated values.

    Args:
        y_true: Ground truth values.
        y_pred: Predicted or estimated values.

    Returns:
        float: Root mean squared error.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_allan_deviation(
    phase_or_freq_series: np.ndarray,
    sampling_rate: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute overlapping Allan deviation σ_y(τ) across multiple averaging factors m.

    Args:
        phase_or_freq_series: 1D array of successive clock frequency/phase offsets.
        sampling_rate: Rate in Hz (1 / sampling interval).

    Returns:
        Tuple of (taus, adevs) arrays.
    """
    y = np.asarray(phase_or_freq_series, dtype=float)
    n = len(y)
    if n < 4:
        return np.array([1.0 / sampling_rate]), np.array([np.std(y)])

    max_m = max(1, n // 3)
    # Logarithmically spaced averaging factors
    m_factors = np.unique(np.logspace(0, np.log10(max_m), num=min(15, max_m)).astype(int))
    taus = []
    adevs = []

    for m in m_factors:
        tau = m / sampling_rate
        # Overlapping Allan variance calculation
        diffs = y[2 * m :] - 2 * y[m : n - m] + y[: n - 2 * m]
        allan_var = np.sum(diffs**2) / (2.0 * m**2 * (n - 2 * m))
        if allan_var >= 0:
            taus.append(tau)
            adevs.append(np.sqrt(allan_var))

    return np.array(taus), np.array(adevs)


def preskill_error_bound(
    n_shots: int,
    fidelity: float = 1.0,
    omega: float = 1.0,
    t2: Optional[float] = None,
    wait_time: float = 0.0,
) -> float:
    """Calculate theoretical timing error bound per Oujaa et al. Eq. (9).

    Formula:
        δt = 1/omega * sqrt( 1/(2*M*eta) + 4*(1 - F_super) )

    where M is shot count, F_super is supersinglet fidelity, and eta = exp(-2*wait_time/T2)
    accounts for optional quantum memory dephasing.

    Args:
        n_shots: Number of measurement shots / state copies M.
        fidelity: Supersinglet state fidelity F_super ∈ (0, 1].
        omega: Angular frequency (rad/s).
        t2: Optional memory coherence dephasing time T2 (s).
        wait_time: Duration qubit was stored in memory before measurement (s).

    Returns:
        float: Theoretical standard error of timing signal δt (seconds).

    Raises:
        ValueError: If omega is non-positive.
    """
    if omega <= 0.0:
        raise ValueError("Angular frequency omega must be positive.")

    dephasing = 1.0
    if t2 is not None and t2 > 0.0 and wait_time > 0.0:
        dephasing = float(np.exp(-2.0 * wait_time / t2))

    m_eff = max(float(n_shots) * dephasing, 1e-12)
    sql_term = 1.0 / (2.0 * m_eff)
    fid_term = 4.0 * max(0.0, 1.0 - float(fidelity))

    return float(np.sqrt(sql_term + fid_term) / omega)
