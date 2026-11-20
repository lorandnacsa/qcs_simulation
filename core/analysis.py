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
    """Overlapping Allan deviation sigma_y(tau) from *time-error (phase) data* x_i in seconds.

        sigma_y^2(tau) = sum_i (x_{i+2m} - 2 x_{i+m} + x_i)^2 / (2 tau^2 (n - 2m)),  tau = m tau0

    (IEEE 1139 / NIST SP 1065 phase-data estimator.) The previous implementation divided by
    m^2 instead of tau^2, which is only correct for tau0 = 1 s.

    Args:
        phase_or_freq_series: Time-error samples x_i (s), spaced tau0 = 1 / sampling_rate.
        sampling_rate: Samples per second.

    Returns:
        (taus, adevs).
    """
    x = np.asarray(phase_or_freq_series, dtype=float)
    n = len(x)
    tau0 = 1.0 / sampling_rate
    if n < 4:
        return np.array([tau0]), np.array([np.std(x) / tau0])
    max_m = max(1, (n - 1) // 2)
    m_factors = np.unique(np.logspace(0, np.log10(max_m), num=min(15, max_m)).astype(int))
    taus, adevs = [], []
    for m in m_factors:
        tau = m * tau0
        diffs = x[2 * m:] - 2 * x[m:n - m] + x[:n - 2 * m]
        if diffs.size == 0:
            continue
        taus.append(tau)
        adevs.append(np.sqrt(np.sum(diffs**2) / (2.0 * tau**2 * diffs.size)))
    return np.array(taus), np.array(adevs)


def compute_time_deviation(x: np.ndarray, sampling_rate: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Time deviation TDEV(tau) = tau / sqrt(3) * MDEV(tau) ≈ tau/sqrt(3) * ADEV (white PM approx.)."""
    taus, adev = compute_allan_deviation(x, sampling_rate)
    return taus, taus * adev / np.sqrt(3.0)


def preskill_error_bound(
    n_shots: int,
    fidelity: float = 1.0,
    omega: float = 1.0,
    t2: Optional[float] = None,
    wait_time: float = 0.0,
) -> float:
    """Timing-error estimate of Oujaa et al. Eq. (9) (derived in their Appendix Eq. 90):

        delta_t ≈ (1/omega) * sqrt( 1/(2M) + 4 (1 - F_super) )

    PROJECT EXTENSION (not in the paper): if `t2` and `wait_time` are given, M is replaced by
    an effective M*eta with eta = exp(-2 wait_time / T2), a heuristic for memory dephasing.
    With t2=None this is exactly the paper's Eq. (9).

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


def single_node_phase_error(amplitude: float, visibility: float, total_copies: float) -> float:
    """Shot-noise phase uncertainty (rad) of a single-node cosine fit over one period.

    For M_tot heralded copies spread uniformly over a period and <X_n> = V A_n cos(wt - phi):
        Var(phi) = (1 - (V A)^2 / 4) / ((V A)^2 M_tot / 2)  ≈  2 / ((V A)^2 M_tot).
    The paper's Eq. (9) shot-noise term 1/(2M) corresponds to a unit-amplitude signal read at
    its steepest point; a single node with |A_n| = 1/3 is ~6x worse.
    """
    va2 = (visibility * amplitude) ** 2
    if va2 <= 0 or total_copies <= 0:
        return float("nan")
    return float(np.sqrt((1.0 - va2 / 4.0) / (va2 * total_copies / 2.0)))


# Per-copy variance of the Eq. (39) unified estimator f_bar at the sensitivity point
# omega t = pi/2 for N = 4: Var = (1/9) sum_ij <X_i X_j> / (A_i A_j) = 3 (exact).
FBAR_VARIANCE_PER_COPY_N4 = 3.0


def corrected_timing_error(n_shots: int, fidelity: float = 1.0, omega: float = 1.0,
                           variance_per_copy: float = FBAR_VARIANCE_PER_COPY_N4) -> float:
    """Eq. (9) with the shot-noise term of the actual Eq. (39) estimator:

        delta_t ≈ (1/omega) sqrt( Var/M + 4 (1 - F) ),   Var = 3 for N = 4 (paper: 1/2)
    """
    return float(np.sqrt(variance_per_copy / n_shots + 4.0 * max(0.0, 1.0 - fidelity)) / omega)


def simulate_eq9_timing_error(
    fidelity: float,
    n_copies: int,
    trials: int,
    seed: int = 0,
    model: str = "worst_case",
) -> Dict[str, float]:
    """Monte-Carlo timing error (omega = 1) of the Eq. (39) estimator at omega t = pi/2.

    Args:
        fidelity: Supersinglet fidelity F.
        n_copies: Copies M per estimate.
        trials: Independent estimates.
        seed: Random seed.
        model: "worst_case" -> coherent residual phase eps = arccos(sqrt F) (paper D9);
               "incoherent" -> rho = p|S><S| + (1-p) I/16 with the same fidelity.

    Returns:
        dict (radians == omega * delta t) with
            rms, bias, std : of the per-trial estimates (truth = 0, so rms includes the bias);
            rms_err        : standard error of rms from the spread of the squared estimates;
            clip_fraction  : share of trials with |f_bar| > 1, where arcsin saturates and the
                             estimate no longer follows the linear error model;
            trials         : number of estimates.
    """
    from qcs_simulation.core.circuit import simulate_qcs_shots
    from qcs_simulation.core.states import receiver_names, supersinglet_vector, theoretical_amplitudes

    amps = theoretical_amplitudes(4)
    names = receiver_names(4)
    if model == "incoherent":
        p = (fidelity - 1 / 16) / (1 - 1 / 16)
        psi = supersinglet_vector(4)
        state, eps = p * np.outer(psi, psi.conj()) + (1 - p) * np.eye(16) / 16, 0.0
    elif model == "worst_case":
        state, eps = None, float(np.arccos(np.sqrt(fidelity)))
    else:
        raise ValueError(model)
    bits = simulate_qcs_shots([np.pi / 2], n_copies * trials, state=state, seed=seed, epsilon=eps)
    vals = np.stack([(1 - 2 * bits[:, k]) / amps[r] for k, r in enumerate(names, start=1)], axis=1).mean(axis=1)
    f_bar = vals.reshape(trials, n_copies).mean(axis=1)
    phi_hat = np.arcsin(np.clip(f_bar, -1, 1))  # f_bar = sin(phi) at omega t = pi/2; truth phi = 0
    sq = phi_hat**2
    rms = float(np.sqrt(sq.mean()))
    # Delta method: rms = sqrt(mean(sq))  ->  se(rms) = se(mean(sq)) / (2 rms)
    rms_err = float(sq.std(ddof=1) / np.sqrt(trials) / (2.0 * rms)) if trials > 1 and rms > 0 else float("nan")
    return {"rms": rms, "bias": float(phi_hat.mean()), "std": float(phi_hat.std()), "rms_err": rms_err,
            "clip_fraction": float(np.mean(np.abs(f_bar) > 1.0)), "trials": int(trials)}
