"""Measurement observables, detection model, expectation values and clock-skew estimators."""

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from qcs_simulation.core.states import party_names, theoretical_amplitudes

# Backwards-compatible 4-party maps (Alice = qubit 0)
NODE_INDEX_MAP = {name: i for i, name in enumerate(party_names(4))}
THEORETICAL_AMPLITUDES = theoretical_amplitudes(4)


def node_index_map(num_parties: int = 4) -> Dict[str, int]:
    """Map party name -> qubit/clbit index for an N-party network."""
    return {name: i for i, name in enumerate(party_names(num_parties))}


def _amplitude(node: str) -> float:
    """4-party default amplitude; for N != 4 callers must pass `amplitude` explicitly
    (a name such as "Charlie" is Group II for N=4 but Group I for N=6)."""
    if node not in THEORETICAL_AMPLITUDES:
        raise KeyError(f"No default amplitude for {node!r}; pass amplitude= explicitly.")
    return THEORETICAL_AMPLITUDES[node]


def _get_bit_for_qubit(bitstring: str, qubit_idx: int) -> int:
    """Bit of clbit `qubit_idx` in a Qiskit bitstring (highest index first)."""
    cleaned = bitstring.replace(" ", "")
    return int(cleaned[len(cleaned) - 1 - qubit_idx])


# --- detection model ------------------------------------------------------------------

def memory_to_bits(memory: Sequence[str], num_clbits: int) -> np.ndarray:
    """Convert Aer per-shot memory strings into an int array of shape (shots, num_clbits)."""
    arr = np.array([list(s.replace(" ", "")) for s in memory], dtype=np.int8)
    return arr[:, ::-1][:, :num_clbits]  # column k == clbit k


def apply_detection_model(
    bits: np.ndarray,
    nodes: Sequence[str],
    index_map: Dict[str, int],
    efficiencies: Optional[Dict[str, float]] = None,
    dark_count_prob: float = 0.0,
    readout_error: Optional[Tuple[float, float]] = None,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Per-shot heralding, dark counts and readout errors for each receiver.

    For each node and each shot:
        * the true signal is detected with probability eta_n (fibre x transduction x detector);
        * a dark count occurs with probability p_dc and yields a uniformly random bit;
        * if both happen the reported bit is chosen at random between them (double click);
        * readout error flips 0->1 with P01 and 1->0 with P10 on detected signal bits.
    A shot is *heralded* for node n if anything clicked. Expectations use heralded shots only.

    Returns:
        {node: {"bits": int array, "heralded": bool array, "dark": bool array}}
    """
    rng = rng or np.random.default_rng()
    shots = bits.shape[0]
    out = {}
    for node in nodes:
        b = bits[:, index_map[node]].astype(np.int8).copy()
        if readout_error is not None:
            p01, p10 = readout_error
            u = rng.random(shots)
            flip = np.where(b == 0, u < p01, u < p10)
            b = np.where(flip, 1 - b, b)
        eta = 1.0 if efficiencies is None else float(efficiencies.get(node, 1.0))
        signal = rng.random(shots) < eta
        dark = rng.random(shots) < dark_count_prob
        random_bits = rng.integers(0, 2, shots).astype(np.int8)
        both = signal & dark
        choose_dark = both & (rng.random(shots) < 0.5)
        reported = np.where(signal & ~choose_dark, b, random_bits)
        out[node] = {"bits": reported, "heralded": signal | dark, "dark": dark & ~(signal & ~choose_dark)}
    return out


def expectations_from_detections(
    detections: Dict[str, Dict[str, np.ndarray]],
) -> Dict[str, Tuple[float, float, int]]:
    """<X_n> and standard error from heralded shots: {node: (mean, stderr, n_heralded)}."""
    res = {}
    for node, d in detections.items():
        vals = 1 - 2 * d["bits"][d["heralded"]].astype(float)
        m = vals.size
        if m == 0:
            res[node] = (0.0, 1.0, 0)
            continue
        mean = float(vals.mean())
        res[node] = (mean, float(np.sqrt(max(1e-12, 1 - mean**2) / m)), int(m))
    return res


# --- counts-based estimators (ideal detection) ---------------------------------------------

def compute_node_expectations_from_counts(
    counts: Dict[str, int],
    nodes: Iterable[str] = ("Bob", "Charlie", "Dave"),
    effective_shots: Optional[Dict[str, int]] = None,
    index_map: Optional[Dict[str, int]] = None,
) -> Dict[str, Tuple[float, float]]:
    """<X_i> and standard error from counts (bit 0 -> +1, bit 1 -> -1).

    `effective_shots` is kept for backwards compatibility only; realistic loss is handled
    per-shot by `apply_detection_model`.
    """
    index_map = index_map or NODE_INDEX_MAP
    total = sum(counts.values())
    if total == 0:
        return {node: (0.0, 0.0) for node in nodes}
    results = {}
    for node in nodes:
        q = index_map[node]
        s = sum((1 if _get_bit_for_qubit(bs, q) == 0 else -1) * c for bs, c in counts.items())
        mean = s / total
        n_err = max(1, (effective_shots or {}).get(node, total))
        results[node] = (float(mean), float(np.sqrt(max(0.0, 1.0 - mean**2) / n_err)))
    return results


def compute_correlations_from_counts(
    counts: Dict[str, int],
    node_pairs: Tuple[Tuple[str, str], ...] = (("Bob", "Charlie"), ("Bob", "Dave"), ("Charlie", "Dave")),
    index_map: Optional[Dict[str, int]] = None,
) -> Dict[str, float]:
    """Two-qubit correlations <X_i X_j> from counts."""
    index_map = index_map or NODE_INDEX_MAP
    total = sum(counts.values())
    if total == 0:
        return {f"{a}_{b}": 0.0 for a, b in node_pairs}
    out = {}
    for a, b in node_pairs:
        qa, qb = index_map[a], index_map[b]
        s = 0
        for bs, c in counts.items():
            va = 1 if _get_bit_for_qubit(bs, qa) == 0 else -1
            vb = 1 if _get_bit_for_qubit(bs, qb) == 0 else -1
            s += va * vb * c
        out[f"{a}_{b}"] = float(s / total)
    return out


def estimate_phase_from_expectation(exp_val: float, amplitude: float = 1.0 / 3.0) -> float:
    """Invert <X> = A cos(phi) for phi in [0, pi]."""
    return float(np.arccos(np.clip(exp_val / amplitude, -1.0, 1.0)))


def compute_clock_offset_estimate(phase_i: float, phase_j: float, omega: float = 1.0) -> float:
    """Relative clock offset Delta t_ij = (phi_j - phi_i) / omega."""
    if omega == 0.0:
        raise ValueError("Angular frequency omega cannot be zero.")
    return float((phase_j - phase_i) / omega)


# --- oscillation fitting ---------------------------------------------------------------

def fit_cosine(
    times: np.ndarray,
    values: np.ndarray,
    omega: float,
    amplitude_guess: float,
    phase_guess: float = 0.0,
    fit_frequency: bool = False,
    sigma: Optional[np.ndarray] = None,
    signed_amplitude: bool = True,
) -> Dict[str, float]:
    """Shared fitting core: values ≈ A cos(w t - phi).

    The phase is fitted *unbounded* starting at `phase_guess`; the amplitude sign is kept
    fixed to the sign of `amplitude_guess` (if signed_amplitude) which removes the A -> -A,
    phi -> phi + pi ambiguity.

    Returns:
        dict with amplitude, omega, phase (rad), phase_err, rmse, chi2_red (if sigma).
    """
    from scipy.optimize import curve_fit

    t = np.asarray(times, dtype=float)
    y = np.asarray(values, dtype=float)
    a_lo, a_hi = (-1.5, 1.5)
    if signed_amplitude:
        a_lo, a_hi = ((1e-3, 1.5) if amplitude_guess > 0 else (-1.5, -1e-3))
    # Time is centred to decorrelate phase from frequency when fitting frequency
    if fit_frequency:
        def model(tt, a, w, phi):
            return a * np.cos(w * tt - phi)
        p0 = [amplitude_guess, omega, phase_guess]
        bounds = ([a_lo, 0.5 * omega, -np.inf], [a_hi, 1.5 * omega, np.inf])
    else:
        def model(tt, a, phi):
            return a * np.cos(omega * tt - phi)
        p0 = [amplitude_guess, phase_guess]
        bounds = ([a_lo, -np.inf], [a_hi, np.inf])
    popt, pcov = curve_fit(model, t, y, p0=p0, bounds=bounds, sigma=sigma,
                           absolute_sigma=sigma is not None, maxfev=20000)
    resid = y - model(t, *popt)
    out = {
        "amplitude": float(popt[0]),
        "omega": float(popt[1]) if fit_frequency else float(omega),
        "phase": float(popt[-1]),
        "phase_err": float(np.sqrt(abs(pcov[-1, -1]))) if np.all(np.isfinite(pcov)) else float("nan"),
        "rmse": float(np.sqrt(np.mean(resid**2))),
    }
    if sigma is not None:
        out["chi2_red"] = float(np.sum((resid / sigma) ** 2) / max(1, t.size - len(popt)))
    return out


def extract_clock_skew_from_oscillation(
    times: np.ndarray,
    exp_vals: np.ndarray,
    omega: float,
    node: str = "Bob",
    initial_phase_guess: float = 0.0,
    fit_frequency: bool = False,
    sigma: Optional[np.ndarray] = None,
    amplitude: Optional[float] = None,
) -> Dict[str, float]:
    """Fit <X_n>(t) = A cos(omega t - phi) and return the clock skew Delta t = phi / omega.

    The amplitude sign is fixed by the node's group (+ for Group I, - for Group II), removing
    the +/- pi ambiguity. The fitted phase is unwrapped to the 2*pi branch closest to
    `initial_phase_guess` (a prior, e.g. from coarse classical synchronisation).
    """
    amp_guess = amplitude if amplitude is not None else _amplitude(node)
    try:
        fit = fit_cosine(times, exp_vals, omega, amp_guess, initial_phase_guess, fit_frequency, sigma)
    except Exception as e:  # pragma: no cover - defensive
        return {"node": node, "fitted_amplitude": amp_guess, "fitted_phase_rad": 0.0,
                "estimated_skew_s": 0.0, "rmse": float(np.std(exp_vals)), "error": str(e)}
    phi = fit["phase"]
    phi += 2 * np.pi * round((initial_phase_guess - phi) / (2 * np.pi))
    res = {
        "node": node,
        "fitted_amplitude": fit["amplitude"],
        "fitted_phase_rad": float(phi),
        "phase_err_rad": fit["phase_err"],
        "estimated_skew_s": float(phi / fit["omega"]),
        "skew_err_s": float(fit["phase_err"] / fit["omega"]),
        "rmse": fit["rmse"],
    }
    if fit_frequency:
        res.update(fitted_omega=fit["omega"], delta_omega=fit["omega"] - omega,
                   fractional_offset=(fit["omega"] - omega) / omega)
    if "chi2_red" in fit:
        res["chi2_red"] = fit["chi2_red"]
    return res


# --- multi-party unified signal ------------------------------------------------------

def compute_normalized_qcs_signal(
    expectations: Dict[str, Tuple],
    amplitudes: Optional[Dict[str, float]] = None,
) -> Tuple[float, float]:
    """Oujaa et al. Eq. (39): f_bar = 1/(N-1) sum_n <X_n>/A_n = cos(omega t - 2 eps).

    Error assumes independent receivers; use `normalized_signal_from_detections` for the
    covariance-correct error from shared shots.
    """
    amplitudes = amplitudes or THEORETICAL_AMPLITUDES
    parties = [p for p in amplitudes if p in expectations]
    if not parties:
        return 0.0, 0.0
    scaled = [expectations[p][0] / amplitudes[p] for p in parties]
    var = [(expectations[p][1] / abs(amplitudes[p])) ** 2 for p in parties]
    return float(np.mean(scaled)), float(np.sqrt(np.sum(var)) / len(parties))


def normalized_signal_from_detections(
    detections: Dict[str, Dict[str, np.ndarray]],
    amplitudes: Dict[str, float],
) -> Tuple[float, float]:
    """Eq. (39) with a covariance-correct standard error.

    Receivers measure halves of the *same* entangled copies, so their outcomes are
    correlated (<X_i X_j> != <X_i><X_j>). The error is obtained from the per-shot
    estimator of the mean of X_n / A_n over nodes, using the sample covariance of the
    heralded shots (missing nodes in a shot are handled by per-node means).
    """
    nodes = [n for n in amplitudes if n in detections]
    k = len(nodes)
    means, n_h = [], []
    for n in nodes:
        d = detections[n]
        v = (1 - 2 * d["bits"][d["heralded"]].astype(float)) / amplitudes[n]
        means.append(v.mean() if v.size else 0.0)
        n_h.append(max(1, v.size))
    cov = np.zeros((k, k))
    for i, a in enumerate(nodes):
        for j, b in enumerate(nodes):
            both = detections[a]["heralded"] & detections[b]["heralded"]
            if both.sum() < 2:
                continue
            va = (1 - 2 * detections[a]["bits"][both].astype(float)) / amplitudes[a]
            vb = (1 - 2 * detections[b]["bits"][both].astype(float)) / amplitudes[b]
            c = np.mean((va - va.mean()) * (vb - vb.mean()))
            cov[i, j] = c * both.sum() / (n_h[i] * n_h[j])  # covariance of the two means
    return float(np.mean(means)), float(np.sqrt(max(0.0, cov.sum())) / k)
