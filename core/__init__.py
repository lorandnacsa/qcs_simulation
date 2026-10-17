"""Core quantum mechanics, state construction, circuits, noise, and analytics for QCS."""

from qcs_simulation.core.states import (
    four_qubit_supersinglet_vector,
    get_supersinglet_statevector,
    get_supersinglet_density_matrix,
    verify_su2_invariance,
)
from qcs_simulation.core.circuit import build_qcs_circuit
from qcs_simulation.core.noise import (
    build_aer_noise_model,
    build_thermal_relaxation_error,
    NOISE_PRESETS,
)
from qcs_simulation.core.measurement import (
    compute_node_expectations_from_counts,
    compute_correlations_from_counts,
    estimate_phase_from_expectation,
    compute_clock_offset_estimate,
    extract_clock_skew_from_oscillation,
    compute_normalized_qcs_signal,
    THEORETICAL_AMPLITUDES,
)
from qcs_simulation.core.analysis import (
    fit_oscillation_curve,
    compute_rmse,
    compute_allan_deviation,
    preskill_error_bound,
)

__all__ = [
    "four_qubit_supersinglet_vector",
    "get_supersinglet_statevector",
    "get_supersinglet_density_matrix",
    "verify_su2_invariance",
    "build_qcs_circuit",
    "build_aer_noise_model",
    "build_thermal_relaxation_error",
    "NOISE_PRESETS",
    "compute_node_expectations_from_counts",
    "compute_correlations_from_counts",
    "estimate_phase_from_expectation",
    "compute_clock_offset_estimate",
    "extract_clock_skew_from_oscillation",
    "compute_normalized_qcs_signal",
    "THEORETICAL_AMPLITUDES",
    "fit_oscillation_curve",
    "compute_rmse",
    "compute_allan_deviation",
    "preskill_error_bound",
]

