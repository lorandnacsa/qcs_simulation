"""Core quantum mechanics: states, circuits, noise, measurement, purification, distillation."""

from qcs_simulation.core.states import (
    party_names,
    receiver_names,
    supersinglet_vector,
    four_qubit_supersinglet_vector,
    get_supersinglet_statevector,
    get_supersinglet_density_matrix,
    verify_su2_invariance,
    theoretical_amplitudes,
    correlation_amplitudes,
    supersinglet_fidelity,
)
from qcs_simulation.core.circuit import build_qcs_circuit, simulate_qcs_shots
from qcs_simulation.core.noise import (
    FiberLinkNoiseParams,
    LINK_PRESETS,
    QCSNoiseSpec,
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
    normalized_signal_from_detections,
    apply_detection_model,
    expectations_from_detections,
    THEORETICAL_AMPLITUDES,
)
from qcs_simulation.core.analysis import (
    fit_oscillation_curve,
    compute_rmse,
    compute_allan_deviation,
    preskill_error_bound,
)
from qcs_simulation.core.purification import purify_link, bbpssw_round
from qcs_simulation.core.distillation import distill_supersinglet, initial_symmetrised_state
from qcs_simulation.core.preparation import PreparationConfig, prepare_supersinglet

__all__ = [name for name in dir() if not name.startswith("_")]
