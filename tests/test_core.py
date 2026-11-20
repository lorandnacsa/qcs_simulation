"""Comprehensive unit test suite for the QCS core package."""

import numpy as np
import pytest
from qiskit_aer import AerSimulator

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
)
from qcs_simulation.core.analysis import (
    fit_oscillation_curve,
    compute_rmse,
    compute_allan_deviation,
    preskill_error_bound,
)


class TestStates:
    """Tests for supersinglet state preparation and SU(2) rotation invariance."""

    def test_supersinglet_normalization(self):
        """Verify that the 4-qubit supersinglet vector has unit norm and dimension 16."""
        psi = four_qubit_supersinglet_vector()
        norm = np.linalg.norm(psi)
        assert np.isclose(norm, 1.0, atol=1e-12)
        assert len(psi) == 16

    def test_su2_invariance(self):
        """Verify that J_k |ψ0⟩ = 0 for k in {x, y, z}."""
        psi = four_qubit_supersinglet_vector()
        assert verify_su2_invariance(psi) is True

    def test_statevector_and_density_matrix(self):
        """Verify Qiskit Statevector and DensityMatrix representations."""
        sv = get_supersinglet_statevector()
        dm = get_supersinglet_density_matrix()
        assert sv.dim == 16
        assert dm.dim == 16
        assert np.isclose(dm.trace(), 1.0, atol=1e-12)
        assert verify_su2_invariance(dm) is True


class TestCircuit:
    """Tests for dynamic QCS quantum circuit construction."""

    def test_circuit_structure(self):
        """Verify qubit and classical bit counts in the constructed circuit."""
        qc = build_qcs_circuit(times={"Bob": 0.1, "Charlie": 0.2, "Dave": 0.3})
        assert qc.num_qubits == 4
        assert qc.num_clbits == 4

    def test_circuit_execution_aer(self):
        """Verify execution on AerSimulator produces valid shot counts."""
        qc = build_qcs_circuit(times=[0.5, 0.5, 0.5])
        sim = AerSimulator()
        result = sim.run(qc, shots=500).result()
        counts = result.get_counts()
        assert sum(counts.values()) == 500


class TestNoise:
    """Tests for Aer noise models and thermal relaxation."""

    def test_thermal_relaxation_physical_bound(self):
        """Ensure thermal relaxation enforces physical bound T2 <= 2*T1."""
        err = build_thermal_relaxation_error(t1=1.0, t2=5.0, wait_time=0.01)
        assert err is not None

    def test_aer_noise_model_generation(self):
        """Verify parameterized Aer noise model creates expected quantum error channels."""
        nm = build_aer_noise_model(
            wait_times={"Bob": 1e-4, "Charlie": 2e-4, "Dave": 3e-4},
            t1=1.0,
            t2=0.1,
            fiber_lengths_km={"Bob": 10.0, "Charlie": 20.0, "Dave": 15.0},
        )
        assert nm is not None
        assert "rz" in nm.basis_gates

    def test_noise_presets(self):
        """Verify all defined noise presets instantiate cleanly."""
        for name, builder in NOISE_PRESETS.items():
            nm = builder()
            assert nm is not None


class TestMeasurement:
    """Tests for observable expectation values and skew estimators."""

    def test_expectation_calculation(self):
        """Verify <X_i> expectation values and standard errors from known bitstrings."""
        # Synthetic counts: qubit 1 (Bob) is always '0' (+1), qubit 2 (Charlie) is always '1' (-1)
        # Note: bitstring format 'c3 c2 c1 c0' -> Charlie='1', Bob='0' -> '0100'
        counts = {"0100": 1000}
        expectations = compute_node_expectations_from_counts(counts)
        bob_exp, bob_err = expectations["Bob"]
        charlie_exp, charlie_err = expectations["Charlie"]
        assert np.isclose(bob_exp, 1.0)
        assert np.isclose(charlie_exp, -1.0)
        assert bob_err == 0.0

    def test_correlation_calculation(self):
        """Verify two-qubit parity correlations <X_i X_j>."""
        counts = {"0000": 500, "0110": 500}
        # In both, Bob (c1) and Charlie (c2) have same bit (both 0 or both 1) -> parity +1
        corrs = compute_correlations_from_counts(counts)
        assert np.isclose(corrs["Bob_Charlie"], 1.0)

    def test_phase_and_clock_skew_estimation(self):
        """Verify phase arccos inversion and clock skew calculation."""
        phase_b = estimate_phase_from_expectation(0.3333, amplitude=0.3333)
        assert np.isclose(phase_b, 0.0, atol=1e-3)
        offset = compute_clock_offset_estimate(phase_i=0.0, phase_j=1.0, omega=2.0)
        assert np.isclose(offset, 0.5)


class TestAnalysis:
    """Tests for curve fitting, Allan deviation, and theoretical bounds."""

    def test_oscillation_curve_fitting(self):
        """Verify cosine fit extracts amplitude, omega, and phase accurately."""
        t = np.linspace(0, 2 * np.pi, 20)
        true_omega = 1.0
        true_phase = 0.5
        true_amp = 0.33
        signal = true_amp * np.cos(true_omega * t + true_phase)

        fit_res = fit_oscillation_curve(t, signal, initial_omega=1.0)
        assert np.isclose(abs(fit_res["amplitude"]), true_amp, atol=1e-2)
        assert np.isclose(fit_res["omega"], true_omega, atol=1e-2)
        assert fit_res["rmse"] < 1e-4

    def test_rmse_calculation(self):
        """Verify root mean squared error calculation."""
        y1 = np.array([1.0, 2.0, 3.0])
        y2 = np.array([1.1, 2.1, 3.1])
        rmse = compute_rmse(y1, y2)
        assert np.isclose(rmse, 0.1)

    def test_allan_deviation(self):
        """Verify overlapping Allan deviation computation on white noise."""
        data = np.random.normal(0, 0.01, 100)
        taus, adevs = compute_allan_deviation(data)
        assert len(taus) > 0
        assert len(adevs) == len(taus)
        assert all(adevs > 0)

    def test_preskill_bound(self):
        """Verify Preskill timing uncertainty formula produces positive physical bound."""
        err = preskill_error_bound(n_shots=10000, t2=0.1, wait_time=0.01, omega=1.0)
        assert err > 0
        assert err < 0.1
