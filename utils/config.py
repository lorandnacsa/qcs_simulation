"""Configuration and constants for Quantum Clock Synchronization (QCS) simulation."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

# Package root (…/qcs_simulation), derived from this file so the project is relocatable.
PACKAGE_ROOT = Path(__file__).resolve().parents[1]

# Standard atomic clock frequencies cited in Oujaa et al. (Page 4)
FREQ_RF_10MHZ = 10.0e6            # 10 MHz RF standard (T0 = 100 ns)
FREQ_CESIUM_133 = 9.192631770e9   # Cesium-133 hyperfine transition (T0 ≈ 108.78 ps, ω^-1 ≈ 17.3 ps)
FREQ_STRONTIUM_87 = 429.228e12    # Strontium-87 optical lattice standard (T0 ≈ 2.33 fs, ω^-1 ≈ 0.37 fs)

# Speed of light in SMF-28 fibre (n = 1.4682)
FIBER_SPEED_M_PER_S = 2.042e8


@dataclass(frozen=True)
class QCSConfig:
    """Central configuration for QCS simulation parameters."""

    # Path configuration (relative to the package, not to a fixed workspace)
    project_root: Path = field(default_factory=lambda: PACKAGE_ROOT)
    data_raw_dir: Path = field(default_factory=lambda: PACKAGE_ROOT / "data" / "raw")
    data_figures_dir: Path = field(default_factory=lambda: PACKAGE_ROOT / "data" / "figures")

    # Physical and quantum parameters
    omega: float = 1.0  # Nominal angular frequency (rad/s or normalized units)
    num_parties: int = 4  # Alice, Bob, Charlie, Dave
    fiber_speed: float = FIBER_SPEED_M_PER_S  # Speed of light in optical fiber (m/s)

    # Default channel lengths from Alice (km)
    channel_lengths_km: Dict[str, float] = field(default_factory=lambda: {
        "Bob": 10.0,
        "Charlie": 20.0,
        "Dave": 15.0
    })

    # Quantum memory defaults (trapped ion / neutral atom standard)
    default_t1: float = 1.0  # seconds (amplitude damping)
    default_t2: float = 0.1  # seconds (pure dephasing: 100 ms)

    # Default simulation settings
    num_shots: int = 2048
    default_times: List[float] = field(default_factory=lambda: np.linspace(0.0, 2 * np.pi, 25).tolist())

    # Reproducibility: master seed from which every random stream is derived
    seed: int = 1234

    def ensure_directories(self) -> None:
        """Create output directories if they do not exist."""
        self.data_raw_dir.mkdir(parents=True, exist_ok=True)
        self.data_figures_dir.mkdir(parents=True, exist_ok=True)

    def rng(self, *stream: int) -> np.random.Generator:
        """Return an independent, reproducible random generator for a named stream.

        Args:
            *stream: Integer labels identifying the stream (e.g. node index, round id).

        Returns:
            np.random.Generator seeded with (seed, *stream).
        """
        return np.random.default_rng([self.seed, *[int(s) for s in stream]])

    def aer_seed(self, *stream: int) -> int:
        """Return a reproducible integer seed for AerSimulator(seed_simulator=...)."""
        return int(self.rng(*stream).integers(0, 2**31 - 1))


DEFAULT_CONFIG = QCSConfig()


def get_physical_metrology_config(
    frequency_hz: float = FREQ_RF_10MHZ,
    num_shots: int = 4096,
    num_steps: int = 25,
    seed: int = 1234,
    channel_lengths_km: Dict[str, float] | None = None,
    t1: float = 1.0,
    t2: float = 0.1,
) -> QCSConfig:
    """Realistic metropolitan network configuration parameterized by clock oscillator frequency.

    Args:
        frequency_hz: Clock frequency standard (e.g. 10 MHz RF, 9.192 GHz Cesium, 429 THz Strontium).
        num_shots: Finite sample size per time step.
        num_steps: Grid resolution covering 1 full oscillation period.
        seed: Master random seed.
        channel_lengths_km: Optional per-receiver link lengths.
        t1: Memory T1 (s).
        t2: Memory T2 (s).

    Returns:
        QCSConfig: Configured QCS parameters for the physical standard.
    """
    omega = 2.0 * np.pi * frequency_hz
    period_s = 1.0 / frequency_hz
    times = np.linspace(0.0, period_s, num_steps, endpoint=False).tolist()
    return QCSConfig(
        omega=omega,
        fiber_speed=FIBER_SPEED_M_PER_S,
        num_shots=num_shots,
        default_times=times,
        default_t1=t1,
        default_t2=t2,
        channel_lengths_km=dict(channel_lengths_km or {"Bob": 10.0, "Charlie": 20.0, "Dave": 15.0}),
        seed=seed,
    )


def get_cesium_metrology_config(
    num_shots: int = 4096,
    num_steps: int = 25,
) -> QCSConfig:
    """Cesium-133 primary standard configuration matching Oujaa et al. Page 4 (9.192631770 GHz)."""
    return get_physical_metrology_config(
        frequency_hz=FREQ_CESIUM_133,
        num_shots=num_shots,
        num_steps=num_steps,
    )
