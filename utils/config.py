"""Configuration and constants for Quantum Clock Synchronization (QCS) simulation."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List
import numpy as np


@dataclass(frozen=True)
class QCSConfig:
    """Central configuration for QCS simulation parameters."""

    # Path configuration
    project_root: Path = field(default_factory=lambda: Path("/workspace/qcs_simulation"))
    data_raw_dir: Path = field(default_factory=lambda: Path("/workspace/qcs_simulation/data/raw"))
    data_figures_dir: Path = field(default_factory=lambda: Path("/workspace/qcs_simulation/data/figures"))

    # Physical and quantum parameters
    omega: float = 1.0  # Nominal angular frequency (rad/s or normalized units)
    num_parties: int = 4  # Alice, Bob, Charlie, Dave
    fiber_speed: float = 2.0e8  # Speed of light in optical fiber (m/s)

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

    def ensure_directories(self) -> None:
        """Create output directories if they do not exist."""
        self.data_raw_dir.mkdir(parents=True, exist_ok=True)
        self.data_figures_dir.mkdir(parents=True, exist_ok=True)


DEFAULT_CONFIG = QCSConfig()

# Standard atomic clock frequencies cited in Oujaa et al. (Page 4)
FREQ_RF_10MHZ = 10.0e6            # 10 MHz RF standard (T0 = 100 ns)
FREQ_CESIUM_133 = 9.192631770e9   # Cesium-133 hyperfine transition (T0 ≈ 108.78 ps, ω^-1 ≈ 17.3 ps)
FREQ_STRONTIUM_87 = 429.228e12    # Strontium-87 optical lattice standard (T0 ≈ 2.33 fs, ω^-1 ≈ 0.37 fs)


def get_physical_metrology_config(
    frequency_hz: float = FREQ_RF_10MHZ,
    num_shots: int = 4096,
    num_steps: int = 25,
) -> QCSConfig:
    """Realistic metropolitan network configuration parameterized by clock oscillator frequency.

    Args:
        frequency_hz: Clock frequency standard (e.g. 10 MHz RF, 9.192 GHz Cesium, 429 THz Strontium).
        num_shots: Finite sample size per time step.
        num_steps: Grid resolution covering 1 full oscillation period.

    Returns:
        QCSConfig: Configured QCS parameters for the physical standard.
    """
    omega = 2.0 * np.pi * frequency_hz
    period_s = 1.0 / frequency_hz
    times = np.linspace(0.0, period_s, num_steps).tolist()
    return QCSConfig(
        omega=omega,
        fiber_speed=2.042e8,  # SMF-28 refractive index n=1.4682 -> c/n ≈ 2.042e8 m/s
        num_shots=num_shots,
        default_times=times,
        default_t1=1.0,
        default_t2=0.1,
        channel_lengths_km={"Bob": 10.0, "Charlie": 20.0, "Dave": 15.0},
    )


def get_cesium_metrology_config(
    num_shots: int = 4096,
    num_steps: int = 25,
) -> QCSConfig:
    """Cesium-133 primary standard configuration matching Oujaa et al. Page 4 (9.192631770 GHz).

    Args:
        num_shots: Finite sample size per time step.
        num_steps: Grid resolution covering 1 full oscillation period.

    Returns:
        QCSConfig: Configured QCS parameters for Cesium-133 metrology.
    """
    return get_physical_metrology_config(
        frequency_hz=FREQ_CESIUM_133,
        num_shots=num_shots,
        num_steps=num_steps,
    )
