"""Local oscillator and clock drift models for asynchronous nodes."""

import numpy as np


class LocalClock:
    """Models an independent physical oscillator for a network node.

    Attributes:
        offset: Initial time offset theta_0 (seconds) relative to the master clock.
        drift: Linear fractional frequency drift alpha (unitless, e.g., 1e-6).
        jitter_std: Standard deviation of white frequency / phase jitter (seconds).
        seed: Optional random seed for reproducible jitter realizations.
    """

    def __init__(
        self,
        offset: float = 0.0,
        drift: float = 0.0,
        jitter_std: float = 0.0,
        seed: int = None,
    ):
        """Initialize local clock with offset, drift rate, and jitter noise.

        Args:
            offset: Clock bias theta_0 in seconds.
            drift: Fractional frequency offset (unitless).
            jitter_std: Standard deviation of additive Gaussian jitter in seconds.
            seed: Optional seed for reproducible pseudo-random jitter.
        """
        self.offset = float(offset)
        self.drift = float(drift)
        self.jitter_std = float(jitter_std)
        self._rng = np.random.default_rng(seed)

    def true_to_local_time(self, t_true: float) -> float:
        """Convert absolute physical simulation time t_true to this node's local reading.

        Formula:
            t_local = (1 + alpha) * t_true + theta_0 + Gaussian(0, sigma)

        Args:
            t_true: True physical time (seconds).

        Returns:
            float: Local oscillator reading (seconds).
        """
        noise = self._rng.normal(0.0, self.jitter_std) if self.jitter_std > 0 else 0.0
        return (1.0 + self.drift) * t_true + self.offset + noise

    def local_to_true_time(self, t_local: float) -> float:
        """Convert a local target time epoch to absolute physical simulation time.

        Formula:
            t_true = (t_local - theta_0) / (1 + alpha)

        Args:
            t_local: Local oscillator reading (seconds).

        Returns:
            float: Inverted true physical time (seconds).
        """
        return (t_local - self.offset) / (1.0 + self.drift)

    def reading_at_timeline_ps(self, timeline_ps: int) -> float:
        """Convert SeQUeNCe integer picoseconds to local time (seconds).

        Args:
            timeline_ps: SeQUeNCe simulation timeline epoch in picoseconds.

        Returns:
            float: Local oscillator reading in seconds.
        """
        t_true = timeline_ps * 1e-12
        return self.true_to_local_time(t_true)

    def __repr__(self) -> str:
        return f"LocalClock(offset={self.offset:.3e}s, drift={self.drift:.3e}, jitter={self.jitter_std:.3e}s)"
