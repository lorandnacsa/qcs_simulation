"""Local oscillator models for asynchronous network nodes.

A node's clock reading as a function of true (timeline) time t is

    t_local(t) = t + theta_0 + alpha * t + x_jitter(t)

where theta_0 is the initial offset, alpha the fractional frequency offset (drift), and
x_jitter a stochastic time error. Two jitter models are supported:

    * "white"       : independent Gaussian error on each reading (white phase noise)
    * "random_walk" : Gaussian increments accumulated between successive readings
                      (white frequency noise; Allan deviation ∝ tau^-1/2)

The *true* clock offset at time t (ground truth for synchronization) is
    theta(t) = t_local(t) - t = theta_0 + alpha * t (+ jitter realisation).
"""

from typing import Optional
import numpy as np


class LocalClock:
    """Models an independent physical oscillator for a network node.

    Attributes:
        offset: Initial time offset theta_0 (seconds) relative to the master clock.
        drift: Linear fractional frequency offset alpha (unitless, e.g., 1e-6).
        jitter_std: Standard deviation of the jitter process (seconds).
        jitter_model: "white" or "random_walk".
    """

    def __init__(
        self,
        offset: float = 0.0,
        drift: float = 0.0,
        jitter_std: float = 0.0,
        seed: Optional[int] = None,
        jitter_model: str = "white",
        rng: Optional[np.random.Generator] = None,
    ):
        """Initialize local clock with offset, drift rate, and jitter noise.

        Args:
            offset: Clock bias theta_0 in seconds.
            drift: Fractional frequency offset (unitless).
            jitter_std: Std. dev. of the jitter (s). For "random_walk" this is the std. dev.
                of the increment per second of elapsed true time (s / sqrt(s)).
            seed: Optional seed for reproducible jitter (ignored if rng is given).
            jitter_model: "white" or "random_walk".
            rng: Optional externally managed random generator.
        """
        if jitter_model not in ("white", "random_walk"):
            raise ValueError(f"Unknown jitter_model {jitter_model!r}")
        self.offset = float(offset)
        self.drift = float(drift)
        self.jitter_std = float(jitter_std)
        self.jitter_model = jitter_model
        self._rng = rng if rng is not None else np.random.default_rng(seed)
        self._rw_state = 0.0
        self._rw_last_t = 0.0

    # --- jitter process -------------------------------------------------------------
    def _draw_jitter(self, t_true: float) -> float:
        """Draw one jitter sample (s) at true time `t_true`.

        "white": independent N(0, jitter_std) per call. "random_walk": accumulates an
        N(0, jitter_std^2 * dt) increment since the last call, so the jitter grows with time.
        """
        if self.jitter_std <= 0.0:
            return 0.0
        if self.jitter_model == "white":
            return float(self._rng.normal(0.0, self.jitter_std))
        dt = max(0.0, t_true - self._rw_last_t)
        self._rw_state += float(self._rng.normal(0.0, self.jitter_std * np.sqrt(dt)))
        self._rw_last_t = max(self._rw_last_t, t_true)
        return self._rw_state

    # --- conversions ------------------------------------------------------------------
    def deterministic_offset(self, t_true: float) -> float:
        """Noise-free clock offset theta_0 + alpha * t at true time t (seconds)."""
        return self.offset + self.drift * t_true

    def true_to_local_time(self, t_true: float) -> float:
        """Convert true time to this node's local reading (draws a new jitter sample).

        Formula:
            t_local = (1 + alpha) * t_true + theta_0 + jitter
        """
        return (1.0 + self.drift) * t_true + self.offset + self._draw_jitter(t_true)

    def local_to_true_time(self, t_local: float) -> float:
        """Find the true time at which this clock *reads* t_local (draws a new jitter sample).

        This is what a node uses to trigger an action "when my clock shows t_local": the
        physical trigger instant inherits the oscillator's jitter.

        Formula:
            t_true = (t_local - theta_0 - jitter) / (1 + alpha)
        """
        t_nominal = (t_local - self.offset) / (1.0 + self.drift)
        jitter = self._draw_jitter(t_nominal)
        return (t_local - self.offset - jitter) / (1.0 + self.drift)

    def reading_at_timeline_ps(self, timeline_ps: int) -> float:
        """Convert SeQUeNCe integer picoseconds to local time (seconds)."""
        return self.true_to_local_time(timeline_ps * 1e-12)

    def __repr__(self) -> str:
        """Summary of offset, drift, jitter and jitter model."""
        return (f"LocalClock(offset={self.offset:.3e}s, drift={self.drift:.3e}, "
                f"jitter={self.jitter_std:.3e}s, model={self.jitter_model})")
