---
title: Utilities Package Documentation
aliases:
  - Utilities Package
  - Metrology & Clocks
  - qcs_simulation.utils
tags:
  - utils
  - metrology
  - clocks
  - config
created: 2026-10-31
status: complete
type: module
---

> [!abstract] Navigation & Context
> 🏠 **[[README|Knowledge Vault Home]]** | 🧭 **Canvas:** [[qcs_architecture.canvas|Interactive Architecture Map]]  
> ⬅️ **Previous:** [[network|Network Package]] | ➡️ **Next:** [[experiments|Experiments Runner]]  
> **Related:** [[paper_mapping|Theoretical Foundations]] | [[data_and_figures|Generated Figures]]

# Utilities Package Documentation (`qcs_simulation.utils`)

The `utils` package provides independent oscillator clock drift models, physical atomic metrology frequency definitions, simulation configuration dataclasses, and serialization utilities for raw telemetry data.

---

## 1. `utils/clocks.py` — Local Oscillator Model

### Theoretical Purpose
In real networks, nodes cannot share a physical master clock cable. Each node operates an independent oscillator exhibiting initial phase offset (skew), fractional frequency drift, and short-term white phase jitter.

### Class: `LocalClock`
```python
class LocalClock:
    def __init__(
        self,
        offset: float = 0.0,
        drift: float = 0.0,
        jitter_std: float = 0.0,
        seed: Optional[int] = None,
    ):
```

> [!math] Oscillator Transformations
> 1. **Physical True Time to Local Reading**:
>    When absolute physical time is $t_{\text{true}}$, the node's local clock displays $t_{\text{local}}$:
>    $$
>    t_{\text{local}} = (1 + \alpha) t_{\text{true}} + \theta_0 + \mathcal{N}(0, \sigma_{\text{jitter}}^2)
>    $$
>    where:
>    - $\theta_0$: Initial clock bias / skew (seconds).
>    - $\alpha$: Fractional frequency drift (dimensionless, typically $\sim 10^{-6}$ for quartz or uncalibrated atomic standards).
>    - $\sigma_{\text{jitter}}$: Standard deviation of additive Gaussian white noise (seconds).
>    - Method: `true_to_local_time(t_true)`
>
> 2. **Local Target Duration to Physical True Time**:
>    When a node intends to precess for local duration $t_{\text{local}}$, the true physical duration elapsed is:
>    $$
>    t_{\text{true}} = \frac{t_{\text{local}} - \theta_0}{1 + \alpha}
>    $$
>    - Method: `local_to_true_time(t_local)`
>
> 3. **Timeline Conversion**:
>    Converts SeQUeNCe integer picoseconds to seconds and evaluates local time:
>    $$t_{\text{true}} = \text{timeline\_ps} \times 10^{-12}$$
>    - Method: `reading_at_timeline_ps(timeline_ps)`

---

## 2. `utils/config.py` — Configuration & Metrology Standards

### Atomic Metrology Standards (Oujaa et al. Page 4)
The paper references concrete physical atomic transitions used for the SI definition of the Second and optical frequency standards:

| Metrology Standard | Frequency $f_0$ | Period $T_0$ | Inverse Frequency $\omega^{-1}$ | Description |
|:---|:---|:---|:---|:---|
| **`FREQ_RF_10MHZ`** | $10.0\text{ MHz}$ | $100.0\text{ ns}$ | $15.92\text{ ns}$ | Laboratory RF quartz / rubidium reference standard |
| **`FREQ_CESIUM_133`** | $9.192631770\text{ GHz}$ | $108.78\text{ ps}$ | $17.31\text{ ps}$ | Primary SI atomic second standard (Oujaa et al. Page 4) |
| **`FREQ_STRONTIUM_87`** | $429.228\text{ THz}$ | $2.33\text{ fs}$ | $0.37\text{ fs}$ | Optical lattice clock transition |

> [!theory] Metrological Scale in the Paper
> Oujaa et al. note on Page 4 that for Cesium-133:
> $$\omega^{-1} = \frac{1}{2\pi \times 9.192631770\text{ GHz}} \approx 17.31\text{ ps}$$
> A dimensionless error of $\omega \delta t = 0.05$ equates to an absolute timing uncertainty of:
> $$\delta t = 0.05 \times 17.31\text{ ps} \approx 0.87\text{ ps}$$
> achieving sub-picosecond synchronization accuracy.

### Dataclass: `QCSConfig`
```python
@dataclass(frozen=True)
class QCSConfig:
    project_root: Path
    data_raw_dir: Path
    data_figures_dir: Path
    omega: float = 1.0
    num_parties: int = 4
    fiber_speed: float = 2.0e8
    channel_lengths_km: Dict[str, float] = field(default_factory=lambda: {"Bob": 10.0, "Charlie": 20.0, "Dave": 15.0})
    default_t1: float = 1.0  # seconds
    default_t2: float = 0.1  # seconds
    num_shots: int = 2048
    default_times: List[float] = field(default_factory=...)
```

### Factory Builders
- **`get_physical_metrology_config(frequency_hz, num_shots, num_steps)`**:
  Constructs a `QCSConfig` tailored for an oscillator operating at `frequency_hz`, generating time evaluation steps covering exactly one full oscillation period $T_0 = \frac{1}{f_0}$. Sets optical fiber speed $v_{\text{fiber}} = 2.042 \times 10^8\text{ m/s}$ (silica refractive index $n=1.4682$).
- **`get_cesium_metrology_config(num_shots, num_steps)`**:
  Pre-configured builder for the Cesium-133 microwave transition ($9.192631770\text{ GHz}$).

---

## 3. `utils/io.py` — Serialization & Data Logging

### Telemetry Format (`STANDARD_COLUMNS`)
Every simulation run records fine-grained telemetry to CSV files:
```python
STANDARD_COLUMNS = [
    "round_id",             # Simulation time step / shot iteration
    "node",                 # Node name ('Bob', 'Charlie', 'Dave', or 'avg')
    "t_nominal",            # Nominal target time (s)
    "t_local",              # Local oscillator time (s)
    "t_wait_memory",        # Quantum memory dwell time (s)
    "measurement_outcome",  # Alice's measurement bit or mode label
    "exp_val_x",            # Measured expectation value <X_n>
    "std_err_x",            # Finite-sampling standard error sigma / sqrt(M)
    "noise_model",          # Active noise model preset label
]
```

### Functions
- **`save_raw_row(filepath, row_data, fieldnames=None)`**:
  Appends a single dictionary row to `filepath`. Automatic directory creation and header initialization.
- **`load_raw_data(filepath)`**:
  Loads raw CSV data into a pandas `DataFrame`. Raises `FileNotFoundError` if file is missing.

---

## v0.2 changes

- `LocalClock.local_to_true_time` now draws jitter: the **trigger instant** of a measurement inherits oscillator jitter (previously jitter only affected logged readings and never reached the quantum simulation).
- Jitter models: `"white"` (independent per reading) and `"random_walk"` (white FM, accumulated between readings).
- `deterministic_offset(t)` = $\theta_0 + \alpha t$.
- `QCSConfig`: paths derived from the package location (no hard-coded `/workspace`), `seed` plus `rng(*stream)` / `aer_seed(*stream)` for reproducible independent random streams.
- `io.reset_csv()` / `save_raw_rows()`: every experiment now writes exactly one run per CSV.
