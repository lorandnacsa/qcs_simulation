# QCS Simulation

Simulation of **multiparty quantum clock synchronization (QCS)** with supersinglet states, based on:

- H. A. Oujaa et al., *Phase assumption-free multiparty quantum clock synchronization*, arXiv:2510.16895 (2025)
- Ahmad et al., *Distillation of supersinglet states*, arXiv:2509.20962 (2025)

Quantum states and measurements are simulated with **Qiskit Aer**. The network (fibre links, delays,
local clocks, quantum memories) is a discrete-event simulation in **SeQUeNCe**.

## Project structure

```
qcs_simulation/
├── core/                 Quantum part of the protocol
│   ├── states.py           Supersinglet |S_N> for any even N, amplitudes A_n, SU(2)-invariance checks
│   ├── circuit.py          QCS circuit (preparation, precession, X measurements) and shot runner
│   ├── noise.py            Fibre, transduction, memory (T1/T2), gate and readout noise models
│   ├── measurement.py      Detection model (loss, dark counts), expectation values, clock-skew estimators
│   ├── analysis.py         Curve fitting, Allan deviation, Eq. (9) timing-error bound
│   ├── purification.py     BBPSSW Bell-pair purification in local phase conventions, sector check
│   ├── distillation.py     Supersinglet distillation (twirl, recurrence, spin-zero truncation)
│   └── preparation.py      End-to-end pipeline: raw pairs -> purification -> distillation
├── network/              SeQUeNCe discrete-event layer
│   ├── channels.py         Quantum / classical fibre channels
│   ├── node.py             Alice (hub) and receiver nodes with local clocks and memory
│   ├── topology.py         N-party star network, Alice at the hub
│   └── protocol.py         QCS rounds: event timing on the network, quantum outcomes from Aer
├── utils/
│   ├── clocks.py           Local oscillator model (offset, drift, white / random-walk jitter)
│   ├── config.py           Simulation parameters, clock standards (10 MHz, Cs-133, Sr-87), output paths
│   └── io.py               CSV helpers
├── experiments/          Runnable studies (write CSVs to data/raw, figures to data/figures)
│   ├── validate_against_paper.py         Checks against the papers' claims (PASS / FAIL / DEVIATION)
│   ├── reproduce_paper_figures.py        Reproduces Oujaa Figs. 3, 5, Eq. 65 and Ahmad Figs. 2, 3
│   ├── run_comprehensive_qcs_experiment.py  End-to-end experiment on a 4-node star network
│   ├── run_realistic_network_campaign.py Distance, clock standard, memory, Preskill and tracking studies
│   ├── run_network_sim.py                Discrete-event network simulation
│   ├── run_noise_study.py                Effect of individual hardware noise sources
│   └── run_preskill_benchmark.py         Monte-Carlo check of the Eq. (9) timing error
├── picture_script/       Thesis figures with Hungarian labels
│   ├── make_figures.py     Recomputes missing data and draws the figures
│   └── check_numbers.py    Recomputes the numbers quoted in the thesis
└── pyproject.toml
```

The `data/`, `documentation/` and `tests/` folders, as well as `picture_script/data/` and
`picture_script/figures/`, are kept locally and are not part of the repository (see `.gitignore`).
The experiment scripts recreate `data/` when they run.

## Requirements

Python 3.12 or later and the packages listed in `pyproject.toml`:

```bash
pip install "qiskit>=2.0" "qiskit-aer>=0.17" "sequence>=0.6" numpy scipy matplotlib pandas
```

## Running

The code is imported as the `qcs_simulation` package, so the project folder must be named
`qcs_simulation`. Run the scripts from the folder that contains it:

```bash
python qcs_simulation/experiments/validate_against_paper.py --quick
python qcs_simulation/experiments/run_realistic_network_campaign.py --study all --quick
python qcs_simulation/experiments/run_network_sim.py --mode physical --noise realistic
```

Each script describes its options at the top of the file and with `--help`, where available.

Thesis figures:

```bash
python qcs_simulation/picture_script/make_figures.py runs    # recompute data the experiments do not save
python qcs_simulation/picture_script/make_figures.py runs7   # comprehensive experiment, 21 seeds
python qcs_simulation/picture_script/make_figures.py figs    # redraw all figures from the CSVs
```
