# SWJTU-CampusLift

**English** | [简体中文](README.zh-CN.md)

Finite-sensing and schedule-predictive elevator group control for university dormitory tidal traffic.

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-23%20passed-brightgreen.svg)](#getting-started)
[![Solver](https://img.shields.io/badge/Solver-SCIP%206.2.1-orange.svg)](https://www.scipopt.org/)
[![Simulator](https://img.shields.io/badge/Plant%20Simulation-13-red.svg)](https://www.siemens.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

This project studies elevator group control in a high-rise university dormitory with pronounced class-schedule tidal demand. The reference building is Hongzhe Hall 2/3 at the Xipu Campus of Southwest Jiaotong University: 12 floors, three elevators arranged as a 1+2 dual-core configuration connected by a long corridor, and a baseline effective capacity of 9 passengers per car. The project combines a six-layer mathematical model, SCIP-based mixed-integer optimization, a Python discrete-event simulator, a native Plant Simulation 13 3D model, cross-simulator validation, and a masked-proximal-policy-optimization (PPO) study built on top of the same simulator and information constraints.

![Plant Simulation 13 optimized 3D model](results/figures/ps13_3d_optimized.png)

---

## Highlights

| Area | Implementation | Key results | Details |
|---|---|---|---|
| **Mathematical modeling & optimization** | Six-layer model covering tidal OD demand, elevator finite-state machine, queue conservation, exact and rolling-horizon MIP, and partially observable sequential decision making. Solved with SCIP 6.2.1 (`pyscipopt`); multi-objective Pareto analysis by weighted-sum and ε-constraint methods. | `MIP-Exact` matches independent brute-force enumeration on **6/6 cases** (`gap = 0.0000`, `max_cons_violation = 0.0`). `MIP-Rolling (β = 1.0)` reaches **91.1 s** mean wait in the morning peak vs. **155.6 s** for `B1_ETA_I0` (**−41.5%**, 5F **−48.0%**, worst floor **−51.9%**, SCIP optimal rate **99.6%**). | [SOLVER_VALIDATION.md](research/math_model/SOLVER_VALIDATION.md) |
| **Plant Simulation 13 native 3D** | Native `.Models.CampusLift` model with seven modular sub-frames, event-driven 3D (three cars, 12 floor queues, seven live KPIs), native batch experiments, and ten exported SimTalk 1.0 source files. | Standalone runnable [baseline.spp](plant_simulation/models/baseline.spp) (`154.13 s`) and [optimized.spp](plant_simulation/models/optimized.spp) (`108.07 s`, 5F **−37.8%**, 5F full-car bypasses `102.0 → 51.5`). | [plant_simulation/README.md](plant_simulation/README.md) |
| **Cross-simulator validation** | Exact MIP ↔ Python discrete-event simulation ↔ Plant Simulation 13.0.0.839, including deterministic micro-cases, 20-seed paired stochastic runs, and a real closed loop between Plant Simulation and SCIP. | **8/8 deterministic cases** at `abs_diff = 0.0000 s`; 20-seed paired `B3_MPC_I2` mean difference **−0.002 s** (max `0.010 s`); `B1_ETA_I0` paired t-test `p = 0.4325`; Plant Simulation ↔ SCIP closed loop **18/18 optimal** (mean wait **−14.59%**). | [CROSS_SIMULATOR_VALIDATION.md](research/CROSS_SIMULATOR_VALIDATION.md) |
| **Reinforcement learning** | PO-SMDP Gymnasium environment with strict `I0/I1/I2` information tiers and a pure PyTorch Action-Masked PPO policy (training seeds `3000..3099`, validation `4000..4009`, held-out test `1000..1019`). | Held-out 20-seed `PPO_Maskable_I2`: **132.88 s** (**−15.5%** vs. `B1_ETA_I0`, 5F **−29.5%**, worst floor **−28.4%**, rank 3/7 among evaluated policies); **0.1148 ms** per inference (**54×** faster than SCIP); action masks behave safely under single-car outage. | [DRL_EXPERIMENTS.md](research/DRL_EXPERIMENTS.md) |

---

## Repository Structure

```text
SWJTU-CampusLift/
├── README.md                           # English overview (default)
├── README.zh-CN.md                     # Chinese overview
├── data/
│   ├── README.md                       # Data sources, provenance tags, and privacy notes
│   └── processed/                      # Aggregated tidal summary and OSM walking times (zero PII)
├── research/
│   ├── math_model/                     # Seven mathematical modeling and solver-validation documents
│   ├── CROSS_SIMULATOR_VALIDATION.md   # Exact MIP ↔ Python DES ↔ Plant Simulation validation report
│   ├── DRL_EXPERIMENTS.md              # Action-Masked PPO experimental report
│   └── literature/                     # Literature review and OpenAlex metadata
├── src/
│   ├── elevator_sim/                   # Kinematics and directional-sweep DES simulator with conservation checks
│   ├── demand_forecast/                # Timetable-driven OD demand and causal 5-minute forecast
│   ├── policies/                       # B0 collective / B1 ETA (I0/I1) / B2 predictive rule / B3 fair MPC
│   ├── optimization/                   # SCIP MIP-Exact, MIP-Rolling, and ideal offline omniscient reference
│   ├── rl/                             # PO-SMDP Gymnasium environment and PyTorch Action-Masked PPO
│   └── evaluation/                     # Baseline, sensitivity, Pareto, and DRL benchmark scripts
├── plant_simulation/
│   ├── README.md                       # Plant Simulation 13 modeling and experiment guide
│   ├── models/{baseline,optimized}.spp # Standalone Plant Simulation 13 3D models
│   ├── simtalk/                        # Ten exported SimTalk 1.0 source files (00–09)
│   ├── simtalk_library.py              # Modular seven-frame architecture generator and offline lint rules
│   ├── bridge_utils.py                 # Isolated COM session helpers for optional live runs
│   ├── build_campus_lift.py            # Live 3D model builder, deterministic validation, and screenshots
│   └── run_ps13_experiments.py         # Native batch experiments, sweeps, and PS13 ↔ SCIP closed loop
├── results/
│   ├── baseline/                       # 20-seed baseline and sensitivity/ablation JSON
│   ├── optimization/                   # SCIP validation logs, offline reference bounds, Pareto frontier JSON
│   ├── plant_simulation/               # Native Plant Simulation experiment results
│   ├── validation/                     # Deterministic cross-validation and PS13 ↔ SCIP closed-loop logs
│   ├── drl/                            # PPO checkpoint and held-out benchmark JSON
│   └── figures/                        # Result figures and Plant Simulation screenshots
├── tests/                              # Automated regression and physical-invariant tests
├── configs/parameters.json             # Building, kinematics, demand-prior, and information-tier parameters
├── requirements.txt
├── pyproject.toml
└── LICENSE
```

---

## Getting Started

### Installation

```powershell
python -m pip install -r requirements.txt
```

Core offline dependencies: `numpy`, `matplotlib`, `scipy`, `pyscipopt` (SCIP), `gymnasium`, `torch`, `pillow`, and `pytest`.  
Optional live Plant Simulation 13 automation additionally requires Windows, an installed and licensed Plant Simulation 13, the companion [PlantSimulationBridge](https://github.com/AmaneSuzuha000/PlantSimulationBridge) repository (`psbridge`), and `pywin32`.

### Reproduce Results

```powershell
# 1. Full automated test suite (23/23 passing; no Plant Simulation dependency)
python -B -X utf8 -m pytest -q -p no:cacheprovider

# 2. Mathematical optimization: exact validation, offline reference, Pareto, baselines, sensitivity
$env:PYTHONPATH = "src"
python -B -X utf8 -m src.optimization.mip_exact
python -B -X utf8 -m src.optimization.offline_reference
python -B -X utf8 -m src.evaluation.pareto_frontier
python -B -X utf8 -m src.evaluation.baseline_benchmark
python -B -X utf8 -m src.evaluation.sensitivity_analysis

# 3. Plant Simulation 13 offline checks (no COM dependency)
python -B -X utf8 -m plant_simulation.build_campus_lift
python -B -X utf8 -m plant_simulation.run_ps13_experiments

# 4. Reinforcement learning: train Action-Masked PPO and run the held-out benchmark
$env:PYTHONPATH = "src"
python -B -X utf8 -m src.evaluation.drl_benchmark
```

### Optional: Live Plant Simulation 13 Runs

The repository already contains standalone [baseline.spp](plant_simulation/models/baseline.spp) and [optimized.spp](plant_simulation/models/optimized.spp) files that can be opened directly in Plant Simulation 13 without any Python bridge. To rebuild the models or run live batch experiments:

```powershell
# Clone the companion bridge repository (read-only usage of psbridge)
git clone https://github.com/AmaneSuzuha000/PlantSimulationBridge.git ..\PlantSimulationBridge
$env:PLANT_SIM_BRIDGE_ROOT = (Resolve-Path ..\PlantSimulationBridge).Path
$env:PLANT_SIM_TEMPLATE_SPP = "C:\Program Files\Siemens\Tecnomatix Plant Simulation 13\Examples\3D\CarbodyProduction.spp"

# Build the 3D model, run eight deterministic cases, save .spp files, and capture screenshots
python -B -X utf8 -m plant_simulation.build_campus_lift --execute --confirm-real-machine

# Run native batch experiments and the PS13 ↔ SCIP closed loop
python -B -X utf8 -m plant_simulation.run_ps13_experiments --execute --confirm-real-machine --seeds 20
```

You can also pass `--bridge-root` and `--template` explicitly. The scripts use an isolated `DispatchEx` COM session, never modify the installed template, and do not disturb open desktop sessions.

---

## Figures

| Pareto frontier | Plant Simulation 13 optimized 3D view |
|---|---|
| ![Pareto frontier](results/figures/pareto_frontier.png) | ![Plant Simulation 13 optimized 3D model](results/figures/ps13_3d_optimized.png) |

| Floor fairness | DRL benchmark |
|---|---|
| ![Floor fairness](results/figures/dorm_floor_fairness.png) | ![DRL benchmark](results/figures/drl_benchmark.png) |

---

## Data & Privacy

- The public repository includes only aggregated, zero-PII files under `data/processed/`, notably [dorm_tidal_summary.json](data/processed/dorm_tidal_summary.json), which summarizes timetable wave shares computed from 3,866 course sections.
- Raw timetable exports are intentionally excluded from version control by `.gitignore` under `data/raw/`. No teacher or student names, IDs, grades, or enrollment lists are collected or stored.
- `extract_tidal_summary()` automatically falls back to the committed aggregated summary when a local raw export is absent, so a fresh clone reproduces all Python, SCIP, and RL experiments offline.
- Parameter provenance tags (`PUB`, `PROXY`, `EST`, `SYN`, `OBS`) are documented in [data/README.md](data/README.md).

---

## License

This project is released under the [MIT License](LICENSE). Plant Simulation 13 is commercial software by Siemens; the `.spp` models are provided for educational and research use and must be used in accordance with the applicable software license.
