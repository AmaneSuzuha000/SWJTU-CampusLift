# SWJTU-CampusLift

[English](README.md) | **简体中文**

**面向高校宿舍潮汐客流的有限感知与预测驱动电梯群控优化**

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-29%20passed-brightgreen.svg)](#快速开始)
[![Solver](https://img.shields.io/badge/Solver-SCIP%206.2.1-orange.svg)](https://www.scipopt.org/)
[![Simulator](https://img.shields.io/badge/Plant%20Simulation-13-red.svg)](https://www.siemens.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

本项目研究高校宿舍在明显课表潮汐客流下的电梯群控优化问题。原型建筑为西南交通大学犀浦校区 **鸿哲斋 2/3 栋**：单栋 12 层，长走廊连通的 **1+2 双核心筒**共 3 部电梯，有效载荷基准为 9 人/梯。项目包含六层数学建模、基于 SCIP 的混合整数优化、Python 离散事件仿真器、Plant Simulation 13 原生 3D 模型、跨仿真器一致性验证，以及在相同仿真器与信息约束之上开展的掩码 PPO 深度强化学习研究。

> **数据状态**：仓库不包含任何定量现场测量数据。建筑容量、运动学、入住人数、需求率与合成行程均为 `EST/PROXY/SYN`；仅派梯策略族有定性 `OBS`。参数逐项审计、敏感性包络与最小现场校准协议见 [REALITY_CALIBRATION.md](research/REALITY_CALIBRATION.md)。

![Plant Simulation 13 优化策略 3D 模型](results/figures/ps13_3d_optimized.png)

---

## 核心结果

| 方向 | 实现内容 | 关键结果 | 文档 |
|---|---|---|---|
| **数学建模与优化** | 六层数学模型：潮汐 OD 需求、电梯有限状态机、队列守恒、精确/滚动时域 MIP 与部分可观测序贯决策。使用 SCIP 6.2.1（`pyscipopt`）求解，并以加权和与 ε-约束两种方法开展多目标 Pareto 分析。 | `MIP-Exact` 与归属枚举穷举在 **6/6 用例**上完全一致（`gap = 0.0000`，`max_cons_violation = 0.0`；精确性范围与代理等待审计见验证文档）。`MIP-Rolling (β = 1.0)` 在同一 10 个种子的早高峰平均等待 **91.45 s**（较 `B1_ETA_I0` 的 **152.92 s** 降低 **40.2%**，5F 降低 **44.4%**，最差楼层降低 **48.5%**，SCIP 最优率 **99.58%**）。 | [SOLVER_VALIDATION.md](research/math_model/SOLVER_VALIDATION.md) |
| **Plant Simulation 13 原生 3D** | 原生 `.Models.CampusLift` 模型：7 个模块化子 Frame、事件驱动 3D（3 部轿厢、12 个楼层候梯柱、7 项实时 KPI）、原生批量实验与 10 份导出 SimTalk 1.0 源码。 | 可独立运行的 [baseline.spp](plant_simulation/models/baseline.spp)（`154.13 s`）与 [optimized.spp](plant_simulation/models/optimized.spp)（`108.07 s`，5F **−37.8%**，5F 满载过站 `102.0 → 51.5`）。 | [plant_simulation/README.md](plant_simulation/README.md) |
| **跨仿真器验证** | 精确 MIP ↔ Python 离散事件仿真 ↔ Plant Simulation 13.0.0.839：确定性微算例、带预冻结 TOST 等价判定的 20 种子配对随机实验与 Plant Simulation ↔ SCIP 全尺度闭环联动。 | **8/8 确定性算例** `abs_diff = 0.0000 s`；20 种子配对 `B1_ETA_I0` 与 `B3_MPC_I2` 两位小数逐种子一致（原始残差 ≤ `0.005 s`），**TOST 边界 ±1.0 s、`p = 0.0`、90% CI `[0,0]`**；全尺度 PS13 ↔ SCIP 闭环 5 种子 / 2,496 人次 / 1,022 次求解：**1,018 次最优（99.61%）**，平均等待 **161.06 → 93.16 s（−42.16%）**，最差楼层 **−54.70%**。 | [CROSS_SIMULATOR_VALIDATION.md](research/CROSS_SIMULATOR_VALIDATION.md) |
| **深度强化学习** | PO-SMDP Gymnasium 环境，严格区分 `I0/I1/I2` 信息档位；纯 PyTorch Action-Masked PPO（训练种子 `3000..3099`、验证 `4000..4009`、最终密封确认 `8000..8019`；历史开发集 `1000..1019` 仅作透明参考）。 | 冻结检查点在密封 20 种子 `8000..8019`：`PPO_Maskable_I2` **129.82 s**（较 `B1_ETA_I0` 159.16 s 平均等待 **−18.4%**，5F **−40.0%**，最差楼层 **−35.2%**；M6 目标 `J` 排名 **3/7**，按平均等待排第 4）；单次推理 **0.1136 ms**（较 SCIP 提速 **54×**）；单梯故障下动作掩码安全有效。 | [DRL_EXPERIMENTS.md](research/DRL_EXPERIMENTS.md) |

---

## 仓库结构

```text
SWJTU-CampusLift/
├── README.md                           # 英文默认说明
├── README.zh-CN.md                     # 中文说明
├── data/
│   ├── README.md                       # 数据来源、溯源标签与隐私说明
│   └── processed/                      # 聚合潮汐摘要与 OSM 步行耗时（零个人隐私）
├── research/
│   ├── math_model/                     # 7 份数学建模与求解器验证文档
│   ├── CROSS_SIMULATOR_VALIDATION.md   # 精确 MIP ↔ Python DES ↔ Plant Simulation 验证报告
│   ├── DRL_EXPERIMENTS.md              # Action-Masked PPO 密封确认实验报告
│   ├── REALITY_CALIBRATION.md          # 参数溯源审计、敏感性包络与现场校准协议
│   └── literature/                     # 文献综述与 OpenAlex 检索元数据
├── src/
│   ├── elevator_sim/                   # 运动学与方向性扫掠 DES 仿真器（含守恒校验）
│   ├── demand_forecast/                # 课表驱动 OD 需求与严格因果 5 分钟预测
│   ├── policies/                       # B0 集选 / B1 ETA (I0/I1) / B2 预测规则 / B3 公平 MPC
│   ├── optimization/                   # SCIP MIP-Exact、MIP-Rolling 与理想离线全知参考界
│   ├── rl/                             # PO-SMDP Gymnasium 环境与 PyTorch Action-Masked PPO
│   └── evaluation/                     # 基线、敏感性、Pareto 与 DRL 评估脚本
├── plant_simulation/
│   ├── README.md                       # Plant Simulation 13 建模与实验指南
│   ├── models/{baseline,optimized}.spp # 独立可运行的 Plant Simulation 13 3D 模型
│   ├── simtalk/                        # 10 份导出的 SimTalk 1.0 源码（00–09）
│   ├── simtalk_library.py              # 7 子 Frame 模块化架构生成器与离线 lint 规则
│   ├── bridge_utils.py                 # 可选实时仿真使用的隔离 COM 会话辅助
│   ├── build_campus_lift.py            # 实时 3D 模型构建、确定性验证与截图采集
│   └── run_ps13_experiments.py         # 原生批量实验、参数扫描与 PS13 ↔ SCIP 闭环
├── results/
│   ├── baseline/                       # 20 种子基线、敏感性/消融 JSON 与溯源审计
│   ├── optimization/                   # SCIP 验证日志、代理等待审计、非认证离线全知参考与 Pareto 前沿 JSON
│   ├── plant_simulation/               # Plant Simulation 原生实验结果
│   ├── validation/                     # 确定性交叉验证与 PS13 ↔ SCIP 闭环日志
│   ├── drl/                            # PPO 权重与留出基准 JSON
│   └── figures/                        # 结果图与 Plant Simulation 截图
├── tests/                              # 自动化回归与物理不变量测试
├── configs/parameters.json             # 建筑、运动学、需求先验与信息档位参数
├── requirements.txt
├── pyproject.toml
└── LICENSE
```

---

## 快速开始

### 环境安装

```powershell
python -m pip install -r requirements.txt
```

核心离线依赖：`numpy`、`matplotlib`、`scipy`、`pyscipopt`（SCIP）、`gymnasium`、`torch`、`pillow` 与 `pytest`。  
可选的 Plant Simulation 13 实时自动化另需 Windows、已安装并授权的 Plant Simulation 13、伴随仓库 [PlantSimulationBridge](https://github.com/AmaneSuzuha000/PlantSimulationBridge)（`psbridge`）以及 `pywin32`。

### 复现实验

```powershell
# 1. 全套自动化测试（29/29 通过，不依赖 Plant Simulation）
python -B -X utf8 -m pytest -q -p no:cacheprovider

# 2. 数学优化：精确验证、离线参考界、代理审计、Pareto、基线与敏感性
$env:PYTHONPATH = "src"
python -B -X utf8 -m src.optimization.mip_exact
python -B -X utf8 -m src.optimization.offline_reference
python -B -X utf8 -m src.optimization.proxy_audit
python -B -X utf8 -m src.evaluation.pareto_frontier
python -B -X utf8 -m src.evaluation.baseline_benchmark
python -B -X utf8 -m src.evaluation.sensitivity_analysis

# 可选：本地课表溯源审计（需要被 Git 排除的原始导出文件）
python -B -X utf8 -m src.demand_forecast.verify_timetable_summary --raw "<path-to-local-raw-export>.jsonl"

# 3. Plant Simulation 13 离线校验（不依赖 COM）
python -B -X utf8 -m plant_simulation.build_campus_lift
python -B -X utf8 -m plant_simulation.run_ps13_experiments

# 4. 强化学习：评估冻结的 Action-Masked PPO 检查点
#    （默认 eval-only；加 --train 才从零重训）
$env:PYTHONPATH = "src"
python -B -X utf8 -m src.evaluation.drl_benchmark
```

### 可选：Plant Simulation 13 实时复现

仓库已包含可直接用 Plant Simulation 13 打开的 [baseline.spp](plant_simulation/models/baseline.spp) 与 [optimized.spp](plant_simulation/models/optimized.spp)，无需 Python 桥接即可查看与重放。若需重新生成模型或运行批量实验：

```powershell
# 克隆伴随桥接仓库（只读引用 psbridge）
git clone https://github.com/AmaneSuzuha000/PlantSimulationBridge.git ..\PlantSimulationBridge
$env:PLANT_SIM_BRIDGE_ROOT = (Resolve-Path ..\PlantSimulationBridge).Path
$env:PLANT_SIM_TEMPLATE_SPP = "C:\Program Files\Siemens\Tecnomatix Plant Simulation 13\Examples\3D\CarbodyProduction.spp"

# 构建 3D 模型、运行 8 类确定性算例、保存 .spp 文件并采集截图
python -B -X utf8 -m plant_simulation.build_campus_lift --execute --confirm-real-machine

# 运行原生批量实验与 PS13 ↔ SCIP 全尺度闭环
python -B -X utf8 -m plant_simulation.run_ps13_experiments --execute --confirm-real-machine --seeds 20 --closed-loop-seeds 5
```

也可通过 `--bridge-root` 与 `--template` 显式传入路径。脚本使用隔离的 `DispatchEx` COM 会话，不修改安装目录模板，也不干扰桌面已打开的仿真窗口。

---

## 主要图表

| Pareto 前沿 | Plant Simulation 13 优化策略 3D 视图 |
|---|---|
| ![Pareto 前沿](results/figures/pareto_frontier.png) | ![Plant Simulation 13 优化策略 3D 模型](results/figures/ps13_3d_optimized.png) |

| 分楼层公平性 | DRL 基准 |
|---|---|
| ![分楼层公平性](results/figures/dorm_floor_fairness.png) | ![DRL 基准](results/figures/drl_benchmark.png) |

---

## 数据与隐私

- 公开仓库仅包含 `data/processed/` 下的聚合、零个人隐私数据，其中 [dorm_tidal_summary.json](data/processed/dorm_tidal_summary.json) 汇总了由 3,866 条课程记录计算得到的课表潮汐波次比例。
- 原始排课导出文件通过 `.gitignore` 排除在 `data/raw/` 之外，不采集或保存任何教师或学生姓名、学号、工号、成绩或选课名单。
- 当本地不存在原始导出文件时，`extract_tidal_summary()` 会自动回退读取仓库自带的聚合摘要，因此新克隆的仓库可完整离线复现全部 Python、SCIP 与强化学习实验。
- 参数溯源标签（`PUB`、`PROXY`、`EST`、`SYN`、`OBS`）的含义见 [data/README.md](data/README.md)。
- 仓库不包含任何定量现场测量数据；参数逐项审计、敏感性包络与最小现场校准协议见 [REALITY_CALIBRATION.md](research/REALITY_CALIBRATION.md)，本地原始课表—聚合汇总一致性审计记录在 [data_provenance_check.json](results/baseline/data_provenance_check.json)。

---

## 许可

本项目采用 [MIT License](LICENSE) 开源。Plant Simulation 13 为西门子商业软件，相关 `.spp` 模型仅供教学与研究使用，使用时应遵守适用的软件许可协议。
