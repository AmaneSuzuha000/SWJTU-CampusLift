# 跨仿真器验证报告：数学精确解 ↔ Python DES ↔ Plant Simulation 13

> **验证对象**：`MIP-Exact`（SCIP 6.2.1 / `pyscipopt`）、Python 离散事件仿真器 `DormElevatorSimulator`（`src/elevator_sim/simulator.py`）、Siemens Tecnomatix Plant Simulation `13.0.0.839` 原生模块化 3D 模型 `.Models.CampusLift`。
> **结果文件**：
> - `results/optimization/mip_exact_validation.json`（§2）
> - `results/validation/cross_validation.json`（§3）
> - `results/plant_simulation/ps13_experiments.json`（§4）
> - `results/validation/ps13_scip_closed_loop.json`（§5）
> **生成/复现脚本**：`src/optimization/mip_exact.py`、`plant_simulation/build_campus_lift.py`、`plant_simulation/run_ps13_experiments.py`。
> **配套文档**：`research/math_model/SOLVER_VALIDATION.md`、`plant_simulation/README.md`。

---

## 1. 误差容限与判定标准

| # | 对照关系 | 容限常量 / 判据（源码位置） | 设定值 | 附加条件 | 运行前固定 |
|---|---|---|---|---|---|
| **T1** | 数学精确解 `MIP-Exact` ↔ 独立穷举 oracle | `gap == 0.0`；`abs(obj_scip − obj_bf) < 1e-4`；`max_cons_violation == 0.0`（`mip_exact_validation.json` 字段 `gap_zero` / `abs_obj_diff` / `max_cons_violation`） | 对偶间隙 **0**，目标差 **< 1e-4**，约束违反 **0** | `brute_force.feasible_count > 0`（可行侧）；不可行探测双方一致判不可行 | 否 |
| **T2** | Python DES ↔ PS13，**确定性微算例** | `DET_WAIT_TOL_S = 1e-3`（`plant_simulation/build_campus_lift.py:38`，注释说明为跨仿真器验证确定性误差容限（s）） | **`0.001 s`** | `n_arrived / n_completed / n_onboard / n_waiting` **四个计数逐一精确相等**，且 PS13 `conservation_ok == 1` | 否 |
| **T3** | Python DES ↔ PS13，**20 种子配对随机** | `paired_tost(ps_values, py_values, margin_s=STOCH_EQUIV_MARGIN_S, alpha=STOCH_TOST_ALPHA)`（`src/evaluation/equivalence.py`；常量 `STOCH_EQUIV_MARGIN_S = 1.0`、`STOCH_TOST_ALPHA = 0.05` 在 `plant_simulation/run_ps13_experiments.py` 顶部固定） | **等价边界 `±1.0 s`**（双侧 TOST，90% CI 须完全落在 `[−1.0, +1.0]`） | **TOST `p < 0.05` 且 `tost_equivalent == true`**；配对 t 检验仅作描述性参考，不再用 `p > 0.05` 宣称等价；**20/20 种子 `conservation_ok == true`** | 是（margin/α 在运行前固定） |

**三处关键判定设计（固定在代码中）**：

0. **等价性用 TOST 而非“不显著即相同”**：`paired_tost` 对配对差计算 90% CI 并在预冻结边界 `±1.0 s` 上执行双侧单尾检验；零假设是“均值差超出 ±1.0 s”，拒绝零假设才判定等价。旧版 `STOCH_PAIRED_MEAN_TOL_S = 12.0` 与 `p > 0.05` 判据已移除。
1. **避免舍入伪差**（`build_campus_lift.py:385-389`）：确定性算例在 `drain` 全完成时，Python 侧不是取两位小数的 `mean_wait_s`，而是用**未舍入**的 `sum_passenger_wait_s / n_arrived` 再 `round(..., 4)`，PS13 侧取 `CLRunSummary.mean_wait_s` 再 `round(..., 4)`；两侧差 `round(|Δ|, 4)` 与 `DET_WAIT_TOL_S + 1e-9` 比较。这样消除了 `0.0025 s` 级的假差异来源。
2. **同一行程轨迹（CRN）**：20 种子由 `generate_peak_trips("morning_peak", np.random.default_rng(1000 + i), summary=tidal)` 生成**唯一一份**客流行程，先写入 PS13 `DemandGenerator.CLTrips`、再原样交给 Python DES；两仿真器消费**物理相同**的到达时刻/起点/终点/核心筒标签，因此差异只可能来自**调度决策与执行器语义**，不是需求噪声。

---

## 2. 数学精确解 vs 独立穷举（`6/6` 全通过）

配置：$\alpha=1.0,\ \beta=0.5,\ \gamma=0.05,\ M_{\text{un}}=1000.0$，$C_e=9$，`solve_mip_exact` 时限 5.0 s，SCIP 6.2.1。穷举 oracle `solve_brute_force` 不建 LP/MIP、不调用任何求解库，直接枚举 $\pi(h)\in\mathcal{E}\cup\{-1\}$。

| # | 用例 | SCIP `primal_obj` | 穷举 `primal_obj` | `dual_bound` | `gap` | `abs_obj_diff` | `max_cons_violation` | `gap_zero` | SCIP 求解 (ms) | 穷举可行解数 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 两梯竞争 3 个下行外呼（含 5F 老化） | **67.25625** | **67.25625** | 67.25625 | **0.0** | **0.0** | 0.0 | ✅ | 5.60 | 27 |
| 2 | 满载 9/9 轿厢不得再接新呼 | **73.89375** | **73.89375** | 73.89375 | **0.0** | **0.0** | 0.0 | ✅ | 2.37 | 9 |
| 3 | 双向混合外呼（4 呼） | **172.5625** | **172.5625** | 172.5625 | **0.0** | **0.0** | 0.0 | ✅ | 4.05 | 81 |
| 4 | 1F 空梯面对 5F/10F 下行：先直达 10F 再下扫 | **24.02125** | **24.02125** | 24.02125 | **0.0** | **0.0** | 0.0 | ✅ | 2.36 | 9 |
| 5 | 内选承诺保护（满载回 1F 清空后方可折返） | **53.26875** | **53.26875** | 53.26875 | **0.0** | **0.0** | 0.0 | ✅ | 2.43 | 9 |
| 6 | $\varepsilon$-约束 `max_w_cap=30 s`（另探测 $\varepsilon=5$ s 不可行） | **48.49** | **48.49** | 48.49 | **0.0** | **0.0** | 0.0 | ✅ | 2.41 | 2 |

**汇总**：`gap == 0.0` → **6/6**；`|obj_scip − obj_bf| < 1e-4` → **6/6（实际 0.0）**；`max_cons_violation == 0.0` → **6/6**；`dual_bound == primal_obj`（精确闭合）→ **6/6**；求解耗时 **2.36–5.60 ms**。
**结论 T1**：在**给定方案集（每子集一条规范方向性扫掠路线）与共享 `_evaluate_car_subset` 路由评估器**的范围内，集合划分 MILP 与归属枚举在全部 6 例上一致（`gap=0`、`abs_obj_diff=0`）；MIP 建模中的唯一性、容量覆盖、ε 约束逻辑无漏约束、无错误线性化。路由物理评估器的独立验证来自方向性扫掠/内选承诺解析探针、守恒/积分不变量及双仿真器交叉验证，而非本 oracle。

---

## 3. 8 类确定性微算例（Python DES ↔ PS13，全部 `abs_diff_s = 0.0000 s`）

来源：`results/validation/cross_validation.json`（`det_wait_tol_s = 0.001`，`all_deterministic_passed = true`）。PS13 侧以 `Strategy="B1_ETA_I0"`、`Enable3D=0`、`EventController.End = horizon_s + 300 s`（`truncate` 场景为 `End = horizon_s`）Plant Simulation 13 运行，结果读自 `CLRunSummary`。

| # | 算例名 | `cutoff_policy` | 人次 | PS13 平均等待 (s) | Python 平均等待 (s) | `abs_diff_s` | `within_tol`（≤ 0.001 s） | 完成 / 在梯 / 候梯（PS13） | Python 完成 | `conservation_match` |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `1_single_passenger` | `drain` | 1 | **9.7** | **9.7** | **0.0000** | ✅ | 1 / 0 / 0 | 1 | ✅ |
| 2 | `2_single_car_multi_pax` | `drain` | 2 | **19.9875** | **19.9875** | **0.0000** | ✅ | 2 / 0 / 0 | 2 | ✅ |
| 3 | `3_two_car_competing_calls` | `drain` | 2 | **27.1125** | **27.1125** | **0.0000** | ✅ | 2 / 0 / 0 | 2 | ✅ |
| 4 | `4_full_car_bypass_5f` | `drain` | 10 | **23.9725** | **23.9725** | **0.0000** | ✅ | 10 / 0 / 0 | 10 | ✅ |
| 5 | `5_bidirectional_mixed` | `drain` | 2 | **5.7875** | **5.7875** | **0.0000** | ✅ | 2 / 0 / 0 | 2 | ✅ |
| 6 | `6_committed_car_call_protection` | `drain` | 2 | **21.575** | **21.575** | **0.0000** | ✅ | 2 / 0 / 0 | 2 | ✅ |
| 7 | `7_empty_car_directional_sweep` | `drain` | 2 | **30.5875** | **30.5875** | **0.0000** | ✅ | 2 / 0 / 0 | 2 | ✅ |
| 8 | `8_horizon_truncate_unfinished` | `truncate` | 3 | **0.0** | **0.0** | **0.0000** | ✅ | **0 / 1 / 2** | **0** | ✅ |

**逐例语义说明（这些算例专门针对"最容易写错"的物理细节）**：

- **#1 `9.7 s` 解析验证**：乘客 0.0 s 在 5F 按铃（`wing`）；翼楼梯在 1F 空闲，行程 4 层 → `dt = 2.2 + 4×(3.0/1.6) = 9.7 s`；到站即上客、`BoardS − ArrS = 9.7 − 0.0 = 9.7 s`。两仿真器必须同时实现同一 `2.2 + d·(3.0/1.6)` 运动学与同一驻留公式 `dwell = 2.0 + max(2.0, 0.8·nAl + 1.0·nBd) + 2.5`，任何一个常量偏差都会立刻暴露在 `abs_diff` 上。
- **#4 `4_full_car_bypass_5f`**：9 名 10F→1F 乘客先占满 9/9 轿厢，5.0 s 时 5F 出现下行外呼；满载轿厢经过 5F **不得接客但必须计入过站**（`CLOnCarArrive` 中 `cars[6,ci] >= cap and fl ≠ prevF` 分支按区间扫描累加 `wt[10,wi]`）。PS13 与 Python 的均值、完成数（10）逐位一致。
- **#7 `7_empty_car_directional_sweep`（空梯先上 `10F` 再向下扫掠 `5F`）**：0.0 s 同时出现 `5F→1F` 与 `10F→1F` 两个 `wing` 下行呼；1F 空梯必须**先直达 10F**（`nxtF = 最高下行呼`）再下行扫掠，而不是"就近先去 5F"。两侧 `30.5875 s` 完全一致，证明方向性扫掠 FSM（`CLDispatch` 中 `dnAbove`/`dnBelow` 分支）被 PS13 原生逻辑精确复现。
- **#8 `8_horizon_truncate_unfinished`（`20 s` 截断未完成乘客守恒）**：行程为 `0.0 s 12F→1F`、`10.0 s 4F→1F`（middle）、`15.0 s 1F→7F`（wing）。窗口截断于 20 s 时，`Init` 只预约 `ArrS ≤ 20 s` 的行程、`CLFinalize(20)` 保留未完成乘客。终态 **`0 completed, 1 onboard, 2 waiting`**，且 `n_arrived = 0 + 1 + 2 = 3`，PS13 `conservation_ok = 1`，Python 侧四计数逐一相等。此例（`mean_wait_s = 0.0`，因为无人 boarding）验证的是**截断口径下的守恒不发生漏算**，是最容易被"只统计完成者"的实现搞错的地方。

**结论 T2**：8/8 例 `abs_diff_s = 0.0000 s`（容限 `0.001 s` 的 **0%**，即低于容限 3 个数量级），8/8 例四计数与守恒标志完全一致。**确定性语义层面，PS13 原生 SimTalk 模型与 Python DES 是同一台物理机器。**

---

## 4. 20 种子配对随机交叉验证（`seeds 1000..1019`，早高峰，`capacity=9`）

轨迹规模：20 个种子的早高峰行程共 **9,965 人次**（单种子 468–532 人次；`seed=1000` 为 499 人次），到达窗口 `4.74 s … 3229.91 s`，`drain` 策略、`Enable3D=0`、`ActiveMask=7`、`HorizonS=3300.0`。

### 4.1 汇总（`results/plant_simulation/ps13_experiments.json` → `paired_stochastic_20seeds`）

| 统计量 | `B1_ETA_I0`（现行基准，`I0`） | `B3_MPC_I2`（优化，`I2`） |
|---|---|---|
| PS13 20 种子均值 | **154.13 s** | **108.07 s** |
| Python DES 20 种子均值 | **154.13 s** | **108.07 s** |
| 配对均值差 `paired_mean_diff_s`（按两位小数保存序列） | **0.000 s** | **0.000 s** |
| 配对平均绝对差 `paired_abs_mean_diff_s` | **0.000 s** | **0.000 s** |
| 配对最大绝对差 `paired_max_abs_diff_s` | **0.000 s** | **0.000 s** |
| 单种子未舍入残差最大值（PS13 原始均值 vs Python 均值） | **0.005 s** | **0.005 s** |
| 配对 t 检验 `t`（仅描述性） | 0.0000 | 0.0000 |
| 配对 t 检验 `p`（仅描述性） | 1.0000 | 1.0000 |
| **TOST 等价边界 `tost_margin_s`** | **±1.0 s** | **±1.0 s** |
| **TOST `tost_p_value`**（α = 0.05） | **0.0** | **0.0** |
| **TOST 90% CI** | **[0.000, 0.000] s** | **[0.000, 0.000] s** |
| **`tost_equivalent`** | **true** | **true** |
| 5F 平均等待（PS13 = Python） | 173.57 s | **107.92 s** |
| 5F 满载过站均值（PS13 = Python） | 102.0 | **51.5** |
| 最差楼层均值（PS13 = Python） | 481.52 s | 328.13 s |
| `all_conservation_ok`（20/20） | **true** | **true** |
| `within_predeclared_equiv_margin`（T3：`±1.0 s`） | **true** | **true** |

> 口径说明：逐种子 `diff_s` 使用 PS13 `CLRunSummary` 未舍入均值与 Python 均值之差，因 PS13 汇总表浮点显示/舍入残差，最大绝对值为 **0.005 s**（两位小数展示 20/20 完全一致）；聚合配对统计与 TOST 在两位小数保存序列上计算，故差值为 `0.000 s`、90% CI 为 `[0,0]`。无论用哪种口径，最大残差 0.005 s 均远小于预冻结等价边界 1.0 s。

### 4.2 逐种子对照全表（完整披露，20/20 两策略一致）

| Seed | PS13 `B1` (s) | Python `B1` (s) | 原始残差 `B1` (s) | PS13 `B3` (s) | Python `B3` (s) | 原始残差 `B3` (s) | `B3` 5F 过站（PS13 = Python） |
|---|---|---|---|---|---|---|---|
| 1000 | 158.68 | 158.68 | −0.003 | 129.08 | 129.08 | +0.002 | 45 = 45 |
| 1001 | 121.13 | 121.13 | +0.002 | 79.69 | 79.69 | +0.004 | 19 = 19 |
| 1002 | 211.09 | 211.09 | −0.002 | 169.05 | 169.05 | −0.000 | 94 = 94 |
| 1003 | 152.10 | 152.10 | +0.004 | 109.72 | 109.72 | +0.002 | 37 = 37 |
| 1004 | 162.32 | 162.32 | −0.001 | 116.00 | 116.00 | −0.002 | 84 = 84 |
| 1005 | 136.16 | 136.16 | +0.001 | 98.45 | 98.45 | +0.000 | 22 = 22 |
| 1006 | 115.60 | 115.60 | −0.001 | 85.41 | 85.41 | +0.003 | 47 = 47 |
| 1007 | 147.89 | 147.89 | +0.001 | 96.82 | 96.82 | −0.004 | 74 = 74 |
| 1008 | 169.22 | 169.22 | −0.005 | 117.31 | 117.31 | −0.002 | 17 = 17 |
| 1009 | 155.00 | 155.00 | +0.004 | 102.12 | 102.12 | −0.004 | 89 = 89 |
| 1010 | 112.38 | 112.38 | +0.005 | 80.00 | 80.00 | +0.002 | 37 = 37 |
| 1011 | 197.24 | 197.24 | −0.002 | 128.93 | 128.93 | −0.002 | 112 = 112 |
| 1012 | 141.68 | 141.68 | +0.004 | 87.95 | 87.95 | −0.001 | 45 = 45 |
| 1013 | 185.58 | 185.58 | −0.000 | 123.25 | 123.25 | +0.000 | 49 = 49 |
| 1014 | 153.44 | 153.44 | −0.002 | 124.47 | 124.47 | +0.002 | 49 = 49 |
| 1015 | 125.38 | 125.38 | −0.002 | 86.29 | 86.29 | −0.004 | 12 = 12 |
| 1016 | 159.06 | 159.06 | +0.004 | 103.11 | 103.11 | +0.001 | 96 = 96 |
| 1017 | 119.85 | 119.85 | +0.000 | 94.18 | 94.18 | +0.003 | 32 = 32 |
| 1018 | 213.90 | 213.90 | −0.003 | 134.31 | 134.31 | −0.005 | 51 = 51 |
| 1019 | 144.96 | 144.96 | +0.004 | 95.19 | 95.19 | −0.003 | 19 = 19 |

### 4.3 一致性的修复来源与证据强度

- **根因修复**：旧 Python DES 只在触发事件的所属核心筒内派梯（`dispatch_core(core)`），而 SimTalk `CLDispatch` 在**每个**到达/到站/初始化事件上对**所有**核心筒统一重派（`CLOnArrival`、`CLOnCarArrive`、`Init` 均调用 `CLDispatch.execute`）。这一事件语义差异曾使 `B1_ETA_I0` 在对称平手处出现 ±10–51 s 分歧（旧报告解释为破平顺序）；现 `DormElevatorSimulator.dispatch_all(now_s)` 与 SimTalk 逐事件对齐，`tests/test_equivalence_and_audit.py::test_dispatch_runs_for_all_cores_on_every_event` 锁定该行为。
- **修复后证据**：两策略 × 20 种子，两位小数下 **20/20 全楼均值一致**，5F 平均等待与 5F 满载过站 **20/20 逐一相等**（`B3` 5F 过站合计 **1030 = 1030**），单种子未舍入残差最大 **0.005 s**。旧报告记录的 `B1_ETA_I0` `−3.056 s` 均值差、`max |Δ| = 51.12 s` 与 `p = 0.4325` 均不再存在，仅保留为修复前的历史问题说明。
- **TOST 判定**：对两位小数序列，配对差为 0、标准差为 0，90% CI `[0,0]` 完全落在 `[−1.0,+1.0]` 内，`tost_p_value = 0.0 < 0.05`，`tost_equivalent = true`；即统计上拒绝“均值差超出 ±1.0 s”。描述性配对 t 检验 `p = 1.0` 只说明没有证据反对相等，**不作为等价性判据**。

**工程定性**：`B1_ETA_I0` 与 `B3_MPC_I2` 在 20 种子配对随机测试上均通过 TOST 等价判定（边界 ±1.0 s）与守恒校验；两套实现现在在事件轨迹层面逐种子吻合。

---

## 5. 全尺度闭环校验：Plant Simulation 13 ↔ SCIP 6.2.1（`results/validation/ps13_scip_closed_loop.json`）

### 5.1 协议（全早高峰、全 3 梯 / 2 核心筒、固定 10 s 控制网格）

- **场景**：`morning_peak`，`capacity=9`，三梯全开（`wing` Car 0 + `middle` Car 1/2），`cutoff_policy="drain"`，`horizon_s=3300.0`，配对 CRN 种子 **`1000..1004`（5 个）**，共 **2,496 人次**（单种子 468–532 人次）。
- **控制网格**：`step_s = 10.0 s` 外部 COM 读—解—写；两个控制点之间的新到达/到站不触发外部重解，由 PS13 原生状态机按当前指派继续执行直到下一网格点。共 `control_grid_epochs = 1646`，其中 `decision_epochs_with_calls = 1183`。
- **求解器**：`solve_mip_exact(alpha=1.0, beta=1.0, gamma=0.05, max_calls_per_car=3, time_limit_s=0.25)`，窗口取最老 5 个 `middle` 外呼；`wing` 外呼直接指派 Car 0（单梯无选择）。等价于 `MIP-Rolling` 的 β=1.0 配置在 PS13 内的全尺度执行。
- **接口**：外部写入 `GroupController.CLMipAssign(Core, CarID, Floor, Dir)` 四列表（`Core ∈ {"wing","middle"}`，`CarID` 为 0-based）与空闲梯 `CLCars[13, ci]` 预置目标；`StrategyLibrary.Strat_MIP_External` 是**纯外部策略**：清空上一轮 `CLCallAges[5]` 后按 `(Core, Floor, Dir)` 覆盖 `AssignedCar := CarID + 1`，不再调用 B1 兜底、不再清零预置目标。
- **三路对照（同一行程）**：① PS13 原生 `B1_ETA_I0`；② PS13 ↔ SCIP 闭环；③ Python 事件驱动 `MIPRollingPolicy(beta=1.0, gamma=0.05, time_limit_s=0.25)`。

| 校验项 | 实测 | 判据 / 说明 | 结论 |
|---|---|---|---|
| 种子数 / 总人次 | 5 / **2,496** | 5 个配对 CRN 种子 | — |
| 控制网格周期 `control_grid_epochs` | **1,646** | 10 s 步进 | — |
| 有呼叫的决策周期 `decision_epochs_with_calls` | **1,183** | — | — |
| SCIP 求解次数 `scip_solves` | **1,022** | 每次有 `middle` 外呼且缓存未命中 | — |
| 最优解数 `scip_optimal_count` | **1,018** | `rate = 0.9961` | **1,018 / 1,022 最优（99.61%）** ✅ |
| 可行性校验通过 `feasibility_checks_passed` | **1,021 / 1,022** | `feasible and max_cons_violation == 0.0` | 99.90% ✅（1 次不可行转贪心兜底） |
| 贪心兜底次数 `fallback_count` | **3** | 含 1 次不可行 + 2 次空指派兜底 | ✅ 全流程完成 |
| 缓存命中 `cache_hits` | **0** | 固定网格下状态总有变化 | — |
| 平均 / P95 / 最大求解耗时 | **6.296 / 12.516 / 79.17 ms** | 预算 250 ms；均值约占 2.5% | ✅ |
| `PS13 B1_ETA_I0` 全楼平均等待 | **161.06 s** | 同 5 种子同轨迹对照 | — |
| `PS13 B1_ETA_I0` 5F 平均等待 / 最差楼层 / 5F 满载过站 | **177.35 s / 476.20 s / 119.4** | 5 种子均值 | — |
| **PS13 ↔ SCIP 闭环平均等待** | **93.16 s** | 相对 B1 **−67.90 s（−42.16%）** | ✅ |
| **PS13 ↔ SCIP 闭环 5F 平均等待** | **92.80 s** | 相对 B1 **−84.55 s（−47.67%）** | ✅ |
| **PS13 ↔ SCIP 闭环最差楼层** | **215.74 s** | 相对 B1 **−260.46 s（−54.70%）** | ✅ |
| **PS13 ↔ SCIP 闭环 5F 满载过站** | **42.2** | 相对 B1 **−77.2（−64.66%）** | ✅ |
| Python 事件驱动 `MIP-Rolling` 平均等待 | **93.54 s** | 同 5 种子同轨迹；与闭环差 **−0.38 s（−0.41%）** | 口径可解释 |
| Python 事件驱动 `MIP-Rolling` 5F / 最差 / 5F 过站 | **99.22 s / 225.29 s / 47.2** | 事件触发相对固定网格的差异见 §5.3 | — |
| 完成数 / 守恒（三路） | **2,496 / `all_conservation_ok = true`** | 5/5 种子完成率 1.0 | ✅ |
| 总墙钟耗时 `wall_time_s` | **359.79 s**（5 种子合计） | 含 PS13 与 Python 对照 | — |

### 5.2 逐种子闭环对照（完整披露）

| Seed | 人次 | PS13 `B1` (s) | PS13 ↔ SCIP (s) | 相对 `B1` | Python MIP (s) | SCIP 求解 / 最优 | 守恒 |
|---|---|---|---|---|---|---|---|
| 1000 | 499 | 158.68 | 105.12 | −33.75% | 97.59 | 197 / 197 | ✅ |
| 1001 | 468 | 121.13 | 71.21 | −41.21% | 63.99 | 221 / 220 | ✅ |
| 1002 | 532 | 211.09 | 118.25 | −43.98% | 130.63 | 204 / 203 | ✅ |
| 1003 | 503 | 152.10 | 84.61 | −44.38% | 80.24 | 203 / 201 | ✅ |
| 1004 | 494 | 162.32 | 86.59 | −46.65% | 95.25 | 197 / 197 | ✅ |

### 5.3 判读与边界披露

- **真实闭环而非离线回放**：每 10 s 从 PS13 读取 `CLCars`（三梯状态）、`CLCallAges`（双核心筒外呼）与 `CLWaiting`（在梯内选），调用 SCIP 求解后再写回 `CLMipAssign` 与预置列；全流程 5 种子累计 1,022 次求解、1,018 次最优、1,021 次可行性校验通过，3 次兜底后仍完成 2,496/2,496 人次且守恒全部成立。
- **闭环相对 Python 事件驱动基准的差异**：聚合均值 93.16 s vs 93.54 s（−0.41%），逐种子在 **−7.53 s 至 +12.38 s** 间（seed 1002 闭环更低 118.25 vs 130.63，seed 1000/1001/1003 略高），因为固定 10 s 网格冻结了网格间的重派，而 Python 在每个到达/到站事件重解；两者都显著优于同轨迹 `B1`（−33.75% 至 −46.65%）。
- **时限求解的非确定性披露**：SCIP 在 `time_limit_s=0.25` 下存在 4 次时限命中；求解路径与耗时受机器负载影响，可能产生小幅运行间差异（本项目一次早期单种子探针曾得 seed 1000 闭环 118.70 s，本次完整运行得 105.12 s）。因此不把限时 MIP 基准宣称为逐位可复现；本文所有数字均来自当前保存的完整运行 `ps13_scip_closed_loop.json`。
- **与旧版 30 人次脉冲的区别**：旧版仅覆盖中区双梯 30 人次、18 次求解；当前版本扩展到全早高峰三梯双核心筒、2,496 人次、1,022 次求解，并保留 `B1` 与 Python MIP 同轨迹对照。

---

## 6. 验证结论

- **数学精确解（限定范围）**：`MIP-Exact` 在 6 个覆盖多梯竞争、满载独占、双向混合、方向性扫掠、内选承诺与 ε-约束的用例上，与归属枚举逐位一致（`gap = 0.0`、`abs_obj_diff = 0.0`、`max_cons_violation = 0.0`）；独立性边界与代理等待审计见 `EXACT_OPTIMIZATION.md`、`SOLVER_VALIDATION.md` 与 `results/optimization/proxy_wait_audit.json`。
- **Plant Simulation 13 原生模型**：`baseline.spp`（`B1_ETA_I0`）与 `optimized.spp`（`B3_MPC_I2`）可独立打开运行；全部 SimTalk 1.0 方法通过离线 lint 并导出 10 份 `.simtalk`；原生 20 种子实验平均等待 `154.13 → 108.07 s`，5F `173.57 → 107.92 s`，5F 满载过站 `102.0 → 51.5`，最差楼层 `481.52 → 328.13 s`。
- **确定性一致性**：8/8 微算例 `abs_diff_s = 0.0000 s`（容限 `0.001 s`），四计数与守恒状态全部一致。
- **20 种子配对随机一致性**：`B1_ETA_I0` 与 `B3_MPC_I2` 的 PS13 与 Python 均值均为 `154.13 s` / `108.07 s`；两位小数逐种子一致，原始残差最大 `0.005 s`；TOST 边界 `±1.0 s`、α=0.05 下 `p = 0.0`、90% CI `[0,0]`、`tost_equivalent = true`；20/20 种子 5F 等待与 5F 过站逐一相等。
- **PS13 ↔ SCIP 全尺度闭环**：5 种子、2,496 人次、1,022 次求解、1,018 次最优（99.61%）、1,021/1,022 可行性通过；PS13 平均等待 `161.06 → 93.16 s`（**−42.16%**），5F `177.35 → 92.80 s`（−47.67%），最差楼层 `476.20 → 215.74 s`（−54.70%），5F 过站 `119.4 → 42.2`（−64.66%），守恒全部通过；Python 事件驱动同轨迹均值 `93.54 s`。

---

## 7. 复现与校验命令

```powershell
# 离线静态 lint + .simtalk 导出（无需 Plant Simulation）
python -B -X utf8 -m plant_simulation.build_campus_lift

# Plant Simulation 13：8 类确定性微算例对账 + 保存 baseline/optimized.spp + 3D 截图
python -B -X utf8 -m plant_simulation.build_campus_lift --execute --confirm-real-machine

# Plant Simulation 13：20 种子配对（TOST ±1.0 s）+ 负载/运力/故障扫描 + 5 种子全尺度 SCIP 闭环
python -B -X utf8 -m plant_simulation.run_ps13_experiments --execute --confirm-real-machine --seeds 20 --closed-loop-seeds 5

# 六用例 SCIP ↔ 归属枚举验证（§2）
python -B -X utf8 -m src.optimization.mip_exact

# 仓库回归测试（29 项，不依赖 PS13）
python -B -X utf8 -m pytest -q -p no:cacheprovider
```
