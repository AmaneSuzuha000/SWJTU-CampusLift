# 求解器验证与数值校验（Solver Validation）

> **对象**：CampusLift 全部 MIP 组件（M4 `MIP-Exact`、M5 `MIP-Rolling`、理想离线参考界）与仿真不变量（M2/M3）。
> **结果文件**：`results/optimization/mip_exact_validation.json`、`results/optimization/pareto_frontier.json`、`results/optimization/offline_reference.json`、`results/baseline/{baseline_summary,sensitivity_ablation}.json`。
> **复现命令**：`python -B -X utf8 -m pytest -q -p no:cacheprovider`；`python -m src.optimization.mip_exact`（重生成 6 用例日志）。

---

## 1. 验证协议（五项独立校验）

| # | 验证手段 | 独立性来源 | 判定标准 | 实测结果 |
|---|---|---|---|---|
| **检查 1** | **归属枚举 oracle** `solve_brute_force` | 不建 LP/MIP、不调用任何求解库；直接枚举 $\pi(h)\in\mathcal{E}\cup\{-1\}$ 并调**同一** `_evaluate_car_subset` 与同一目标式（验证集合划分 MILP 建模，不独立验证路由物理） | $\lvert\text{SCIP obj}-\text{BF obj}\rvert = 0$ | **6/6 用例 `abs_obj_diff = 0.0`** |
| **检查 2** | **独立约束违反校验**（求解后由 Python 重新核对覆盖唯一性/重复覆盖/$\varepsilon$ 越界/全覆盖） | 与 SCIP 模型完全分离的代码路径（`solve_mip_exact` 尾部，非硬编码） | `max_cons_violation == 0.0` | **6/6 用例 `0.000e+00`** |
| **检查 3** | **方向性扫掠物理探针**（用例 4） | 直接调用 `_evaluate_car_subset`，不经过任何优化器 | 空梯在 $f=1$ 面对下行呼时必须先达最高呼再向下扫掠 | $w_{10,-1}=19.075 < w_{5,-1}=37.15$，`earlier_honored=true` |
| **检查 4** | **内选承诺探针**（用例 5） | 同上直调 | 满载 9/9、$D=\{1\}$ 时必先抵 1F 清空轿厢方可折返 | `milestone_floor=1`、`first_served_floor=6`、$w_5=51.05>w_6=40.475$、`floors=18`、`stops=4` |
| **检查 5** | **$\varepsilon$-约束双侧一致性**（用例 6：可行 $\varepsilon=30$ s ＋ 不可行 $\varepsilon=5$ s） | SCIP 与独立穷举各自判定 | 可行侧目标一致；不可行侧双方均不可行 | 可行：`feasible_count=2`、obj $=48.49$；不可行：`agreed_infeasible=true`、`brute_force_feasible_count=0` |

> **检查 1 的独立性边界（审计修正）**：若 SCIP 模型有建模错误（漏约束、错线性化、大 M 取值不当），SCIP 会给出与归属枚举**不同**的目标值，因此检查 1 有效约束了 **MILP 建模/线性化/约束逻辑**。但 `solve_brute_force` 与 `solve_mip_exact` 共享 `_evaluate_car_subset`（且每子集仅生成一条规范方向性扫掠路线，不枚举任意服务排列），所以它**不独立验证路由物理评估器**；物理语义由检查 3/4 的解析探针、§3 守恒/积分不变量以及 Python DES ↔ Plant Simulation 13 交叉验证共同约束。代理目的层对 `wait_by_call` 的影响已由 `results/optimization/proxy_wait_audit.json` 定量披露（混合方向案例 30.525 s vs 实际 45.530 s）。

---

## 2. 六用例验证全表（取自 `results/optimization/mip_exact_validation.json`）

验证配置：$\alpha=1.0,\ \beta=0.5,\ \gamma=0.05,\ M_{\text{un}}=1000.0$，$C_e=9$，`solve_mip_exact` 求解时限 5.0 s，SCIP 6.2.1（`pyscipopt`）。

| # | 用例名 | 轿厢初始态 | 外呼 $H$ | 老化 | $\varepsilon$ |
|---|---|---|---|---|---|
| 1 | 两梯竞争 3 个下行外呼（含 5F 老化） | car1 (5F,↓,L=3,D={1})；car2 (12F,↓,L=0,D=∅) | (10,−1),(7,−1),(5,−1) | (5,−1): 25.0 s | — |
| 2 | 满载 9/9 轿厢不得再接新呼 | car1 (9F,↓,L=9,D={1})；car2 (2F,→0,L=0,D=∅) | (5,−1),(7,−1) | (5,−1): 15.0 s | — |
| 3 | 双向混合外呼（上行+下行，共 4 呼） | car1 (4F,↑,L=1,D={8})；car2 (12F,↓,L=0,D=∅) | (1,+1),(5,−1),(9,−1),(3,+1) | (5,−1): 30.0 s；(1,+1): 10.0 s | — |
| 4 | 1F 空梯面对 5F/10F 下行外呼 | car1 (1F,→0,L=0,D=∅)；car2 (12F,→0,L=0,D=∅) | (10,−1),(5,−1) | — | — |
| 5 | 内选承诺保护（满载回 1F 清空） | car1 (9F,↓,L=9,D={1})；car2 (12F,→0,L=0,D=∅) | (5,−1),(6,−1) | — | — |
| 6 | $\varepsilon$-约束 SCIP/穷举精确一致 | car1 (1F,→0,L=0,D=∅)；car2 (1F,→0,L=0,D=∅) | (12,−1),(5,−1) | — | **30.0 s**（探测 5.0 s） |

### 2.1 主验证表（SCIP vs 独立穷举）

| # | SCIP `primal_obj` | BF `primal_obj` | `dual_bound` | `gap` | `solve_ms` | `w_max_s` | `max_cons_violation` | `abs_obj_diff` | `gap_zero` | `n_routes_total` | `floors_traveled` | `stops_count` | BF `feasible_count` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **67.25625** | **67.25625** | 67.25625 | **0.0000** | 5.60 | 25.000 | 0.000e+00 | 0.0 | ✅ | 16 | 15 | 5 | 27 |
| 2 | **73.89375** | **73.89375** | 73.89375 | **0.0000** | 2.37 | 39.025 | 0.000e+00 | 0.0 | ✅ | 8 | 19 | 4 | 9 |
| 3 | **172.562500** | **172.562500** | 172.562500 | **0.0000** | 4.05 | 54.025 | 0.000e+00 | 0.0 | ✅ | 32 | 28 | 7 | 81 |
| 4 | **24.02125** | **24.02125** | 24.02125 | **0.0000** | 2.36 | 9.700 | 0.000e+00 | 0.0 | ✅ | 8 | 19 | 4 | 9 |
| 5 | **53.26875** | **53.26875** | 53.26875 | **0.0000** | 2.43 | 24.025 | 0.000e+00 | 0.0 | ✅ | 8 | 19 | 4 | 9 |
| 6 | **48.49000** | **48.49000** | 48.49000 | **0.0000** | 2.41 | 22.825 | 0.000e+00 | 0.0 | ✅ | 8 | 30 | 4 | 2 |

**汇总**：`gap == 0.0` → **6/6**；`abs_obj_diff == 0.0` → **6/6**；`max_cons_violation == 0.0` → **6/6**；`dual_bound == primal_obj`（精确闭合）→ **6/6**；求解耗时 **2.36–5.60 ms**。

### 2.2 最优指派（SCIP 与 BF 一致）

| # | car 1 指派 | car 2 指派 | `unserved` |
|---|---|---|---|
| 1 | `[(5,−1)]` | `[(10,−1),(7,−1)]`（SCIP 序）/ `[(10,−1),(7,−1)]`（BF 序 `[10,7]`） | `[]` |
| 2 | `[]`（满载，方案集为空） | `[(5,−1),(7,−1)]` | `[]` |
| 3 | `[(3,+1)]` | `[(1,+1),(5,−1),(9,−1)]` | `[]` |
| 4 | `[(5,−1)]` | `[(10,−1)]` | `[]` |
| 5 | `[]`（满载不可接） | `[(5,−1),(6,−1)]` | `[]` |
| 6 | `[(12,−1)]` | `[(5,−1)]` | `[]` |

⇒ 用例 2 与用例 5 证明**满载轿厢的方案集为空集**（不是“接了但不服务”），用例 1/3/4/6 证明**全覆盖**（`unserved=[]`）。

### 2.3 物理探针明细

**用例 4 — `sweep_probe`（方向性扫掠）**
```
car_id = 1 ;  subset = [(5,-1), (10,-1)]
wait_by_call = { "10,-1": 19.075 , "5,-1": 37.150 } ;  earlier_honored = true ;  feasible = true
```
解析核对：$1\to10$ 运行 $2.2+9\times1.875=19.075$ s ⇒ $w_{10}=19.075$；停站 $6.5$ s（上 1 人）⇒ $25.575$；$10\to5$ 运行 $2.2+5\times1.875=11.575$ s ⇒ $w_5=37.150$ ⇒ $w_{10}<w_5$ 成立。该**假设子集**的行程为 $1\to10\to5\to1=9+5+4=18$ 层；而 §2.1 保存的最优指派为 `car1←[(5,−1)]`（$1\to5\to1=4+4=8$ 层）＋`car2←[(10,−1)]`（$12\to10\to1=2+9=11$ 层），合计 $8+11=\mathbf{19}$ 层，与 `floors_traveled=19` 逐位吻合。若沿用旧实现（$\min\text{above}_{\downarrow}$ 截断），$w_5$ 会小于 $w_{10}$，`earlier_honored` 为 `false`——本探针即为该缺陷的回归锁。

**用例 5 — `commit_probe`（内选承诺）**
```
car_id = 1 ;  subset = [(5,-1), (6,-1)]
route_feasible = true ;  stops_count = 4 ;  floors_traveled = 18
wait_by_call = { "6,-1": 40.475 , "5,-1": 51.050 }
first_served_floor = 6 ;  milestone_floor = 1
```
解读（逐步可手算）：满载 9 人、内选 $\{1\}$。$9\to1$ 运行 $2.2+8\times1.875=17.2$ s，1F 一次性下 9 人（$|D|=1$），$T_{\text{dwell}}=2+\max(2,9\times0.8)+2.5=11.7$ s ⇒ $t=28.9$ **清零**；$1\to6$ 运行 $11.575$ s ⇒ $t=40.475=w_{6,-1}$，上 1 人、停站 $6.5$ s ⇒ $46.975$；$6\to5$ 运行 $4.075$ s ⇒ $t=51.050=w_{5,-1}$，上 1 人、停站 $6.5$ s ⇒ $57.55$；$5\to1$ 运行 $9.7$ s ⇒ $67.25$，下 2 人、停站 $6.5$ s ⇒ `travel_cost_s=73.75`。行程 $|1-9|+|6-1|+|5-6|+|1-5|=8+5+1+4=\mathbf{18}$ 层、停站 **4** 次（1F 下 9、6F 上 1、5F 上 1、1F 下 2），与 `floors_traveled=18`、`stops_count=4` 逐位吻合。核心结论：**$w_{6}=40.475 < w_{5}=51.050$（首达楼层 6），且必须先经 `milestone_floor=1` 完成清空**——「内选不可剥夺 + 单点清空」双语义同时成立。

**用例 6 — `eps_infeasible_probe`（$\varepsilon$ 不可行边界）**
```
max_w_cap = 5.0 ;  scip_status = "infeasible" ;  scip_feasible = false
brute_force_status = "infeasible" ;  brute_force_feasible_count = 0 ;  agreed_infeasible = true
```
解析核对：两部轿厢均位于 1F，外呼为 12F/5F 下行。任何指派的最早到达为 $T_{\text{move}}(1\to5)=9.7$ s（或 $1\to12=22.825$ s），且 $\text{age}=0$，故 $\min_\pi W_{\max}=9.7 > 5.0$ ⇒ 不可行。这与 `EXACT_OPTIMIZATION.md` §4.3 的不可行边界命题一致，且**双方（SCIP 与穷举）一致判定**，排除了「模型不可行但求解器误报」或反之的假阳性/假阴性。

**用例 6 的可行侧**（$\varepsilon=30$ s）：SCIP 与穷举同得 obj $48.49$、$w_{\max}=22.825$ s（$=T_{\text{move}}(1\to12)$），`feasible_count=2`（即两部轿厢互换指派的 2 种排列），`floors_traveled=30`（含往返代理行程），`stops=4`。⇒ **可行域被 $\varepsilon$ 精确收紧到 2 个点**，验证 $\varepsilon$ 约束真正生效（而非被 $u_h$ 架空）。

---

## 3. 自动化测试与不变量校验

### 3.1 单元测试（29/29 通过）

**复现命令与测试输出**：
```
> python -B -X utf8 -m pytest -q -p no:cacheprovider
.............................                                            [100%]
29 passed in 5.39s
```

| 文件 | 测试函数 | 覆盖的不变量 |
|---|---|---|
| `tests/test_elevator_sim.py` | `test_kinematics_zero_and_positive` | $T_{\text{move}}(f,f)=0$；$T_{\text{move}}>0$（$\Delta f>0$）；$T_{\text{dwell}}$ 线性与下界 6.5 s |
| | `test_empty_car_sweeps_highest_down_call_first` | **方向性扫掠不变式**（检查 3 的自动化版）：空梯先达 $\max\text{above}_{\downarrow}$ |
| | `test_capacity_conservation_and_5f_full_car_bypass` | $L_e\le C_e$；$N_{\text{arr}}=N_{\text{wait}}+N_{\text{onb}}+N_{\text{compl}}$；满载过站计数与 5F 探针 |
| | `test_queue_integral_identity_drain_and_truncate` | **积分恒等式 $\int q\,dt=\sum_p w_p$ 在 `drain` 与 `truncate` 双口径下均成立** |
| | `test_disabled_car_outage_never_dispatched` | `OUTAGE` 状态：故障梯永不被派、不出现在 `obs["cars"]` |
| | `test_information_tier_isolation` | **$\Omega_{\text{tier}}$ 严格投影**：`I0⊂I1⊂I2`，任何 tier 都不含隐藏队列人数与未来到达 |
| | `test_od_matrix_and_causal_forecast` | $\lambda_{ii}\equiv0$、$\lambda_{ij}\ge0$、$F_{\text{5min}}$ 严格因果（仅读先验与当前时刻） |
| | `test_baselines_serve_all_passengers` | 全部基线 `completion_rate=1.0` |
| `tests/test_mip_exact.py` | `test_mip_exact_matches_brute_force_six_cases` | **检查 1**：6/6 用例 SCIP 与归属枚举一致（`abs_obj_diff=0.0`、`gap=0.0`）+ `max_cons_violation=0.0` |
| | `test_evaluate_car_subset_full_cabin_empties_at_single_car_call` | **检查 4 的自动化版**：单内选目的地时一次性清空轿厢（`est_load→0`） |
| | `test_mip_exact_eps_constraint_infeasible_no_crash` | **检查 5 的自动化版**：过紧 $\varepsilon$ 干净返回 `infeasible` 而不抛异常 |
| | `test_mip_rolling_online_feasibility_and_conservation` | M5 在线：`completion_rate=1.0`、`conservation_ok=true`、`queue_integral_abs_err_s=0.0`、`relaxation/fallback` 遥测存在 |
| | `test_offline_reference_lower_bounds_online_policies` | 全知参考在测试实例上不劣于在线策略；`non_causal=true`、`fair_online_baseline=false`、`exhaustive=true` |
| `tests/test_equivalence_and_audit.py` | `test_paired_tost_equivalent_and_non_equivalent` | 预冻结 TOST 等价/非等价判定与 90% CI 行为 |
| | `test_new_owned_plant_simulation_process_can_coexist_with_user_gui` | 隔离 `DispatchEx` 可与已打开用户 GUI 共存，仍要求恰好 1 个新拥有进程 |
| | `test_dispatch_runs_for_all_cores_on_every_event` | Python 全局 `dispatch_all` 与 SimTalk `CLDispatch` 语义一致（每个事件触发所有核心筒重派） |
| | `test_mip_rolling_non_anticipative_and_state_key_sensitivity` | 未来字段不改变 MIP 动作；老化/可用时刻/内选承诺变化会改变状态指纹 |
| | `test_proxy_audit_quantifies_proxy_wait_mismatch` | 代理目的层会改变 `wait_by_call`（量化审计回归） |
| | `test_hall_call_assignment_is_reassignable_but_onboard_destination_is_not` | 厅门呼叫可重分配，但在梯内选目的地仍被保护且守恒成立 |

### 3.2 守恒与积分恒等式的全量校验

| 校验集合 | 运行数 | `conservation_all_ok` | `max_queue_integral_err_s` |
|---|---|---|---|
| 20 配对 CRN 种子 × 5 策略（`B0`/`B1_I0`/`B1_I1`/`B2`/`B3`）× 3 场景（早/午/晚） | 15 组汇总（每组 20 seed） | **全部 `true`** | **`0.0`** |
| Pareto 方法 A（$\beta$ 6 组，各 10 seed） | 6 组 | **全部 `true`** | **`0.0`** |
| Pareto 方法 B（$\varepsilon$ 5 组，各 10 seed） | 5 组 | **全部 `true`** | **`0.0`** |
| 基线同文件（`pareto_frontier.baselines` 3 策略） | 3 组 | **全部 `true`** | **`0.0`** |
| 容量网格 4 档 × 5 策略 + 载荷网格 5 档 × 5 策略 + 故障压力 2 × 5 策略 | 55 组 | `completion_rate = 1.0`（该 JSON 未持久化 `conservation_all_ok` 布尔字段） | **`0.0`** |

⇒ 人数守恒（M3.2）与时长积分（M3.3）两条独立恒等式在**全部已保存配置**上零误差。这是「无乘客被静默丢弃 / 无重复计数 / 无时间倒流」的机器可验证结果。

### 3.3 M5 在线可靠性的量化校验（`pareto_frontier.json`）

| 校验项 | 实测区间（6 组 $\beta$ / 5 组 $\varepsilon$） | 判据 |
|---|---|---|
| `completion_rate` | **1.0 / 1.0** | 必须恒为 1.0 |
| `scip_optimal_rate` | 0.9845–0.9989（方法 A）／0.9988–0.9993（方法 B） | ≥0.98 |
| `relaxation_count` | 0（方法 A）／2,998–5,679（方法 B） | 与 $\varepsilon$ 语义自洽 |
| `fallback_count` | 5–31（方法 A）／3–7（方法 B） | ≤0.5% 决策 |
| 均值 / P95 / 最大求解耗时 | 3.020–16.854 ms / 3.82–58.54 ms / 14.52–474.07 ms | 均值 ≪ 250 ms 时间上限 |
| `max_w_cap` 透传 | `null`（A）／45–150（B） | 与设定一致 |

### 3.4 理想离线全知参考的性质校验（`offline_reference.json`）

| 校验项 | 实测 |
|---|---|
| `benchmark_label` / `warning` | 含 `IDEAL OFFLINE OMNISCIENT REFERENCE ONLY — non-causal ... NOT a fair online baseline`；并声明不是经证明的严格数学下界 |
| `interpretation.certified_mathematical_lower_bound` | `false`（仅在固定乘客级运行规则下穷举分配 × 接客顺序）；可解析证明的宽松下界为 `naive_release_lower_bound` |
| 每实例 `non_causal` / `fair_online_baseline` / `exhaustive` | `true` / `false` / `true`（6/6） |
| 穷举规模与公式一致 | $n=6$: 1,957 / $n=7$: 13,700 / $n=8$: 109,601（$=\sum_k\binom nk k!$，逐位吻合） |
| 可解析平凡下界 $\le$ 全知参考 | 0.9725≤1.0367、0.0≤0.0、1.1971≤2.0614、0.2364≤0.2364、1.3406≤5.4506、0.6031≤1.3075（6/6） |
| 全知参考 $\le$ 全部在线策略（经验性） | 6/6 实例全部成立（非严格数学证明，仅固定规则参考；含 `MIP-Rolling` 81/81 次求解最优、`relaxation=0`） |
| $n>8$ 行为 | 显式抛 `ValueError`（拒绝给出伪精确参考） |

---

## 4. 结果汇总

| 校验维度 | 结论 |
|---|---|
| 精确性 | `MIP-Exact` 在 6 个用例上取得全局最优，`gap = 0.0000`，与归属枚举 `abs_obj_diff = 0.0`，`max_cons_violation = 0.0`；该精确性限定在“给定规范扫掠方案集上的集合划分 MILP”，代理模型差异见 `proxy_wait_audit.json`。 |
| 物理一致性 | 方向性扫掠（`earlier_honored=true`）与内选承诺（`milestone_floor=1`）由解析探针锁定，并与 `simulator.py` 及 SimTalk 实现逐事件一致。 |
| 在线可靠性 | `MIP-Rolling` 严格非预见（$\mathcal{F}_t$-可测），求解均值 3.02–16.85 ms，SCIP 最优率 98.45%–99.89%（全尺度）/ 100%（小规模 81/81），`completion_rate = 1.0`。 |
| 不变量 | 人数守恒（`conservation_all_ok = true`）与队列积分恒等式（`max_queue_integral_err_s = 0.0`）在全部配置上零误差；pytest 29/29 通过。 |
| 多目标 | 加权和法在 $\beta \in [0, 1.0]$ 前沿带较同种子基线 `B1_ETA_I0`（152.92 s）均值降低 39.9%–41.2%；`MIP-Rolling` β=1.0 均值 91.45 s、5F 101.73 s、最差层 242.13 s、`byp5F` 46.9、完成率 1.0、SCIP 最优率 99.58%；按（均值，最差楼层）两目标定义的非支配集：方法 A 为 β∈{0, 0.25, 0.5, 4.0}，方法 B 为 ε∈{80, 150} s；ε-约束严格可行率 0.2172–0.5893（松弛 2,998–5,679 次）。 |
| 边界声明 | 理想全知界标注 `non_causal` 且不作为在线基线；无虚构实测日志、无 kWh 换算、无 DCS 假设。 |

> **限制与后续工作**：① `EST` 运动学与容量参数需铭牌/秒表实测校准（A7/A8/A9），审计与最小现场校准协议见 `REALITY_CALIBRATION.md`；② 楼梯分流（L5）与走廊溢出（L4）未建模，5F 候梯可能被高估；③ 相对 $C_e=9$ 和 $R=720$ 的强敏感性（容量每 ±1 人约 ±16–38 s；载荷 ±20% 约 ±44–76 s）意味着绝对秒数必须绑定前提引用；④ 求解 max 耗时在 $\beta=2.0$ 达 345.39 ms、$\beta=4.0$ 达 474.07 ms，超过 250 ms 名义预算（SCIP 在节点边界检查时限），在线部署需硬中断或限制 $\beta \le 1$；⑤ 代理目的层与离线全知参考的非严格下界性质已分别在 `proxy_wait_audit.json` 与 `offline_reference.json` 量化披露。
