# M5 随机滚动时域优化（MIP-Rolling）

> **对应实现**：`src/optimization/mip_rolling.py`（`MIPRollingPolicy.decide / _state_key / _solve / stats`）。
> **输出文件**：`results/optimization/pareto_frontier.json`（10 配对 CRN 种子 1000–1009，早高峰 3300 s）、`results/optimization/offline_reference.json`（6 小规模实例）。
> **依赖**：内层子问题＝M4 `solve_mip_exact`（见 `EXACT_OPTIMIZATION.md`）；记号见 `NOTATION_AND_PARAMETERS.md`。

---

## 1. 滚动时域架构

### 1.1 事件触发（非固定采样）

`simulator.dispatch_core(core, now_s)` 在**两类事件**上被唤醒并要求决策：

$$\mathcal{E}_{\text{trigger}} = \{\texttt{ARRIVAL}\ \text{（新乘客到达，可能新激活外呼）}\} \;\cup\; \{\texttt{CAR\_READY}\ \text{（门关复位，轿厢可再派遣）}\}.$$

决策序列 $\{t_0 < t_1 < \cdots < t_N\}$ 由事件时刻内生决定，而非等间隔采样。物理依据：真实群控器不会在无事件时重算；且事件间隔 $\Delta_t = \min\{\Delta_{\text{next arrival}},\ T_{\text{move}}+T_{\text{dwell}}\}$ 恰是 PO-SMDP 的驻留时间（`MATHEMATICAL_MODEL.md` §M6.1）。

### 1.2 滑动窗口与规模控制

对激活外呼按**按压时长降序**取窗口：

$$H_{\text{win}}(t) = \operatorname{top}_{k}\big(\operatorname{sort}_{\downarrow \text{age}_h} H(t)\big),\qquad k = \min\!\big(5,\ \texttt{max\_calls\_window}=7\big) \equiv \mathbf{5},$$

$$\text{每梯最多承接}\quad \texttt{max\_calls\_per\_car}=3 \quad\Longrightarrow\quad |\mathcal{R}_e|\le \sum_{j=0}^{3}\binom{5}{j}=26,\quad \sum_e|\mathcal{R}_e|\le 52,\quad \text{变量数}\le 52+5+1=\mathbf{58}.$$

**为什么按老化排序取 top-5**：老化最久的外呼是 $W_{\max}$（最小最大公平项）的直接贡献者，也是 5F 焦点层被饿死的直接受害者（§5 实测 `byp5F` 从 119.4 降至 45.7）。用窗口把 $m$ 从「可能 20+ 同时激活」压到 5，是不损失公平性关注点的前提下把 MILP 锁在毫秒级的**唯一必要近似**；被截断的外呼不会丢失（它们在下一决策时刻仍以更长老化排到窗口前列）。

### 1.3 状态指纹缓存

$$\Phi(t)=\Big(\underbrace{H_{\text{win}}(t)}_{\text{有序窗口}},\;\underbrace{\big(e,\ f_e,\ d_e,\ L_e,\ \operatorname{sort}(D_e),\ \lfloor\max(0, t^{\text{avail}}_e-t)\rceil\big)_{e\in\mathcal{E}_c}}_{\text{轿厢部：位置/方向/载荷/内选承诺/可用延迟(1 s 取整)}},\;\underbrace{\big(\lfloor \text{age}_h/10\rfloor\big)_{h\in H_{\text{win}}}}_{\text{10 s 老化分桶}}\Big).$$

$$\Phi(t)=\Phi(t^-)\ \Rightarrow\ a_t \leftarrow a_{t^-}\ \text{（免解复用）};\qquad \Phi(t)\neq\Phi(t^-)\ \Rightarrow\ \text{重解}.$$

**三处精度修正的必要性**（旧指纹仅用 `(calls, car_id/floor/direction/load)`）：

| 缺失项 | 造成的后果 | 修复 |
|---|---|---|
| `available_at_s` 变化 | 前段行程耗时不同导致可用时刻变化时不重算，指派与真实可派时刻错位 | 以 `⌊available_delay⌉`（1 s 取整）入键 |
| 老化增长 | $W_{\max}$ 的权重结构与最老外呼排序变化时不重算，缓存陈旧 | `⌊age/10⌋` 10 s 分桶入键（老化每跨 10 s 必触发重解） |
| `car_calls`（内选承诺） | 承诺目的层集合变化被完全忽略，导致重算结果与将被保护的 $D_e$ 不符 | `tuple(sorted(car_calls))` 入键 |

⇒ 缓存不会掩盖任何**真实状态变化**，只复用真正等价的状态。

---

## 2. 非预见性证明（Non-Anticipativity）

**命题**：对任意决策时刻 $t$，动作 $a_t=\pi^{\text{roll}}(o_t^{I2})$ 关于 t 时刻信息流 $\mathcal{F}_t$ 可测；即 $a_t \in \sigma(o_t^{I2}) \subseteq \mathcal{F}_t$。

*证*：`MIPRollingPolicy.decide(obs)` 逐行只读取以下键：

1. `obs["cars"][e]` 的 `car_id / floor / direction / car_calls / load_pax / available_at_s`；
2. `obs["active_hall_calls"]`、`obs["now_s"]`、`obs["call_ages_s"]`；
3. `obs["forecast_5min"]`。

由 `simulator.build_obs(now_s, core)` 的定义，前两类键在 $t$ 时刻由**当前状态**（已发生事件累计）确定，是 $\mathcal{F}_t$-可测的；第三类 $F_{\text{5min}}(t)=\frac{1}{5}\sum_{k=0}^{4}\Lambda(t/60+k+\frac12)$ 是**先验课表率 $\Lambda$ 与 $t$ 的确定性函数**（`make_causal_forecast_fn`，不含任何观测样本）。状态指纹 $\Phi(t)$ 同理。`solve_mip_exact` 的输入为 `(car_inputs, window_calls, ages)` 三者皆为 $t$ 时刻量；路由评估 `_evaluate_car_subset` 只使用静态物理常数 $T_{\text{move}},T_{\text{dwell}}$。故 $a_t$ 是上述键的确定性函数 ⇒ $a_t\in\sigma(o_t^{I2})\subseteq\mathcal{F}_t$。∎

**三条被禁令读取的字段**：

| 潜在泄漏 | 状态 | 说明 |
|---|---|---|
| 未来到达时刻/目的层 | **不读** | 仅在 DES 内部推进到达事件；策略侧无接口 |
| 隐藏候梯队列人数 $Q_{f,d}(t)$ | **不读** | `build_obs` 对任何 tier 都不输出逐层人数，只输出「该 (f,d) 是否激活」二值 |
| 当日实时观测样本（用于“边测边调”） | **不读** | `forecast_5min` 是纯先验泛函 |

**边界说明（诚实披露）**：`call_ages_s` 在信息论上确实与队列长度**相关**（按了 3 分钟还在按 ⇒ 大概率人多）。但这是**当前已可观测**的信息（厅门呼梯计时即真实可读），不是隐藏状态泄漏；模型从不读取人数本身。此外，`I2` 层级的 `forecast_5min` 虽不携带未来实现，却携带「未来到达的期望强度」——这是 I2 层级定义所允许的信息（`configs/parameters.json` → `information_tiers.I2`），在对比中始终与 `B2/B3` 共享同一 tier，故对比公平。

---

## 3. 计算预算、SCIP 遥测与可行性三层防线

### 3.1 求解预算与实测遥测

| 配置（$\beta$ 加权和扫掠，10 paired CRN seed） | `decision_count`（缓存未命中求解数） | `optimal_count` | `timelimit_count` | `scip_optimal_rate` | 均值 (ms) | p95 (ms) | max (ms) | `max_gap` |
|---|---|---|---|---|---|---|---|---|
| $\beta=0.0$ | 5,179 | 5,175 | 4 | 0.9992 | **3.001** | 3.790 | 15.82 | 0.0 |
| $\beta=0.25$ | 5,231 | 5,217 | 14 | 0.9973 | 3.986 | 6.950 | 21.11 | 37218.88 |
| $\beta=0.5$ | 5,208 | 5,194 | 14 | 0.9973 | 4.822 | 8.330 | 24.13 | 7430.24 |
| $\beta=1.0$ | 5,179 | 5,157 | 22 | 0.9958 | 6.143 | 11.501 | 64.10 | 1710.46 |
| $\beta=2.0$ | 5,174 | 5,127 | 47 | 0.9909 | 11.334 | 33.813 | 234.46 | 21283.56 |
| $\beta=4.0$ | 5,176 | 5,101 | 75 | 0.9855 | **17.523** | 61.477 | 476.02 | 4978.28 |

（$\varepsilon$-约束扫掠的均值求解耗时 3.048–3.135 ms；小规模 6 实例的 81 次求解 81/81 最优，单实例均值 1.93–2.414 ms。）

- **预算达成**：默认硬预算 `time_limit_s = 0.25` s（250 ms）；实测**均值 3.0–17.5 ms**（占预算 1.2%–7.0%），p95 3.79–61.48 ms，均远低于预算。
- **最优率**：**98.55%（$\beta=4$）～99.92%（$\beta=0$）**；小规模 6 实例达 **100.0%**（81/81）。⇒ 可表述为「**98.6%–100.0% 的求解在时限内被 SCIP 证明全局最优**」。
- **时限超冲（诚实披露）**：`max` 列在 $\beta=2,4$ 时出现 234.46 / 476.02 ms，**超过 250 ms 名义预算**——SCIP 的时间上限在节点边界检查，无法在毫秒级硬切；该超冲仅影响个别节点，且被 §3.3 的兜底覆盖，不破坏完成率。Pareto 扫掠实际以更紧的 50 ms 预算运行，故 `max_gap` 在少数节点非零（如 37218.88），但 `mean_gap` 均 $\le 9.02$，`max_w_cap=null` 下不影响可行性。

### 3.2 $\varepsilon$-约束的软松弛机制

$$\pi_{\varepsilon}(o_t)=\begin{cases}\textsc{mip}\big(H_{\text{win}},\mathbf{c};\ u_h\equiv0,\ W_{\max}\le\varepsilon\big), & \text{若 SCIP 返回可行}\\[3pt] \textsc{mip}\big(H_{\text{win}},\mathbf{c};\ \text{无 }\varepsilon,\ \text{无全覆盖}\big),\ \texttt{relaxation\_count}\mathrel{+}=1, & \text{否则}\end{cases}$$

由 `EXACT_OPTIMIZATION.md` §4.3 的不可行边界命题：$\exists h:\text{age}_h>\varepsilon\Rightarrow$ 必不可行。高负载下老化外呼天然超 $\varepsilon$，故**严格 $\varepsilon$ 可行率极低**——实测 `eps_strict_feasible_rate`：$\varepsilon=45$ s → **0.2296**、60 → 0.3078、80 → 0.3980、110 → 0.4848、150 → 0.5961（对应 `relaxation_count` 3,969 / 3,558 / 3,127 / 2,671 / 2,085 次）。因此松弛不是例外而是**常态路径**，这正是必须设计它（而非直接放弃）的原因。

### 3.3 超时/无解兜底

若松弛后仍无 primal 解或指派全空（`fallback_count` 实测 1–12 次/扫掠），按代价函数贪心分派：

$$\operatorname{cost}(e,h)=1000\cdot\mathbf{1}\{L_e\ge C_e\} + 2\,|f_e - f_h| + \big(t^{\text{avail}}_e - t\big),$$

即「满载梯先排除 → 最近层 → 最早可用」。**三层防线（精确解 → $\varepsilon$ 松弛解 → 贪心兜底）⇒ 在线完成率恒为 `completion_rate = 1.0`**（全部 6 个 $\beta$ 配置 × 10 seed、全部 5 个 $\varepsilon$ 配置 × 10 seed、6 小规模实例均实测 1.0）。

### 3.4 空驶预置规则

仅当 $d_e=0 \wedge A_e=\varnothing \wedge D_e=\varnothing$ 时生效，由 `forecast_5min` 判别潮汐方向：

$$\text{preposition}(e)=\begin{cases} 11\ (e=\text{首梯})\ \text{或}\ 6\ (e=\text{次梯}), & \rho_{\downarrow}>1.3\rho_{\uparrow}\wedge\rho_{\downarrow}>0.5\quad(\text{下行潮汐})\\ 1, & \rho_{\uparrow}>1.3\rho_{\downarrow}\wedge\rho_{\uparrow}>0.5\quad(\text{上行潮汐})\\ \varnothing, & \text{否则}\end{cases}$$

早高峰（下行潮汐）实测效果：高区梯驻 **11F** 使其自 12/11 层向下扫掠覆盖高区，低区梯驻 **6F** 恰好**守 5F 焦点层**（避免 5F 为空梯自 1F 上行时被 $\max\text{above}_{\downarrow}$ 越过后长时间无梯可达）。单梯（故障）时驻 9F 折中。该规则不使用任何外呼信息（纯预测驱动），因此在零到达时也能生效。

### 3.5 `decide()` 执行流程

```
decide(obs):
  cars ← sort(obs.cars, key=car_id);  calls ← obs.active_hall_calls;  now ← obs.now_s
  ages ← obs.call_ages_s;  (ρ↓, ρ↑) ← obs.forecast_5min.{down_rate, up_rate}
  is_down_peak ← ρ↓ > 1.3ρ↑ and ρ↓ > 0.5 ;  is_up_peak ← ρ↑ > 1.3ρ↓ and ρ↑ > 0.5
  assign ← {e: []}
  if calls ≠ ∅:
      if |cars| = 1:  assign[唯一梯] ← 全部 calls          # 单梯无选择，跳过求解
      else:
          window ← top-5( sort_by_age_desc(calls) )
          key ← _state_key(window, cars, ages, now)
          if key = last_key:  assign ← last_assign          # 缓存命中
          else:  res ← _solve(car_inputs, window, ages)     # §3.2 松弛 + §3.3 兜底
                 assign ← res.assignments;  last_key ← key;  last_assign ← assign
  prep ← {}  # §3.4 预置（仅空且无指派且无内选）
  return {"assign": assign, "preposition": prep}
```

注意「单梯分支」：核心筒内只有 1 部可用轿厢时无选择权（所有外呼归它），直接跳过 MILP——这既是优化也是语义正确（避免窗口截断导致单梯漏接）。

---

## 4. 与启发式基线组的实测对照

### 4.1 表 A：同种子集直接可比（10 paired CRN seed 1000–1009，早高峰，`results/optimization/pareto_frontier.json`）

| 策略 | `mean_wait_s` | `p95_wait_s` | `mean_wait_5f_s` | 2–6F | 7–12F | `worst_floor` | `floor_std` | `byp_total` | `byp5F` | `total_stops` | `floors_traveled` | 完成率 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `B1_ETA_I0`（现行就近 ETA，I0） | **155.56** | 680.68 | 193.55 | 278.56 | 62.03 | 478.71 | 147.35 | 1017.5 | 119.4 | 389.3 | 1641.4 | 1.0 |
| `B1_ETA_I1`（+ 载荷可见，I1） | 141.45 | 634.64 | 164.73 | 254.26 | 54.93 | 434.08 | 135.52 | 827.5 | 85.2 | 389.5 | 1639.0 | 1.0 |
| `B3_MPC_I2`（公平 MPC，I2） | 110.37 | 503.23 | 112.67 | 179.21 | 58.70 | 346.48 | 95.36 | 583.3 | 52.8 | 398.3 | 1870.4 | 1.0 |
| **`MIP-Rolling` β=0.0** | **89.60** | 337.23 | 106.67 | **133.50** | 58.26 | 232.62 | 56.71 | 412.0 | 53.7 | 396.4 | 1894.4 | 1.0 |
| **`MIP-Rolling` β=0.25** | 91.26 | 339.50 | 102.47 | 136.50 | 58.87 | 241.49 | 59.12 | 425.9 | 48.4 | 396.2 | 1912.4 | 1.0 |
| **`MIP-Rolling` β=0.5** | 91.49 | 338.97 | 108.88 | 135.42 | 60.49 | 227.67 | 55.34 | 415.4 | 52.3 | 394.3 | 1913.0 | 1.0 |
| **`MIP-Rolling` β=1.0** | **91.06** | **332.83** | **100.65** | 135.52 | 59.29 | 230.15 | 56.80 | 403.9 | **45.7** | 393.9 | 1916.4 | 1.0 |
| **`MIP-Rolling` β=2.0** | 93.80 | 334.65 | 109.21 | 137.03 | 63.34 | 233.51 | 55.55 | 399.1 | 52.0 | 389.8 | 1927.6 | 1.0 |
| **`MIP-Rolling` β=4.0** | 95.12 | 338.13 | 114.28 | 139.35 | 64.17 | 231.25 | 54.92 | 391.8 | 52.8 | 387.6 | 1948.6 | 1.0 |

**逐项改善幅度（$\beta\in\{0,0.25,0.5,1\}$，MIP-Rolling 相对基线）**：

| 对比 | `mean_wait_s` 相对降幅 | 绝对降幅 |
|---|---|---|
| vs `B1_ETA_I0`（155.56 s） | **41.19% – 42.40%** | 64.07 – 65.96 s |
| vs `B1_ETA_I1`（141.45 s） | **35.34% – 36.65%** | 49.99 – 51.85 s |
| vs `B3_MPC_I2`（110.37 s） | **17.11% – 18.82%** | 18.88 – 20.77 s |

（例：$(155.56-89.60)/155.56 = 42.40\%$；$(110.37-91.06)/110.37 = 17.50\%$。）

**其他关键下降（$\beta=1.0$ 相对 `B1_ETA_I0`）**：`p95` 680.68→332.83（−51.1%）；`mean_wait_5f` 193.55→100.65（−48.0%）；`worst_floor` 478.71→230.15（−51.9%）；`floor_std` 147.35→56.80（−61.5%）；`byp_total` 1017.5→403.9（−60.3%）；`byp5F` 119.4→**45.7**（−61.7%）；`2–6F` 278.56→135.52（−51.4%）。**相对 `B3_MPC_I2`**：`5F` 112.67→100.65、`byp5F` 52.8→45.7、`worst` 346.48→230.15（−33.6%）、`std` 95.36→56.8（−40.4%）。

### 4.2 表 B：20 种子全基线组（`results/baseline/baseline_summary.json` → `morning_peak`）

| 策略 | `mean_wait_s` | `p95_wait_s` | `mean_wait_5f_s` | 2–6F | 7–12F | `worst_floor` | `floor_std` | `byp_total` | `byp5F` | `total_stops` | `floors_traveled` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `B0_Collective_I0`（集选） | 126.51 | 587.04 | 158.51 | 231.44 | 46.79 | 406.22 | 123.66 | 889.7 | 104.2 | 395.9 | 1738.5 |
| `B1_ETA_I0`（现行） | 157.19 | 688.26 | 180.53 | 282.21 | 64.19 | 490.28 | 148.46 | 1022.2 | 105.8 | 389.3 | 1635.2 |
| `B1_ETA_I1` | 137.73 | 626.59 | 156.65 | 249.15 | 54.03 | 428.12 | 131.16 | 797.6 | 79.3 | 391.8 | 1628.1 |
| `B2_Predictive_I2`（课表规则） | 130.02 | 595.78 | 130.70 | 223.94 | 59.96 | 427.73 | 127.81 | 655.2 | 54.5 | 392.8 | 2040.0 |
| `B3_MPC_I2`（公平 MPC） | **108.07** | **483.06** | **107.92** | **173.75** | 60.54 | **328.13** | **90.09** | **566.0** | **51.5** | 401.4 | 1867.2 |
| 参考：`MIP-Rolling` β=1.0（**10 seed**） | 91.06 | 332.83 | 100.65 | 135.52 | 59.29 | 230.15 | 56.80 | 403.9 | 45.7 | 393.9 | 1916.4 |

> ⚠ **跨表纪律（A23）**：表 B 为 20 seed（1000–1019），表 A / MIP-Rolling 行为 10 seed（1000–1009）。同一策略在两表的差异为 $155.56$ vs $157.19$（`B1_ETA_I0`，+1.0%）与 $110.37$ vs $108.07$（`B3_MPC_I2`，−2.1%），属种子集差异量级。**结论应基于表 A 的同种子直接对照**；表 B 仅用于展示全部基线族（含 `B0/B2`）的量级与排序：`B1_ETA_I0` > `B1_ETA_I1` > `B2` > `B0` > `B3` > `MIP-Rolling`。

### 4.3 为什么 MIP-Rolling 能把均值从 155.6 s 压到 89.6–91.5 s（机制归因）

| # | 机制 | 数学解释 | 观测指标 |
|---|---|---|---|
| **1** | **外呼级全局联合规划**（替代“就近 ETA”逐个匹配） | `B1_ETA` 的决策规则 $e^\star(h)=\arg\min_e \text{ETA}(e,h)$ 逐呼独立 → 多梯被同一最近呼**聚集**，低中区被系统性忽略。M4 是**联合组合优化**：在 (C1)(C2) 下一次性决定「每梯接哪 3 呼、按何顺序」，把「某梯顺路捎带」与「另一梯长扫掠」的耦合成本都计入 $\overline{w}_h$ 与 $tc_{er}$ | 低中区 `2–6F` 278.56→135.52（−51.4%）；高区基本不变 62.03→59.29 |
| **2** | **最小最大公平项 $\beta W_{\max}$** | 目标显式含 $\max_h \overline{w}_h$，等价于对「最老呼」施加单独惩罚，使求解器愿意牺牲一点均值换取尾部压平 | `worst_floor` 478.71→230.15；`floor_std` 147.35→56.80；`p95` 680.68→332.83 |
| **3** | **窗口按老化降序（top-5）** | 决策集本身就是 $W_{\max}$ 的活跃集，构造上保证 5F 长期未接的外呼**必然**进入模型而非被忽视 | `byp5F` 119.4→45.7（−61.7%） |
| **4** | **路线级精确等待（含方向性扫掠）** | `_evaluate_car_subset` 给出每个外呼的**可达等待**（含“1F 空梯须先达最高下行呼再扫掠”），求解器不会因低估低层下行等待而错误地把低层呼塞给 1F 空梯 | 用例 4 探针（$w_{10}=19.075 < w_5=37.15$）；每次求解的 `w_max_s` 均保存并可手算复核（用例 1 的 $W_{\max}=25.0$ s 与独立穷举一致） |
| **5** | **I2 潮汐预测驱动的空驶预置** | 空闲梯在早高峰驻 **11F / 6F**：11F 覆盖 12→7 高区，6F 守 5F；把「首次到达上行距离」从 1F 的 0–11 层压到 1–5 层 | `preposition` 仅影响空闲梯；`total_floors_traveled` +15.4%–16.8% 即为预置与扫掠的机械代价 |
| **6** | **内选承诺保护 + 容量硬约束** | 路线级评估保证$L_e\le C_e$ 且不弃内选，故 M4 的方案是**真实可执行**的（不是“账面覆盖”）；这直接压低 `full_car_bypasses` | `byp_total` 1017.5→403.9（−60.3%） |

### 4.4 代价与边界（不得隐藏的负面项）

1. **机械行程上升**：`total_floors_traveled` 1641.4 → 1894.4–1916.4（**+15.4%–16.8%**），`total_stops` 389.3 → 393.9–396.4（+1.2%–1.8%）。这是「扫掠 + 预置」买效率与公平的机械代价；**它是行程代理，不能换算为能耗**（见 `MODEL_ASSUMPTIONS.md` L6）。
2. **高区略慢**：`7–12F` 62.03 → 59.29–60.49（$\beta\le1$ 基本持平），但 $\beta=2/4$ 时升至 63.34/64.17（+2.1%/+3.5%）——过度强调 $W_{\max}$ 会开始侵蚀高区。
3. **求解时限超冲**：$\beta=2/4$ 时 `max` 达 234/476 ms（§3.1），在线部署需配硬中断或降低 $\beta$。
4. **小规模实例不占优**：6 个小规模（$n\le8$）实例上 MIP-Rolling 均值 14.37 s 略逊于 `B1_ETA_I0` 的 12.72 s（`offline_reference.json`）——优势只在持续高负载下显现（`EXACT_OPTIMIZATION.md` §5.4）。
5. **故障退化**：中部少 1 梯时与基线收敛（390.97 vs 396.47，`sensitivity_ablation.json`）——优化不能替代运力。

---

## 5. M5 小结（校验口径）

| 校验项 | 结论 | 出处字段 |
|---|---|---|
| 非预见性 | 严格 $\mathcal{F}_t$-可测；不读未来到达/隐藏队列 | §2 证明 + `test_information_tier_isolation` |
| 缓存正确性 | 状态指纹含 1 s 取整可用延迟、10 s 老化分桶、内选承诺 | `_state_key` |
| 预算 | 250 ms 硬预算；实测均值 **3.001–17.523 ms**（占 1.2%–7.0%） | `scip_mean_solve_ms` |
| 最优率 | **98.55%–99.92%**（全尺度）；**100.0%**（小规模 81/81） | `scip_optimal_rate` |
| 可行性 | 松弛 + 兜底三层防线 ⇒ `completion_rate = 1.0` 恒成立 | `relaxation_count`, `fallback_count` |
| 守恒校验 | 全部配置 `conservation_all_ok = true`、`max_queue_integral_err_s = 0.0` | `pareto_frontier.json` |
| 核心收益 | 均值 **89.6–91.5 s**（较现行 155.56 s 降 **41.2%–42.4%**；较 `B3_MPC_I2` 110.37 s 降 **17.1%–18.8%**） | 表 A |
| 公平性收益 | `byp5F` 119.4→45.7（−61.7%）；`worst_floor` 478.71→230.15（−51.9%） | 表 A |
