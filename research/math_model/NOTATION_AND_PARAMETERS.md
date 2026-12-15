# CampusLift 记号与参数全表（Notation & Parameters）

> **本文档是 `research/math_model/` 下全部公式的唯一记号真源**。所有参数值均由 `configs/parameters.json`、`data/processed/dorm_tidal_summary.json`、`data/processed/dorm_to_academic_walk.csv` 与 `results/**` 逐项核对，**不含任何估计值以外的臆造数字**。
>
> **数据溯源标签（严格互斥、逐项标注）**
>
> | 标签 | 含义 | 可否当实测值引用 |
> |---|---|---|
> | `PUB` | 公开可查：学校作息表、OSM 步行路网，以及登录教务系统导出的本科生排课原始表（3,866 行） | 是（注明来源与年份学期） |
> | `PROXY` | 代理量：`已选/容量` 为**人·课上界**，非宿舍实际出行人数 | 否（仅作相对波次权重） |
> | `EST` | 工程估计 / 待实测校准（铭牌、秒表、现场计数） | 否（须标注 EST） |
> | `SYN` | 仿真合成（DES 抽样的乘客实现） | 否（但为优化实验主要 KPI 来源） |
> | `OBS` | 现场定性观测（仅支持「单梯就近 ETA 派梯族」等定性事实） | 否（无量化日志） |

---

## 1. 集合与索引

| 记号 | 含义 | 取值 / 基数 |
|---|---|---|
| $\mathcal{F}$ | 楼层集 | $\{1,2,\dots,12\}$，$|\mathcal{F}|=12$；1 为地面层 |
| $\mathcal{F}_{HI}$ | 2–12 层（住宿楼层） | $\{2,\dots,12\}$，$N_{HI}=11$ |
| $\mathcal{E}$ | 轿厢集 | $\{0,1,2\}$：$e=0$ 为 `wing`，$e=1,2$ 为 `middle` |
| $\mathcal{E}_c$ | 核心筒 $c\in\{\texttt{wing},\texttt{middle}\}$ 内轿厢 | $|\mathcal{E}_{\text{wing}}|=1$，$|\mathcal{E}_{\text{middle}}|=2$ |
| $\mathcal{D}$ | 外呼/行驶方向 | $\{+1,-1\}$ |
| $\mathcal{H}$ | 外呼键集 | $H\subseteq \mathcal{F}\times\mathcal{D}$，$h=(f_h,d_h)$，$m=|H|$ |
| $\mathcal{P}$ | 乘客（行程 trip）集 | $p=(\text{origin},\text{dest},\text{core},a_p)$ |
| $\mathcal{T}$ / $\mathcal{S}$ / $\mathcal{O}$ / $\mathcal{A}$ | (PO-SMDP) 时域 / 状态 / 观测 / 动作空间 | 见 `MATHEMATICAL_MODEL.md` §M6 |
| $\Theta$ | 场景时间网格 | 逐分钟桶 $m\in\{0,\dots,K-1\}$ |
| $\Sigma$ | 种子集 | 主基准 20 seed $\{1000,\dots,1019\}$；Pareto 10 paired CRN seed $\{1000,\dots,1009\}$；离线参考 seed $\{2000,2001,2100,2101,2200,2201\}$ |

---

## 2. 参数表

### 2.1 建筑与构型（`configs/parameters.json`）

| 参数 | 符号 | 值 | 单位 | 溯源 |
|---|---|---|---|---|
| 原型建筑 | — | 西南交通大学犀浦校区鸿哲斋 2/3 栋（单栋基准） | — | `OBS` + `EST` |
| 层数 / 地面层 | $N_f$ / $f_0$ | 12 / 1 | 层 | `EST` |
| 翼部轿厢数 | $\|\mathcal{E}_{\text{wing}}\|$ | 1 | 部 | `OBS` |
| 中部轿厢数 | $\|\mathcal{E}_{\text{middle}}\|$ | 2 | 部 | `OBS` |
| 长走廊连通 | `corridor_connected` | `true` | — | `OBS` |
| 走廊步行时间 | $T_{\text{corr}}$ | 35.0 | s | `EST` |
| 翼部居民分担率 | $\pi_{\text{wing}}$ | 0.333 | — | `EST`（中部 $0.667=2\pi_{\text{wing}}$） |
| 现役派梯族 | — | `single_car_nearest_eta`（`B1_ETA`） | — | `OBS` |

### 2.2 电梯运动学（`kinematics.py` / `ElevatorConfig`，全部 `EST`，待铭牌与秒表实测校准）

| 参数 | 符号 | 值 | 单位 | 溯源 |
|---|---|---|---|---|
| 有效额定容量 | $C_e$ | **9** | pax | `EST`（敏感性网格 $\{8,9,10,12\}$） |
| 层高 | $h$ | 3.0 | m | `EST` |
| 巡航速度 | $v$ | 1.6 | m/s | `EST` |
| 加减速惩罚 | $\phi_{\text{ad}}$ | 2.2 | s | `EST` |
| 每层行驶时间 | $h/v$ | 1.875 | s/层 | 派生 |
| 开门时间 | $\tau_o$ | 2.0 | s | `EST` |
| 关门时间 | $\tau_c$ | 2.5 | s | `EST` |
| 上客速率 | $\tau_{\text{bd}}$ | 1.0 | s/pax | `EST` |
| 下客速率 | $\tau_{\text{al}}$ | 0.8 | s/pax | `EST` |
| 最小换乘时间 | $\tau_{\min}$ | 2.0 | s | `EST` |
| 单次停站最小占时 | $T_{\text{dwell}}^{\min}$ | $\tau_o+\tau_{\min}+\tau_c=$ **6.5** | s | 派生 |

$$T_{\text{move}}(\Delta f)=\begin{cases}0,&\Delta f=0\\ 2.2+1.875\,\Delta f,&\Delta f>0\end{cases}\ \text{[s]},\qquad T_{\text{dwell}}(n_{\text{al}},n_{\text{bd}})=2.0+\max(2.0,\;0.8n_{\text{al}}+1.0n_{\text{bd}})+2.5\ \text{[s]}.$$

### 2.3 需求先验（`configs/parameters.json` + `dorm_tidal_summary.json`）

| 参数 | 符号 | 值 | 单位 | 溯源 |
|---|---|---|---|---|
| 课表原始行数 | $n_{\text{rows}}$ | **3,866** | 行 | `PUB`（犀浦本科生排课聚合摘要 `data/processed/dorm_tidal_summary.json`；原始导出不入库） |
| 分析周次 | `week` | 6（周一至周五） | — | `PUB` |
| 官方作息 | `bell_schedule.json` | 13 节时刻 | — | `PUB`（jwc.swjtu.edu.cn） |
| 单栋住宿人数（上界） | $R$ | 720 | 人 | `EST` |
| 早高峰窗口 / 时长 | — / $K$ | 07:20–08:15 / **55** min（3300 s） | — | `EST` |
| 早高峰下行离宿率 | — | 0.65 | — | `EST` |
| 层间出行率 | $r_{\text{if}}$ | **0.03** | pax/min | `EST`（早高峰专属，摊到 110 个有序对） |
| 早高峰上行回宿率 | — | 0.04 | — | `EST` |
| 午餐窗口 / 时长 | — / $K$ | 11:20–14:15 / **175** min（10500 s） | — | `EST` |
| 午餐返回双波权重 | $(w_4,w_5)$ | (0.3856, 0.6144) | — | `PROXY`（`period_4/5` 下课人次，27,309 / 43,510） |
| 午餐步行延迟均值 / 标准差 | — | 8.0 / 2.5 | min | `PUB` / `EST` |
| 下午课出发调制 | $w_{\text{aft}}$ | 0.7493 | — | `EST`（`period_6_1400` = 58,857 `PROXY`） |
| 晚间窗口 / 时长 | — / $K$ | 17:20–20:00 / **160** min（9600 s） | — | `EST` |
| 晚间返回双波权重 | $(w_9,w_{10})$ | (0.0632, 0.9368) | — | `PROXY`（`period_9/10` 下课 2,432 / 36,078） |
| 晚间出发压缩比 | $w_{11}$ | 0.395 | — | `PROXY`（`period_11` 12,828 ÷ `period_1` 32,474） |
| 早高峰波 1 占比 | $w_1$ | 0.3273 | — | `PROXY`（`period_1` 32,474 ÷ 99,209） |
| 楼层人口权重 | — | `uniform_2_to_12`（$1/11$） | — | `EST` |

**步行前导时间（`PUB`，OSM 步道最短路，1.25 m/s，起点簇＝北区宿舍群 天佑 15/17 + 鸿哲 8–10）**

| 目标节点 | 步行时间 (min) | 标签 | 来源文件 |
|---|---|---|---|
| 教学楼/图书馆 6 节点**均值** | **10.76** | `PUB` | `data/processed/dorm_to_academic_walk.csv` |
| 西南交大犀浦 8 号教学楼（最短） | 6.53 | `PUB` | 同上 |
| 环境科学与工程实验教学中心 | 8.70 | `PUB` | 同上 |
| 土木工程实验教学中心 | 8.91 | `PUB` | 同上 |
| 西南交通大学犀浦校区图书馆 | 9.15 | `PUB` | 同上 |
| 电气馆 | 14.21 | `PUB` | 同上 |
| TEACH-CORE（1–4 号教学楼群聚合，最长） | 17.04 | `EST` | 同上 |
| 食堂 6 节点均值（**不用于上课波**） | 12.77（5.15–19.30） | `PUB` | `od_matrix.csv` |

> 上课出发/返回的需求波中心一律取 $\bar w_{\text{acad}} = \mathbf{10.76\ min}$；食堂均值 12.77 min 仅服务就餐场景，不得混用。

### 2.4 信息层级与优化器配置

| 参数 | 符号 | 值 | 溯源 |
|---|---|---|---|
| `I0` 观测 | — | `hall_calls + car_pos + car_dir + car_calls`（+ `available_at_s`, `assigned_hall_calls`, `call_ages_s`） | 代码定义 |
| `I1` 观测 | — | `I0 + car_load_pax` | 代码定义 |
| `I2` 观测 | — | `I1 + timetable_surge_forecast_5min` | 代码定义 |
| 隐藏队列 | $Q_{f,d}$ | **任何 tier 均不可见** | 不变式 |
| 预测窗口 | — | 5.0 min（1 min 步长前向积分） | 代码定义 |
| M4 权重（基准） | $(\alpha,\beta,\gamma)$ | $(1.0,\;0.5,\;0.05)$（`solve_mip_exact` 默认；优化验证 $\beta=0.5$） | 代码定义 |
| M4 未服务罚 | $M_{\text{un}}$ | 1000.0 | 代码定义 |
| M4 求解时限 / 验证 | — | 5.0 s（验证档） | 代码定义 |
| M5 权重（基准） | $(\alpha,\beta,\gamma)$ | $(1.0,\;0.8,\;0.05)$（`MIPRollingPolicy` 默认；Pareto/离线参考实例化时置 $\beta=0.0$ 或扫掠值） | 代码定义 |
| M5 单次求解时限 | — | **0.25 s**（250 ms 硬预算） | 代码定义 |
| M5 窗口 / 每梯上限 | $k_{\max}^{\text{win}}$ / `max_calls_per_car` | 7（实取 top-5 最老）/ **3** | 代码定义 |
| 老化分桶 / 延迟取整 | — | 10 s / 1 s | 代码定义 |
| Pareto 加权和网格 | $\beta$ | $\{0,\;0.25,\;0.5,\;1.0,\;2.0,\;4.0\}$，$\alpha=1,\gamma=0.05$，`time_limit_s=0.25 s`（250 ms） | 保存 `pareto_frontier.json`（实际使用 0.25 s 预算） |
| Pareto $\varepsilon$ 网格 | $\varepsilon$ | $\{45,\;60,\;80,\;110,\;150\}$ s，$\alpha=1,\beta=0,\gamma=0.05$ | 同上 |
| 公平性层组 | — | 低中区 $2\text{–}6$F、高区 $7\text{–}12$F；**焦点层 5F** | `configs/parameters.json` |

### 2.5 仿真协议

| 参数 | 值 |
|---|---|
| 配对 CRN 种子 | 20 个：1000…1019（`baseline_summary` / `sensitivity_ablation`）；10 个：1000…1009（`pareto_frontier`） |
| 时域 | 早高峰 3300 s；午餐 10500 s；晚间 9600 s |
| 截断口径 | `cutoff_policy = "drain"`（默认，排空至 $T_{\text{end}}+3600$ s）或 `"truncate"` |
| 容量敏感性网格 | $C_e\in\{8,9,10,12\}$ |
| 载荷敏感性网格 | $\kappa\in\{0.4,0.6,0.8,1.0,1.2\}$ |
| 故障压力 | `single_car_outage_middle_car2`（中部 2 号梯停用） |

---

## 3. 状态变量

| 符号 | 定义 | 定义域 | 代码字段 |
|---|---|---|---|
| $Q_{f,d}(t)$ | $(f,d)$ 处候梯队列（FIFO） | $\mathbb{Z}_{\ge0}$ | `waiting[(core,floor,dir)]` |
| $q(t)$ | 总队列长度 $\sum_{f,d}Q_{f,d}(t)$ | $\mathbb{Z}_{\ge0}$ | `q_total` |
| $L_e(t)$ | 轿厢 $e$ 载荷 | $\{0,\dots,C_e\}$ | `len(c.onboard)` / `load_pax` |
| $f_e(t),\,d_e(t)$ | 轿厢楼层 / 方向 | $\{1..12\}\times\{-1,0,+1\}$ | `floor`, `direction` |
| $t^{\text{avail}}_e(t)$ | 轿厢可用（门关/到达）时刻 | $\mathbb{R}_{\ge0}$ | `available_at_s` |
| $D_e(t)$ | 内选承诺目的层集 | $2^{\{1..12\}}$ | `car_calls()` |
| $A_e(t)$ | 已指派外呼集 | $2^{\mathcal{H}}$ | `assigned_hall_calls` |
| $\text{age}_h(t)$ | 外呼按压时长 $t - t^{\text{press}}_h$ | $\mathbb{R}_{\ge0}$ | `call_ages_s` |
| $B^{\text{bypass}}_{f,d}$ | 满载过站累计次数 | $\mathbb{Z}_{\ge0}$ | `Passenger.bypasses` |
| $\Phi(t)$ | M5 状态指纹（§M5.2） | 元组 | `_state_key(...)` |
| $W_{\max}$ | M4 最小最大等待辅助变量 | $\mathbb{R}_{\ge0}$ | `w_max`（SCIP var） |

---

## 4. 决策变量

| 符号 | 类型 | 含义 | 约束 |
|---|---|---|---|
| $z_{er}$ | $\{0,1\}$ | 轿厢 $e$ 选用方案 $r\in\mathcal{R}_e$ | $\sum_{r} z_{er}=1\ \forall e$ |
| $u_h$ | $\{0,1\}$ | 外呼 $h$ 未被覆盖（记罚） | $\sum_{e,r\ni h} z_{er} + u_h = 1$ |
| $W_{\max}$ | $\mathbb{R}_{\ge0}$ | $\max_h \overline{w}_h$ 的上界（线性化） | $W_{\max}\ge \sum_{e,r}(\text{age}_h + w_{er,h})z_{er} - M_{\text{un}}u_h$ |
| （C4） | — | $\varepsilon$-约束 | $W_{\max}\le\varepsilon$ 且 $u_h\equiv0$（全覆盖） |
| $a_t=(A_e)$ | 离散指派 | M5 在线动作 | $\bigcup_e A_e = H(t)$，$|A_e|\le3$，M2 FSM 单趟可达 |
| $\text{preposition}(e)\in\mathcal{F}\cup\{\varnothing\}$ | 离散 | 空梯预置目标层 | 仅 $d_e=0\wedge A_e=\varnothing\wedge D_e=\varnothing$ |

---

## 5. KPI 定义（全部输出字段逐一对应）

设已服务乘客集 $\mathcal{P}^{\text{srv}} = \{p: b_p \neq \text{None}\}$，$w_p = b_p - a_p$。

| KPI | 公式 | 物理含义 | 输出字段 | 溯源 |
|---|---|---|---|---|
| `mean_wait_s` | $\frac{1}{|\mathcal{P}^{\text{srv}}|}\sum_{p\in\mathcal{P}^{\text{srv}}} w_p$ | 平均候梯（**到上客为止**，不含乘梯） | `mean_wait_s` | `SYN` |
| `p95_wait_s` | $\mathrm{Quantile}_{0.95}\{w_p\}$ | 尾部体验（高峰拥堵探针） | `p95_wait_s` | `SYN` |
| `mean_wait_5f_s` | $\frac{1}{|\{p:\text{orig}=5\}|}\sum_{\text{orig}=5} w_p$ | **焦点层 5F** 平均候梯 | `mean_wait_5f_s` | `SYN` |
| `mean_wait_low_mid_2_6f_s` | $\{(p:\text{orig}\in[2,6])\}$ 均值 | 低中区（长走廊端 + 被满载跨过区） | 同名字段 | `SYN` |
| `mean_wait_high_7_12f_s` | $\{(p:\text{orig}\in[7,12])\}$ 均值 | 高区（下行扫掠先到层） | 同名字段 | `SYN` |
| `worst_floor_mean_wait_s` | $\max_{f\in\{2..12\}}\bar w_f$（$\bar w_f$：按 origin 分层的均值） | 最差楼层体验 | 同名字段 | `SYN` |
| `floor_wait_std_s` | $\mathrm{std}_{f\in\{2..12\}}\bar w_f$ | 楼层间公平性离散度 | 同名字段 | `SYN` |
| `fairness_gap_low_minus_high_s` | $\bar w_{\text{low-mid}} - \bar w_{\text{high}}$ | 层组差（负值＝高区更快） | 同名字段 | `SYN` |
| `full_car_bypasses_total` | $\sum_p \text{bypasses}_p$ | 满载过站总次数 | 同名字段 | `SYN` |
| `full_car_bypasses_low_mid` | 仅 $2\le\text{orig}\le6$ | 低中区被跨过次数 | 同名字段 | `SYN` |
| `full_car_bypasses_5f` | 仅 $\text{orig}=5$ | **5F 被跨过次数**（公平性核心探针） | 同名字段 | `SYN` |
| `total_stops` | $\sum_e \#\{\text{发生上下客的停站}\}$ | **机械行程代理**：停站总次数 | `total_stops` | `SYN` |
| `total_floors_traveled` | $\sum_e\sum_{\text{move}} |f_{\text{next}}-f_{\text{prev}}|$ | **机械行程代理**：累计层数 | `total_floors_traveled` | `SYN` |
| `total_move_time_s` | 行驶事件占时之和 | **机械行程代理**：纯行驶秒数 | 同名字段 | `SYN` |
| `completion_rate` | $|\mathcal{P}^{\text{srv}}|/|\mathcal{P}|$ | 完成率（必须 $=1.0$） | 同名字段 | `SYN` |
| `conservation_ok` | $N_{\text{arr}}=N_{\text{wait}}+N_{\text{onb}}+N_{\text{compl}}$ | 人数守恒校验 | 同名字段 | 校验 |
| `queue_wait_integral_s` | $\int_0^{T_{\text{final}}} q(t)\,dt$ | 队列长度积分（面积） | 同名字段 | 校验 |
| `sum_passenger_wait_s` | $\sum_p(b_p - a_p)$ | 逐乘客候梯和 | 同名字段 | 校验 |
| `queue_integral_abs_err_s` | $\left|J_{\text{wait}}-\sum_p w_p\right|$ | **精确积分恒等式误差，须 $=0.0$** | 同名字段 | 校验 |
| 目标分量 $J_{\text{wait}}$ | $\sum_h \omega_h \overline{w}_h$（M4/M5 内层） | 加权外呼等待 | — | 模型 |
| 目标分量 $J_{\text{fair}}$ | $W_{\max}=\max_h \overline{w}_h$ | 最小最大公平项 | `w_max_s` | 模型 |
| 目标分量 $J_{\text{travel}}$ | $\sum_e \text{travel\_cost}_e$ | 方案占时（行驶＋停站） | — | 模型 |

> ⚠ **`total_floors_traveled` 与 `total_stops` 是机械行程代理，不是电能消耗（kWh）**。
> 二者只用于刻画**相对机械动作量**（如「β 从 0 升至 4 使总行程由 1903.2 层升至 1937.6 层，代价 $+1.8\%$」）。本项目**不做** kWh 当量换算：缺少电机铭牌功率、待机/照明/空调基荷、再生制动效率、启停能耗曲线等校准参数（均属后续 `EST` 实测项）。任何「节能 X%」的陈述在本项目中**不可由这两个字段推出**。

---

## 6. 求解器与产物字段

| 字段 | 含义 | 单位 |
|---|---|---|
| `scip.primal_obj` / `dual_bound` / `gap` | SCIP 原目标 / 对偶界 / 相对间隙 | 目标单位（秒当量加权） |
| `scip.solve_time_s` | 单次求解墙钟耗时 | s（遥测另以 ms 报） |
| `scip.w_max_s` | 最优 $W_{\max}$ | s |
| `scip.n_routes_total` | 生成可行方案总数 $\sum_e|\mathcal{R}_e|$ | 条 |
| `scip.floors_traveled` / `stops_count` | 被选方案的机械代理合计 | 层 / 次 |
| `scip.max_cons_violation` | **独立**约束违反校验（覆盖/重复/$\varepsilon$/全覆盖） | ≥0，须 0.0 |
| `scip.decision_count` / `total_solves` | 决策时刻数 / SCIP 实际求解次数（含松弛重解） | 次 |
| `scip.optimal_count` / `timelimit_count` / `fallback_count` | 最优 / 时限 / 兜底 计数 | 次 |
| `scip.relaxation_count` | $\varepsilon$ 不可行→松弛重解计数 | 次 |
| `scip.eps_strict_feasible_rate` | $1-\text{relaxation}/\text{decision}$ | — |
| `scip.scip_optimal_rate` | $\text{optimal}/\text{decision}$ | — |
| `scip.scip_{mean,p95,max}_solve_ms` | 求解耗时统计 | ms |
| `scip.max_gap` / `mean_gap` | 间隙统计（时限命中时可 $>0$） | 相对量 |
| `brute_force.feasible_count` | 独立穷举的可行指派数 | 个 |
| `abs_obj_diff` / `gap_zero` | SCIP 与穷举目标绝对差 / 间隙为零标志 | — |
| `pareto_nondominated_A/B` | 加权和 / $\varepsilon$-约束 两法各自的非支配标志 | bool |

---

## 7. 记号使用规范

1. 外呼键统一写作 $h=(f,d)$，JSON 中序列化为 `"f,d"`（如 `"5,-1"`）；输出数组形式为 `[f, d]`。
2. 时间一律以「场景窗口起点」为 $t=0$（秒）；课表分钟桶以场景窗口起点为 $t=0$ 分钟（如早高峰 $t=40$ min 对应 08:00）。
3. 所有等待时间只统计**到上客为止**（`board_s - arrival_s`），不含乘梯时间与到站后步行时间；`alight_s` 仅用于守恒校验。
4. **绝不**把 `mean_wait_s` 与 $\bar w_{\text{acad}} = 10.76$ min 相加混称「总通勤时间」；两者口径不同（前者为电梯厅等待，后者为步行）。
5. 「高区/低中区」按**出发层**（origin）划分，与轿厢所在层无关。
