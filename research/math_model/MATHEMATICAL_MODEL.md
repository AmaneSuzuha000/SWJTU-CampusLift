# CampusLift 统一数学模型（M1–M6）

> **对象**：西南交通大学犀浦校区 **鸿哲斋 2/3 栋**（单栋基准，12 层，1 层为地面层）。
> **物理构型**：长走廊连通的 `1+2` 双核心筒 —— 翼部核心筒 1 部轿厢（`wing`，`car_id=0`）＋中部核心筒 2 部轿厢（`middle`，`car_id=1,2`）；有效额定容量 $C_e = 9$ 人。
> **数据溯源**：课表 `PUB`（3,866 行 `yhxt` 本科生排课）× 官方作息 `PUB` × OSM 步行网络 `PUB` × 现场定性观测 `OBS`；客流实现 `SYN`。凡 `EST/PROXY/SYN` 标记字段均不得当作实测值引用。
> **本文档定位**：CampusLift 的形式化数学模型规范，供 `EXACT_OPTIMIZATION.md`、`ROLLING_OPTIMIZATION.md`、`MULTIOBJECTIVE_ANALYSIS.md`、`SOLVER_VALIDATION.md` 四份深入文档共同引用。

---

## 0. 六层模型总览与耦合关系

| 层 | 名称 | 数学对象 | 时间尺度 | 代码实现 |
|---|---|---|---|---|
| **M1** | 时变随机 OD 需求模型 | 非齐次泊松过程强度矩阵 $\Lambda(t)\in\mathbb{R}^{12\times12}_{+}$ | 分钟级（先验） | `src/demand_forecast/dorm_tidal_demand.py` |
| **M2** | 电梯有限状态机与事件转移 | 状态集 $\mathcal{S}_{\text{car}}$ ＋转移时间映射 | 事件级（秒） | `src/elevator_sim/kinematics.py` + `simulator.py` |
| **M3** | 多层排队网络与客流守恒 | 队列轨迹 $Q_{f,d}(t)$、轿厢载荷 $L_e(t)$ | 事件级（秒） | `src/elevator_sim/simulator.py` |
| **M4** | 混合整数方案选择模型 | MILP：$\{z_{er}\},\{u_h\},W_{\max}$ | 决策时刻 | `src/optimization/mip_exact.py` |
| **M5** | 随机滚动时域优化 | 非预见策略 $\pi^{\text{roll}}(o_t^{I2})$ | 事件触发 | `src/optimization/mip_rolling.py` |
| **M6** | 部分可观测半马尔可夫决策过程 | PO-SMDP $\langle\mathcal{S},\Omega,\mathcal{A},\mathcal{T},\mathcal{R}\rangle$ | 半马尔可夫 | DRL 理论底座（本文档定义） |

**耦合链**：$\text{M1}\xrightarrow{\text{抽样 }N_{ij}(t)}\text{需求实现}\xrightarrow{\text{M2/M3 物理}}\text{状态轨迹 }\mathcal{T}\xrightarrow{\text{观测投影 }\Omega_{\text{tier}}}\text{M4 内层精确子问题}\xrightarrow{\text{M5 外壳}}\text{调度动作}\xrightarrow{\text{M6}}\text{DRL 强化学习空间}$。

六层严格分层：**M1 生成、M2/M3 演化、M4 求解单步最优、M5 保证在线可行、M6 给出可学习泛化界**。任何一层不得越权读取下一层的隐藏信息（见 §M5 非预见性）。

---

## M1 — 时变随机 OD 需求模型

### M1.1 非齐次泊松到达

将单栋宿舍电梯厅的到达流建模为**非齐次泊松过程**（NHPP），强度为逐时变 $12\times12$ 起讫（OD）率矩阵：

$$\Lambda(t) = \left[\lambda_{ij}(t)\right]_{12\times 12},\qquad \lambda_{ii}(t)\equiv 0,\quad \lambda_{ij}(t)\ge 0,\quad i,j\in\{1,\dots,12\}.$$

在分钟桶 $m\in\{0,\dots,K-1\}$ 上，各 OD 对独立计数：

$$N_{ij}^{(m)} \sim \mathrm{Poisson}\!\left(\int_{60m}^{60(m+1)}\lambda_{ij}(t)\,dt\right) \approx \mathrm{Poisson}\!\left(\lambda_{ij}(m+\tfrac12)\cdot 60\right),$$

到达时刻在该分钟内均匀抖动：$t_{ij}^{(m)} = 60m + U(0,60)$。对角线为 $0$ 意味着「同层不算一次电梯出行」，有效 OD 对数为 $12\cdot 11 = 132$。核心筒归属为独立 Bernoulli 分裂：

$$\mathbb{P}(\text{core}=\texttt{wing}) = \pi_{\text{wing}} = 0.333,\qquad \mathbb{P}(\text{core}=\texttt{middle}) = 0.667 = 2\pi_{\text{wing}} \;\;(\text{EST}).$$

### M1.2 需求分量分解

$\Lambda(t)$ 由若干方向分量叠加，每一分量 $c$ 由「总量 $n_c$、逐分钟密度 $f_c(t)$、方向 $d_c\in\{-1,+1\}$」决定：

$$\rho_c(t) = \kappa \cdot n_c \cdot f_c(t), \qquad \Lambda(t) = \sum_{c}\rho_c(t)\,P_c + \mathbf{1}_{\text{morning}}(t)\cdot\frac{r_{\text{if}}}{N_{HI}(N_{HI}-1)}\,\mathbf{1}\{i\neq j,\;i,j\ge 2\},$$

其中 $\kappa$ 为压力测试乘子（`load_scale`，基准 $\kappa=1$），$N_{HI}=11$（2–12 层），$P_c$ 为均匀分配矩阵：下行分量 $\lambda_{i,1} \mathrel{+}= \rho_c/N_{HI},\; i\in\{2,\dots,12\}$；上行分量 $\lambda_{1,j} \mathrel{+}= \rho_c/N_{HI},\; j\in\{2,\dots,12\}$；层间率 $r_{\text{if}} = 0.03\ \text{pax/min}$（EST）均匀摊到 $11\times10=110$ 个有序楼层对。

单峰密度采用「高斯主峰＋均匀底噪」的分段常值曲线（$\sum_m f_c(m)=1$）：

$$g_c(m) = \exp\!\left[-\frac{1}{2}\left(\frac{m+\tfrac12 - t_c}{\sigma_c}\right)^2\right],\quad f_c^{(G)} = \frac{g_c}{\sum_{l}g_c(l)},\quad f_c = (1-\phi_c)\,f_c^{(G)} + \frac{\phi_c}{K}.$$

### M1.3 三场景参数（全部取自 `dorm_tidal_summary.json` 与 `configs/parameters.json`）

**课表潮汐锚点（`PUB`，第 6 周周一至周五，$n_{\text{rows}}=3866$，`PROXY`＝人·课上界）**：

| 锚点 | 内容 | 值 |
|---|---|---|
| 早 1 节 08:00 开课 | `period_1_0800_enrolled` | 32,474 |
| 早 3 节 09:50 开课 | `period_3_0950_enrolled` | 66,735 |
| 早高峰波 1 权重 | $w_1 = p_1/(p_1+p_3)$ | 0.3273 |
| 午 4 节 11:25 下课 | `period_4_1125_enrolled` | 27,309 |
| 午 5 节 12:15 下课 | `period_5_1215_enrolled` | 43,510 |
| 午餐返回双波权重 | $(w_4, w_5)$ | (0.3856, 0.6144) |
| 下午 6 节 14:00 开课 | `period_6_1400_enrolled` | 58,857 |
| 下午课出发调制 | $w_{\text{aft}}$ | 0.7493 |
| 晚 9/10 节 17:25 / 18:15 下课 | `period_9/10_end` | 2,432 / 36,078 |
| 晚间返回双波权重 | $(w_9, w_{10})$ | (0.0632, 0.9368) |
| 晚 11 节 19:30 开课 | `period_11_1930_start` | 12,828 |
| 晚间出发压缩比 | $w_{11} = p_{11}/p_1$ | 0.395 |

**步行前导时间（`PUB`，OSM 路网 1.25 m/s 最短路，起点簇＝北区宿舍群）**：教学楼/图书馆 6 节点，均值 $\bar w_{\text{acad}} = \mathbf{10.76\ min}$，范围 $[6.53,\,17.04]$ min（8 号教学楼 6.53 最短、TEACH-CORE 聚合点 17.04 最长；图书馆 9.15、土木 8.91、环境 8.70、电气馆 14.21）。**上课/下课波次中心一律用教学楼均值 10.76 min，而非食堂均值 12.77 min。**

**三场景需求分量**（$R=720$ 人≈单栋住宿人数 EST；窗口长度 $K$ 分钟）：

| 场景 | 窗口 / $K$ | 分量 | 总量 $n_c$ | 中心 $t_c$ (min) | $\sigma_c$ | 底噪 $\phi_c$ |
|---|---|---|---|---|---|---|
| `morning_peak` | 07:20–08:15 / 55 | 下行（各层→1F） | $R\cdot 0.65 = 468$ | $\max(10,\;40-\bar w_{\text{acad}}-5)=\mathbf{24.24}$ | 6.5 | 0.15 |
| | | 上行（1F→各层） | $R\cdot 0.04 = 28.8$ | 全程均匀 $1/55$ | — | — |
| `lunch_peak` | 11:20–14:15 / 175 | 上行返回（1F→层） | $R\cdot 0.62 = 446.4$ | $w_4\,\mathcal{N}(5+\bar w_{\text{acad}}+14;\;7.0) + w_5\,\mathcal{N}(55+\bar w_{\text{acad}}+14;\;8.0)$，即 29.76 / 79.76，再 $0.90$ 主波$+0.10$ 均匀 | 7.0 / 8.0 | 0.10 |
| | | 下行（层→1F，下午课） | $R\cdot0.65\cdot w_{\text{aft}} = 350.67$ | $160-\bar w_{\text{acad}}-5=\mathbf{144.24}$ | 6.5 | 0.12 |
| `evening_peak` | 17:20–20:00 / 160 | 上行返回 | $R\cdot0.50 = 360$ | $w_9\,\mathcal{N}(29.76;\,8.0)+w_{10}\,\mathcal{N}(79.76;\,8.0)$，再 $0.88+0.12$ 均匀 | 8.0 | 0.12 |
| | | 下行（晚间课） | $R\cdot0.65\cdot\min(0.8,0.395)=184.86$ | $130-\bar w_{\text{acad}}-5=\mathbf{114.24}$ | 7.0 | 0.15 |

场景时长：早高峰 $3300$ s、午餐 $10500$ s、晚间 $9600$ s。**物理含义**：$t_c = t_{\text{开课}} - \bar w_{\text{acad}} - \Delta_{\text{buf}}$ 表示「走到教室需 10.76 min，再留 5 min 缓冲」，故早高峰下行需求的实测峰值落在 07:44 前后而非 07:20；午餐/晚间返回波在 $t_{\text{下课}}+\bar w_{\text{acad}}+\Delta_{\text{meal}}$ 处出现（$\Delta_{\text{meal}}=14$ min 为就餐/回程缓冲，EST），从而把「课表潮汐」严格耦合到电梯厅到达曲线，而非把课表人数直接当客流。

### M1.4 I2 因果预测算子

$$F_{\text{5min}}(t) = \frac{1}{5}\sum_{k=0}^{4}\left(\sum_{i\ge2}\lambda_{i,1}(t_k),\;\sum_{j\ge2}\lambda_{1,j}(t_k),\;\sum_{i,j\ge2}\lambda_{ij}(t_k)\right),\qquad t_k = \frac{t}{60}+k+\tfrac12,$$

即对**同一先验** $\Lambda(\cdot)$ 做前向 5 分钟积分，输出 `down_rate / up_rate / interfloor_rate`（pax/min）。该算子**严格因果**：只读先验与当前时刻 $t$，不含任何当期观测、隐藏队列或未来实现；它同时被 `MIP-Rolling` 的空驶预置与 `B2/B3` 启发式共用，保证「预测-实现」口径零漂移。

---

## M2 — 电梯有限状态机（FSM）与事件转移模型

### M2.1 单轿厢运动学核（`kinematics.py`）

点对点运行时间与单次停站耗时（全部 `EST`，待后续铭牌/秒表校准）：

$$T_{\text{move}}(\Delta f) = \begin{cases}0, & \Delta f = 0\\[2pt] \phi_{\text{ad}} + \Delta f\cdot\dfrac{h}{v}, & \Delta f>0\end{cases} = \begin{cases}0,&\Delta f=0\\[2pt] 2.2 + 1.875\,\Delta f,&\Delta f>0\end{cases}\ \text{[s]},$$

其中 $\phi_{\text{ad}}=2.2$ s 为加减速惩罚，$h=3.0$ m 层高，$v=1.6$ m/s 巡航速度 $\Rightarrow$ 每层 $1.875$ s。

$$T_{\text{dwell}}(n_{\text{al}}, n_{\text{bd}}) = \tau_o + \max\!\left(\tau_{\min},\; n_{\text{al}}\tau_{\text{al}} + n_{\text{bd}}\tau_{\text{bd}}\right) + \tau_c = 2.0 + \max\!\left(2.0,\; 0.8\,n_{\text{al}} + 1.0\,n_{\text{bd}}\right) + 2.5\ \text{[s]}.$$

$n_{\text{al}}+n_{\text{bd}}>0$ 时最小停站为 $2.0+2.0+2.5=\mathbf{6.5\ s}$；若该层无人上下则 $T_{\text{dwell}}=0$（不记停站，不累计 `total_stops`）。

### M2.2 状态集与转移条件

离散事件语义下，门开/上客/门关三相位被**聚合**为一次不可分割的 $T_{\text{dwell}}$ 占时（等价于零门保持时间的压缩 FSM），对外仍保留七个逻辑状态：

| # | 逻辑状态 | 进入条件 | 退出事件 | 占时 | `simulator.py` 对应 |
|---|---|---|---|---|---|
| 1 | `IDLE` | $\text{onboard}=\varnothing \wedge \text{car\_calls}=\varnothing \wedge$ 无可用外呼 | `ARRIVAL` 触发 `dispatch_core` | 0 | `next_stop_for_car` 返回 `None` 且 `preposition_target=None` |
| 2 | `MOVING_UP` | 选定 $f'>f$ | `CAR_ARRIVE` | $T_{\text{move}}(\Delta f)$ | `schedule_car_if_ready`（$nxt>f$） |
| 3 | `MOVING_DOWN` | 选定 $f'<f$ | `CAR_ARRIVE` | $T_{\text{move}}(\Delta f)$ | `schedule_car_if_ready`（$nxt<f$） |
| 4 | `DOOR_OPENING` | 到达即服务楼层 | 立即转入 5 | $\tau_o=2.0$（含于 dwell） | `dwell_time_s` 首项 |
| 5 | `BOARDING_ALIGHTING` | $n_{\text{al}}+n_{\text{bd}}>0$ | 转入 6 | $\max(\tau_{\min},0.8n_{\text{al}}+1.0n_{\text{bd}})$ | `CAR_ARRIVE` 分支 1（下客）/3（上客） |
| 6 | `DOOR_CLOSING` | 上下客完成 | 发 `CAR_READY` | $\tau_c=2.5$（含于 dwell） | `c.available_at_s = now + dwell` |
| 7 | `OUTAGE` | $c\in\texttt{disabled\_cars}$ | 故障解除（本仿真内不解除） | ∞ | 恒停 1F、不进 `obs["cars"]`、`CAR_ARRIVE` 直接 `continue` |

同一层「到达即服务」用 $t_{\text{avail}} \mathrel{+}= 10^{-6}$ 的 ε 推进保证事件堆严格单调（`schedule_car_if_ready` 中 $nxt=f$ 分支）。

### M2.3 方向性扫掠不变式

设空轿厢位于 $f$、当前方向 $d$，指派外呼集 $H_e = H_e^{\uparrow}\cup H_e^{\downarrow}$（$H_e^{\uparrow}$ 上行、$H_e^{\downarrow}$ 下行），定义

$$\text{above}_{\uparrow} = \{f'\in H_e^{\uparrow}: f'>f\},\; \text{above}_{\downarrow} = \{f'\in H_e^{\downarrow}: f'>f\},\; \text{below}_{\downarrow} = \{f'\in H_e^{\downarrow}: f'<f\},\; \text{below}_{\uparrow} = \{f'\in H_e^{\uparrow}: f'<f\}.$$

**不变式（上行段）**：

$$f^{\text{next}} = \begin{cases}\min\,\text{above}_{\uparrow}, & \text{above}_{\uparrow}\neq\varnothing \quad(\text{同向优先})\\[2pt] \max\,\text{above}_{\downarrow}, & \text{above}_{\uparrow}=\varnothing \wedge \text{above}_{\downarrow}\neq\varnothing \quad(\textbf{直达最高下行外呼再全程向下扫掠}).\end{cases}$$

**对称不变式（下行段）**：$\max\,\text{below}_{\downarrow}$ 优先；若仅存 $\text{below}_{\uparrow}$，则先直达 $\min\,\text{below}_{\uparrow}$ 再全程向上扫掠。方向偏好：$d\ge0$ 且上方有呼则上行，$d\le0$ 且下方有呼则下行，否则跨段反弹。

> **关键修正**：旧实现错误地以 $\min\,\text{above}_{\downarrow}$ 截断下行扫掠，导致 1F 空梯只能接最低下行外呼。优化验证用例 4（1F 空梯面对 5F/10F 下行外呼）实测：先直达 10F，$w_{10}=19.075$ s，$w_{5}=37.15$ s，满足 $w_{10}<w_{5}$（`earlier_honored=true`）。物理含义：下行外呼必须由**高位向下**收集，否则在上行途中接走低层下行乘客会造成该乘客反向绕行。

### M2.4 内选承诺不可剥夺（Committed Car-Call Protection）

设内选目的层集合 $D_e(t)=\{p.\text{dest}: p\in\text{onboard}(t)\}\neq\varnothing$，则服务方向由 $D_e$ 锁定：

$$d^{\text{serve}} = \begin{cases}+1, & d\ge0 \wedge \exists f'\in D_e:\ f'>f\\[2pt] -1, & \exists f'\in D_e:\ f'<f\\[2pt] +1, & \text{其余且 }\exists f'\in D_e:\ f'>f\end{cases}$$

且**任何情况下不丢弃内选**：若沿向扫描未命中，则兜底 $f^{\text{next}}=\arg\min_{f'\in D_e}(|f'-f|,\,f')$。载客途中仅在 $L_e<C_e$ 时顺路接**同向**外呼；满载 $L_e = C_e$ 时 `up_calls/dn_calls` 置空，绝不接收新外呼。

验证用例 5 实测：满载 9/9 位于 9F、内选 $\{1\}$，面对 5F/6F 下行外呼必须先下到 1F 一次性清空轿厢（`milestone_floor=1`，`first_served_floor=6`，$w_{5}=51.05>w_{6}=40.475$ s，`floors_traveled=18`，`stops_count=4`）。

### M2.5 与 Plant Simulation 13 SimTalk 的一一对应

| FSM 角色 | Python DES（`simulator.py`） | Plant Simulation 13（`plant_simulation/build_campus_lift.py`） |
|---|---|---|
| 到达事件 | `ARRIVAL`（入堆） | `CLOnArrival`（Method） |
| 派梯/决策 | `dispatch_core(core, now_s)` | `CLDispatch`（Method） |
| 轿厢到达 / 上下客 | `CAR_ARRIVE` → `(cid, floor)` | `CLOnCarArrive`（Method） |
| 门关后复位 | `CAR_READY` → `dispatch_core` | `CLDispatch` 回调（`CLCar*` SingleProc 释放） |
| 轿厢载体 | `CarState`（`floor/dir/onboard`） | `CLCar0_Wing` / `CLCar1_Mid` / `CLCar2_Mid`（SingleProc） |
| 候梯队列 | `waiting[(core,floor,dir)]` | `CLWaiting`（TableFile） |
| 乘客行程表 | `trips` 列表 | `CLTrips`（TableFile） |
| 参数/校验日志 | `ElevatorConfig` / `run()` 返回 | `CLParams` / `CLLog`（TableFile） |
| 初始化 | 核心筒 `dispatch_core(·, 0.0)` | `Init`（Method） |

两边共享同一 $T_{\text{move}}, T_{\text{dwell}}$ 闭式与同一守恒恒等式（§M3），故 DES 与 Plant Simulation 的结果可逐事件对照。

---

## M3 — 多层排队网络与客流守恒

### M3.1 队列与载荷演化

状态变量：楼层-方向队列 $Q_{f,d}(t)$（$f\in\{1..12\}, d\in\{+1,-1\}$，按到达时刻 FIFO）与轿厢载荷 $L_e(t)=|\text{onboard}_e(t)|$。事件更新规则（$t^+$ 表示事件瞬时之后）：

$$Q_{f,d}(t^+) = Q_{f,d}(t^-) + a_{f,d}(t) - b_{f,d}(t), \qquad L_e(t^+) = L_e(t^-) - n_{\text{al}} + n_{\text{bd}},$$

$$a_{f,d}(t) = \#\{\text{到达事件}\},\quad n_{\text{al}} = \#\{p\in\text{onboard}_e: p.\text{dest}=f\},\quad n_{\text{bd}} = \min\!\Big(Q_{f,d^{\text{serve}}}(t^-),\; C_e - L_e(t^-)\Big).$$

**容量硬约束**：$0 \le L_e(t) \le C_e = 9$ 对一切 $t$ 成立（`while q and len(c.onboard) < capacity`）。

**满载过站计数**（`full_car_bypasses`）：两类触发均计入——
(1) 停站上客时队列仍有剩余：$\forall p\in Q_{f,d^{\text{serve}}}^{\text{rem}},\ p.\text{bypasses} \mathrel{+}= 1$；
(2) **经过中间楼层**时（$prev\_floor \neq floor$ 且 $L_e\ge C_e$）：对 $f' \in (\min,\max)$ 且方向为行驶方向的候梯者各记 1 次。这正是 5F 被满载直下轿厢“跨过”的物理刻画，`full_car_bypasses_5f` 为上表的核心公平性探针。

记 $B^{\text{bypass}}_{f,d} = \sum_{p\in(f,d)} p.\text{bypasses}$。

### M3.2 全局客流守恒

对任意有限时域 $[0,T]$，记 $N_{\text{arrival}}$ 为已到达乘客总数，$N_{\text{waiting}}$ 为 $T$ 时刻仍候梯人数，$N_{\text{onboard}}$ 为 $T$ 时刻轿厢内人数，$N_{\text{completed}}$ 为已出轿厢人数：

$$\boxed{\,N_{\text{arrival}} = N_{\text{waiting}}(T) + N_{\text{onboard}}(T) + N_{\text{completed}}(T)\,}$$

代码实现为 `n_arrived == len(completed) + n_onboard_at_end + n_waiting_at_end`，输出字段 `conservation_ok`。全部 20 配对 CRN 种子 × 5 策略 × 3 场景与 11 组 Pareto 配置均实测 `conservation_all_ok = true`。

### M3.3 精确队列长度积分定理

定义队列长度过程 $q(t) = \sum_{f,d} Q_{f,d}(t)$。由于 $q(t)$ 是**分段常值右连续**且仅在事件时刻跳变，矩形法逐段结算给出：

$$J_{\text{wait}} \;=\; \int_0^{T} q(t)\,dt \;=\; \sum_{k} q(t_k)\cdot(t_{k+1}-t_k) \;=\; \sum_{p\in\mathcal{P}(T)}\big(\min(b_p, T) - a_p\big),$$

其中 $a_p$ 为到达时刻、$b_p$ 为登记上客时刻（未上客者取 $T$）。即「队列长度曲线下的面积」恒等于「逐乘客候梯时长之和」——**这是排队论 Little/面积恒等式在事件级仿真中的精确形式**，用于捕获任何“乘客被静默丢弃/重复计数/时间倒流”的实现缺陷。

**截断口径的严格区分**（`cutoff_policy`）：

- `drain`（默认）：继续排空至 $T_{\text{stop}} = T_{\text{end}} + 3600$ s，$T_{\text{final}} = $ 最后一个事件时刻；对未上客乘客以 $b_p := T_{\text{final}}$ 结算，故恒等式两侧**同时**包含尾段候梯。
- `truncate`：严格在 $T_{\text{end}}$ 截断（丢弃 $t>T_{\text{end}}$ 的事件），$T_{\text{final}} = T_{\text{end}}$，未上客者取 $b_p := T_{\text{end}}$。

两种口径下均以 $T_{\text{final}}$ 统一闭合积分，因此

$$\varepsilon_{\text{int}} \;=\; \left|J_{\text{wait}} - \sum_{p} w_p\right| \;=\; \texttt{queue\_integral\_abs\_err\_s}$$

在全部 20 seed × 5 策略 × 3 场景、全部 11 组 Pareto 配置、全部 6 个 MIP 验证用例中实测 $\varepsilon_{\text{int}} = \mathbf{0.0}$（`max_queue_integral_err_s = 0.0`）。守恒恒等式（人数）与积分恒等式（时长）**互补**：前者查人数账，后者查时间账。

---

## M4 — 混合整数方案选择模型（MIP-Exact）

### M4.1 可行方案集与决策变量

给定决策时刻的轿厢状态 $\mathbf{c}=(c_e)_{e\in\mathcal{E}}$ 与激活外呼集 $H$（$|H|=m$），先由 M2 的方向性 FSM 逐子集精确推进生成可行方案集 $\mathcal{R}_e$（§EXACT_OPTIMIZATION 详述生成算法）：

$$\mathcal{R}_e = \big\{r = (\text{covered}, \text{wait\_by\_call}, \text{travel\_cost}, \text{floors}, \text{stops}) : r = \textsc{evaluate}(c_e, S),\; S\subseteq H,\; \text{可行}\big\}.$$

决策变量：

$$z_{er}\in\{0,1\}\ (e\in\mathcal{E},\ r\in\mathcal{R}_e),\qquad u_h\in\{0,1\}\ (h\in H),\qquad W_{\max}\in\mathbb{R}_{\ge0}.$$

$z_{er}=1$ 表示轿厢 $e$ 执行方案 $r$；$u_h=1$ 表示外呼 $h$ 本轮**不被覆盖**（记罚）。

### M4.2 约束体系

$$(\text{C1})\quad \sum_{r\in\mathcal{R}_e} z_{er} = 1,\qquad \forall e\in\mathcal{E}\quad(\text{每梯选且仅选一条方案})$$

$$(\text{C2})\quad \sum_{e\in\mathcal{E}}\ \sum_{r\in\mathcal{R}_e:\, h\in r.\text{covered}} z_{er} + u_h = 1,\qquad \forall h\in H\quad(\text{每呼恰好被 1 梯覆盖，或被记为未服务})$$

$$(\text{C3})\quad W_{\max} \;\ge\; \sum_{e\in\mathcal{E}}\ \sum_{r\in\mathcal{R}_e}\big(\text{age}_h + r.\text{wait\_by\_call}[h]\big)\,z_{er} \;-\; M_{\text{un}}\,u_h,\qquad \forall h\in H\quad(W_{\max}\ \text{线性化})$$

$$(\text{C4})\quad W_{\max} \le \varepsilon,\qquad u_h = 0\ \ \forall h\in H \qquad(\text{仅当启用 }\varepsilon\text{-约束})$$

其中 $\text{age}_h$ 为外呼已按压时长（秒），$M_{\text{un}} = 1000.0$ 为未服务大 M。

**线性化正确性（C3）**：$W_{\max}$ 在目标中带正系数 $\beta\ge0$，最小化会把 $W_{\max}$ 压至所有 $\beta$-相关项的上确界；由于 C2 保证每个 $h$ 恰好由一条 $z_{er}=1$ 的路线覆盖（或 $u_h=1$），对每个 $h$ 右侧恰为单个常数，故 $W_{\max}\ge \max_{h}\overline{w}_h$，取等号于最优解。若 $u_h=1$，右侧被 $M_{\text{un}}$ 下压至负数，$W_{\max}$ 不被该 $h$ 束缚——这正是需要 C4 强制全覆盖的原因。

### M4.3 目标函数

$$\min\; J \;=\; \alpha\underbrace{\sum_{h\in H}\omega_h\,\overline{w}_h}_{\textstyle J_{\text{wait}}} \;+\; \beta\underbrace{W_{\max}}_{\textstyle J_{\text{fair}}} \;+\; \gamma\underbrace{\sum_{e\in\mathcal{E}\ r\in\mathcal{R}_e}\!\!\text{travel\_cost}_{er}\,z_{er}}_{\textstyle J_{\text{travel}}} \;+\; M_{\text{un}}\sum_{h\in H} u_h,$$

$\overline{w}_h = \text{age}_h + r.\text{wait\_by\_call}[h]$ 为外呼 $h$ 的**总等待**（含已老化部分）。默认 $\alpha=1,\ \gamma=0.05$；$\beta$ 为公平性权重（优化基准 $\beta=0.5$，Pareto 扫掠 $\beta\in\{0,0.25,0.5,1,2,4\}$）。$\omega_h\equiv1$ 为加权等待权重（可为异议外呼赋权）。

### M4.4 常规厅门按钮（非 DCS）语义声明

鸿哲斋 2/3 栋现役为**常规两按钮厅门呼叫**：乘客只能产生 `(f, +1)/(f, -1)` 二值外呼，**目的地未知**（`I0` 观测仅含 `active_hall_calls / car_pos / car_dir / car_calls`）。因此：

1. 等待时间 $w_p$ 由「外呼被 1 梯承接」决定，模型式中的 $\overline{w}_h$ 是**外呼级**等待，与乘客级等待通过 M3 的队列共享一一对应；
2. 模型中**不含**任何「按目的层分配（destination dispatch / DCS）」变量，例如「某乘客被指定去某号梯」的指派矩阵 $x_{pe}$——该类变量在只有两个呼叫按钮的电梯上不可观测、不可执行；
3. 覆盖的是**外呼**（hall call），不是**乘客**（passenger）：一条方案覆盖 $h$ 的语义是「该梯承诺在 $t+\text{wait\_by\_call}[h]$ 到达 $f$ 且尚有余量上客」，容量由 M2.4 的 $L_e<C_e$ 约束逐层检查。

### M4.5 $\varepsilon$-约束的正确语义

C4 同时强制**全覆盖**（$u_h=0$）与 $W_{\max}\le\varepsilon$。若允许 $u_h=1$，则任何 $\varepsilon\ge0$ 都恒可行（丢弃所有呼叫即得 $W_{\max}=0$），$\varepsilon$ 约束被「丢呼」架空而退化失效。强制全覆盖后，过紧的 $\varepsilon$ 会**真实暴露不可行性**（用例 6：$\varepsilon=5$ s 时 SCIP 与独立穷举一致判定 `infeasible`），上层滚动控制器据此松弛（§M5）。

---

## M5 — 随机滚动时域优化（MIP-Rolling）

### M5.1 决策时刻与合法观测

策略在每次 `ARRIVAL` 与 `CAR_READY` 事件被 `dispatch_core` 唤醒时决策（**事件触发**，非固定采样）。合法字段严格限定为 I2 层级：

$$o_t^{I2} = \Big(\underbrace{\texttt{active\_hall\_calls}}_{H(t)},\ \underbrace{\texttt{call\_ages\_s}}_{\{\text{age}_h\}},\ \underbrace{\texttt{cars}[e].(\text{floor},\text{direction},\text{car\_calls},\texttt{load\_pax},\texttt{available\_at\_s})}_{\text{轿厢状态}},\ \underbrace{\texttt{forecast\_5min}=F_{\text{5min}}(t)}_{\text{§M1.4 因果预测}}\Big).$$

**非预见性公理**：$o_t^{I2}$ 不含（a）未来到达时刻/目的层，（b）隐藏候梯队列人数（$\Omega_{\text{tier}}$ 严格投影，见 §M6.2），（c）任何 $t'>t$ 的事件。由此策略是 $\mathcal{F}_t$-可测的。

### M5.2 滑动窗口与状态指纹缓存

对激活外呼按老化降序取窗口：

$$H_{\text{win}}(t) = \operatorname{top}_{k}\big(\text{sort}_{\downarrow \text{age}_h} H(t)\big),\qquad k = \min(5,\,k_{\max}^{\text{win}}),\quad k_{\max}^{\text{win}}=7,$$

且每梯最多承接 `max_calls_per_car = 3` 条外呼（故 $|\mathcal{R}_e| \le \sum_{i\le3}\binom{k}{i}$，规模可控）。

**状态指纹**（缓存键）：

$$\Phi(t) = \Big(\underbrace{H_{\text{win}}(t)}_{\text{有序表}},\ \underbrace{\big(e,f_e,d_e,L_e,\text{sort}(D_e),\lfloor\max(0,t^{\text{avail}}_e - t)\rceil\big)_{e}}_{\text{轿厢部}},\ \underbrace{\big(\lfloor \text{age}_h / 10 \rfloor\big)_{h\in H_{\text{win}}}}_{\text{10 s 老化分桶}}\Big).$$

可用延迟按 1 s 取整、老化按 10 s 分桶、内选承诺 $D_e$ 全量入键。$\Phi(t)=\Phi(t^-)$ 时复用上一步指派（免解）；**老化增长或可用时刻变化必然触发重算**，避免陈旧指派。

### M5.3 求解预算、$\varepsilon$ 松弛与可行性保证

- 单次求解时限 `time_limit_s = 0.25`（基准扫描档）→ 实测 3.020 / 4.050 / 4.938 / 6.306 / 12.722 / 16.854 ms（$\beta=0\dots4$，Pareto），SCIP 最优率 99.89%–98.45%，**远低于 250 ms 硬预算**。
- **$\varepsilon$ 松弛**：`max_w_cap` 非空且 SCIP 返回不可行时，控制器**干净地**以 `max_w_cap=None` 重解并 `relaxation_count += 1`，即
  $$\pi_\varepsilon(o_t) = \begin{cases}\textsc{mip}(H_{\text{win}}, \mathbf{c}; W_{\max}\le\varepsilon, u=0), & \text{若可行}\\ \textsc{mip}(H_{\text{win}}, \mathbf{c}; \text{无 }\varepsilon), & \text{否则（松弛计数）}\end{cases}$$
- **超时兜底**：极端情况下无 primal 解或全空指派，按
  $$\text{cost}(e,h) = 1000\cdot\mathbf{1}\{L_e\ge C_e\} + 2|f_e - h_{\text{floor}}| + t^{\text{avail}}_e - t$$
  贪心最近分派并 `fallback_count += 1`。三层防线 ⇒ **在线完成率恒为 `completion_rate = 1.0`**。

### M5.4 空驶预置规则

仅对 $d_e=0\wedge\text{assign}[e]=\varnothing\wedge D_e=\varnothing$ 的空闲轿厢生效：

$$\text{preposition}(e) = \begin{cases} 11\ (e\text{ 为高区梯})\ \text{或}\ 6\ (e\text{ 为低区梯}), & \text{下行潮汐：}\rho_{\downarrow}>1.3\rho_{\uparrow}\wedge \rho_{\downarrow}>0.5\\[2pt] 1, & \text{上行潮汐：}\rho_{\uparrow}>1.3\rho_{\downarrow}\wedge \rho_{\uparrow}>0.5\\[2pt] \text{不预置}, & \text{否则}\end{cases}$$

（双梯时守 11F/6F；单梯驻 9F；$\rho_{\downarrow},\rho_{\uparrow}$ 取自 $F_{\text{5min}}(t)$。）高区梯驻 11F 使其沿下行方向扫掠覆盖 12→7 层，低区梯驻 6F 使**5F 焦点层**不被跳过。

---

## M6 — 部分可观测半马尔可夫决策过程（PO-SMDP）

### M6.1 形式化定义

$$\mathcal{M} = \big\langle \mathcal{S},\ \mathcal{A},\ \Omega,\ \mathcal{T},\ \mathcal{R},\ \gamma_{\text{disc}} \big\rangle$$

- **状态** $s_t = \big(\mathbf{q}_t,\ \mathbf{c}_t,\ \boldsymbol{\tau}_t \big) \in \mathcal{S}$：队列向量 $\mathbf{q}_t = (Q_{f,d}(t))$、轿厢向量 $\mathbf{c}_t=(f_e,d_e,L_e,D_e,t^{\text{avail}}_e)$、外呼老化向量 $\boldsymbol{\tau}_t=(\text{age}_h)$。状态空间离散且有限（$Q$ 有界于时域内到达上界）。
- **观测投影** $o_t = \Omega_{\text{tier}}(s_t)$，三层严格递增：

| Tier | 观测内容 | 隐藏字段（不可见） |
|---|---|---|
| `I0` | `active_hall_calls`, `cars[].(floor, direction, available_at_s, car_calls, assigned_hall_calls)`, `call_ages_s` | 队列人数 $Q_{f,d}$、载荷 $L_e$、预测 $\rho$ |
| `I1` | `I0` ＋ `cars[].load_pax` | 队列人数 $Q_{f,d}$、预测 $\rho$ |
| `I2` | `I1` ＋ `forecast_5min`（$F_{\text{5min}}(t)$） | 队列人数 $Q_{f,d}$（**始终不可见**） |

  **隐藏队列不变式**：对任意 tier，$\Omega_{\text{tier}}$ 都不包含 $Q_{f,d}(t)$ 的逐层人数，只暴露「该 (f,d) 是否激活」这一二值。这保证策略不能作弊读取候梯人数（由 `test_information_tier_isolation` 断言）。由此问题本质上是**部分可观测**的：外呼激活了但不知有几人在等。

- **合法动作掩码** $\mathcal{A}(s_t)$：动作是「当前事件上把激活外呼指派给本核心筒轿厢」的指派向量 $a_t = (A_e)_{e\in\mathcal{E}}$，
  $$\mathcal{A}(s_t) = \Big\{a:\ \bigcup_e A_e = H(t),\ A_e \cap A_{e'}=\varnothing,\ |A_e|\le k^{\text{per\_car}},\ \text{且每个 }A_e\text{ 在 }c_e\text{ 下由 §M2 FSM 单趟可达}\Big\} \cup \{a^{\text{prep}}\},$$
  即在 `MIP-Exact` 可行方案集上诱导的**状态依赖可行集**（满载梯 $A_e=\varnothing$ 强制）。
- **半马尔可夫转移** $\mathcal{T}(s_{t+1}\mid s_t,a_t)$：下一决策时刻 $t+\Delta_t$，其中 $\Delta_t$ 为**驻留时间**（sojourn）
  $$\Delta_t = \min\Big\{\Delta_{\text{next arrival}},\ \Delta_{\text{next CAR\_READY}}\Big\},\qquad \Delta_{\text{CAR\_READY}} = T_{\text{move}}(\Delta f) + T_{\text{dwell}}(n_{\text{al}}, n_{\text{bd}}).$$
  随机性来自下一到达（NHPP，强度 $\Lambda$）与队列中已到达者的去向分配。
- **奖励结构**（与目标函数同构）：

$$r(s_t,a_t,s_{t+1}) = -\Big[\underbrace{\sum_{h\in H(t)}(t_{t+1}-t_t)\,\text{age}_h\!\left(+\sum \omega_h w_h\right)}_{\text{等待累计}\ \to\ J_{\text{wait}}} + \beta\underbrace{\max_h \overline{w}_h}_{\to\, J_{\text{fair}}} + \gamma\underbrace{\big(T_{\text{move}}+T_{\text{dwell}}\big)}_{\to\, J_{\text{travel}}}\Big]$$

  **精确恒等**：取「连续性奖励」$r_t = -\int_{t}^{t+\Delta_t} \sum_{h}\omega_h \mathbf{1}\{h\text{ 已按未接}\}\,d\tau$，则折扣因子 $\gamma_{\text{disc}}=1$ 下对整条轨迹求和恰等于 $-J_{\text{wait}}$（由 §M3.3 的积分定理保证，见 `queue_integral_abs_err_s = 0.0`）。因此DRL 的 DRL 环境奖励只要复用该式，学习目标与 M4/M5 的 MILP 目标**数值同构**，可直接对比。

- **$\beta$ 公平项的马尔可夫化**：$W_{\max}$ 依赖全时域最大值，可通过增广状态 $\tilde{s}_t = (s_t, W_{\max}^{(t)})$（$W_{\max}^{(t+1)}=\max(W_{\max}^{(t)}, \max_h \overline{w}_h(t+1))$）恢复马尔可夫性，代价是状态维数 +1。

---

## 7. 代码与产物可追溯性表

| 模型层 | 精确文件路径 | 关键函数 / 类 | 输出文件 |
|---|---|---|---|
| M1 | `src/demand_forecast/dorm_tidal_demand.py` | `extract_tidal_summary`, `build_od_rate_matrix`, `make_causal_forecast_fn`, `generate_peak_trips` | `data/processed/dorm_tidal_summary.json`, `data/processed/dorm_to_academic_walk.csv` |
| M2 运动学 | `src/elevator_sim/kinematics.py` | `ElevatorConfig`, `travel_time_s`, `dwell_time_s` | （被 DES / MIP / 离线参考共用） |
| M2 FSM + M3 | `src/elevator_sim/simulator.py` | `DormElevatorSimulator.run`, `next_stop_for_car`, `dispatch_core`, `build_obs`, `schedule_car_if_ready`, `_q_touch` | `results/baseline/baseline_summary.json`, `results/baseline/sensitivity_ablation.json` |
| M2 SimTalk 对照 | `plant_simulation/build_campus_lift.py` | `build_simtalk_init`, `build_simtalk_methods`（`CLOnArrival`/`CLDispatch`/`CLOnCarArrive`） | `plant_simulation/models/{baseline,optimized}.spp` |
| M4 | `src/optimization/mip_exact.py` | `_evaluate_car_subset`, `build_feasible_routes`, `solve_mip_exact`, `solve_brute_force`, `run_validation` | `results/optimization/mip_exact_validation.json` |
| M4 理想全知参考（非认证下界） | `src/optimization/offline_reference.py` | `_serve_car_route`, `solve_offline_exact_small`, `run_reference` | `results/optimization/offline_reference.json` |
| M5 | `src/optimization/mip_rolling.py` | `MIPRollingPolicy.decide`, `_state_key`, `_solve`, `stats` | `results/optimization/pareto_frontier.json` |
| M5 基线组 | `src/policies/baselines.py`, `src/policies/mpc_policy.py` | `ETAPolicy`, `CollectivePolicy`, `PredictiveRulePolicy`, `FairnessPredictiveMPCPolicy` | `results/baseline/baseline_summary.json` |
| M6 | （模型定义，DRL 实现） | `build_obs`（$\Omega_{\text{tier}}$）、`MIPRollingPolicy.decide`（$\mathcal{A}$ 的贪心/精确投影） | — |
| 多目标评估 | `src/evaluation/pareto_frontier.py` | Pareto 加权和/$\varepsilon$-约束扫掠 | `results/optimization/pareto_frontier.json`, `results/figures/pareto_frontier.png` |
| 基准/敏感性 | `src/evaluation/baseline_benchmark.py`, `src/evaluation/sensitivity_analysis.py` | 20 配对 CRN 种子评估 | `results/baseline/*.json`, `results/figures/dorm_*.png` |

**参数单一真源**：`configs/parameters.json`（建筑、运动学、需求先验、信息层级、仿真网格）；**课表聚合真源**：`data/processed/dorm_tidal_summary.json`（由本地 3,866 行教务排课导出聚合，原始 `.jsonl` 因隐私边界不入库）。

---

## 8. 分层一致性与禁止项

1. **不得虚构**：任何 `OBS` 实测候梯时长日志在 中**不存在**，`mean_wait_s` 等指标一律来自 `SYN DES`；`OBS` 仅支持「单梯就近 ETA 派梯族」这一调度事实陈述。
2. **不得混淆代理与能量**：`total_floors_traveled`、`total_stops` 是**机械行程代理**，不做 kWh 当量换算。
3. **不得对常规两按钮梯假设 DCS**：M4 的决策对象是外呼，不是乘客目的地指派。
4. **不得在在线策略中读取隐藏队列/未来到达**：$\Omega_{\text{tier}}$ 是硬约束，由 `test_information_tier_isolation` 守护。
5. **不得把理想离线全知界当在线基线**：`offline_reference.py` 输出的 `offline_ideal` 仅为固定规则下的 Value-of-Information 全知参考（`certified_mathematical_lower_bound = false`，见 `EXACT_OPTIMIZATION.md` §5）；可解析证明的宽松下界是 `naive_release_lower_bound`。

> 后续深入文档：记号与参数全表 → `NOTATION_AND_PARAMETERS.md`；假设与边界 → `MODEL_ASSUMPTIONS.md`；M4 与理想全知参考 → `EXACT_OPTIMIZATION.md`；M5 → `ROLLING_OPTIMIZATION.md`；多目标 → `MULTIOBJECTIVE_ANALYSIS.md`；验证校验 → `SOLVER_VALIDATION.md`；数据溯源与现场校准 → `../REALITY_CALIBRATION.md`。
