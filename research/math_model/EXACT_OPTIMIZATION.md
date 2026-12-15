# M4 精确优化（MIP-Exact）与小规模理想离线全知参考（非认证下界）

> **对应实现**：`src/optimization/mip_exact.py`（MILP + 归属枚举验证器）、`src/optimization/offline_reference.py`（理想全知参考，非认证下界）。
> **输出文件**：`results/optimization/mip_exact_validation.json`（6 用例）、`results/optimization/offline_reference.json`（6 实例 VoI）。
> **记号**：$H$ 激活外呼集（$m=|H|$），$\mathcal{E}$ 轿厢集，$\mathcal{R}_e$ 可行方案集，$\text{age}_h$ 外呼已按压时长。

---

## 1. 精确模型回顾（决策变量、约束、目标）

$$\min_{z,u,W_{\max}}\; J=\alpha\sum_{h\in H}\omega_h\overline{w}_h + \beta W_{\max} + \gamma\sum_{e\in\mathcal{E}}\sum_{r\in\mathcal{R}_e}\text{tc}_{er}z_{er} + M_{\text{un}}\sum_{h\in H}u_h$$

$$\text{s.t.}\quad \underbrace{\sum_{r\in\mathcal{R}_e}z_{er}=1}_{\text{(C1) 每梯一方案}}\ \forall e;\qquad \underbrace{\sum_{e}\sum_{r\ni h}z_{er}+u_h=1}_{\text{(C2) 呼叫覆盖}}\ \forall h;\qquad \underbrace{W_{\max}\ge\sum_{e}\sum_{r}(\text{age}_h+w_{er,h})z_{er}-M_{\text{un}}u_h}_{\text{(C3) 最小最大线性化}}\ \forall h;$$

$$z_{er},u_h\in\{0,1\},\quad W_{\max}\ge0,\quad \overline{w}_h=\text{age}_h+w_{er,h},\quad \text{tc}_{er}=\text{travel\_cost\_s}(e,r).$$

**「精确」的准确含义与边界（必须连同范围引用）**：① 可行方案集 $\mathcal{R}_e$ 由**解析方向性扫掠 FSM** 枚举外呼子集生成（每子集一条规范扫掠路线，**不枚举同一子集的所有服务顺序排列**）；② 在给定方案集上，集合划分子问题由 SCIP 6.2.1（`pyscipopt`）求解到 `gap = 0.0`，且与**不调用求解库的归属枚举**逐用例对齐；③ 每次求解后执行**独立约束违反校验**（非硬编码 0），输出 `max_cons_violation`。因此“精确”指 **集合划分 MILP 建模与归属枚举的一致最优性**，不是对所有任意内选服务策略的全局最优证明；方案物理语义由方向性扫掠/内选承诺探针与双仿真器交叉验证约束。

---

## 2. 可行方案生成算法 `_evaluate_car_subset`

### 2.1 算法契约

输入：轿厢状态 $\big(f,d,L,D,\{h\}\big)$ 与外呼子集 $S\subseteq H$；输出：`RouteOption` 或 `None`（单趟不可行）。

```
_evaluate_car_subset(car, S, cfg):
  remaining ← set(S);  D ← set(car.car_calls);  L ← car.load_pax
  t ← max(0, available_delay_s);  f ← car.floor;  d ← car.direction
  guard ← 0
  while (D ≠ ∅ or remaining ≠ ∅) and guard < 64:
      carrying ← (D ≠ ∅ or L > 0)
      if carrying:  # ── 载客梯：方向锁 + 绝不跳过内选 ──
          if d ≥ 0 and ∃f'∈D: f' > f:  d ← +1
          elif ∃f'∈D: f' < f:          d ← −1
          elif ∃f'∈D: f' > f:          d ← +1
          elif D = ∅:                   d ← 0
          sdir ← +1 if ∃f'∈D: f'>f else (−1 if D≠∅ else d)
          if f ∈ D:                                    nxt ← f        # 当前层下客
          elif L < C_e and ∃h∈remaining: h=(f, sdir):  nxt ← f        # 当前层同向上客
          elif d = +1: nxt ← min( {f'∈D: f'>f} ∪ {f_h: h∈remaining, f_h>f, d_h=+1} )
          elif d = −1: nxt ← max( {f'∈D: f'<f} ∪ {f_h: h∈remaining, f_h<f, d_h=−1} )
          if nxt = ∅ and D ≠ ∅:  nxt ← argmin_{f'∈D} (|f'−f|, f')      # 兜底：不弃内选
      else:         # ── 空梯：同向优先，否则直达最远反向呼再全程扫掠 ──
          if f ∈ {f_h: h∈remaining}:  nxt ← f
          else:  nxt ← pick(d)  # 见 §2.2 扫掠不变式
      if nxt = ∅: break
      t ← t + T_move(|nxt − f|);  floors ← floors + |nxt − f|;  f ← nxt
      # ── 下客：均摊到剩余内选目的地，单一目的地时一次性清空 ──
      n_al ← 0
      if f ∈ D:
          k ← |D|;  al ← L if k ≤ 1 else clamp(round(L/k), 1, L)
          D.discard(f);  L ← L − al;  n_al ← al
      if D = ∅:  L ← 0
      # ── 上客：仅 L < C_e；载客中只接同向 ──
      n_bd ← 0
      if L < C_e and remaining ≠ ∅:
          cands ← {(f_h, d_h) ∈ remaining: f_h = f}
          if D ≠ ∅: cands ← {h∈cands: d_h = sdir}
          sort(cands) by 同向优先
          for each h in cands while L < C_e:
              wait_by_call[h] ← t;  remaining.discard(h);  L ← L+1;  n_bd ← n_bd+1
              D ← D ∪ { proxy_dest(h) }      # d=−1 → 1F；d=+1 → min(N_f, f+4)
              d ← d_h
      if n_al > 0 or n_bd > 0:
          stops ← stops + 1;  t ← t + T_dwell(n_al, n_bd)
  return None            if remaining ≠ ∅
  return RouteOption(covered=sort(S), wait_by_call, travel_cost_s=t, floors, stops)
```

### 2.2 三条硬物理语义（与 `simulator.py` 逐条对齐）

| 语义 | 数学表达 | 验证探针 |
|---|---|---|
| **方向性扫掠** | $\text{above}_{\uparrow}\neq\varnothing\Rightarrow f^{\text{next}}=\min\text{above}_{\uparrow}$；$\text{above}_{\uparrow}=\varnothing\wedge\text{above}_{\downarrow}\neq\varnothing\Rightarrow f^{\text{next}}=\max\text{above}_{\downarrow}$；下行段对称 | 用例 4：1F 空梯子集 $\{(5,-1),(10,-1)\}$ ⇒ $w_{10,-1}=19.075$ s $<$ $w_{5,-1}=37.15$ s，`earlier_honored=true` |
| **内选承诺保护** | $D\neq\varnothing\Rightarrow$ 方向锁由 $D$ 决定；$L=C_e\Rightarrow$ 不接受新呼；兜底不弃内选 | 用例 5：9F 满载 9/9、$D=\{1\}$，子集 $\{(5,-1),(6,-1)\}$ 仍可行，先达 1F（`milestone_floor=1`），首接楼层 `first_served_floor=6`，$w_{5}=51.05>w_{6}=40.475$ s，`floors_traveled=18`，`stops=4` |
| **下客均摊与单点清空** | $n_{\text{al}}=\;L\ (\|D\|=1)$；$n_{\text{al}}=\text{clamp}(\text{round}(L/\|D\|),1,L)\ (\|D\|>1)$；$D=\varnothing\Rightarrow L\leftarrow0$ | 用例 2：满载 9/9 轿厢可选方案为空集（`assignments["1"]=[]`），第二梯独立服务 5F/7F，$W_{\max}=39.025$ s |

**为什么「单内选清空」是必须的**：若 9 名乘客同去 1F 而模型在 1F 只下 $\text{round}(9/1)=9$——看似等价，但当 $D=\{1\}$ 且 $L=9$ 时若残留人数不清零，该梯在 1F 将被误判为「仍载 8 人」，从而永远无法折返接单，导致 $\mathcal{R}_e$ 出现**虚假不可行**。用例 5 正是该修正的回归探针。

**代理目的层**（`proxy_dest`）：电梯模型在外呼级决策，但轿厢必须知道「这一程大概去哪」以确定方向锁。下行外呼取 1F（宿舍下行潮汐的真实终点），上行外呼取 $\min(N_f, f+4)$（上行 4 层以内的保守估计）。这是 M4 在常规两按钮梯（无 DCS）语义下的**必要代理**。必须诚实指出：代理不仅影响 `travel_cost_s` 与方向锁，也会通过**下客时刻、驻留时间与容量释放**影响后续呼叫的 `wait_by_call`。定量审计（`src/optimization/proxy_audit.py` → `results/optimization/proxy_wait_audit.json`）给出一个混合方向反例：1F 空梯面对 `(1F,↑)` 与 `(8F,↓)` 时，代理模型把上行乘客在 5F 放下的假设给出 8F 等待 **30.525 s**，而乘客级 DES 实际送该乘客至 12F 后得到 8F 等待 **45.530 s**（差 **15.005 s**）。因此 M4/M5 的 `w_{er,h}` 是**路线级代理等待**而非逐乘客精确轨迹；在线滚动重规划与 PS13 原生离散事件执行共同承担真实执行语义。

**不可行判定**：若 `guard` 耗尽（上限 64 次停靠）或循环结束后 `remaining ≠ ∅`，则该子集**单趟不可行**（真实容量/几何原因），返回 `None` 并从 $\mathcal{R}_e$ 中剔除。

---

## 3. 复杂度与可解性分析

### 3.1 方案集规模

$$|\mathcal{R}_e| \;\le\; \sum_{k=0}^{K_{\max}}\binom{m}{k},\qquad K_{\max}=\begin{cases}m,&\texttt{max\_calls\_per\_car}=\text{None}\\ 3,&\text{M5 在线}\end{cases}$$

| 场景 | $m$ | $K_{\max}$ | 每梯上界 | 2 梯合计上界 | 实测 `n_routes_total` |
|---|---|---|---|---|---|
| 验证用例 1 | 3 | 3 | $\sum_{k\le3}\binom3k=8$ | 16 | **16** |
| 验证用例 2/4/5/6 | 2 | 2 | 4 | 8 | **8** |
| 验证用例 3 | 4 | 4 | 16 | 32 | **32** |
| **M5 在线（窗口 top-5）** | 5 | **3** | $\sum_{k\le3}\binom5k=1+5+10+10=26$ | **52** | — |
| M5 若窗口取满 7 | 7 | 3 | $\sum_{k\le3}\binom7k=64$ | 128 | — |

⇒ **在线窗口将每梯方案数硬截断在 26 条**，MILP 规模恒为 ≤52 个 $z$ 变量 + 5 个 $u$ + 1 个 $W_{\max}$ = **58 个变量**。这是 `3.0–16.9 ms` 求解实测的根本原因：问题不是「NP-hard 难」，而是「规模被窗口物理约束住」。

### 3.2 与独立穷举的对比（`solve_brute_force`）

独立穷举枚举每个外呼的归属 $\pi(h)\in\mathcal{E}\cup\{-1\}$：

$$\text{搜索空间}= \begin{cases}(|\mathcal{E}|+1)^{m}, & \text{无 }\varepsilon\text{-约束（含 } u_h \text{ 分支）}\\ |\mathcal{E}|^{m}, & \text{强制全覆盖}\end{cases}$$

| 用例 | $m$ | 搜索空间 | 实测 `feasible_count` | 说明 |
|---|---|---|---|---|
| 1 | 3 | $3^3=27$ | 27 | 全部归属可行 |
| 2 | 2 | $3^2=9$ | 9 | 满载梯归属被判不可行后仍剩 9 条可行 |
| 3 | 4 | $3^4=81$ | 81 | 双向混合全部可行 |
| 4 | 2 | $3^2=9$ | 9 | — |
| 5 | 2 | $3^2=9$ | 9 | — |
| 6（$\varepsilon=30$ s，全覆盖） | 2 | $2^2=4$ | **2** | 仅 2 个指派满足 $W_{\max}\le30$ |
| 6（$\varepsilon=5$ s 探测） | 2 | $2^2=4$ | **0** | 与 SCIP `infeasible` **一致** |

穷举器的独立性体现在：**不建模型、不调用任何 LP/MIP 库**，直接对每个归属调用同一个 `_evaluate_car_subset` 并按同一目标函数比较。因此它与 SCIP 的一致（6/6 用例 `abs_obj_diff = 0.0`）是**求解器无关的 MILP 建模正确性证据**（覆盖约束、唯一性、线性化、ε 约束），但**不是对路由物理评估器的独立验证**——两者共享 `_evaluate_car_subset`。路由物理语义另由 §2.3 的解析探针、§3 的守恒/积分不变量以及 Python DES ↔ Plant Simulation 13 交叉验证约束；代理模型与真实乘客级 DES 的差异见 §2.2 与 `proxy_wait_audit.json`。

---

## 4. 约束紧性与线性化正确性

### 4.1 (C1) 与 (C2) 的紧性

- **(C1) 的必要性**：若取消 $\sum_r z_{er}=1$，模型可选「空方案」来规避行程成本 $\gamma J_{\text{travel}}$，将导致 $\mathcal{R}_e$ 中 $S=\varnothing$ 的零成本方案被优先选中而所有呼叫落入 $u_h$。设为**等式**（而非 $\le1$）保证每梯必出勤。
- **(C2) 的必要性**：$\sum_{e,r\ni h}z_{er}+u_h=1$ 是**集合划分（set partitioning）**约束。若改为 $\ge1$，同一呼叫可被两梯同时“覆盖”，导致虚增覆盖、$W_{\max}$ 与等待计算重复计数。等号同时承担「呼叫不被重复承诺」与「呼叫不被静默丢失」双重作用。
- **可行方案集的自洽性**：$S=\varnothing\in\mathcal{R}_e$ 恒可行（`_evaluate_car_subset` 对空集返回 $t=0$ 的空方案），故 (C1)+(C2) 对任意不依赖 $\varepsilon$ 的实例**恒可行**（取全部 $u_h=1$ 且每梯选空方案即一个可行解，目标被 $M_{\text{un}}m$ 惩罚但可行）。这是「无 $\varepsilon$ 时 100% 可解」的结构性保证。

### 4.2 (C3) 线性化的正确性证明

**命题**：在 (C1)(C2) 成立且 $\beta\ge0$ 下，最优解处 $W_{\max}^\star = \max_{h}\overline{w}_h^\star$。

*证*：由 (C2)，对每个 $h$ 存在唯一的 $(e^\star,r^\star)$ 使 $z_{e^\star r^\star}=1$ 且 $h\in r^\star.\text{covered}$，或 $u_h=1$。
情形 1（$u_h=0$）：右侧 $\sum_e\sum_r(\text{age}_h+w_{er,h})z_{er}=\overline{w}_h$ 为常数，故 $W_{\max}\ge\overline{w}_h$。取 $W_{\max}=\max_h\overline{w}_h$ 满足全部此类约束且最省目标（$\beta>0$ 时严格；$\beta=0$ 时目标与 $W_{\max}$ 无关，任意可行值不影响最优目标）。
情形 2（$u_h=1$）：右侧 $=\overline{w}_h - M_{\text{un}} \le 0$（因 $\overline{w}_h \le 10^3$ 量级远小于 $M_{\text{un}}=1000$ 加最大等待上界），故 $W_{\max}\ge$ 负数恒成立，该 $h$ 不束缚 $W_{\max}$。∎

**$M_{\text{un}}$ 的取值条件**：需 $M_{\text{un}} > \max_h \overline{w}_h$。最坏情况 $\max\overline{w}_h \lesssim 700$ s（早高峰 `p95_wait_s = 688.26` s，`B1_ETA_I0`），故 $M_{\text{un}}=1000$ 有余量。同时 $M_{\text{un}}$ 必须大于「单呼叫等待的边际目标贡献」$\alpha\omega_h \overline{w}_h$ 的最大值，以保证罚项真能阻止丢呼。

**要点**：$W_{\max}$ 引入**仅 1 个连续变量**、**$m$ 条线性约束**，完全避免「$\max$ 在 MILP 中不可直接表达」的问题；且因右侧系数已由 $r.\text{wait\_by\_call}[h]$ 常数化，无需大 M 处理 $\min/\max$ 的非线性耦合。

### 4.3 $\varepsilon$-约束的形式化语义与不可行边界

$$\text{(C4)}\quad W_{\max}\le\varepsilon\qquad\text{且}\qquad u_h=0\ \ \forall h\in H.$$

**为什么必须同时强制 $u_h=0$**：若允许 $u_h=1$，则取 $u_h=1\ \forall h$ 即可得 $W_{\max}=0\le\varepsilon$ 对**任意** $\varepsilon\ge0$ 成立 ⇒ 约束恒可行，$\varepsilon$ 被「丢呼」架空。故 `require_full = (max_w_cap is not None)` 在模型中附加 `model.addCons(u[h] == 0)`（约束名 `fullcov_f_d`）。

**不可行边界命题**：在强制全覆盖下，若存在外呼 $h$ 其**已老化时长** $\text{age}_h > \varepsilon$，则实例必不可行。

*证*：全覆盖 ⇒ $u_h=0$ 且 $h$ 必被某 $(e,r)$ 覆盖；由于 $T_{\text{move}}\ge0, T_{\text{dwell}}\ge0$ 且 `_evaluate_car_subset` 的 $t$ 单调不减，$w_{er,h}\ge0$，故 $\overline{w}_h = \text{age}_h + w_{er,h}\ge\text{age}_h>\varepsilon$；由 (C3) 的 (C4) 推得 $W_{\max}\ge\overline{w}_h>\varepsilon$，与 $W_{\max}\le\varepsilon$ 矛盾。∎

这条命题解释了 `MULTIOBJECTIVE_ANALYSIS.md` 中 $\varepsilon$-约束扫掠的关键现象：**瓶颈拥堵（burst queue）时老化外呼天然超过 $\varepsilon$，导致严格 $\varepsilon$ 可行率仅 22.96%–59.61%**（$\varepsilon=45\dots150$ s 实测），必须先松弛再解。用例 6 的 $\varepsilon=5$ s 探测正是该机制的最小复现：$2^2=4$ 个指派全被拒，SCIP 与穷举**一致**返回 `infeasible`（`agreed_infeasible=true`、`brute_force_feasible_count=0`）。

### 4.4 数值可复核算例（用例 1 手工逐步验证）

**输入**：`car1=(5F, d=−1, L=3, D={1})`，`car2=(12F, d=−1, L=0, D=∅)`，`H={(10,−1),(7,−1),(5,−1)}`，`age[(5,−1)]=25.0`，$\alpha=1,\beta=0.5,\gamma=0.05$。

SCIP 最优指派：`car1 ← [(5,−1)]`，`car2 ← [(10,−1),(7,−1)]`。

- **car1**：$5\to5$（0 s），上客 1 人，$w_{5,-1}=\mathbf{0.0}$，$L=4$，$T_{\text{dwell}}=2+\max(2,1.0)+2.5=6.5$ s ⇒ $t=6.5$；$5\to1$：$2.2+4\times1.875=9.7$ s ⇒ $t=16.2$；$1\in D$ 且 $|D|=1$ ⇒ 一次性下 4 人，$T_{\text{dwell}}=2+\max(2,3.2)+2.5=7.7$ s ⇒ $\text{tc}=23.9$ s，`floors=4`，`stops=2`。
- **car2**：$12\to10$：$2.2+2\times1.875=5.95$ ⇒ $w_{10,-1}=\mathbf{5.95}$；停站 6.5 s ⇒ $12.45$；$10\to7$：$7.825$ ⇒ $w_{7,-1}=\mathbf{20.275}$；停站 6.5 s ⇒ $26.775$；$7\to1$：$13.45$ ⇒ $40.225$；下 2 人，$T_{\text{dwell}}=2+\max(2,1.6)+2.5=6.5$ ⇒ $\text{tc}=46.725$ s，`floors=11`，`stops=3`。

$$\textstyle\sum_h\omega_h\overline{w}_h = (25+0)+5.95+20.275 = 51.225,\quad W_{\max}=25.0,\quad \sum\text{tc}=23.9+46.725=70.625$$
$$J = 1\times51.225 + 0.5\times25.0 + 0.05\times70.625 = 51.225+12.500+3.53125 = \mathbf{67.25625}$$

与 `mip_exact_validation.json` 的 `primal_obj = dual_bound = brute_force_obj = 67.25625`、`w_max_s = 25.0`、`floors_traveled = 15 (=4+11)`、`stops_count = 5 (=2+3)` **逐位一致**。该算例可作为六模型一致性的可手算基线。

---

## 5. 理想离线全知参考（`offline_reference.py`）

> ### ⚠️ IDEAL OFFLINE OMNISCIENT REFERENCE ONLY — **非因果（non-causal）；NOT a fair online baseline**
>
> 该模块**同时**拥有：① 全部未来乘客的到达时刻与目的地；② 任意轿厢–乘客分配；③ 任意接客顺序。任何在线策略（只读 `I0/I1/I2`、必须因果地逐步决策）**不可能**达到该值。
> **唯一合法用途**：量化 **Value of Information (VoI) / 经验最优性间隙** ——
> $$\text{VoI}(\pi) = \overline{w}^{\text{online}}_{\pi} - \overline{w}^{\text{ideal}}_{\text{offline}}\quad[\text{s}].$$
> **禁止**：把 `offline_ideal` 填入「在线策略对比表」或据此宣称「在线策略劣于基线」。
>
> **严格性边界（本次审计修正）**：该参考穷举全部 $2^n$ 个两梯分配与每部轿厢全部 $|S|!$ 个接客顺序，但在给定接客顺序后采用**固定乘客级运行规则**（满载先送最近内选目的地；前往下一接客层途中顺路先下最近内选乘客）。它**不是对所有物理可行运行图（例如任意穿插下客策略）的严格数学下界认证**，`offline_reference.json` 显式记录 `certified_mathematical_lower_bound = false`。可解析证明的宽松下界是 `naive_release_lower_bound`；`offline_ideal` 仅作为全知参考，在 6 个小实例上实测均不劣于在线策略（6/6）。

### 5.1 全知参考的穷举搜索数学（分配 × 接客顺序）

问题：2 部 `middle` 轿厢、$n$ 名乘客、容量 $C_e=9$、初始 `start_floors=(1,1)`、释放时间 $a_p$（到达电梯厅前不得被接走）均严格尊重。

**分解**：两梯除「每乘客恰好分给一梯」外**无耦合**（小规模 $n\le8<C_e$ 保证容量不产生跨梯耦合），故

$$W^\star \;=\; \min_{S\subseteq [n]}\ \Big[\; \underbrace{\min_{\sigma_1\in\mathfrak{S}(S)}\; F_1(\sigma_1)}_{\text{best\_car}(S)} \;+\; \underbrace{\min_{\sigma_2\in\mathfrak{S}(\bar S)}\; F_2(\sigma_2)}_{\text{best\_car}(\bar S)} \;\Big],$$

其中 $\mathfrak{S}(S)$ 为 $S$ 的全部 $|S|!$ 个接客排列，$F_e(\sigma)$ 由 `_serve_car_route` 用与 DES **完全相同**的 $T_{\text{move}},T_{\text{dwell}}$ 逐事件推进（到层后先下后上、容量受限、释放时间钳位：若目标层最早未到乘客尚未出现则 $t\leftarrow\max(t+T_{\text{move}},\min\{a_p: p.\text{origin}=f', a_p>t\})$）。

**穷举规模**（无动态规划、无剪枝、无启发式）：

$$\text{方案评估次数} = \sum_{k=0}^{n}\binom{n}{k}k! \;\le\; \mathrm{round}(e\cdot n!),\qquad \text{分配评估次数}=\sum_{k=0}^{n}\binom{n}{k}=2^{n}.$$

| $n$ | $\sum_k\binom nk k!$ | 实测 `n_route_evaluations` | $2^n$ | 实测 `n_assignment_evaluations` | 实测 `solve_time_s` |
|---|---|---|---|---|---|
| 6 | 1,957 | **1,957** | 64 | **64** | 0.0180–0.0194 |
| 7 | 13,700 | **13,700** | 128 | **128** | 0.1265–0.1493 |
| 8 | 109,601 | **109,601** | 256 | **256** | 1.1239–1.1591 |

$n>8$ 时**显式抛错**（`MAX_EXHAUSTIVE_TRIPS=8`）而非静默返回乐观的伪下界——这是「不许把启发式冒充下界」的工程纪律。

**平凡下界对照**：`naive_release_lower_bound` 忽略容量与排队耦合，取 $\overline{w}^{\text{LB}} = \frac1n\sum_p\max(0, \min_e T_{\text{move}}(f^{0}_e,p.\text{origin}) - a_p)$；该式可从运动学直接证明为任意策略等待的宽松下界（任何轿厢从初始楼层到该层不可能快于纯移动时间）。它用于确认全知参考没有被算“飞”（6 实例实测：LB 0.9725 / 0.0 / 1.1971 / 0.2364 / 1.3406 / 0.6031，均 $\le$ 对应 `offline_ideal`）。

### 5.2 实例生成与在线对照协议

- 实例：`make_small_instance(seed, n_trips, floor_set, spread_s=60.0, down_share=0.65)`，origin 从 `floor_set\{1}` 均匀抽，65% 下行到 1F，40 秒级紧致窗口内到达（窗口越紧，双梯越无法同时覆盖所有层，下界越不平凡）。
- 楼层集两档：`low_zone=(1,3,4,5,6)`、`mid_zone=(1,2,4,5,6)`；6 实例 seed = $2000+100\cdot\text{size}_i+s_i$：`n6_seed2000/2001`、`n7_seed2100/2101`、`n8_seed2200/2201`（2 档楼层集交替，全部 `core="middle"`）。
- 在线策略在同一 $n$ 元 trip 集上以 `DormElevatorSimulator.run(..., horizon_s = max_arrival + 900)` 运行；`MIP-Rolling` 实例化为 $\alpha=1,\ \beta=0.0,\ \gamma=0.05$（与本模块目标对齐）。

### 5.3 6 实例 Value-of-Information 全表（取自 `results/optimization/offline_reference.json`）

| 实例 | $n$ | `offline_ideal` 均值 (s) | 平凡 LB (s) | `B1_ETA_I0` (s) | `B1_ETA_I1` (s) | `B3_MPC_I2` (s) | `MIP-Rolling` (s) | VoI(B1_I0) | VoI(B3) | VoI(MIP-R) |
|---|---|---|---|---|---|---|---|---|---|---|
| `n6_seed2000` | 6 | **1.0367** | 0.9725 | 14.14 | 14.14 | 22.50 | 19.40 | 13.103 | 21.463 | 18.363 |
| `n6_seed2001` | 6 | **0.00** | 0.00 | 6.14 | 6.14 | 16.72 | 7.82 | 6.14 | 16.72 | 7.82 |
| `n7_seed2100` | 7 | **2.0614** | 1.1971 | 19.53 | 19.53 | 28.98 | 16.19 | 17.469 | 26.919 | 14.129 |
| `n7_seed2101` | 7 | **0.2364** | 0.2364 | 16.38 | 16.38 | 24.89 | 12.35 | 16.144 | 24.654 | 12.114 |
| `n8_seed2200` | 8 | **5.4506** | 1.3406 | 12.94 | 12.94 | 17.06 | 17.06 | 7.489 | 11.609 | 11.609 |
| `n8_seed2201` | 8 | **1.3075** | 0.6031 | 7.19 | 7.19 | 27.32 | 13.40 | 5.883 | 26.012 | 12.093 |
| **6 实例均值** | — | **1.682** | — | **12.72** | **12.72** | **22.912** | **14.37** | **11.038** | **21.229** | **12.688** |

（在线策略的 `max_wait_s_of_means`：`B1_ETA_I0` 19.53、`B1_ETA_I1` 19.53、`B3_MPC_I2` 28.98、`MIP-Rolling` 19.4；全部 `completion_rate = 1.0`。）

### 5.4 三条必须写进结论的读法

1. **VoI 是信息价值，不是策略缺陷评分**。理想界知道未来 60 s 内每个乘客的到达与去向，可提前把轿厢park在**恰好**正确的楼层——这在物理上不可能预先知道。故 `MIP-Rolling` 的 VoI = **12.688 s** 只说明「这批小规模实例上，未来信息的边际价值约 12.7 s」，**不**说明 MIP-Rolling 差。
2. **禁止用相对间隙（`relative_gap_pct`）做排名**：当 `offline_ideal` 接近 0（`n6_seed2001` 的 0.0、`n7_seed2101` 的 0.2364）时相对值爆炸（如 6828.93%、847.41%），完全由分母主导，无统计意义；一律以**绝对秒数 VoI** 表述。
3. **`MIP-Rolling` 在小规模实例上的行为可解释**：其在线解 `14.37 s` 与 `B1_ETA_I0` 的 `12.72 s` 同量级（甚至更差一点），因为小规模实例只有 1–2 个外呼同时激活、$n\le8$，MIP 的滚动窗口几乎退化为「按老化排序的贪心」，且预置规则（§M5.4）在只有 middle 双梯、无潮汐（`β=0`、`γ=0.05`）时会引入额外空驶。**真正的优势区间是 3300 s 全尺度早高峰**（见 `ROLLING_OPTIMIZATION.md`：同种子均值由 152.92 s 降至 89.95–91.94 s），因为只有在持续高负载下「多梯外呼级协同规划」才对 $W_{\max}$ 和 5F 焦点层产生结构性改善。
4. **`MIP-Rolling` 在这 6 个小实例上的求解也是全最优**：合计 `total_solves = 81`（14+10+14+15+13+15），`optimal_count = 81`，`relaxation_count = 0`，`timelimit_count = 0`，`max_gap = 0.0`；单实例均值求解耗时 1.93–2.414 ms。

---

## 6. M4 精确性总结

| 维度 | 结论 | 证据 |
|---|---|---|
| 物理一致性 | 方向性扫掠、内选承诺、单点清空三条硬语义与 `simulator.py` 及 SimTalk 一致 | 用例 4/5 数值探针；§4.4 手算 |
| 求解精确性 | 6/6 用例 `gap = 0.0000`、`abs_obj_diff = 0.0`（集合划分 MILP 与归属枚举一致；共享路由评估器） | `mip_exact_validation.json` + §2.2 代理审计 |
| 约束正确性 | 6/6 用例 `max_cons_violation = 0.000e+00` | 同上（独立校验，非硬编码） |
| $\varepsilon$-约束 | 可行（$\varepsilon=30$ s，`feasible_count=2`）与不可行（$\varepsilon=5$ s，`feasible_count=0`）双侧一致 | 用例 6 + 用例 6 `eps_infeasible_probe` |
| 规模可解性 | 在线窗口 58 变量；验证档单次求解 2.36–5.6 ms | `solve_time_s` |
| 理想参考纪律 | `non_causal=true`、`fair_online_baseline=false`、`certified_mathematical_lower_bound=false`、$n>8$ 抛错；`naive_release_lower_bound` 为可解析证明的宽松下界 | `offline_reference.json` |
