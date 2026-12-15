# 强化学习实验报告：M6 PO-SMDP Gymnasium 环境、Action-Masked PPO 与密封确认基准

> 本报告数据来自 `results/drl/drl_benchmark.json`（由 `python -m src.evaluation.drl_benchmark` 生成）。最终结论基于
> **预先冻结、从未参与任何训练/选模/调参的 20 个密封配对 CRN 种子（8000..8019）**，
> 在修正后的 `DormElevatorSimulator`（全局 `dispatch_all` 事件语义，与 Plant Simulation 13 一致；`capacity = 9`，
> `morning_peak`，`horizon_s = 3300 s`，`cutoff_policy = "drain"`）与严格因果 `make_causal_forecast_fn` 下评估。
> **PPO 检查点 `results/drl/ppo_i2.pt` 已冻结，未在密封集上重新训练或调参。**
>
> 透明披露：旧种子集 `1000..1019` 曾用于早期 Pareto β 扫描与基准观察，现仅保留为历史开发参考，
> 不再作为最终确认证据。

## 1. M6 部分可观测序贯决策（PO-SMDP）建模

| 要素 | 规格 |
| --- | --- |
| 状态（24 维 `float32`） | 逐外呼特征：外呼 5 维（`floor/12`、`dir`、`min(age,300)/300`、中低层下行指示、5F 痛点指示）+ middle 双梯各 8 维（`floor/12`、`dir`、`min(avail_delay,60)/60`、`_eta_score/24`、`load_pax/cap`、满载指示、接近满载 `cap-2` 指示、`assigned/5`）+ 潮汐 3 维（`down/20`、`up/20`、下行潮汐指示） |
| 动作 | `Discrete(2)`：把当前 **最老** 活跃外呼指派给 middle 核心筒 Car 1（idx 0）或 Car 2（idx 1） |
| 动作掩码 | `[car0_enabled, car1_enabled]`；故障/停用轿厢在 softmax 前置 `-1e9`（实现中恒为 `MASK_LOGIT = -1e9`） |
| 合法信息档位 | 编码器仅读 `obs` 的 `active_hall_calls` / `call_ages_s` / `cars` / `forecast_5min`；I0 档载荷位与潮汐位恒 0，I1 档潮汐位恒 0；**绝不读取隐藏候梯队列人数或未来到达** |
| 决策粒度 | 各 episode 内对每条新外呼只做一次承诺（因果承诺台账，被服务即清除），单 episode 约 300–400 个决策步 |
| 回报 | `R = -(mean_wait_s + 0.35*worst_floor_mean_wait_s + 0.25*mean_wait_5f_s + 0.15*full_car_bypasses_5f) / 100` |
| 信用分配 | 回合回报按 `w_t = 1 + 0.5*min(age,180)/180 + 0.25*min(n_active,5)/5` 归一化再分配到每个决策步，再用 GAE(`gamma=0.98`, `lam=0.95`) 估计优势 |
| 环境 | `ElevatorDispatchEnv(gymnasium.Env)`：`reset()/step()/action_masks()`，通过仿真线程 ↔ 协程桥逐步驱动 `DormElevatorSimulator` |

## 2. 训练协议、数据划分与冻结检查点

| 项目 | 设置 |
| --- | --- |
| 算法 | 纯 on-policy Action-Masked PPO（PyTorch 2.14.1+cu130，无 BC 暖启动；BC 工具仅在 `rl.maskable_ppo.behavior_clone` 中提供为可选对照） |
| 网络 | Actor `24→64→64→2` + Critic `24→64→64→1`，`Tanh`，正交初始化（actor 头 gain 0.01，critic 头 gain 1.0） |
| 优化 | `lr=0.0003`、`clip=0.2`、`ent_coef=0.015`、`vf_coef=0.5`、`ppo_epochs=4`、`minibatch=512`、`episodes_per_update=8` |
| 设备 | `cpu`（`torch.cuda.is_available() = True`，`resolve_device()` 自动检测；24→64→64 小网络在 CPU 上单样本推理时延更低，故主实验在 CPU 上运行） |
| 训练种子 | `3000..3099`（100 个），`load_scale ∈ {0.8, 1.0, 1.2}` 轮换；共 `240` episodes |
| 验证种子 | `4000..4009`（10 个），每 16 episodes 评估一次，仅用于挑选最佳 checkpoint |
| 历史开发/旧测试集（非确认证据） | `1000..1019`（20 个配对 CRN 种子）；曾用于早期 Pareto β 扫描/基准观察，透明保留在 `development_benchmark` |
| **最终密封确认集** | **`8000..8019`（20 个配对 CRN 种子），相对训练、选模、Pareto 与全部调参全程零接触；运行前冻结全部超参数与检查点** |
| 密封 OOD 集 | `8000..8009`（10 个种子） |
| 训练耗时 | `123.5 s`（240 episodes，含验证评估） |
| 最佳 checkpoint | 第 `224` episode，验证 M6 目标 `J = -2.5901` → 保存为 `results/drl/ppo_i2.pt`（冻结，未重训） |

> **仿真器语义说明**：PPO 检查点最初在同题早期的 Python 仿真器语义下训练；随后 Python 仿真器的调度时点修正为与
> SimTalk `CLDispatch` 一致的全局核心筒派单（`dispatch_all`），使 Python 与 Plant Simulation 13 在 `B1/B3` 上逐种子一致。
> 本次密封确认**不重新训练 PPO**，直接在修正后的统一仿真器上评估冻结检查点，并与其他全部策略同轨迹配对比较。
> 训练曲线数值为历史训练记录；验证集参考线与本报告全部基准表均在修正后的统一仿真器上重新评估。

学习曲线关键点（验证集 4000..4009，确定性 argmax；历史训练记录）：

| 阶段 | 平均等待 (s) | 5F 平均等待 (s) | 最差楼层 (s) | M6 目标 J |
| --- | --- | --- | --- | --- |
| 训练前（随机初始化） | 178.81 | 220.59 | 515.98 | -4.3027 |
| 训练结束（末次评估） | 130.83 | 155.25 | 418.79 | -3.2813 |
| 最佳验证 checkpoint | 124.73 | 103.86 | 289.85 | -2.5901 |
| 验证集参考 B1_ETA_I0（当前仿真器） | 151.96 | 198.22 | 447.82 | -3.7413 |
| 验证集参考 B3_MPC_I2（当前仿真器） | 101.16 | 80.10 | 302.11 | -2.3153 |
| 验证集参考 MIP-Rolling (β=1.0, 3 种子) | 85.86 | 79.00 | 181.47 | -1.7527 |

![DRL benchmark](../results/figures/drl_benchmark.png)

## 3. 最终密封确认：20 配对 CRN 种子（8000..8019）公平基准

| 策略 | 平均等待 (s) | P95 (s) | 5F 等待 (s) | 2–6F (s) | 7–12F (s) | 最差楼层 (s) | 5F 满载过站 | M6 目标 J | 最低完成率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0_Collective_I0 | 127.78 | 625.76 | 144.03 | 243.65 | 43.12 | 417.34 | 82.40 | -3.2221 | 1.0000 |
| B1_ETA_I0 | 159.16 | 729.56 | 182.84 | 298.54 | 57.58 | 531.95 | 94.90 | -4.0528 | 1.0000 |
| B1_ETA_I1 | 137.38 | 652.54 | 141.86 | 259.57 | 48.44 | 455.67 | 57.60 | -3.4097 | 1.0000 |
| B2_Predictive_I2 | 135.84 | 655.00 | 111.76 | 247.76 | 54.75 | 479.17 | 39.30 | -3.3738 | 1.0000 |
| B3_MPC_I2 | 105.35 | 483.90 | 91.29 | 169.42 | 60.88 | 311.47 | 35.95 | -2.4258 | 1.0000 |
| MIP_Rolling_I2 | 85.51 | 317.47 | 92.60 | 124.25 | 60.37 | 195.86 | 37.40 | -1.8282 | 1.0000 |
| PPO_Maskable_I2 | 129.82 | 544.10 | 109.68 | 188.01 | 92.65 | 344.82 | 49.55 | -2.8536 | 1.0000 |

守恒与积分校验（全部 7 条策略 × 20 密封种子 = 140 次仿真）：

- `conservation_all_ok = True`；
- `max_queue_integral_err_s = 0.0`（`∫q(t)dt` 与 `Σ(boarding-arrival)` 逐秒一致）；
- 所有策略最低完成率 `min_completion_rate = 1.0`。

## 4. 与基线、规则与优化策略的对比（密封确认集）

- 按 M6 回报 `J`（越高越优）排序：MIP_Rolling_I2 (-1.8282) > B3_MPC_I2 (-2.4258) > PPO_Maskable_I2 (-2.8536) > B0_Collective_I0 (-3.2221) > B2_Predictive_I2 (-3.3738) > B1_ETA_I1 (-3.4097) > B1_ETA_I0 (-4.0528)。
- 最优策略：**MIP_Rolling_I2**；`PPO_Maskable_I2` 排名第 **3/7**。
- `PPO_Maskable_I2` 相对基线 `B1_ETA_I0`：平均等待 -18.4%、
  5F 等待 -40.0%、
  最差楼层 -35.2%、
  M6 目标 J -29.6%。
- `PPO_Maskable_I2` 相对 `B3_MPC_I2`：平均等待 +23.2%、
  5F 等待 +20.1%、
  最差楼层 +10.7%、
  M6 目标 J +17.6%。
- `PPO_Maskable_I2` 相对 `MIP_Rolling_I2`（SCIP β=1.0）：平均等待 +51.8%、
  5F 等待 +18.4%、
  最差楼层 +76.1%、
  M6 目标 J +56.1%。
- **结论**：在密封确认种子上 SCIP 滚动优化（MIP-Rolling）仍优于 Action-Masked PPO。
  这不是实现缺陷，而是由信息与决策结构决定的：MIP-Rolling 在每个决策时刻对全部活跃外呼做
  全局联合优化（含最坏楼层加权项 `β·W_max`），而 PPO 的控制律是 24 维特征的静态映射
  （每条外呼一次承诺），只能用无模型的回合级回报去逼近同一目标，样本效率与最优性都受限于此。

## 5. 分布外（OOD）泛化：午高峰 / 晚高峰 / 单梯故障（密封 OOD 种子 8000..8009）

未重新训练（训练仅见 `morning_peak`、`capacity=9`、三梯在线）：

| 场景 | 策略 | 平均等待 (s) | 5F 等待 (s) | 最差楼层 (s) | M6 目标 J | 最低完成率 |
| --- | --- | --- | --- | --- | --- | --- |
| lunch_peak | B1_ETA_I0 | 50.53 | 89.94 | 269.01 | -1.7070 | 1.0000 |
| lunch_peak | B2_Predictive_I2 | 42.32 | 59.72 | 223.83 | -1.3635 | 1.0000 |
| lunch_peak | B3_MPC_I2 | 34.90 | 40.77 | 126.98 | -0.9029 | 1.0000 |
| lunch_peak | PPO_Maskable_I2 | 46.63 | 54.09 | 176.49 | -1.2331 | 1.0000 |
| evening_peak | B1_ETA_I0 | 36.57 | 24.06 | 42.79 | -0.5757 | 1.0000 |
| evening_peak | B2_Predictive_I2 | 34.77 | 25.85 | 41.83 | -0.5587 | 1.0000 |
| evening_peak | B3_MPC_I2 | 33.85 | 21.35 | 37.03 | -0.5216 | 1.0000 |
| evening_peak | PPO_Maskable_I2 | 37.72 | 31.80 | 50.37 | -0.6338 | 1.0000 |
| morning_peak_outage_car2 | B1_ETA_I0 | 388.91 | 655.08 | 1016.99 | -9.5133 | 1.0000 |
| morning_peak_outage_car2 | B2_Predictive_I2 | 386.42 | 679.68 | 976.84 | -9.4338 | 1.0000 |
| morning_peak_outage_car2 | B3_MPC_I2 | 386.42 | 679.68 | 976.84 | -9.4338 | 1.0000 |
| morning_peak_outage_car2 | PPO_Maskable_I2 | 386.42 | 679.68 | 976.84 | -9.4338 | 1.0000 |

OOD 结论：单梯故障（`disabled_cars = {2}`）下动作掩码严格屏蔽 Car 2，策略退化为单梯派单，
仍然保持 `completion_rate = 1.0` 与 `queue_integral_abs_err_s = 0.0`，说明掩码机制与派单回路在
降级工况下安全；但午/晚高峰等潮汐结构不同的场景上 PPO 的调度质量明显退化（策略只在早高峰下行潮汐
分布上训练过），而规则/优化类基线（B2/B3）由于显式编码潮汐逻辑、无需训练数据，跨场景更稳。

## 6. 推理时延对比（密封确认集，同一进程计时）

| 策略 | 决策次数 | 均值时延 | P95 | 最大 |
| --- | --- | --- | --- | --- |
| `PPO_Maskable_I2`（Actor-Critic MLP，CPU 单样本） | 101390 | 0.1136 ms | 0.1274 ms | 1.3107 ms |
| `MIP_Rolling_I2`（SCIP 6.2.1，time_limit=0.25 s） | 14777（求解 14777 次） | 6.17 ms | 11.14 ms | 107.13 ms |

- 均值时延加速比：**54×**（P95：**87×**）；
- SCIP 遥测：最优率 `99.5%`，时限命中 `70`
  次，最大 gap `7383.5283`，ε-约束松弛 `0` 次
  （本配置未启用 ε-约束，`max_w_cap = None`）。
- 工程含义：MIP-Rolling 的在线求解预算是 **百毫秒级**、需要外部求解器进程/库依赖；
  Action-Masked PPO 的单次决策是 **微秒级** 纯张量运算（可嵌入 PLC/边缘控制器），
  二者构成「最优性 ↔ 实时性」的清晰权衡，而不是互相替换关系。

## 7. 历史开发集参考（1000..1019，非最终确认证据）

> 该集合在早期迭代中用于 Pareto/β 选择与观察，故仅用于透明追溯，不用于宣称最终泛化性能。

| 策略 | 平均等待 (s) | 5F 等待 (s) | 最差楼层 (s) | M6 目标 J |
| --- | --- | --- | --- | --- |
| B0_Collective_I0 | 126.51 | 158.51 | 406.22 | -3.2393 |
| B1_ETA_I0 | 154.13 | 173.57 | 481.52 | -3.8137 |
| B1_ETA_I1 | 137.50 | 162.33 | 419.76 | -3.3739 |
| B2_Predictive_I2 | 133.09 | 133.39 | 444.65 | -3.3017 |
| B3_MPC_I2 | 108.07 | 107.92 | 328.13 | -2.5762 |
| MIP_Rolling_I2 | 90.44 | 102.71 | 216.43 | -1.9906 |
| PPO_Maskable_I2 | 133.10 | 136.89 | 325.37 | -2.9193 |

## 8. 局限与复现说明

1. **绝对性能差距**：PPO 的目标是回合级标量回报，需从随机初始化自学；SCIP 每个决策都在求解
   带 `β·W_max` 公平项的联合指派模型，因此在密封确认集上占优。若需要 DRL 逼近甚至超过 SCIP，
   需要（已预留但未在主实验中启用的）BC 暖启动（`rl.maskable_ppo.collect_expert_decisions` +
   `behavior_clone`）、更大规模训练，或把 SCIP 作为教师做策略蒸馏。
2. **承诺台账**：为消除仿真器在同一状态下反复触发 `decide()` 造成的 10× 冗余决策，
   `dispatch_core` 对每条新外呼只承诺一次（因果台账，被服务即清除）。这缩小了策略可表达的动作空间
   （不能在后续时刻改派），是 PPO 相对 SCIP 的另一处固有劣势。
3. **偏好权重**：M6 目标权重 `(1.0, 0.35, 0.25, 0.15)` 是固定的；PPO 学习的是该标量化的权衡，
   并未像 MIP-Rolling 的 ε-约束那样给出整条 Pareto 前沿。
4. **训练随机性**：单次运行（seed 0）；未做多种子重复训练，因此学习曲线的具体数值会随种子波动。
5. **冻结检查点**：密封确认不重新训练 PPO；检查点在旧仿真器语义下训练、在统一的修正仿真器下评估，属于冻结迁移评估。
6. **复现**：
   - 完整重训（会更新 checkpoint）：`$env:PYTHONPATH='src'; python -B -X utf8 -m src.evaluation.drl_benchmark --train`
   - 仅评估冻结检查点并重生成报告（默认行为，无需额外参数）：`$env:PYTHONPATH='src'; python -B -X utf8 -m src.evaluation.drl_benchmark`
   - 产物：`results/drl/ppo_i2.pt`、`results/drl/drl_benchmark.json`、
     `results/figures/drl_benchmark.png`、`research/DRL_EXPERIMENTS.md`。
