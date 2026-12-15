# 电梯群控文献综述与工程基准

**研究范围**：传统电梯群控（EGCS）已高度成熟，但围绕**“不新增摄像头/传感器（`I0/I1/I2` 有限感知）+ 高校宿舍课表潮汐预测 + 中低层满载过站公平性”**的交叉场景仍具有明确的研究切入点。

## 1. 核心参考文献

1. Crites, R. H., & Barto, A. G. (1995/1998). *Improving Elevator Performance Using Reinforcement Learning* / *Elevator Group Control Using Multiple Reinforcement Learning Agents*. Machine Learning. — https://openalex.org/W2117341272 | https://doi.org/10.1023/a:1007518724497
   - 奠定多梯群控强化学习基准，但未结合高校课表外生潮汐先验。
2. *A Survey of Elevator Control Algorithms: From Classical Dispatching to Deep Reinforcement Learning with an Analytical Queueing Comparison* (2026). — https://doi.org/10.14445/22315373/ijmtt-v72i6p106
   - 对比经典集选/ETA 与 DRL，指出强基线对比的必要性。
3. *Do Weighted Cost Functions Improve Elevator Dispatch Beyond Minimum ETA? A Simulation Search of the Design Space* (2026). — https://doi.org/10.2991/978-94-6239-859-7_11
   - 直接讨论“加权代价函数能否稳定超越最小 ETA”，与本项目 `B1_ETA` vs `B3_MPC`（外呼老化 + 载荷加权）形成对照。
4. *A Hybrid Approach of Imitation Learning and Deep Reinforcement Learning with Direct-Effect Update Interval for Elevator Dispatching* (2026). — https://doi.org/10.1145/3790252
   - 事件驱动直接效应更新间隔，支撑本项目 `PPO_Maskable` 在离散事件仿真事件步上训练。
5. *Camera-Driven Probabilistic Algorithm for Multi-Elevator Systems* (2020). — https://doi.org/10.3390/en13236161
   - 代表“依赖额外视觉传感器”的路线；本项目专门检验**不加装摄像头**时仅靠 `I0/I1/I2` 的性能边界。

## 2. 现行控制对照基准

- 楼栋电梯运行由外部托管服务提供，厂商群控固件代码不对外公开。本项目不猜测特定厂商私有逻辑，而是采用工业界两类标准强基线：**`B0` 全集选控制**与 **`B1` 最小 ETA 派梯（含/不含载荷）**，结合 `I0/I1/I2` 有限感知档位作为统一对照。
- 通过公开运行特征观察（单梯响应 vs. 多梯同停、满载是否直驶）将原型建筑的现行控制定性为单梯就近响应族 `B1_ETA`，该定性假设与参数定义见 `configs/parameters.json`。
