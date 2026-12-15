# Plant Simulation 13 原生建模与实验指南

> **模型**：Tecnomatix Plant Simulation 13.0.0.839 原生模块化 3D 电梯模型 `.Models.CampusLift`（7 个子 Frame / 5 层架构 / SimTalk 1.0 事件闭环）。
> **生成器与实验脚本**：`plant_simulation/simtalk_library.py`、`plant_simulation/build_campus_lift.py`、`plant_simulation/run_ps13_experiments.py`。
> **结果文件**：`results/plant_simulation/ps13_experiments.json`、`results/validation/cross_validation.json`、`results/validation/ps13_scip_closed_loop.json`、`results/figures/ps13_{2d_modular,3d_baseline,3d_optimized,experiments}.png`、`plant_simulation/simtalk/00..09_*.simtalk`。
> **模型文件**：`plant_simulation/models/baseline.spp`（`B1_ETA_I0`）、`plant_simulation/models/optimized.spp`（`B3_MPC_I2`）。
> **说明**：本文数值取自上述结果文件。

---

## 1. 软件环境、许可与模板选型

### 1.1 运行环境与 COM 自动化边界

| 项 | 实测配置 | 代码位置 |
|---|---|---|
| 仿真平台 | Siemens Tecnomatix Plant Simulation **13.0.0.839**（本地已授权，COM 自动化可写模型） | `plant_simulation/simtalk_library.py` 头部注释 |
| 自动化通道 | 隔离 `DispatchEx` Win32 COM 后端 `IsolatedWin32ComBackend`（由 `plant_simulation.bridge_utils.make_isolated_win32_backend(resolved_bridge, model_root=ps_root)` 构造） | `build_campus_lift.py:346`、`run_ps13_experiments.py:316` |
| 桥接层 | 伴随开源仓库 `PlantSimulationBridge`（`https://github.com/AmaneSuzuha000/PlantSimulationBridge`，包名 `psbridge`），通过环境变量 `PLANT_SIM_BRIDGE_ROOT`、`--bridge-root` 或同目录克隆配置；**只读引用**：仅 `ensure_bridge_importable` + 导入 `psbridge.{com.executor,com.win32,config,core.ops}` | `plant_simulation/bridge_utils.py` |
| COM 执行器 | `ComExecutor(name="campuslift-ps13", initializer=pythoncom_initializer, finalizer=pythoncom_finalizer)` | `build_campus_lift.py:343-347` |
| 会话配置 | `BridgeConfig(com_timeout_s=45.0, operation_timeout_s=120.0, allow_model_write=True, auto_save_on_disconnect=False, backend="win32")` | `build_campus_lift.py:334-342` |
| 进程卫生 | 全流程 **零 `taskkill`**、**零 `SetTrustModels`**；COM 实例由隔离后端以 `DispatchEx` 托管并按 `ops.disconnect()` / `executor.close()` 有序释放（`finally` 块）。`verify_new_owned_process` 已验证自动化会话可与已打开的桌面 PS13 GUI 共存（只新增 1 个自身拥有的隐藏实例），不会干扰用户窗口 | `build_campus_lift.py:448-450`、`run_ps13_experiments.py:448-450`、`tests/test_equivalence_and_audit.py` |
| 许可合规 | 仅调用本地已授权 PS13 实例；模板 `.spp` 以 `shutil.copy2` 复制到 `plant_simulation/runs/run_*/` 后**在副本上**构建，绝不改写安装目录模板 | `build_campus_lift.py:327-330` |

> **为什么必须用隔离 `DispatchEx`**：桌面上可能同时打开 PS13 GUI 窗口。隔离后端把自动化实例与交互实例分离，避免 COM `GetActiveObject` 连接到正在编辑的窗口；同时 `auto_save_on_disconnect=False` 保证脚本化载入不会在用户模型上产生隐式保存。

### 1.2 模板选型：从 2D-only 模板迁移到 3D 干净模板

| 方案 | 模板 | 运行目录产物 | 问题 |
|---|---|---|---|
| 早期 2D 尝试 | `DeliveryConcept.spp`（2D-only，仅有 `.Models` 物料流对象，无 3D 视口） | `plant_simulation/runs/run_*/staged_template.spp` | 无法在 Plant Simulation 13 中呈现 3D 井道剖面，`.BuildingFrame._3D` 无 OpenGL 窗口可截图 |
| 最终方案 | `Examples\3D\CarbodyProduction.spp`（通过 `PLANT_SIM_TEMPLATE_SPP` 或 `--template` 指定本地模板路径） | `plant_simulation/runs/run_*/staged_3d_template.spp`、`exp_*/` | 模板自带 `.Models.Demo` 演示子模型，含 `autoexec` 启动弹窗，会污染干净建模 |

**构建规则（`simtalk_library.build_architecture_simtalk`）**：

1. `if existsObject(".Models.Demo") then .Models.Demo.deleteObject; end;` —— **删除模板自带 Demo**，消除 `autoexec` 弹窗与命名空间污染；
2. 仅当 `.Models.CampusLift` 不存在时以 `.MaterialFlow.&Frame.createObject(.Models, 100, 100)` 新建，保证迭代重建**幂等**；
3. 模型主体 `.Models.CampusLift` 是**完全独立、自包含的 3D 模型**：唯一 EventController + 7 个子 Frame + 全部表/方法/变量 + 统计侧的 `.UserInterface.&Chart`（`WaitChart`），不依赖任何外部 `.spp` 或 `.lib`；
4. 所有 3D 几何在 BuildingFrame 中以 `createCuboid` + `_3D.Position/Scale` 显式建立，故模型**在 GUI 中离线打开即可渲染 3D**。

### 1.3 SimTalk 1.0 语言约束

以下 8 条均由 `simtalk_library.validate_simtalk_syntax_offline(methods)` 在**离线静态 lint** 中强制，任一违反即 `raise RuntimeError(f"SimTalk 1.0 offline lint failed: ...")`（`build_campus_lift.py:278-281`），从而在触碰 COM 之前就阻断语法不兼容：

| # | 约束 | 错误写法（PS13 报错/静默失效） | 正确写法（已实测） | lint 规则 |
|---|---|---|---|---|
| 1 | 类实例化前缀 `&` | `.MaterialFlow.Frame.createObject(...)` | `.MaterialFlow.&Frame.createObject(.Models, 100, 100)`、`.InformationFlow.&Method`、`.InformationFlow.&TableFile`、`.InformationFlow.&Variable`、`.UserInterface.&Chart`、`.MaterialFlow.&SingleProc`、`.MaterialFlow.&Buffer` | 代码生成统一经 `build_architecture_simtalk` |
| 2 | 3D 向量必须 `makeArray(x,y,z)` | `obj._3D.Position := [-7.5, 0.0, 0.0]`（`[x,y,z]` 是 SimTalk 2.0 字面量，1.0 不认） | `obj._3D.Position := makeArray(-7.5, 0.0, 0.0)`、`_3D.Scale := makeArray(1.6, 1.6, 2.2)` | `Position\s*:=\s*\[` / `Scale\s*:=\s*\[` |
| 3 | 局部变量名大小写不敏感去重 | `nTotal` 与 `ntotal` 并存 → 变量重复声明 | 局部变量表唯一（如 `nTotal` / `nMidEn` / `nServed` 互不冲突） | `len(var_names) != len(set(var_names))`（全部转小写比较） |
| 4 | 局部变量上限 `<= 31` | 一个方法内声明 32+ 个局部 → 编译截断/报错 | 每个方法局部变量最多 31 个（`CLFinalize` 24 个、`CLDispatch` 29 个、`CLOnCarArrive` 25 个，均在限内） | `len(var_names) > 31` |
| 5 | 仿真时钟必须显式取对象 | `root.EventController.SimTime`（`root` 指向不明确，可能空对象） | `str_to_obj(".Models.CampusLift.EventController").SimTime` | `"root.EventController" in src` |
| 6 | 自调度调用 `methCall` 零参传延时 | `carArr.methCall(dt, ...)`（多参不合法） | `carArr.methCall(dt)`（`dt` 为相对延时秒）、`disp.methCall(dwell)`、`v_step.methCall(v_trips[2, v_r])` | 代码生成统一单参 |
| 7 | 注释与比较符 | `-- 注释`、`a <> b`、`a != b` | 不用 `--` 注释；比较写 `not (a = b)`；`exitloop` 提前退出 | `"--" in src`、`"<>" in src or "!=" in src` |
| 8 | 结构与方法签名 | 缺少 `is/do/end;`、或变量命名为保留字 `log` | 每个方法以 `: boolean` 起头，`is` 段声明、`do` 段实现、`end;` 收尾；日志表取名 `CLLog`/`v_log` 而非 `log` | `startswith(": boolean")`、`is/do/end;`、`\blog\s*:` |

**表格 API 约束（工程实践）**：所有 `TableFile` 在使用前 `ColumnIndex := true`（第 0 行为表头），并以 `while obj.yDim > 0 loop obj.cutRow(obj.yDim); end;` 自尾向上清表，再以 `obj.setDataType(col, "integer"|"real"|"string")` 固定列类型，避免 `CLTrips`/`CLWaiting` 在 700+ 人次写入时发生隐式字符串化。

---

## 2. 五层模块化架构与 7 大子 Frame

### 2.1 五层架构与 7 个子 Frame 的映射

| 层 | 架构层定义 | 本模型承载子 Frame / 对象 | 关键职责与事件入口 |
|---|---|---|---|
| **L1 物理层** | Building / Floor / Elevator / PassengerMU | `BuildingFrame` | 12 块楼板（`createCuboid`，`z=(fl-1)*3.0`）、3 根井道导轨、3 台轿厢（`CLCar0_Wing` / `CLCar1_Mid` / `CLCar2_Mid`）、12 根楼层候梯柱（`FloorQ_1..FloorQ_12`） |
| **L2 事件层** | EventController 离散事件调度 | `.CampusLift.EventController` + `DemandGenerator.CLOnArrival` + `GroupController.CLOnCarArrive` | 到达事件、到站事件、停站驻留自调度（`methCall(dwell)`）；运行采用 `reset → End := T → start` 三段式并轮询 `IsRunning` |
| **L3 控制层** | 派梯策略与状态机 | `DemandGenerator`（`CLTrips`, `CLOnArrival`）+ `GroupController`（`CLParams`, `CLCars`, `CLWaiting`, `CLCallAges`, `CLMipAssign`, `CLDispatch`, `CLOnCarArrive`, `CLFinalize`）+ `StrategyLibrary`（`Strat_B1_ETA_I0`, `Strat_B3_MPC_I2`, `Strat_MIP_External`） | 与 `src/elevator_sim/simulator.py` 逐行对齐的方向性扫掠 FSM、满载过站计数、内选承诺保护 |
| **L4 实验层** | 实验管理与原生统计 | `ExperimentManager`（`CLScenarioTable`, `CLScenarioResults`）+ `StatisticsCenter`（`CLLog`, `CLFloorStats`, `CLRunSummary`, `WaitChart`）+ `CLParams` 参数注入 | 由 `set_ps13_params(...)` 写入 `CLParams` 驱动批量场景；`CLFinalize` 汇总原生指标表 |
| **L5 参数化三维可视化层** | 事件驱动 3D 剖面（不做 3DGS/精密测绘） | `VisualizationCenter.CLUpdate3D` + `StatisticsCenter.KPI_*` 7 个实时变量 | 由 `Enable3D=1` 开关控制，仅事件驱动更新轿厢 `_3D.Position` 与候梯柱 `_3D.Scale` |

> **分层解耦说明**：`CLDispatch` 通过 `par[3, 1]`（Strategy 字符串）动态 `str_to_obj` 选择 `StrategyLibrary` 中的策略方法并 `.execute`（`simtalk_library._method_dispatch`）。更换策略 = 改一个表单元，控制层与物理层零改动。

### 2.2 全对象清单（`build_architecture_simtalk` 逐字对应）

| 父 Frame | 对象名 | PS 类（实例化后缀） | 2D 坐标 (x, y) | 3D 位置 (x, y, z) | 用途 |
|---|---|---|---|---|---|
| `.Models.CampusLift` | `EventController` | `.MaterialFlow.&EventController` | (40, 40) | — | 全局离散事件钟（`SimTime` 唯一来源） |
| `.Models.CampusLift` | `Init` | `.InformationFlow.&Method` | (140, 40) | — | 一键初始化 + 载入 `CLTrips` + 触发 `CLDispatch`/`CLFinalize`/`CLUpdate3D` |
| `.Models.CampusLift` | `BuildingFrame` | `.MaterialFlow.&Frame` | (80, 140) | (0.0, 0.0, 0.0) | L1 物理层 |
| `.Models.CampusLift` | `DemandGenerator` | `.MaterialFlow.&Frame` | (260, 140) | (22.0, 6.0, 0.0) | L3 到达生成 |
| `.Models.CampusLift` | `GroupController` | `.MaterialFlow.&Frame` | (440, 140) | (22.0, 0.0, 0.0) | L3 群控与状态 |
| `.Models.CampusLift` | `StrategyLibrary` | `.MaterialFlow.&Frame` | (620, 140) | (22.0, −6.0, 0.0) | L3 策略库 |
| `.Models.CampusLift` | `StatisticsCenter` | `.MaterialFlow.&Frame` | (260, 280) | (30.0, 0.0, 0.0) | L4 统计与 KPI |
| `.Models.CampusLift` | `VisualizationCenter` | `.MaterialFlow.&Frame` | (440, 280) | (30.0, −6.0, 0.0) | L5 3D 刷新 |
| `.Models.CampusLift` | `ExperimentManager` | `.MaterialFlow.&Frame` | (620, 280) | (30.0, 6.0, 0.0) | L4 场景表 |
| `BuildingFrame` | `CLCar0_Wing` | `.MaterialFlow.&SingleProc` | (80, 100) | (−7.5, 0.0, 0.0)，Scale (1.6, 1.6, 2.2) | 翼楼单梯（CarID 0，`core="wing"`） |
| `BuildingFrame` | `CLCar1_Mid` | `.MaterialFlow.&SingleProc` | (200, 100) | (2.5, 0.0, 0.0)，Scale (1.6, 1.6, 2.2) | 中区梯 1（CarID 1，`core="middle"`） |
| `BuildingFrame` | `CLCar2_Mid` | `.MaterialFlow.&SingleProc` | (320, 100) | (6.5, 0.0, 0.0)，Scale (1.6, 1.6, 2.2) | 中区梯 2（CarID 2，`core="middle"`） |
| `BuildingFrame` | `FloorQ_1` … `FloorQ_12` | `.MaterialFlow.&Buffer` | (60 + (fl−1)·55, 240) | (−2.2, 0.0, (fl−1)·3.0)，Scale (0.85, 0.85, 0.25) | 楼层候梯柱（3D 动态高度） |
| `BuildingFrame` | 12 块楼板 | `_3D.createCuboid` | — | 起点 (0, 0, (fl−1)·3.0)，尺寸 (22.0, 5.0, 0.22) | 楼层几何 |
| `BuildingFrame` | 3 根导轨 | `_3D.createCuboid` | — | 起点 (−7.5 / 2.5 / 6.5, 1.8, 16.5)，尺寸 (0.4, 0.4, 35.0) | 井道导轨 |
| `DemandGenerator` | `CLTrips` | `.InformationFlow.&TableFile` | (80, 80) | — | 客流输入表（`PID, ArrS, Orig, Dest, Core`） |
| `DemandGenerator` | `CLOnArrival` | `.InformationFlow.&Method` | (220, 80) | — | 到达事件：登记 `CLWaiting`、建 `CLCallAges`、触发派梯 |
| `GroupController` | `CLParams` | `.InformationFlow.&TableFile` | (60, 60) | — | 9 项运行时参数（见 §2.3） |
| `GroupController` | `CLCars` | `.InformationFlow.&TableFile` | (180, 60) | — | 13 列轿厢状态表（`CarID, Core, Floor, Dir, AvailS, LoadPax, TargetF, NextTrip, Stops, FloorsMoved, Enabled, InTransit, PrepTarget`） |
| `GroupController` | `CLWaiting` | `.InformationFlow.&TableFile` | (300, 60) | — | 10 列乘客状态表（`PID, ArrS, Orig, Dest, Core, Dir, State, BoardS, AlightS, Bypasses`；`State`: 0 候梯 / 1..3 已在梯 / 9 完成） |
| `GroupController` | `CLCallAges` | `.InformationFlow.&TableFile` | (420, 60) | — | 外呼登记表（`Core, Floor, Dir, PressedAtS, AssignedCar`）——同一时刻同呼只登记一次，是 B1 ETA 平手来源 |
| `GroupController` | `CLMipAssign` | `.InformationFlow.&TableFile` | (540, 60) | — | 外部 SCIP 指派回写表（**4 列：`Core, CarID, Floor, Dir`**；`CarID` 为 0-based，`Core ∈ {"wing","middle"}`） |
| `GroupController` | `CLDispatch` | `.InformationFlow.&Method` | (120, 180) | — | 选策略 → 逐梯 FSM 决定 `TargetF`/`Dir` → 预约 `CLOnCarArrive` |
| `GroupController` | `CLOnCarArrive` | `.InformationFlow.&Method` | (280, 180) | — | 到站：满载过站计数、下客、换向、上客、内选承诺清除、驻留 `dwell`、记 `CLLog` |
| `GroupController` | `CLFinalize` | `.InformationFlow.&Method` | (440, 180) | — | 汇总 `CLRunSummary`（11 指标）与 `CLFloorStats`（12 层×4 列）、写 7 个 KPI |
| `StrategyLibrary` | `Strat_B1_ETA_I0` | `.InformationFlow.&Method` | (80, 100) | — | 现行基准：纯 ETA 最近梯（`I0` 信息级） |
| `StrategyLibrary` | `Strat_B3_MPC_I2` | `.InformationFlow.&Method` | (240, 100) | — | 公平预测软分区（`I2`）：老化优先 + 载荷惩罚 + 软区非对称 + 空梯预置 |
| `StrategyLibrary` | `Strat_MIP_External` | `.InformationFlow.&Method` | (400, 100) | — | **纯外部策略**：先清空 `CLCallAges[5]`，再按 `CLMipAssign(Core, CarID, Floor, Dir)` 逐行覆盖 `AssignedCar := CarID + 1`；不调用 B1 兜底、不清零空闲梯 `CLCars[13, ci]` 预置目标 |
| `StatisticsCenter` | `CLLog` | `.InformationFlow.&TableFile` | (60, 60) | — | 逐乘客完成日志（9 列，含 `WaitS`、`Bypasses`） |
| `StatisticsCenter` | `CLFloorStats` | `.InformationFlow.&TableFile` | (180, 60) | — | 分楼层 `PaxCount / MeanWaitS / Bypasses` |
| `StatisticsCenter` | `CLRunSummary` | `.InformationFlow.&TableFile` | (300, 60) | — | 11 项运行级指标（含 `conservation_ok`） |
| `StatisticsCenter` | `WaitChart` | `.UserInterface.&Chart` | (460, 80) | — | 原生统计图表对象（`.UserInterface` 命名空间，非 `.Models` 内嵌） |
| `StatisticsCenter` | `KPI_Strategy` | `.InformationFlow.&Variable` (string) | (60, 200) | — | 当前策略名（初值 `"B1_ETA_I0"`） |
| `StatisticsCenter` | `KPI_MeanWait` | `.InformationFlow.&Variable` (real) | (160, 200) | — | 全楼平均等待（初值 `0.0`） |
| `StatisticsCenter` | `KPI_5FWait` | `.InformationFlow.&Variable` (real) | (260, 200) | — | 5F 平均等待（初值 `0.0`） |
| `StatisticsCenter` | `KPI_5FBypasses` | `.InformationFlow.&Variable` (integer) | (360, 200) | — | 5F 满载过站（初值 `0`） |
| `StatisticsCenter` | `KPI_WorstFloor` | `.InformationFlow.&Variable` (real) | (460, 200) | — | 最差楼层等待（2F–12F，初值 `0.0`） |
| `StatisticsCenter` | `KPI_Completed` | `.InformationFlow.&Variable` (integer) | (560, 200) | — | 已完成人次（初值 `0`） |
| `StatisticsCenter` | `KPI_Waiting` | `.InformationFlow.&Variable` (integer) | (660, 200) | — | 期末候梯人次（初值 `0`） |
| `VisualizationCenter` | `CLUpdate3D` | `.InformationFlow.&Method` | (120, 100) | — | 事件驱动 3D 刷新（见 §3） |
| `ExperimentManager` | `CLScenarioTable` | `.InformationFlow.&TableFile` | (80, 80) | — | 场景定义表（策略/容量/负载/故障组合） |
| `ExperimentManager` | `CLScenarioResults` | `.InformationFlow.&TableFile` | (240, 80) | — | 场景结果表 |

### 2.3 `.simtalk` 导出清单（`plant_simulation/simtalk/`，便于查阅与追踪）

`export_simtalk_files` 在每次构建时把全部方法体保存为独立 UTF-8 `.simtalk` 文件（`build_campus_lift.py:282`）：

| 文件 | 对应 PS13 对象 | 字节数 | 说明 |
|---|---|---|---|
| `00_build_architecture.simtalk` | 架构构建脚本 | 14061 | 幂等创建 `.Models.CampusLift` + 7 子 Frame + 全部对象 + 12 层几何 + `CLParams` 默认表头/数值 |
| `01_Init.simtalk` | `.Models.CampusLift.Init` | 4946 | 清表建表头 → 逐行程 `methCall(arrival_s)` → `CLDispatch` → `truncate` 时 `CLFinalize(horizon)` → `CLUpdate3D` |
| `02_DemandGenerator__CLOnArrival.simtalk` | `DemandGenerator.CLOnArrival` | 1951 | 到达登记 + 外呼去重登记 + 触发 `CLDispatch` / `CLUpdate3D` |
| `03_StrategyLibrary__Strat_B1_ETA_I0.simtalk` | `StrategyLibrary.Strat_B1_ETA_I0` | 2063 | ETA 成本 = `abs(cf-tf)`（空闲）/ 方向一致直达 / 否则延伸折返 `(extF-cf)+abs(extF-tf)+2.0` |
| `04_StrategyLibrary__Strat_B3_MPC_I2.simtalk` | `StrategyLibrary.Strat_B3_MPC_I2` | 4730 | 老化优先排序 + B1 成本 + 载荷惩罚（`cap:+80.0`、`cap-2:+24.0`、`cap-3:+10.0`）+ 软分区惩罚（`tf<=6 & ci=2 → 12.0`、`tf>6 & ci=3 → 14.0`，超 90 s 老化衰减 `(callAge-90)*0.15`）+ 已指派负载 `1.5×` + 空梯预置（早高峰 `9` / `11` / `6`） |
| `05_StrategyLibrary__Strat_MIP_External.simtalk` | `StrategyLibrary.Strat_MIP_External` | 689 | 纯外部指派覆盖：清空 `CLCallAges[5]` 后按 `(Core, CarID, Floor, Dir)` 写 `AssignedCar := CarID + 1`，不调用 B1 |
| `06_GroupController__CLDispatch.simtalk` | `GroupController.CLDispatch` | 5343 | 策略分派 + 三梯 FSM（内选优先、方向性扫掠、空梯 `PrepTarget`）+ 行程时间 `dt = 2.2 + d*(3.0/1.6)` |
| `07_GroupController__CLOnCarArrive.simtalk` | `GroupController.CLOnCarArrive` | 4867 | 满载过站计数、下客、换向、上客、内选承诺清除、驻留 `dwell = 2.0 + max(2.0, 0.8·nAl + 1.0·nBd) + 2.5` |
| `08_GroupController__CLFinalize.simtalk` | `GroupController.CLFinalize` | 4052 | 守恒校验 `nArr = nDone + nOnb + nWait`、`CLRunSummary` / `CLFloorStats` / KPI 写回 |
| `09_VisualizationCenter__CLUpdate3D.simtalk` | `VisualizationCenter.CLUpdate3D` | 2657 | 3 轿厢 `_3D.Position` + 12 候梯柱 `_3D.Scale` + 实时 KPI |

### 2.4 参数化契约 `CLParams`（零代码改动切换全部运行场景）

| 列 | 参数名 | 类型 | 默认值 | 语义 | 切换效果（无需改 SimTalk） |
|---|---|---|---|---|---|
| 1 | `Floors` | integer | `12` | 楼层数 | 决定 `CLUpdate3D` 刷新行数、`CLFinalize` 分楼层统计上限、`Init` 统计边界 |
| 2 | `Capacity` | integer | `9` | 单梯有效容量（人） | 直接驱动 `CLDispatch` 的 `loadP < cap` 判定、`CLOnCarArrive` 上客阈值、B3 载荷惩罚阈值 |
| 3 | `Strategy` | string | `"B1_ETA_I0"` | `"B1_ETA_I0"` / `"B3_MPC_I2"` / `"MIP_EXTERNAL"` | `CLDispatch` 内 `str_to_obj` 选策略方法；其余分支（`else`）回落 `B1_ETA_I0` |
| 4 | `DisabledCar` | integer | `0` | `0`=无故障；`1/2/3`=CarID 0（翼楼）/1（中区 1）/2（中区 2）退出 | `Init` 置 `CLCars[11, ci] := 0`（Enabled），所有 FSM 与策略循环均跳过该梯 |
| 5 | `CutoffPolicy` | string | `"drain"` | `"drain"`=跑完所有已到达乘客；`"truncate"`=硬截断于 `HorizonS` | `Init` 只调度 `ArrS <= HorizonS + 1e-6` 的行程，且 `CLFinalize(HorizonS)` 保留未完成乘客守恒 |
| 6 | `HorizonS` | real | `3300.0` | 早高峰服务窗口（s） | 同时作为 B3 的 `peakMode` 判定上界（`tNow < HorizonS` 才进入早高峰软分区） |
| 7 | `PeakType` | string | `"morning_peak"` | `"morning_peak"` / `"evening_peak"` | B3 `peakMode = -1 / +1`，决定软区非对称惩罚方向与空梯预置（早高峰 `9/11/6`，晚高峰全部预置 `1`） |
| 8 | `Enable3D` | integer | `1` | `0`=高速无 3D；`1`=每次事件刷新 3D | 批量实验全部以 `Enable3D=0` 跑测（等价且更快），独立模型保存为 `1` |
| 9 | `ActiveMask` | integer | `7` | 位掩码：`7`=三梯全开；`6`=仅中区 2 梯（翼楼停用）；`2`=仅中区 1 梯；`1`=仅翼楼梯 | `Init` 按 `v_mask ∈ {2,4,6,0} → 停翼楼`、`v_mask ∈ {1,4,5,0} → 停中区 1`、`v_mask < 4 → 停中区 2` 计算 `Enabled` |

**注入接口**：`set_ps13_params(executor, backend, ...)` 以**单条 SimTalk 语句**写 9 个单元（`build_campus_lift.py:181-189`），例如：

```text
var p : object := str_to_obj(".Models.CampusLift.GroupController.CLParams");p[1, 1] := 12; p[2, 1] := 9;p[3, 1] := "B3_MPC_I2"; p[4, 1] := 0;p[5, 1] := "drain"; p[6, 1] := 3300.00;p[7, 1] := "morning_peak"; p[8, 1] := 0;p[9, 1] := 7;
```

⇒ 全部 20 种子 × 2 策略、5 档负载、4 类运力/故障、5 种子全尺度 SCIP 闭环，**零次修改模型源码**，仅通过 `CLParams` + `CLTrips` 两张表切换。

---

## 3. 事件驱动 3D 可视化与运行截图

### 3.1 `VisualizationCenter.CLUpdate3D` 的事件驱动机制

`CLUpdate3D` **不是**逐帧动画轮询，而是由三个离散事件点条件触发（`if par[8, 1] = 1 then ... execute; end`）：

| 触发点 | 位置 | 频率 |
|---|---|---|
| 乘客到达 | `DemandGenerator.CLOnArrival` 尾部 | 每次到达 1 次 |
| 轿厢到站 | `GroupController.CLOnCarArrive` 尾部 | 每次到站 1 次 |
| 运行收尾 | `GroupController.CLFinalize` 尾部 | 1 次 |
| 初始化收尾 | `Init` 尾部 | 1 次 |

**3 台轿厢的 3D 位移**（`z` 直接由 `CLCars.Floor` 线性映射，楼层间距 3.0 m）：

```text
c0._3D.Position := makeArray(-7.5, 0.0, (cars[3, 1] - 1) * 3.0);   -- CLCar0_Wing（翼楼）
c1._3D.Position := makeArray( 2.5, 0.0, (cars[3, 2] - 1) * 3.0);   -- CLCar1_Mid（中区 1）
c2._3D.Position := makeArray( 6.5, 0.0, (cars[3, 3] - 1) * 3.0);   -- CLCar2_Mid（中区 2）
```

**12 根动态候梯柱**：对 `fl = 1..Floors` 统计 `State=0`（候梯）且 `Orig=fl` 的人数 `qCnt`，然后

```text
sz := 0.25 + qCnt * 0.28;   if sz > 2.6 then sz := 2.6; end;
str_to_obj("...BuildingFrame.FloorQ_" + to_str(fl))._3D.Scale := makeArray(0.85, 0.85, sz);
```

即**柱高完全由当前候梯人数线性驱动**（未计 `State=1..3` 已在梯者），上限 2.6，使 5F、2F 的排队堆积在 3D 视口中肉眼可辨。

**7 个实时 KPI 变量**：每次刷新同时写回 `KPI_Strategy`、`KPI_MeanWait`（`sumW / nServed`）、`KPI_5FWait`、`KPI_5FBypasses`、`KPI_Completed`、`KPI_Waiting`。其中 `KPI_MeanWait` 在运行中为**已 boarding 者**的滚动均值（`BoardS - ArrS`），`CLFinalize` 写的是**全局终值**，两者口径区分在 `CLRunSummary` 中固定为最终权威值。

### 3.2 Plant Simulation 13 运行截图（DPI 感知 `PrintWindow`）

截图由 `capture_ps13_window(out_path, target_hint)` 完成：`shcore.SetProcessDpiAwareness(2)` → `EnumWindows` 匹配标题含 `Plant Simulation`/`Tecnomatix` 的窗口 → `ShowWindow(SW_MAXIMIZE)` → 子窗口按 `CampusLift` / `BuildingFrame` 最大化 → `user32.PrintWindow(hwnd, dc, 2)`（`PW_RENDERFULLCONTENT`，可捕获 OpenGL 3D 视口）→ `PIL` 存盘。历史采集全部返回 `res=1`（PrintWindow 成功），分辨率 `3200 × 1904`；当前仓库保留三张 `results/figures/ps13_*.png`，最近一次模型重建使用 `--no-shots` 未重写截图元数据字段。

| 截图 | 窗口标题（实测） | 采集条件 | 3D/2D 内容判读 |
|---|---|---|---|
| `results/figures/ps13_2d_modular.png` | `staged_3d_template.spp - Tecnomatix Plant Simulation 13 - .Models.CampusLift` | `Enable3D=1`，`EventController.End = 1500.0` 跑完后 `CampusLift.openDialog` | 顶层 2D 模块化视图：`.Models` 树 + 7 子 Frame 布局（0/22/30 三列）+ `CLParams` 表 + 统计表 |
| `results/figures/ps13_3d_baseline.png` | `staged_3d_template.spp - Tecnomatix Plant Simulation 13 - [.Models.CampusLift.BuildingFrame]` | `Strategy="B1_ETA_I0"`，`End = 1500.0`（即 **t = 25:00**），`BuildingFrame._3D.openWindow` | 3D 井道剖面：翼楼梯（x=−7.5）独立，**中区两梯（x=2.5 与 x=6.5）在低中区聚集串联**——`B1_ETA_I0` 无分区约束，两台同构中区梯依相同 ETA 规则反复扎堆抢同一批下行外呼（bunching），低层候梯柱（2F–6F）明显偏高 |
| `results/figures/ps13_3d_optimized.png` | `staged_3d_template.spp - Tecnomatix Plant Simulation 13 - [.Models.CampusLift.BuildingFrame]` | `Strategy="B3_MPC_I2"`，`End = 1500.0`（**t = 25:00**），同一 `CLTrips`（seed=1000） | 同一时刻：中区两梯**高低分离**——`CLCar1_Mid` 被软区规则拉向 ≤6F、`CLCar2_Mid` 被拉向 >6F（`PrepTarget := 11` vs `6`，`tf<=6 & ci=2 → +12.0`、`tf>6 & ci=3 → +14.0`），低层候梯柱整体更矮、分布更均匀 |

> **t = 25:00 的可视差异为什么"物理正确"**：`End = 1500.0 s` 既覆盖了早高峰的主要到达段（seed=1000 行程窗口 `4.74 s … 3229.91 s`），又尚未进入长尾排空期。`B3_MPC_I2` 的软分区项只在 `peakMode = -1`（`tNow < HorizonS`）且 `nMidEn >= 2` 时生效，因此在 1500 s 这一刻，两条策略的差别**恰好**体现在中区两梯的空间站位与低层柱高上——这是 3D 层不是"装饰性动画"的直接证据。

---

## 4. 独立模型文件与打开/运行方法

| 文件 | 策略（`CLParams[3,1]`） | 其它 `CLParams` | 内含客流 | 文件 |
|---|---|---|---|---|
| `plant_simulation/models/baseline.spp` | **`B1_ETA_I0`**（现行单梯就近响应，`I0` 信息级） | `Floors=12, Capacity=9, DisabledCar=0, CutoffPolicy="drain", HorizonS=3300.0, PeakType="morning_peak", Enable3D=1, ActiveMask=7` | 真实早高峰 `seed=1000`（`generate_peak_trips("morning_peak", default_rng(1000))`，**499 人次**，已写入 `DemandGenerator.CLTrips`） | `baseline.spp` |
| `plant_simulation/models/optimized.spp` | **`B3_MPC_I2`**（公平预测软分区，`I2` 信息级） | 同上（`Enable3D=1`） | 同一 `seed=1000` 499 人次 | `optimized.spp` |

**保存流程（`build_campus_lift.py:419-467`）**：两模型均在 `Enable3D=0` 的高速模式下先完成整段早高峰跑测并与 Python DES 对账（`model_smoke`），随后把 `Enable3D` 设回 `1` 再 `ops.save_model(...)`。因此提供的 `.spp` 打开即带 3D 刷新能力，且 `CLTrips` 是真实客流、非玩具样例。

### 4.1 在 PS13 GUI 中打开（无需 Python、无需 DRL、无需桥接）

1. PS13 `13.0.0.839` → `File ▸ Open` → 选择 `plant_simulation/models/baseline.spp`（或 `optimized.spp`）。
2. 左侧 Class Library 展开 `.Models.CampusLift`，可见 1 个 `EventController` + `Init` + 7 个子 Frame（无 `.Models.Demo`、无 `autoexec` 弹窗）。
3. **方式 A（走 EventController，推荐）**：双击 `EventController` → 确认 `End = 5100.0`（`drain` 模式下须大于最大到达 3300 s + 排空余量）→ `Reset` → `Start`。客流行程由 `Init`/外部写入的 `CLTrips` 驱动；若要重放，直接 `Start` 即可，因为 `CLOnArrival` 通过 `methCall` 由 `Init` 一次性预约。
4. **方式 B（走 Init 方法）**：打开 `.Models.CampusLift.Init` → `Execute`（或 `F5`）→ 该方法会清表重建表头、逐行程 `CLOnArrival.methCall(arrival_s)`、再 `CLDispatch.execute`、`truncate` 时 `CLFinalize(horizon)`、最后 `CLUpdate3D.execute`。
5. **看 3D**：在 `.Models.CampusLift.BuildingFrame` 上右键 → `Open 3D Window`（脚本等价：`.Models.CampusLift.BuildingFrame._3D.openWindow;`）。
6. **看统计**：`StatisticsCenter.CLRunSummary`（`Metric` / `Value` 两列 11 行，第 5 行 `conservation_ok` 必须为 `1`）、`StatisticsCenter.CLFloorStats`（`Floor / PaxCount / MeanWaitS / Bypasses`）、`StatisticsCenter.CLLog`（逐乘客 `WaitS`、`Bypasses`）、`StatisticsCenter.KPI_*` 7 个变量、`StatisticsCenter.WaitChart`。
7. **改参重跑**：只需编辑 `GroupController.CLParams` 任一单元（例如 `[3,1] := "B3_MPC_I2"`、`[2,1] := 8` 改容量、`[4,1] := 2` 停中区 1、`[9,1] := 6` 仅中区 2 梯），然后重复步骤 3/4。

### 4.2 脚本化复现（Plant Simulation 13，需 `--execute --confirm-real-machine`）

```powershell
# 1) 离线干跑：只做 SimTalk 1.0 静态 lint + 导出 .simtalk，不触碰 COM
python -B -X utf8 -m plant_simulation.build_campus_lift

# 2) Plant Simulation 13构建 7 子 Frame 3D 模型 + 8 类确定性微算例交叉验证 + 保存 baseline/optimized.spp + 3D 截图
python -B -X utf8 -m plant_simulation.build_campus_lift --execute --confirm-real-machine

# 3) Plant Simulation 13原生批量实验：20 种子配对 + 负载扫描 + 运力/故障 + PS13<->SCIP 闭环
python -B -X utf8 -m plant_simulation.run_ps13_experiments --execute --confirm-real-machine --seeds 20 --closed-loop-seeds 5
```

---

## 5. 原生 PS13 实验批量结果（取自 `results/plant_simulation/ps13_experiments.json`）

### 5.1 20 种子配对 CRN：早高峰基准 vs 优化（`seeds 1000..1019`，`Enable3D=0`，`capacity=9`）

| 指标 | `B1_ETA_I0`（现行基准） | `B3_MPC_I2`（优化） | 变化 |
|---|---|---|---|
| 全楼平均等待（20 种子均值） | **154.13 s** | **108.07 s** | **−46.06 s（−29.88%）** |
| 5F 平均等待 | **173.57 s** | **107.92 s** | **−65.65 s（−37.82%）** |
| 5F 满载过站（均值） | **102.0** | **51.5** | **−50.5（−49.5%）** |
| 最差楼层等待（2F–12F 均值） | **481.52 s** | **328.13 s** | **−153.39 s（−31.86%）** |
| 守恒校验（20/20 种子 `conservation_ok`） | `true` | `true` | 100% |

补充（Python DES 同轨迹对照，用于跨仿真器验证）：修复后的 Python 事件语义与 SimTalk `CLDispatch` 逐事件对齐（全局核心筒 `dispatch_all`），`B1_ETA_I0` Python 均值 **154.13 s**（配对差 `0.000 s`，TOST 边界 ±1.0 s、`p = 0.0`、90% CI `[0,0]`）；`B3_MPC_I2` Python 均值 **108.07 s**（配对差 `0.000 s`，TOST 等价）；两策略 20/20 种子 5F 等待与 5F 过站逐一相等，原始残差 ≤0.005 s。详见 `research/CROSS_SIMULATOR_VALIDATION.md`。

### 5.2 客流强度敏感性（40%–120%，每档 5 种子均值，原生 PS13）

| 客流强度 | `B1_ETA_I0` 平均等待 | `B3_MPC_I2` 平均等待 | 平均等待变化 | `B1` 5F 等待 | `B3` 5F 等待 | 5F 变化 |
|---|---|---|---|---|---|---|
| 40% | 29.29 s | 26.37 s | −2.92 s（−9.97%） | 29.85 s | 22.18 s | −7.67 s（−25.69%） |
| 60% | 41.61 s | 36.25 s | −5.36 s（−12.88%） | 44.61 s | 33.02 s | −11.59 s（−25.98%） |
| 80% | 97.94 s | 68.56 s | −29.38 s（−30.00%） | 90.09 s | 47.45 s | −42.64 s（−47.33%） |
| 100% | 191.92 s | 123.57 s | −68.35 s（−35.61%） | 224.66 s | 104.44 s | −120.22 s（−53.51%） |
| 120% | 231.85 s | 157.32 s | −74.53 s（−32.15%） | 282.87 s | 150.54 s | −132.33 s（−46.78%） |

**判读**：优化收益随负载单调放大并在 100% 附近达到峰值（平均等待 −35.61%），120% 超载下仍保持 −32.15%；低负载（40%）几乎无副作用（−9.97%），5F 甚至更优（−25.69%）——说明 `B3_MPC_I2` 的软区惩罚不是"用简单场景换复杂场景"的零和交易。

### 5.3 分楼层公平性（2F–12F，20 种子原生 PS13 均值）

| 楼层 | `B1_ETA_I0` (s) | `B3_MPC_I2` (s) | Δ (s) | Δ (%) |
|---|---|---|---|---|
| 1F（下客/上行起点，不参与 `worst_floor`） | 14.44 | 17.85 | +3.41 | +23.61% |
| **2F** | 466.91 | 308.55 | **−158.36** | −33.92% |
| **3F** | 324.00 | 237.22 | **−86.78** | −26.78% |
| **4F** | 256.31 | 149.73 | **−106.58** | −41.58% |
| **5F** | 173.57 | 107.92 | **−65.65** | −37.82% |
| **6F** | 141.90 | 70.80 | **−71.10** | −50.11% |
| 7F | 145.06 | 100.66 | −44.40 | −30.61% |
| 8F | 88.81 | 73.28 | −15.53 | −17.49% |
| 9F | 55.96 | 55.08 | −0.88 | −1.57% |
| **10F** | 42.04 | 47.85 | +5.81 | +13.82% |
| **11F** | 39.29 | 44.76 | +5.47 | +13.92% |
| **12F** | 39.32 | 44.02 | +4.70 | +11.95% |

**公平性判读（诚实披露的权衡）**：低中区（2F–6F）获得 −65.65 s 至 −158.36 s 的**巨幅**改善（−26.78% ~ −50.11%），代价是上三层的 **约 +4.7 ~ +5.8 s** 小幅劣化（+11.95% ~ +13.92%）。这是**帕累托合理**的：1F 与 2F–6F 是早高峰主要候梯人群（下层居住者到达更早、堆积更久），10F–12F 在基准下仅 ~39–42 s 等待（远未达到不公平阈值）。同时最差楼层由 481.52 s 降至 328.13 s，说明"最差层—最好层"极差显著收窄。

### 5.4 运力配置与中区单梯故障压力测试（每场景 5 种子均值）

| 场景 | `ActiveMask` | `DisabledCar` | `B1_ETA_I0` | `B3_MPC_I2` | Δ | 结论 |
|---|---|---|---|---|---|---|
| **3梯正常(1+2)** | 7 | 0 | **161.06 s** | **120.71 s** | −40.35 s（−25.05%） | 正常运力：优化稳定兑现约 1/4 等待削减 |
| **中区单梯故障(1+1)** | 7 | 3 | **417.15 s** | **417.26 s** | +0.11 s（+0.03%） | 运力塌陷：中区仅剩 1 梯、系统进入饱和排队，两策略均被容量瓶颈主导，差异消失（+12.80 pp、+1.60 pp 无统计意义） |
| **仅中区2梯(0+2)** | 6 | 0 | **159.83 s** | **108.88 s** | −50.95 s（−31.88%） | 翼楼停用、中区满编：优化收益**最大**（正是软区+老化起作用的双中区形态） |
| **仅中区1梯(0+1)** | 2 | 0 | **549.68 s** | **546.46 s** | −3.22 s（−0.59%） | 单梯绝对容量不足，任何调度均无法弥补（≈9 分钟等待），进一步佐证**运力优先于调度**的管理含义 |

**工程结论**：`B3_MPC_I2` 的价值区间是"双中区梯同时在线（`ActiveMask=7` 或 `6`）"，即本宿舍楼（1+2 双核心筒）的**正常**运行形态；在单梯饱和故障下它不劣化（+0.03% 噪声级），不会雪上加霜。

---

## 6. PS13 ↔ SCIP 6.2.1 闭环架构与实测结果

### 6.1 表交换闭环（`run_ps13_experiments._run_scip_closed_loop_ps13`）

```text
┌──────────────────────── Plant Simulation 13.0.0.839（Plant Simulation 13 COM） ─────────────────────────┐
│  EventController 以 fixed 10 s 网格步进：t_target = 10, 20, 30, ...（step_s = 10.0）         │
│      │                                                                                   │
│      ├─ 状态读出（COM read_table_range / evaluate）                                        │
│      │    GroupController.CLCars     1..3 行 × 13 列  → floor/dir/load/car_calls/avail/prep │
│      │    GroupController.CLCallAges 1..n 行 × 5 列   → (Core, Floor, Dir, PressedAtS)      │
│      │    GroupController.CLWaiting  1..n 行 × 7 列   → State∈{2,3} 即 "已指派内选" → car_calls│
│      │    EventController.SimTime  → 兼容数值 与 hh:mm(:ss) 文本解析                       │
│      ▼                                                                                   │
│  SCIP 6.2.1 (pyscipopt) solve_mip_exact(alpha=1.0, beta=1.0, gamma=0.05,                 │
│      max_calls_per_car=3, time_limit_s=0.25, 取最老 5 个 middle 外呼窗口)                   │
│      ▼                                                                                   │
│  可行性校验（res["feasible"] and res["max_cons_violation"] == 0.0）；不可行/空指派→贪心兜底   │
│      ▼                                                                                   │
│  写回 GroupController.CLMipAssign（Core / CarID / Floor / Dir 四列）与空闲车 CLCars[13] 预置    │
│      │     再执行 CLDispatch.execute                                                        │
│      │     StrategyLibrary.Strat_MIP_External：纯外部策略，先清空上一轮 CLCallAges[5]，      │
│      │     再按 (Core, Floor, Dir) 逐行覆盖 AssignedCar := CarID + 1（不调用 B1 兜底）      │
│      ▼                                                                                   │
│  PS13 原生执行到达/上客/下客/驻留，进入下一 10 s 决策点；wing 外呼直接指派 Car 0           │
└──────────────────────────────────────────────────────────────────────────────────────────┘
```

**场景**：`morning_peak` 全早高峰、三梯双核心筒、`capacity=9`、`cutoff_policy="drain"`，配对 CRN 种子 **`1000..1004`（5 个）**，共 **2,496 人次**。同轨迹先跑 PS13 原生 `B1_ETA_I0`，再跑 `MIP_EXTERNAL` 闭环，同时用 Python DES 事件驱动 `MIPRollingPolicy(beta=1.0, gamma=0.05, time_limit_s=0.25)` 跑同一行程做三路对照。

### 6.2 闭环实测指标（取自 `results/validation/ps13_scip_closed_loop.json`）

| 指标 | 实测值 |
|---|---|
| 种子数 / 仿真人次 `n_trips_total` | 5 / **2,496** |
| 决策步长 `step_s` | 10.0 s（固定网格） |
| 控制网格周期 `control_grid_epochs` | **1,646** |
| 有呼叫的决策周期 `decision_epochs_with_calls` | **1,183** |
| SCIP 求解次数 `scip_solves` | **1,022** |
| SCIP 求得最优 `scip_optimal_count` | **1,018 / 1,022（99.61%）** |
| 可行性校验通过 `feasibility_checks_passed` | **1,021 / 1,022（99.90%）** |
| 贪心兜底次数 `fallback_count` | **3**（1 次不可行 + 2 次空指派） |
| 平均 / P95 / 最大求解耗时 | **6.296 / 12.516 / 79.17 ms** |
| `PS13 B1_ETA_I0` 平均等待 | **161.06 s**（5F 177.35 s，最差层 476.20 s，5F 过站 119.4） |
| `PS13 B1_ETA_I0` 完成 / 守恒 | 2,496 完成，`all_conservation_ok = true` |
| **PS13 ↔ SCIP 闭环平均等待** | **93.16 s**（**−42.16%**） |
| **PS13 ↔ SCIP 闭环 5F 平均等待** | **92.80 s**（**−47.67%**） |
| **PS13 ↔ SCIP 闭环最差楼层** | **215.74 s**（**−54.70%**） |
| **PS13 ↔ SCIP 闭环 5F 满载过站** | **42.2**（**−64.66%**） |
| 闭环完成 / 守恒 | 2,496 完成，`all_conservation_ok = true` |
| Python 事件驱动 `MIP-Rolling` 平均等待 | **93.54 s**（5F 99.22 s，最差层 225.29 s，5F 过站 47.2） |

| Seed | 人次 | PS13 `B1` (s) | PS13 ↔ SCIP (s) | 相对 `B1` | Python MIP (s) | SCIP 求解 / 最优 |
|---|---|---|---|---|---|---|
| 1000 | 499 | 158.68 | 105.12 | −33.75% | 97.59 | 197 / 197 |
| 1001 | 468 | 121.13 | 71.21 | −41.21% | 63.99 | 221 / 220 |
| 1002 | 532 | 211.09 | 118.25 | −43.98% | 130.63 | 204 / 203 |
| 1003 | 503 | 152.10 | 84.61 | −44.38% | 80.24 | 203 / 201 |
| 1004 | 494 | 162.32 | 86.59 | −46.65% | 95.25 | 197 / 197 |

**判读**：在全早高峰、2,496 人次、1,022 次求解的真实 COM 闭环中，SCIP 滚动优化把 PS13 原生平均等待从 **161.06 s** 压到 **93.16 s（−42.16%）**，5F 等待 −47.67%，最差楼层 −54.70%，5F 满载过站 −64.66%，且完成数与守恒全部成立；同轨迹 Python 事件驱动 MIP 均值 **93.54 s**，与闭环差 −0.41%，差异来自固定 10 s 网格与事件触发重解的决策时点不同。求解平均 6.296 ms（P95 12.516 ms，最大 79.17 ms），远低于 10 s 决策周期；固定网格限时求解的运行间差异（见 `CROSS_SIMULATOR_VALIDATION.md` §5.3）已披露。

---

## 7. 复现命令与验证摘要

### 7.1 命令

```powershell
# 离线静态 lint + .simtalk 导出（不触碰 COM，无需 Plant Simulation）
python -B -X utf8 -m plant_simulation.build_campus_lift

# Plant Simulation 13 构建 + 8 类确定性微算例 + 保存 baseline.spp / optimized.spp + 3D 截图
python -B -X utf8 -m plant_simulation.build_campus_lift --execute --confirm-real-machine

# Plant Simulation 13 批量实验 + SCIP 闭环
python -B -X utf8 -m plant_simulation.run_ps13_experiments --execute --confirm-real-machine --seeds 20 --closed-loop-seeds 5

# 仓库回归测试（不依赖 PS13，29 项）
python -B -X utf8 -m pytest -q -p no:cacheprovider
```

### 7.2 验证摘要

- **原生运行**：Plant Simulation `13.0.0.839`，隔离 `DispatchEx` COM，可与已打开的用户 GUI 共存，会话自动释放，不修改安装模板。
- **模型结构**：删除模板 Demo 的独立 `.Models.CampusLift`，7 个子 Frame + 5 层架构；全部 SimTalk 1.0 方法通过离线 lint 并导出 10 份 `.simtalk`。
- **独立模型**：[baseline.spp](models/baseline.spp) 与 [optimized.spp](models/optimized.spp) 可在 GUI 中直接打开运行，含 seed=1000 早高峰客流。
- **原生实验结果**：20 种子平均等待 `154.13 s → 108.07 s`，5F `173.57 → 107.92 s`，5F 满载过站 `102.0 → 51.5`，最差楼层 `481.52 → 328.13 s`；Python/PS13 同轨迹 TOST 等价（±1.0 s，`p=0.0`，20/20 种子一致）。
- **可视化**：事件驱动 3D（3 轿厢 + 12 候梯柱 + 7 KPI）及 3 张 `3200×1904` 运行截图。
- **闭环联动**：PS13 ↔ SCIP 6.2.1 全尺度 5 种子共 1,022 次求解、1,018 次最优（99.61%）、1,021/1,022 可行性通过，平均等待 `161.06 → 93.16 s`（−42.16%），5F `177.35 → 92.80 s`（−47.67%），最差楼层 `476.20 → 215.74 s`（−54.70%），守恒校验通过。

> 总结：模块化原生 `.spp`、事件驱动 3D、SimTalk 1.0 事件闭环与原生实验管理均已在 Plant Simulation 13 `13.0.0.839` 上验证；跨仿真器一致性结果见 `research/CROSS_SIMULATOR_VALIDATION.md`。
