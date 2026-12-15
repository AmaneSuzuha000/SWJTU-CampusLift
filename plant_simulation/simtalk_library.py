"""Plant Simulation 13 原生模块化 3D 架构与 SimTalk 1.0 类库生成器。

严格适配 Tecnomatix Plant Simulation 13.0.0.839 API：
  - 3D 干净模板：CarbodyProduction.spp（删除原 Demo 后构建独立 .Models.CampusLift）；
  - 7 大模块化子 Frame：BuildingFrame / DemandGenerator / GroupController /
    StrategyLibrary / StatisticsCenter / VisualizationCenter / ExperimentManager；
  - 3D 向量统一使用 makeArray(x, y, z)，严禁使用 SimTalk 2.0 数组字面量 [x,y,z]；
  - 严格对齐 src/elevator_sim/simulator.py 的方向性扫掠 FSM、满载过站与内选承诺保护，
    以及 B1_ETA_I0、B3_MPC_I2 与外部 SCIP MIP-Rolling 闭环表接口（CLMipAssign）。
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT_FRAME = ".Models.CampusLift"

SUBFRAMES = (
    "BuildingFrame",
    "DemandGenerator",
    "GroupController",
    "StrategyLibrary",
    "StatisticsCenter",
    "VisualizationCenter",
    "ExperimentManager",
)


def build_architecture_simtalk(root_frame: str = ROOT_FRAME, n_floors: int = 12) -> str:
    """生成构建完整 3D 模块化类库结构与参数化 12 层 3 井道剖面几何的 SimTalk 1.0 脚本。"""
    lines = [
        "var f : object;",
        "var ec : object;",
        "var sf : object;",
        "var obj : object;",
        "var bf : object;",
        "var fl : integer;",
        "var zf : real;",
        'if not existsObject(".Models.CampusLift") then',
        "  f := .MaterialFlow.&Frame.createObject(.Models, 100, 100);",
        '  f.Name := "CampusLift";',
        "  ec := .MaterialFlow.&EventController.createObject(f, 40, 40);",
        "else",
        f'  f := str_to_obj("{root_frame}");',
        "end;",
        'if existsObject(".Models.Demo") then',
        "  .Models.Demo.deleteObject;",
        "end;",
        f'if not existsObject("{root_frame}.Init") then',
        "  obj := .InformationFlow.&Method.createObject(f, 140, 40);",
        '  obj.Name := "Init";',
        "end;",
    ]

    sub_layout = [
        ("BuildingFrame", 80, 140, 0.0, 0.0, 0.0),
        ("DemandGenerator", 260, 140, 22.0, 6.0, 0.0),
        ("GroupController", 440, 140, 22.0, 0.0, 0.0),
        ("StrategyLibrary", 620, 140, 22.0, -6.0, 0.0),
        ("StatisticsCenter", 260, 280, 30.0, 0.0, 0.0),
        ("VisualizationCenter", 440, 280, 30.0, -6.0, 0.0),
        ("ExperimentManager", 620, 280, 30.0, 6.0, 0.0),
    ]
    for name, x2d, y2d, x3, y3, z3 in sub_layout:
        lines.extend([
            f'if not existsObject("{root_frame}.{name}") then',
            f"  sf := .MaterialFlow.&Frame.createObject(f, {x2d}, {y2d});",
            f'  sf.Name := "{name}";',
            f"  sf._3D.Position := makeArray({x3}, {y3}, {z3});",
            "end;",
        ])

    # BuildingFrame: 12 块楼板 + 3 根井道导轨 + 3 台轿厢 + 12 个楼层候梯柱
    lines.extend([
        f'bf := str_to_obj("{root_frame}.BuildingFrame");',
        f"for fl := 1 to {int(n_floors)} loop",
        "  zf := (fl - 1) * 3.0;",
        "  bf._3D.createCuboid(makeArray(0.0, 0.0, zf), makeArray(22.0, 5.0, 0.22));",
        "next;",
        "bf._3D.createCuboid(makeArray(-7.5, 1.8, 16.5), makeArray(0.4, 0.4, 35.0));",
        "bf._3D.createCuboid(makeArray(2.5, 1.8, 16.5), makeArray(0.4, 0.4, 35.0));",
        "bf._3D.createCuboid(makeArray(6.5, 1.8, 16.5), makeArray(0.4, 0.4, 35.0));",
    ])

    cars_3d = [
        ("CLCar0_Wing", 80, 100, -7.5, 0.0, 0.0),
        ("CLCar1_Mid", 200, 100, 2.5, 0.0, 0.0),
        ("CLCar2_Mid", 320, 100, 6.5, 0.0, 0.0),
    ]
    for cname, cx, cy, x3, y3, z3 in cars_3d:
        lines.extend([
            f'if not existsObject("{root_frame}.BuildingFrame.{cname}") then',
            f"  obj := .MaterialFlow.&SingleProc.createObject(bf, {cx}, {cy});",
            f'  obj.Name := "{cname}";',
            f"  obj._3D.Position := makeArray({x3}, {y3}, {z3});",
            "  obj._3D.Scale := makeArray(1.6, 1.6, 2.2);",
            "end;",
        ])

    for fl in range(1, int(n_floors) + 1):
        z3 = (fl - 1) * 3.0
        lines.extend([
            f'if not existsObject("{root_frame}.BuildingFrame.FloorQ_{fl}") then',
            f"  obj := .MaterialFlow.&Buffer.createObject(bf, {60 + (fl - 1) * 55}, 240);",
            f'  obj.Name := "FloorQ_{fl}";',
            f"  obj._3D.Position := makeArray(-2.2, 0.0, {z3:.1f});",
            "  obj._3D.Scale := makeArray(0.85, 0.85, 0.25);",
            "end;",
        ])

    # 子 Frame 内所有对象规格
    sub_objects = [
        ("DemandGenerator", "CLTrips", ".InformationFlow.&TableFile", 80, 80),
        ("DemandGenerator", "CLOnArrival", ".InformationFlow.&Method", 220, 80),
        ("GroupController", "CLParams", ".InformationFlow.&TableFile", 60, 60),
        ("GroupController", "CLCars", ".InformationFlow.&TableFile", 180, 60),
        ("GroupController", "CLWaiting", ".InformationFlow.&TableFile", 300, 60),
        ("GroupController", "CLCallAges", ".InformationFlow.&TableFile", 420, 60),
        ("GroupController", "CLMipAssign", ".InformationFlow.&TableFile", 540, 60),
        ("GroupController", "CLDispatch", ".InformationFlow.&Method", 120, 180),
        ("GroupController", "CLOnCarArrive", ".InformationFlow.&Method", 280, 180),
        ("GroupController", "CLFinalize", ".InformationFlow.&Method", 440, 180),
        ("StrategyLibrary", "Strat_B1_ETA_I0", ".InformationFlow.&Method", 80, 100),
        ("StrategyLibrary", "Strat_B3_MPC_I2", ".InformationFlow.&Method", 240, 100),
        ("StrategyLibrary", "Strat_MIP_External", ".InformationFlow.&Method", 400, 100),
        ("StatisticsCenter", "CLLog", ".InformationFlow.&TableFile", 60, 60),
        ("StatisticsCenter", "CLFloorStats", ".InformationFlow.&TableFile", 180, 60),
        ("StatisticsCenter", "CLRunSummary", ".InformationFlow.&TableFile", 300, 60),
        ("StatisticsCenter", "WaitChart", ".UserInterface.&Chart", 460, 80),
        ("VisualizationCenter", "CLUpdate3D", ".InformationFlow.&Method", 120, 100),
        ("ExperimentManager", "CLScenarioTable", ".InformationFlow.&TableFile", 80, 80),
        ("ExperimentManager", "CLScenarioResults", ".InformationFlow.&TableFile", 240, 80),
    ]
    for sub, name, cls, x2d, y2d in sub_objects:
        lines.extend([
            f'if not existsObject("{root_frame}.{sub}.{name}") then',
            f'  sf := str_to_obj("{root_frame}.{sub}");',
            f"  obj := {cls}.createObject(sf, {x2d}, {y2d});",
            f'  obj.Name := "{name}";',
            "end;",
        ])

    kpi_vars = [
        ("KPI_Strategy", "string", 60, 200, '"B1_ETA_I0"'),
        ("KPI_MeanWait", "real", 160, 200, "0.0"),
        ("KPI_5FWait", "real", 260, 200, "0.0"),
        ("KPI_5FBypasses", "integer", 360, 200, "0"),
        ("KPI_WorstFloor", "real", 460, 200, "0.0"),
        ("KPI_Completed", "integer", 560, 200, "0"),
        ("KPI_Waiting", "integer", 660, 200, "0"),
    ]
    for vname, dtype, x2d, y2d, init_v in kpi_vars:
        lines.extend([
            f'if not existsObject("{root_frame}.StatisticsCenter.{vname}") then',
            f'  sf := str_to_obj("{root_frame}.StatisticsCenter");',
            f"  obj := .InformationFlow.&Variable.createObject(sf, {x2d}, {y2d});",
            f'  obj.Name := "{vname}";',
            f'  obj.DataType := "{dtype}";',
            f"  obj.Value := {init_v};",
            "end;",
        ])

    # 初始化默认 CLParams 表头与数值（供独立打开即运行）
    lines.extend([
        f'obj := str_to_obj("{root_frame}.GroupController.CLParams");',
        "while obj.yDim > 0 loop obj.cutRow(obj.yDim); end;",
        "obj.ColumnIndex := true;",
        'obj[1, 0] := "Floors"; obj.setDataType(1, "integer");',
        'obj[2, 0] := "Capacity"; obj.setDataType(2, "integer");',
        'obj[3, 0] := "Strategy"; obj.setDataType(3, "string");',
        'obj[4, 0] := "DisabledCar"; obj.setDataType(4, "integer");',
        'obj[5, 0] := "CutoffPolicy"; obj.setDataType(5, "string");',
        'obj[6, 0] := "HorizonS"; obj.setDataType(6, "real");',
        'obj[7, 0] := "PeakType"; obj.setDataType(7, "string");',
        'obj[8, 0] := "Enable3D"; obj.setDataType(8, "integer");',
        'obj[9, 0] := "ActiveMask"; obj.setDataType(9, "integer");',
        f"obj[1, 1] := {int(n_floors)};",
        "obj[2, 1] := 9;",
        'obj[3, 1] := "B1_ETA_I0";',
        "obj[4, 1] := 0;",
        'obj[5, 1] := "drain";',
        "obj[6, 1] := 3300.0;",
        'obj[7, 1] := "morning_peak";',
        "obj[8, 1] := 1;",
        "obj[9, 1] := 7;",
    ])
    return "\n".join(lines) + "\n"


def _method_init(r: str) -> str:
    return f''': boolean
is
  v_r : integer;
  v_cars : object;
  v_wt : object;
  v_ages : object;
  v_log : object;
  v_trips : object;
  v_step : object;
  v_par : object;
  v_disp : object;
  v_fin : object;
  v_vis : object;
  v_mask : integer;
  v_dis : integer;
  v_en : integer;
  v_ci : integer;
  v_cutoff : string;
  v_hor : real;
do
  v_par := str_to_obj("{r}.GroupController.CLParams");
  v_cars := str_to_obj("{r}.GroupController.CLCars");
  v_wt := str_to_obj("{r}.GroupController.CLWaiting");
  v_ages := str_to_obj("{r}.GroupController.CLCallAges");
  v_log := str_to_obj("{r}.StatisticsCenter.CLLog");
  v_trips := str_to_obj("{r}.DemandGenerator.CLTrips");
  v_step := str_to_obj("{r}.DemandGenerator.CLOnArrival");
  v_disp := str_to_obj("{r}.GroupController.CLDispatch");
  v_fin := str_to_obj("{r}.GroupController.CLFinalize");
  v_vis := str_to_obj("{r}.VisualizationCenter.CLUpdate3D");

  v_dis := v_par[4, 1];
  v_cutoff := v_par[5, 1];
  v_hor := v_par[6, 1];
  v_mask := v_par[9, 1];

  while v_cars.yDim > 0 loop v_cars.cutRow(v_cars.yDim); end;
  v_cars.ColumnIndex := true;
  v_cars[1, 0] := "CarID"; v_cars.setDataType(1, "integer");
  v_cars[2, 0] := "Core"; v_cars.setDataType(2, "string");
  v_cars[3, 0] := "Floor"; v_cars.setDataType(3, "integer");
  v_cars[4, 0] := "Dir"; v_cars.setDataType(4, "integer");
  v_cars[5, 0] := "AvailS"; v_cars.setDataType(5, "real");
  v_cars[6, 0] := "LoadPax"; v_cars.setDataType(6, "integer");
  v_cars[7, 0] := "TargetF"; v_cars.setDataType(7, "integer");
  v_cars[8, 0] := "NextTrip"; v_cars.setDataType(8, "integer");
  v_cars[9, 0] := "Stops"; v_cars.setDataType(9, "integer");
  v_cars[10, 0] := "FloorsMoved"; v_cars.setDataType(10, "integer");
  v_cars[11, 0] := "Enabled"; v_cars.setDataType(11, "integer");
  v_cars[12, 0] := "InTransit"; v_cars.setDataType(12, "integer");
  v_cars[13, 0] := "PrepTarget"; v_cars.setDataType(13, "integer");

  for v_ci := 1 to 3 loop
    v_cars[1, v_ci] := v_ci - 1;
    if v_ci = 1 then v_cars[2, v_ci] := "wing"; else v_cars[2, v_ci] := "middle"; end;
    v_cars[3, v_ci] := 1;
    v_cars[4, v_ci] := 0;
    v_cars[5, v_ci] := 0.0;
    v_cars[6, v_ci] := 0;
    v_cars[7, v_ci] := 1;
    v_cars[8, v_ci] := 0;
    v_cars[9, v_ci] := 0;
    v_cars[10, v_ci] := 0;
    v_en := 1;
    if v_dis = v_ci then v_en := 0; end;
    if v_ci = 1 and (v_mask = 2 or v_mask = 4 or v_mask = 6 or v_mask = 0) then v_en := 0; end;
    if v_ci = 2 and (v_mask = 1 or v_mask = 4 or v_mask = 5 or v_mask = 0) then v_en := 0; end;
    if v_ci = 3 and (v_mask < 4) then v_en := 0; end;
    v_cars[11, v_ci] := v_en;
    v_cars[12, v_ci] := 0;
    v_cars[13, v_ci] := 0;
  next;

  while v_wt.yDim > 0 loop v_wt.cutRow(v_wt.yDim); end;
  v_wt.ColumnIndex := true;
  v_wt[1, 0] := "PID"; v_wt.setDataType(1, "integer");
  v_wt[2, 0] := "ArrS"; v_wt.setDataType(2, "real");
  v_wt[3, 0] := "Orig"; v_wt.setDataType(3, "integer");
  v_wt[4, 0] := "Dest"; v_wt.setDataType(4, "integer");
  v_wt[5, 0] := "Core"; v_wt.setDataType(5, "string");
  v_wt[6, 0] := "Dir"; v_wt.setDataType(6, "integer");
  v_wt[7, 0] := "State"; v_wt.setDataType(7, "integer");
  v_wt[8, 0] := "BoardS"; v_wt.setDataType(8, "real");
  v_wt[9, 0] := "AlightS"; v_wt.setDataType(9, "real");
  v_wt[10, 0] := "Bypasses"; v_wt.setDataType(10, "integer");

  while v_ages.yDim > 0 loop v_ages.cutRow(v_ages.yDim); end;
  v_ages.ColumnIndex := true;
  v_ages[1, 0] := "Core"; v_ages.setDataType(1, "string");
  v_ages[2, 0] := "Floor"; v_ages.setDataType(2, "integer");
  v_ages[3, 0] := "Dir"; v_ages.setDataType(3, "integer");
  v_ages[4, 0] := "PressedAtS"; v_ages.setDataType(4, "real");
  v_ages[5, 0] := "AssignedCar"; v_ages.setDataType(5, "integer");

  while v_log.yDim > 0 loop v_log.cutRow(v_log.yDim); end;
  v_log.ColumnIndex := true;
  v_log[1, 0] := "PID"; v_log.setDataType(1, "integer");
  v_log[2, 0] := "ArrS"; v_log.setDataType(2, "real");
  v_log[3, 0] := "Orig"; v_log.setDataType(3, "integer");
  v_log[4, 0] := "Dest"; v_log.setDataType(4, "integer");
  v_log[5, 0] := "Core"; v_log.setDataType(5, "string");
  v_log[6, 0] := "BoardS"; v_log.setDataType(6, "real");
  v_log[7, 0] := "AlightS"; v_log.setDataType(7, "real");
  v_log[8, 0] := "WaitS"; v_log.setDataType(8, "real");
  v_log[9, 0] := "Bypasses"; v_log.setDataType(9, "integer");

  v_r := 1;
  while v_r <= v_trips.yDim loop
    if not (v_cutoff = "truncate") or v_trips[2, v_r] <= v_hor + 0.000001 then
      v_step.methCall(v_trips[2, v_r]);
    end;
    v_r := v_r + 1;
  end;

  v_disp.execute;
  if v_cutoff = "truncate" then
    v_fin.methCall(v_hor);
  end;
  if v_par[8, 1] = 1 then
    v_vis.execute;
  end;
  return true;
end;
'''


def _method_on_arrival(r: str) -> str:
    return f''': boolean
is
  tr : object;
  cars : object;
  wt : object;
  ages : object;
  par : object;
  disp : object;
  vis : object;
  ec : object;
  idx : integer;
  row : integer;
  orig : integer;
  dest : integer;
  d : integer;
  core : string;
  tNow : real;
  ai : integer;
  found : integer;
do
  ec := str_to_obj("{r}.EventController");
  tNow := ec.SimTime;
  par := str_to_obj("{r}.GroupController.CLParams");
  if par[5, 1] = "truncate" and tNow > par[6, 1] + 0.000001 then
    return true;
  end;
  cars := str_to_obj("{r}.GroupController.CLCars");
  tr := str_to_obj("{r}.DemandGenerator.CLTrips");
  wt := str_to_obj("{r}.GroupController.CLWaiting");
  ages := str_to_obj("{r}.GroupController.CLCallAges");
  idx := cars[8, 1] + 1;
  cars[8, 1] := idx;
  if idx <= tr.yDim then
    orig := tr[3, idx];
    dest := tr[4, idx];
    core := tr[5, idx];
    if dest > orig then d := 1; else d := -1; end;
    row := wt.yDim + 1;
    wt[1, row] := tr[1, idx];
    wt[2, row] := tr[2, idx];
    wt[3, row] := orig;
    wt[4, row] := dest;
    wt[5, row] := core;
    wt[6, row] := d;
    wt[7, row] := 0;
    wt[8, row] := -1.0;
    wt[9, row] := -1.0;
    wt[10, row] := 0;

    found := 0;
    for ai := 1 to ages.yDim loop
      if ages[1, ai] = core and ages[2, ai] = orig and ages[3, ai] = d then
        found := 1;
        exitloop;
      end;
    next;
    if found = 0 then
      ai := ages.yDim + 1;
      ages[1, ai] := core;
      ages[2, ai] := orig;
      ages[3, ai] := d;
      ages[4, ai] := tNow;
      ages[5, ai] := 0;
    end;
  end;
  disp := str_to_obj("{r}.GroupController.CLDispatch");
  disp.execute;
  if par[8, 1] = 1 then
    vis := str_to_obj("{r}.VisualizationCenter.CLUpdate3D");
    vis.execute;
  end;
  return true;
end;
'''


def _method_strat_b1_eta_i0(r: str) -> str:
    return f''': boolean
is
  cars : object;
  wt : object;
  ages : object;
  ai : integer;
  ci : integer;
  wi : integer;
  core : string;
  tf : integer;
  td : integer;
  cf : integer;
  cd : integer;
  bestCi : integer;
  bestCost : real;
  cost : real;
  extF : integer;
  ccF : integer;
do
  cars := str_to_obj("{r}.GroupController.CLCars");
  wt := str_to_obj("{r}.GroupController.CLWaiting");
  ages := str_to_obj("{r}.GroupController.CLCallAges");

  for ci := 1 to 3 loop
    cars[13, ci] := 0;
  next;

  for ai := 1 to ages.yDim loop
    core := ages[1, ai];
    tf := ages[2, ai];
    td := ages[3, ai];
    bestCi := 0;
    bestCost := 1000000000.0;
    for ci := 1 to 3 loop
      if cars[11, ci] = 1 and cars[2, ci] = core then
        cf := cars[3, ci];
        cd := cars[4, ci];
        if cd = 0 then
          cost := abs(cf - tf);
        elseif cd = 1 then
          if td = 1 and tf >= cf then
            cost := tf - cf;
          else
            extF := cf;
            for wi := 1 to wt.yDim loop
              if wt[7, wi] = ci then
                ccF := wt[4, wi];
                if ccF > extF then extF := ccF; end;
              end;
            next;
            if td = -1 and tf > extF then extF := tf; end;
            cost := (extF - cf) + abs(extF - tf) + 2.0;
          end;
        else
          if td = -1 and tf <= cf then
            cost := cf - tf;
          else
            extF := cf;
            for wi := 1 to wt.yDim loop
              if wt[7, wi] = ci then
                ccF := wt[4, wi];
                if ccF < extF then extF := ccF; end;
              end;
            next;
            if td = 1 and tf < extF then extF := tf; end;
            cost := (cf - extF) + abs(tf - extF) + 2.0;
          end;
        end;
        if cost < bestCost then
          bestCost := cost;
          bestCi := ci;
        end;
      end;
    next;
    ages[5, ai] := bestCi;
  next;
  return true;
end;
'''


def _method_strat_b3_mpc_i2(r: str) -> str:
    return f''': boolean
is
  cars : object;
  wt : object;
  ages : object;
  par : object;
  ec : object;
  i : integer;
  j : integer;
  ci : integer;
  core : string;
  tf : integer;
  td : integer;
  cf : integer;
  cd : integer;
  cap : integer;
  bestCi : integer;
  bestCost : real;
  cost : real;
  extF : integer;
  tNow : real;
  callAge : real;
  pen : real;
  peakMode : integer;
  nMidEn : integer;
  pickAi : integer;
  maxAge : real;
  nTotal : integer;
do
  ec := str_to_obj("{r}.EventController");
  tNow := ec.SimTime;
  par := str_to_obj("{r}.GroupController.CLParams");
  cars := str_to_obj("{r}.GroupController.CLCars");
  wt := str_to_obj("{r}.GroupController.CLWaiting");
  ages := str_to_obj("{r}.GroupController.CLCallAges");
  cap := par[2, 1];

  peakMode := 0;
  if par[7, 1] = "morning_peak" and tNow < par[6, 1] then
    peakMode := -1;
  elseif par[7, 1] = "evening_peak" and tNow < par[6, 1] then
    peakMode := 1;
  end;

  nMidEn := 0;
  if cars[11, 2] = 1 then nMidEn := nMidEn + 1; end;
  if cars[11, 3] = 1 then nMidEn := nMidEn + 1; end;

  nTotal := ages.yDim;
  for i := 1 to nTotal loop
    ages[5, i] := 0;
  next;

  for j := 1 to nTotal loop
    pickAi := 0;
    maxAge := -1.0;
    for i := 1 to nTotal loop
      if ages[5, i] = 0 then
        callAge := tNow - ages[4, i];
        if callAge > maxAge then
          maxAge := callAge;
          pickAi := i;
        end;
      end;
    next;
    if pickAi = 0 then exitloop; end;

    core := ages[1, pickAi];
    tf := ages[2, pickAi];
    td := ages[3, pickAi];
    callAge := tNow - ages[4, pickAi];
    bestCi := 0;
    bestCost := 1000000000.0;

    for ci := 1 to 3 loop
      if cars[11, ci] = 1 and cars[2, ci] = core then
        cf := cars[3, ci];
        cd := cars[4, ci];

        if cd = 0 then
          cost := abs(cf - tf);
        elseif cd = 1 then
          if td = 1 and tf >= cf then
            cost := tf - cf;
          else
            extF := cf;
            for i := 1 to wt.yDim loop
              if wt[7, i] = ci and wt[4, i] > extF then extF := wt[4, i]; end;
            next;
            if td = -1 and tf > extF then extF := tf; end;
            cost := (extF - cf) + abs(extF - tf) + 2.0;
          end;
        else
          if td = -1 and tf <= cf then
            cost := cf - tf;
          else
            extF := cf;
            for i := 1 to wt.yDim loop
              if wt[7, i] = ci and wt[4, i] < extF then extF := wt[4, i]; end;
            next;
            if td = 1 and tf < extF then extF := tf; end;
            cost := (cf - extF) + abs(tf - extF) + 2.0;
          end;
        end;

        if cars[6, ci] >= cap then
          cost := cost + 80.0;
        elseif cars[6, ci] >= cap - 2 then
          cost := cost + 24.0;
        elseif cars[6, ci] >= cap - 3 then
          cost := cost + 10.0;
        end;

        if peakMode = -1 and core = "middle" and nMidEn >= 2 and td = -1 then
          pen := 0.0;
          if tf <= 6 and ci = 2 then pen := 12.0; end;
          if tf > 6 and ci = 3 then pen := 14.0; end;
          if pen > 0.0 and callAge > 90.0 then
            if (callAge - 90.0) * 0.15 > 12.0 then
              pen := pen - 12.0;
            else
              pen := pen - (callAge - 90.0) * 0.15;
            end;
            if pen < 0.0 then pen := 0.0; end;
          end;
          cost := cost + pen;
        end;

        extF := 0;
        for i := 1 to nTotal loop
          if ages[5, i] = ci then extF := extF + 1; end;
        next;
        cost := cost + 1.5 * extF;

        if cost < bestCost then
          bestCost := cost;
          bestCi := ci;
        end;
      end;
    next;
    ages[5, pickAi] := bestCi;
  next;

  for ci := 1 to 3 loop
    cars[13, ci] := 0;
    if cars[11, ci] = 1 and cars[4, ci] = 0 and cars[6, ci] = 0 then
      extF := 0;
      for i := 1 to ages.yDim loop
        if ages[5, i] = ci then extF := 1; exitloop; end;
      next;
      if extF = 0 then
        for i := 1 to wt.yDim loop
          if wt[7, i] = ci then extF := 1; exitloop; end;
        next;
      end;
      if extF = 0 then
        if peakMode = -1 then
          if ci = 1 then
            cars[13, ci] := 9;
          elseif nMidEn >= 2 then
            if ci = 2 then cars[13, ci] := 11; else cars[13, ci] := 6; end;
          else
            cars[13, ci] := 9;
          end;
        elseif peakMode = 1 then
          cars[13, ci] := 1;
        end;
      end;
    end;
  next;
  return true;
end;
'''


def _method_strat_mip_external(r: str) -> str:
    return f''': boolean
is
  ages : object;
  mip : object;
  ai : integer;
  mi : integer;
  matched : integer;
do
  ages := str_to_obj("{r}.GroupController.CLCallAges");
  mip := str_to_obj("{r}.GroupController.CLMipAssign");
  for ai := 1 to ages.yDim loop
    ages[5, ai] := 0;
  next;
  if mip.yDim = 0 then
    return true;
  end;
  for ai := 1 to ages.yDim loop
    matched := 0;
    for mi := 1 to mip.yDim loop
      if mip[1, mi] = ages[1, ai] and mip[3, mi] = ages[2, ai] and mip[4, mi] = ages[3, ai] then
        ages[5, ai] := mip[2, mi] + 1;
        matched := 1;
        exitloop;
      end;
    next;
  next;
  return true;
end;
'''


def _method_dispatch(r: str) -> str:
    return f''': boolean
is
  cars : object;
  wt : object;
  ages : object;
  par : object;
  carArr : object;
  strat : object;
  ci : integer;
  i : integer;
  tNow : real;
  curF : integer;
  curD : integer;
  loadP : integer;
  cap : integer;
  nxtF : integer;
  ccAbove : integer;
  ccBelow : integer;
  ccHere : integer;
  ccNear : integer;
  ccNearDist : integer;
  upAbove : integer;
  dnAbove : integer;
  dnBelow : integer;
  upBelow : integer;
  hereDn : integer;
  hereUp : integer;
  f : integer;
  d : integer;
  dt : real;
do
  tNow := str_to_obj("{r}.EventController").SimTime;
  par := str_to_obj("{r}.GroupController.CLParams");
  if par[5, 1] = "truncate" and tNow > par[6, 1] + 0.000001 then
    return true;
  end;
  cars := str_to_obj("{r}.GroupController.CLCars");
  wt := str_to_obj("{r}.GroupController.CLWaiting");
  ages := str_to_obj("{r}.GroupController.CLCallAges");
  carArr := str_to_obj("{r}.GroupController.CLOnCarArrive");
  cap := par[2, 1];

  if par[3, 1] = "B3_MPC_I2" then
    strat := str_to_obj("{r}.StrategyLibrary.Strat_B3_MPC_I2");
  elseif par[3, 1] = "MIP_EXTERNAL" then
    strat := str_to_obj("{r}.StrategyLibrary.Strat_MIP_External");
  else
    strat := str_to_obj("{r}.StrategyLibrary.Strat_B1_ETA_I0");
  end;
  strat.execute;

  for ci := 1 to 3 loop
    if cars[11, ci] = 1 and cars[12, ci] = 0 and cars[5, ci] <= tNow + 0.000001 then
      curF := cars[3, ci];
      curD := cars[4, ci];
      loadP := cars[6, ci];

      ccAbove := 999; ccBelow := -1; ccHere := 0; ccNear := -1; ccNearDist := 999;
      for i := 1 to wt.yDim loop
        if wt[7, i] = ci then
          f := wt[4, i];
          if f = curF then ccHere := 1; end;
          if f > curF and f < ccAbove then ccAbove := f; end;
          if f < curF and f > ccBelow then ccBelow := f; end;
          d := abs(f - curF);
          if d < ccNearDist or (d = ccNearDist and (ccNear < 0 or f < ccNear)) then
            ccNearDist := d; ccNear := f;
          end;
        end;
      next;

      upAbove := 999; dnAbove := -1; dnBelow := -1; upBelow := 999;
      hereDn := 0; hereUp := 0;
      if loadP < cap then
        for i := 1 to ages.yDim loop
          if ages[5, i] = ci then
            f := ages[2, i];
            d := ages[3, i];
            if f = curF then
              if d = -1 then hereDn := 1; else hereUp := 1; end;
            elseif f > curF then
              if d = 1 and f < upAbove then upAbove := f; end;
              if d = -1 and f > dnAbove then dnAbove := f; end;
            else
              if d = -1 and f > dnBelow then dnBelow := f; end;
              if d = 1 and f < upBelow then upBelow := f; end;
            end;
          end;
        next;
      end;

      nxtF := -1;
      if loadP > 0 then
        if curD >= 0 and ccAbove < 999 then
          curD := 1;
        elseif ccBelow > 0 then
          curD := -1;
        elseif ccAbove < 999 then
          curD := 1;
        end;
        if ccHere = 1 then
          nxtF := curF;
        elseif curD = 1 and hereUp = 1 then
          nxtF := curF;
        elseif curD = -1 and hereDn = 1 then
          nxtF := curF;
        elseif curD = 1 then
          nxtF := ccAbove;
          if upAbove < nxtF then nxtF := upAbove; end;
          if nxtF >= 999 then nxtF := ccNear; end;
        elseif curD = -1 then
          nxtF := ccBelow;
          if dnBelow > nxtF then nxtF := dnBelow; end;
          if nxtF <= 0 then nxtF := ccNear; end;
        else
          nxtF := ccNear;
        end;
      else
        if curD = 1 and hereUp = 1 then
          nxtF := curF; curD := 1;
        elseif curD = -1 and hereDn = 1 then
          nxtF := curF; curD := -1;
        elseif hereDn = 1 then
          nxtF := curF; curD := -1;
        elseif hereUp = 1 then
          nxtF := curF; curD := 1;
        elseif curD >= 0 and (upAbove < 999 or dnAbove > 0) then
          curD := 1;
          if upAbove < 999 then nxtF := upAbove; else nxtF := dnAbove; end;
        elseif curD <= 0 and (dnBelow > 0 or upBelow < 999) then
          curD := -1;
          if dnBelow > 0 then nxtF := dnBelow; else nxtF := upBelow; end;
        elseif upAbove < 999 or dnAbove > 0 then
          curD := 1;
          if upAbove < 999 then nxtF := upAbove; else nxtF := dnAbove; end;
        elseif dnBelow > 0 or upBelow < 999 then
          curD := -1;
          if dnBelow > 0 then nxtF := dnBelow; else nxtF := upBelow; end;
        else
          f := cars[13, ci];
          if f > 0 and not (f = curF) then
            if f > curF then curD := 1; else curD := -1; end;
            nxtF := f;
          else
            curD := 0;
            nxtF := -1;
          end;
        end;
      end;

      cars[4, ci] := curD;
      if nxtF > 0 then
        d := abs(nxtF - curF);
        if d = 0 then
          dt := 0.0;
        else
          dt := 2.2 + d * (3.0 / 1.6);
        end;
        cars[7, ci] := nxtF;
        cars[5, ci] := tNow + dt;
        cars[12, ci] := 1;
        carArr.methCall(dt);
      end;
    end;
  next;
  return true;
end;
'''


def _method_on_car_arrive(r: str) -> str:
    return f''': boolean
is
  ci : integer;
  fl : integer;
  prevF : integer;
  tNow : real;
  ec : object;
  cars : object;
  wt : object;
  ages : object;
  par : object;
  v_log : object;
  disp : object;
  vis : object;
  wi : integer;
  ai : integer;
  lr : integer;
  nAl : integer;
  nBd : integer;
  cap : integer;
  dwell : real;
  trf : real;
  sDir : integer;
  hasUp : integer;
  hasDn : integer;
  remHere : integer;
  hasAboveCC : integer;
do
  ec := str_to_obj("{r}.EventController");
  tNow := ec.SimTime;
  par := str_to_obj("{r}.GroupController.CLParams");
  if par[5, 1] = "truncate" and tNow > par[6, 1] + 0.000001 then
    return true;
  end;
  cars := str_to_obj("{r}.GroupController.CLCars");
  wt := str_to_obj("{r}.GroupController.CLWaiting");
  ages := str_to_obj("{r}.GroupController.CLCallAges");
  v_log := str_to_obj("{r}.StatisticsCenter.CLLog");
  disp := str_to_obj("{r}.GroupController.CLDispatch");
  cap := par[2, 1];

  for ci := 1 to 3 loop
    if cars[11, ci] = 1 and cars[12, ci] = 1 and cars[5, ci] <= tNow + 0.000001 then
      prevF := cars[3, ci];
      fl := cars[7, ci];
      if cars[6, ci] >= cap and not (fl = prevF) then
        if fl > prevF then sDir := 1; else sDir := -1; end;
        for wi := 1 to wt.yDim loop
          if wt[7, wi] = 0 and wt[5, wi] = cars[2, ci] and wt[6, wi] = sDir then
            if (fl > prevF and wt[3, wi] > prevF and wt[3, wi] < fl) or (fl < prevF and wt[3, wi] > fl and wt[3, wi] < prevF) then
              wt[10, wi] := wt[10, wi] + 1;
            end;
          end;
        next;
      end;
      cars[10, ci] := cars[10, ci] + abs(fl - prevF);
      cars[3, ci] := fl;
      cars[12, ci] := 0;
      if cars[13, ci] = fl then cars[13, ci] := 0; end;

      nAl := 0; nBd := 0;
      for wi := 1 to wt.yDim loop
        if wt[7, wi] = ci and wt[4, wi] = fl then
          wt[7, wi] := 9;
          wt[9, wi] := tNow;
          cars[6, ci] := cars[6, ci] - 1;
          nAl := nAl + 1;
          lr := v_log.yDim + 1;
          v_log[1, lr] := wt[1, wi];
          v_log[2, lr] := wt[2, wi];
          v_log[3, lr] := wt[3, wi];
          v_log[4, lr] := wt[4, wi];
          v_log[5, lr] := wt[5, wi];
          v_log[6, lr] := wt[8, wi];
          v_log[7, lr] := tNow;
          v_log[8, lr] := wt[8, wi] - wt[2, wi];
          v_log[9, lr] := wt[10, wi];
        end;
      next;

      if cars[6, ci] = 0 then
        hasUp := 0; hasDn := 0;
        for wi := 1 to wt.yDim loop
          if wt[7, wi] = 0 and wt[5, wi] = cars[2, ci] and wt[3, wi] = fl then
            if wt[6, wi] = 1 then hasUp := 1; else hasDn := 1; end;
          end;
        next;
        if cars[4, ci] = 1 and hasUp = 1 then
          sDir := 1;
        elseif cars[4, ci] = -1 and hasDn = 1 then
          sDir := -1;
        elseif hasDn = 1 and hasUp = 0 then
          sDir := -1;
        elseif hasUp = 1 and hasDn = 0 then
          sDir := 1;
        elseif hasDn = 1 then
          sDir := -1;
        elseif hasUp = 1 then
          sDir := 1;
        else
          sDir := 0;
        end;
      else
        hasAboveCC := 0;
        for wi := 1 to wt.yDim loop
          if wt[7, wi] = ci and wt[4, wi] > fl then
            hasAboveCC := 1; exitloop;
          end;
        next;
        if hasAboveCC = 1 then sDir := 1; else sDir := -1; end;
      end;
      cars[4, ci] := sDir;

      if not (sDir = 0) then
        remHere := 0;
        for wi := 1 to wt.yDim loop
          if wt[7, wi] = 0 and wt[5, wi] = cars[2, ci] and wt[3, wi] = fl and wt[6, wi] = sDir then
            if cars[6, ci] < cap then
              wt[7, wi] := ci;
              wt[8, wi] := tNow;
              cars[6, ci] := cars[6, ci] + 1;
              nBd := nBd + 1;
            else
              wt[10, wi] := wt[10, wi] + 1;
              remHere := remHere + 1;
            end;
          end;
        next;
        if remHere = 0 then
          ai := ages.yDim;
          while ai >= 1 loop
            if ages[1, ai] = cars[2, ci] and ages[2, ai] = fl and ages[3, ai] = sDir then
              ages.cutRow(ai);
            end;
            ai := ai - 1;
          end;
        end;
      end;

      if nAl > 0 or nBd > 0 then
        cars[9, ci] := cars[9, ci] + 1;
        trf := nAl * 0.8 + nBd * 1.0;
        if trf < 2.0 then trf := 2.0; end;
        dwell := 2.0 + trf + 2.5;
      else
        dwell := 0.0;
      end;
      cars[5, ci] := tNow + dwell;
      disp.methCall(dwell);
    end;
  next;

  if par[8, 1] = 1 then
    vis := str_to_obj("{r}.VisualizationCenter.CLUpdate3D");
    vis.execute;
  end;
  return true;
end;
'''


def _method_finalize(r: str) -> str:
    return f''': boolean
is
  wt : object;
  cars : object;
  par : object;
  fs : object;
  rs : object;
  v_vis : object;
  wi : integer;
  fl : integer;
  nArr : integer;
  nDone : integer;
  nOnb : integer;
  nWait : integer;
  nServed : integer;
  sumWait : real;
  flCnt : integer;
  flSum : real;
  flByp : integer;
  flMean : real;
  worstFl : real;
  w5f : real;
  byp5f : integer;
  totStops : integer;
  totFloors : integer;
  consOk : integer;
  ci : integer;
do
  par := str_to_obj("{r}.GroupController.CLParams");
  wt := str_to_obj("{r}.GroupController.CLWaiting");
  cars := str_to_obj("{r}.GroupController.CLCars");
  fs := str_to_obj("{r}.StatisticsCenter.CLFloorStats");
  rs := str_to_obj("{r}.StatisticsCenter.CLRunSummary");

  nArr := wt.yDim;
  nDone := 0; nOnb := 0; nWait := 0; nServed := 0; sumWait := 0.0;
  for wi := 1 to nArr loop
    if wt[7, wi] = 9 then
      nDone := nDone + 1;
    elseif wt[7, wi] = 0 then
      nWait := nWait + 1;
    else
      nOnb := nOnb + 1;
    end;
    if wt[8, wi] >= 0.0 then
      nServed := nServed + 1;
      sumWait := sumWait + (wt[8, wi] - wt[2, wi]);
    end;
  next;

  while fs.yDim > 0 loop fs.cutRow(fs.yDim); end;
  fs.ColumnIndex := true;
  fs[1, 0] := "Floor"; fs.setDataType(1, "integer");
  fs[2, 0] := "PaxCount"; fs.setDataType(2, "integer");
  fs[3, 0] := "MeanWaitS"; fs.setDataType(3, "real");
  fs[4, 0] := "Bypasses"; fs.setDataType(4, "integer");

  worstFl := 0.0; w5f := 0.0; byp5f := 0;
  for fl := 1 to par[1, 1] loop
    flCnt := 0; flSum := 0.0; flByp := 0;
    for wi := 1 to nArr loop
      if wt[3, wi] = fl then
        flByp := flByp + wt[10, wi];
        if wt[8, wi] >= 0.0 then
          flCnt := flCnt + 1;
          flSum := flSum + (wt[8, wi] - wt[2, wi]);
        end;
      end;
    next;
    if flCnt > 0 then flMean := flSum / flCnt; else flMean := 0.0; end;
    fs[1, fl] := fl;
    fs[2, fl] := flCnt;
    fs[3, fl] := flMean;
    fs[4, fl] := flByp;
    if fl >= 2 and flMean > worstFl then worstFl := flMean; end;
    if fl = 5 then w5f := flMean; byp5f := flByp; end;
  next;

  totStops := 0; totFloors := 0;
  for ci := 1 to 3 loop
    totStops := totStops + cars[9, ci];
    totFloors := totFloors + cars[10, ci];
  next;
  if nArr = nDone + nOnb + nWait then consOk := 1; else consOk := 0; end;

  while rs.yDim > 0 loop rs.cutRow(rs.yDim); end;
  rs.ColumnIndex := true;
  rs[1, 0] := "Metric"; rs.setDataType(1, "string");
  rs[2, 0] := "Value"; rs.setDataType(2, "real");
  rs[1, 1] := "n_arrived"; rs[2, 1] := nArr;
  rs[1, 2] := "n_completed"; rs[2, 2] := nDone;
  rs[1, 3] := "n_onboard"; rs[2, 3] := nOnb;
  rs[1, 4] := "n_waiting"; rs[2, 4] := nWait;
  rs[1, 5] := "conservation_ok"; rs[2, 5] := consOk;
  if nServed > 0 then
    rs[1, 6] := "mean_wait_s"; rs[2, 6] := sumWait / nServed;
  else
    rs[1, 6] := "mean_wait_s"; rs[2, 6] := 0.0;
  end;
  rs[1, 7] := "mean_wait_5f_s"; rs[2, 7] := w5f;
  rs[1, 8] := "bypasses_5f"; rs[2, 8] := byp5f;
  rs[1, 9] := "worst_floor_wait_s"; rs[2, 9] := worstFl;
  rs[1, 10] := "total_stops"; rs[2, 10] := totStops;
  rs[1, 11] := "total_floors_traveled"; rs[2, 11] := totFloors;

  str_to_obj("{r}.StatisticsCenter.KPI_Strategy").Value := par[3, 1];
  str_to_obj("{r}.StatisticsCenter.KPI_MeanWait").Value := rs[2, 6];
  str_to_obj("{r}.StatisticsCenter.KPI_5FWait").Value := w5f;
  str_to_obj("{r}.StatisticsCenter.KPI_5FBypasses").Value := byp5f;
  str_to_obj("{r}.StatisticsCenter.KPI_WorstFloor").Value := worstFl;
  str_to_obj("{r}.StatisticsCenter.KPI_Completed").Value := nDone;
  str_to_obj("{r}.StatisticsCenter.KPI_Waiting").Value := nWait;

  if par[8, 1] = 1 then
    v_vis := str_to_obj("{r}.VisualizationCenter.CLUpdate3D");
    v_vis.execute;
  end;
  return true;
end;
'''


def _method_update_3d(r: str) -> str:
    return f''': boolean
is
  cars : object;
  wt : object;
  par : object;
  c0 : object;
  c1 : object;
  c2 : object;
  qObj : object;
  fl : integer;
  wi : integer;
  qCnt : integer;
  nDone : integer;
  nWait : integer;
  nServed : integer;
  sumW : real;
  w5Cnt : integer;
  w5Sum : real;
  byp5 : integer;
  sz : real;
do
  par := str_to_obj("{r}.GroupController.CLParams");
  cars := str_to_obj("{r}.GroupController.CLCars");
  wt := str_to_obj("{r}.GroupController.CLWaiting");
  c0 := str_to_obj("{r}.BuildingFrame.CLCar0_Wing");
  c1 := str_to_obj("{r}.BuildingFrame.CLCar1_Mid");
  c2 := str_to_obj("{r}.BuildingFrame.CLCar2_Mid");

  c0._3D.Position := makeArray(-7.5, 0.0, (cars[3, 1] - 1) * 3.0);
  c1._3D.Position := makeArray(2.5, 0.0, (cars[3, 2] - 1) * 3.0);
  c2._3D.Position := makeArray(6.5, 0.0, (cars[3, 3] - 1) * 3.0);

  for fl := 1 to par[1, 1] loop
    qCnt := 0;
    for wi := 1 to wt.yDim loop
      if wt[7, wi] = 0 and wt[3, wi] = fl then
        qCnt := qCnt + 1;
      end;
    next;
    qObj := str_to_obj("{r}.BuildingFrame.FloorQ_" + to_str(fl));
    sz := 0.25 + qCnt * 0.28;
    if sz > 2.6 then sz := 2.6; end;
    qObj._3D.Scale := makeArray(0.85, 0.85, sz);
  next;

  nDone := 0; nWait := 0; nServed := 0; sumW := 0.0; w5Cnt := 0; w5Sum := 0.0; byp5 := 0;
  for wi := 1 to wt.yDim loop
    if wt[7, wi] = 9 then nDone := nDone + 1; end;
    if wt[7, wi] = 0 then nWait := nWait + 1; end;
    if wt[8, wi] >= 0.0 then
      nServed := nServed + 1;
      sumW := sumW + (wt[8, wi] - wt[2, wi]);
      if wt[3, wi] = 5 then
        w5Cnt := w5Cnt + 1;
        w5Sum := w5Sum + (wt[8, wi] - wt[2, wi]);
      end;
    end;
    if wt[3, wi] = 5 then byp5 := byp5 + wt[10, wi]; end;
  next;

  str_to_obj("{r}.StatisticsCenter.KPI_Strategy").Value := par[3, 1];
  if nServed > 0 then
    str_to_obj("{r}.StatisticsCenter.KPI_MeanWait").Value := sumW / nServed;
  else
    str_to_obj("{r}.StatisticsCenter.KPI_MeanWait").Value := 0.0;
  end;
  if w5Cnt > 0 then
    str_to_obj("{r}.StatisticsCenter.KPI_5FWait").Value := w5Sum / w5Cnt;
  else
    str_to_obj("{r}.StatisticsCenter.KPI_5FWait").Value := 0.0;
  end;
  str_to_obj("{r}.StatisticsCenter.KPI_5FBypasses").Value := byp5;
  str_to_obj("{r}.StatisticsCenter.KPI_Completed").Value := nDone;
  str_to_obj("{r}.StatisticsCenter.KPI_Waiting").Value := nWait;
  return true;
end;
'''


def build_all_methods(root_frame: str = ROOT_FRAME) -> dict[str, str]:
    """返回全部模块化 SimTalk 1.0 方法（完整路径 -> 方法体源码）。"""
    r = root_frame
    return {
        f"{r}.Init": _method_init(r),
        f"{r}.DemandGenerator.CLOnArrival": _method_on_arrival(r),
        f"{r}.StrategyLibrary.Strat_B1_ETA_I0": _method_strat_b1_eta_i0(r),
        f"{r}.StrategyLibrary.Strat_B3_MPC_I2": _method_strat_b3_mpc_i2(r),
        f"{r}.StrategyLibrary.Strat_MIP_External": _method_strat_mip_external(r),
        f"{r}.GroupController.CLDispatch": _method_dispatch(r),
        f"{r}.GroupController.CLOnCarArrive": _method_on_car_arrive(r),
        f"{r}.GroupController.CLFinalize": _method_finalize(r),
        f"{r}.VisualizationCenter.CLUpdate3D": _method_update_3d(r),
    }


def export_simtalk_files(out_dir: Path, root_frame: str = ROOT_FRAME) -> list[Path]:
    """导出全部 SimTalk 1.0 方法及建构脚本到独立 .simtalk 文件，便于查阅与追踪。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    arch_path = out_dir / "00_build_architecture.simtalk"
    arch_path.write_text(build_architecture_simtalk(root_frame), encoding="utf-8")
    written.append(arch_path)
    for idx, (full_path, body) in enumerate(build_all_methods(root_frame).items(), 1):
        short = full_path.replace(f"{root_frame}.", "").replace(".", "__")
        p = out_dir / f"{idx:02d}_{short}.simtalk"
        p.write_text(body, encoding="utf-8")
        written.append(p)
    return written


def validate_simtalk_syntax_offline(methods: dict[str, str]) -> list[str]:
    """离线静态校验 SimTalk 1.0 语法规则，返回错误列表（空列表 = 通过）。"""
    errors: list[str] = []
    for path, src in methods.items():
        if not src.lstrip().startswith(": boolean"):
            errors.append(f"{path}: must start with ': boolean'")
        if "\nis\n" not in src or "\ndo\n" not in src or not src.rstrip().endswith("end;"):
            errors.append(f"{path}: missing SimTalk 1.0 is/do/end; structure")
        if re.search(r"\bvar\s+log\b|\blog\s*:", src):
            errors.append(f"{path}: forbidden reserved variable name 'log'")
        if "--" in src:
            errors.append(f"{path}: forbidden '--' comment in SimTalk 1.0")
        if "<>" in src or "!=" in src:
            errors.append(f"{path}: use 'not (a = b)' instead of '<>' or '!='")
        if re.search(r"Position\s*:=\s*\[|Scale\s*:=\s*\[", src):
            errors.append(f"{path}: use makeArray(...) instead of [...] literal")
        if "root.EventController" in src:
            errors.append(f"{path}: use explicit .Models.CampusLift.EventController instead of root.EventController")
        head = src.split("\ndo\n", 1)[0]
        var_names = [
            ln.split(":", 1)[0].strip().lower()
            for ln in head.splitlines()
            if ":" in ln and not ln.strip().startswith(":")
        ]
        if len(var_names) > 31:
            errors.append(f"{path}: {len(var_names)} local variables exceeds SimTalk 1.0 safe limit (31)")
        if len(var_names) != len(set(var_names)):
            errors.append(f"{path}: case-insensitive duplicate local variable name detected")
    return errors
