"""Plant Simulation 13 原生模块化 3D 电梯模型构建、运行截图采集与 8 类确定性交叉验证。

主要功能：
  1. 使用 3D 干净模板 CarbodyProduction.spp，清除模板 Demo，构建 7 个模块化子 Frame：
     BuildingFrame / DemandGenerator / GroupController / StrategyLibrary /
     StatisticsCenter / VisualizationCenter / ExperimentManager；
  2. 构建并保存两个可独立运行、策略不同的模型：
     - plant_simulation/models/baseline.spp  -> B1_ETA_I0（初始就近派梯，载入早高峰 seed=1000）
     - plant_simulation/models/optimized.spp -> B3_MPC_I2（公平预测软分区优化，同早高峰 seed=1000）
  3. 导出全部 .simtalk 源码至 plant_simulation/simtalk/；
  4. 执行 8 类确定性微算例（含空梯先上 10F 再扫掠 5F、窗口截断未完成乘客守恒），
     使用预先设定的误差容限 DET_WAIT_TOL_S = 1e-3 s 逐例核对 Plant Simulation 13 与 Python DES；
  5. 通过 DPI 感知 PrintWindow 采集 2D/3D 运行截图（results/figures/ps13_*.png）。
"""
from __future__ import annotations

import argparse
import ctypes
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO / "plant_simulation" / "models"
SIMTALK_DIR = REPO / "plant_simulation" / "simtalk"
FIG_DIR = REPO / "results" / "figures"
OUT_VALIDATION = REPO / "results" / "validation" / "cross_validation.json"

#: 跨仿真器验证的确定性误差容限（s）
DET_WAIT_TOL_S = 1e-3

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from demand_forecast.dorm_tidal_demand import extract_tidal_summary, generate_peak_trips, make_causal_forecast_fn  # noqa: E402
from elevator_sim.kinematics import ElevatorConfig  # noqa: E402
from elevator_sim.simulator import DormElevatorSimulator  # noqa: E402
from plant_simulation.bridge_utils import (  # noqa: E402
    ensure_bridge_importable,
    make_isolated_win32_backend,
    resolve_bridge_root,
    resolve_template_spp,
)
from plant_simulation.simtalk_library import (  # noqa: E402
    ROOT_FRAME,
    build_all_methods,
    build_architecture_simtalk,
    export_simtalk_files,
    validate_simtalk_syntax_offline,
)
from policies.baselines import ETAPolicy  # noqa: E402
from policies.mpc_policy import FairnessPredictiveMPCPolicy  # noqa: E402


def deterministic_cases() -> list[dict[str, Any]]:
    """8 类确定性微算例（覆盖单乘客、多客竞争、满载过站、双向混合、内选承诺、方向性扫掠与截断守恒）。"""
    return [
        {
            "name": "1_single_passenger",
            "cutoff_policy": "drain",
            "horizon_s": 600.0,
            "trips": [{"arrival_s": 0.0, "origin": 5, "dest": 1, "core": "wing"}],
        },
        {
            "name": "2_single_car_multi_pax",
            "cutoff_policy": "drain",
            "horizon_s": 600.0,
            "trips": [
                {"arrival_s": 0.0, "origin": 8, "dest": 1, "core": "wing"},
                {"arrival_s": 5.0, "origin": 5, "dest": 1, "core": "wing"},
            ],
        },
        {
            "name": "3_two_car_competing_calls",
            "cutoff_policy": "drain",
            "horizon_s": 600.0,
            "trips": [
                {"arrival_s": 0.0, "origin": 10, "dest": 1, "core": "middle"},
                {"arrival_s": 2.0, "origin": 5, "dest": 1, "core": "middle"},
            ],
        },
        {
            "name": "4_full_car_bypass_5f",
            "cutoff_policy": "drain",
            "horizon_s": 600.0,
            "trips": (
                [{"arrival_s": 0.0, "origin": 10, "dest": 1, "core": "wing"} for _ in range(9)]
                + [{"arrival_s": 5.0, "origin": 5, "dest": 1, "core": "wing"}]
            ),
        },
        {
            "name": "5_bidirectional_mixed",
            "cutoff_policy": "drain",
            "horizon_s": 600.0,
            "trips": [
                {"arrival_s": 0.0, "origin": 1, "dest": 9, "core": "middle"},
                {"arrival_s": 4.0, "origin": 6, "dest": 1, "core": "middle"},
            ],
        },
        {
            "name": "6_committed_car_call_protection",
            "cutoff_policy": "drain",
            "horizon_s": 600.0,
            "trips": [
                {"arrival_s": 0.0, "origin": 1, "dest": 11, "core": "wing"},
                {"arrival_s": 8.0, "origin": 3, "dest": 1, "core": "wing"},
            ],
        },
        {
            "name": "7_empty_car_directional_sweep",
            "cutoff_policy": "drain",
            "horizon_s": 600.0,
            "trips": [
                {"arrival_s": 0.0, "origin": 5, "dest": 1, "core": "wing"},
                {"arrival_s": 0.0, "origin": 10, "dest": 1, "core": "wing"},
            ],
        },
        {
            "name": "8_horizon_truncate_unfinished",
            "cutoff_policy": "truncate",
            "horizon_s": 20.0,
            "trips": [
                {"arrival_s": 0.0, "origin": 12, "dest": 1, "core": "middle"},
                {"arrival_s": 10.0, "origin": 4, "dest": 1, "core": "middle"},
                {"arrival_s": 15.0, "origin": 1, "dest": 7, "core": "wing"},
            ],
        },
    ]


def write_trips_to_ps13(
    executor: Any,
    backend: Any,
    trips: list[dict[str, Any]],
    root_frame: str = ROOT_FRAME,
    chunk_size: int = 80,
) -> None:
    """分批把乘客行程写入 DemandGenerator.CLTrips（兼容大客流早高峰 700+ 人次）。"""
    header = "\n".join([
        f'var tr : object := str_to_obj("{root_frame}.DemandGenerator.CLTrips");',
        "while tr.yDim > 0 loop tr.cutRow(tr.yDim); end;",
        "tr.ColumnIndex := true;",
        'tr[1, 0] := "PID"; tr.setDataType(1, "integer");',
        'tr[2, 0] := "ArrS"; tr.setDataType(2, "real");',
        'tr[3, 0] := "Orig"; tr.setDataType(3, "integer");',
        'tr[4, 0] := "Dest"; tr.setDataType(4, "integer");',
        'tr[5, 0] := "Core"; tr.setDataType(5, "string");',
    ])
    executor.call(backend.execute_simtalk, header)
    for start in range(0, len(trips), chunk_size):
        batch = trips[start : start + chunk_size]
        lines = [f'var tr : object := str_to_obj("{root_frame}.DemandGenerator.CLTrips");']
        for offset, t in enumerate(batch):
            pid = start + offset + 1
            lines.append(
                f'tr[1, {pid}] := {pid}; tr[2, {pid}] := {float(t["arrival_s"]):.4f}; '
                f'tr[3, {pid}] := {int(t["origin"])}; tr[4, {pid}] := {int(t["dest"])}; '
                f'tr[5, {pid}] := "{t["core"]}";'
            )
        executor.call(backend.execute_simtalk, "\n".join(lines))


def set_ps13_params(
    executor: Any,
    backend: Any,
    *,
    floors: int = 12,
    capacity: int = 9,
    strategy: str = "B1_ETA_I0",
    disabled_car: int = 0,
    cutoff_policy: str = "drain",
    horizon_s: float = 3300.0,
    peak_type: str = "morning_peak",
    enable_3d: int = 1,
    active_mask: int = 7,
    root_frame: str = ROOT_FRAME,
) -> None:
    src = (
        f'var p : object := str_to_obj("{root_frame}.GroupController.CLParams");'
        f"p[1, 1] := {int(floors)}; p[2, 1] := {int(capacity)};"
        f'p[3, 1] := "{strategy}"; p[4, 1] := {int(disabled_car)};'
        f'p[5, 1] := "{cutoff_policy}"; p[6, 1] := {float(horizon_s):.2f};'
        f'p[7, 1] := "{peak_type}"; p[8, 1] := {int(enable_3d)};'
        f"p[9, 1] := {int(active_mask)};"
    )
    executor.call(backend.execute_simtalk, src)


def read_ps13_summary(executor: Any, backend: Any, root_frame: str = ROOT_FRAME) -> dict[str, Any]:
    """执行 CLFinalize 并读取 StatisticsCenter.CLRunSummary 与 CLFloorStats。"""
    executor.call(backend.execute_simtalk, f'str_to_obj("{root_frame}.GroupController.CLFinalize").execute;')
    rows = executor.call(backend.read_table_range, f"{root_frame}.StatisticsCenter.CLRunSummary", 1, 1, 11, 2)
    summary: dict[str, Any] = {}
    for k, v in rows:
        summary[str(k)] = float(v)
    frows = executor.call(backend.read_table_range, f"{root_frame}.StatisticsCenter.CLFloorStats", 1, 1, 12, 4)
    per_floor = {}
    for fl, cnt, mw, byp in frows:
        per_floor[str(int(float(fl)))] = {
            "count": int(float(cnt)),
            "mean_wait_s": round(float(mw), 3),
            "bypasses": int(float(byp)),
        }
    summary["per_floor"] = per_floor
    return summary


def capture_ps13_window(out_path: Path, target_hint: str = "CampusLift") -> dict[str, Any]:
    """DPI 感知截取 Plant Simulation 13 窗口（含 OpenGL 3D 视口）。"""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

    import win32con
    import win32gui
    import win32ui
    from PIL import Image

    matches: list[tuple[int, str]] = []

    def _enum(hwnd: int, _arg: Any) -> None:
        if win32gui.IsWindowVisible(hwnd):
            title = win32gui.GetWindowText(hwnd)
            if "Plant Simulation" in title or "Tecnomatix" in title:
                matches.append((hwnd, title))

    win32gui.EnumWindows(_enum, None)
    if not matches:
        return {"ok": False, "reason": "no_ps13_window"}
    hwnd, title = matches[0]
    win32gui.ShowWindow(hwnd, win32con.SW_MAXIMIZE)
    time.sleep(0.8)

    def _enum_child(ch: int, _a: Any) -> None:
        t = win32gui.GetWindowText(ch)
        if target_hint in t or "3D" in t or "BuildingFrame" in t:
            try:
                win32gui.ShowWindow(ch, win32con.SW_MAXIMIZE)
            except Exception:
                pass

    try:
        win32gui.EnumChildWindows(hwnd, _enum_child, None)
        time.sleep(0.7)
    except Exception:
        pass

    left, top, right, bottom = win32gui.GetWindowRect(hwnd)
    width = max(1, right - left)
    height = max(1, bottom - top)
    hwnd_dc = win32gui.GetWindowDC(hwnd)
    mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
    save_dc = mfc_dc.CreateCompatibleDC()
    bmp = win32ui.CreateBitmap()
    bmp.CreateCompatibleBitmap(mfc_dc, width, height)
    save_dc.SelectObject(bmp)
    res = ctypes.windll.user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), 2)
    bmpinfo = bmp.GetInfo()
    bmpstr = bmp.GetBitmapBits(True)
    img = Image.frombuffer("RGB", (bmpinfo["bmWidth"], bmpinfo["bmHeight"]), bmpstr, "raw", "BGRX", 0, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path))
    win32gui.DeleteObject(bmp.GetHandle())
    save_dc.DeleteDC()
    mfc_dc.DeleteDC()
    win32gui.ReleaseDC(hwnd, hwnd_dc)
    return {"ok": True, "title": title, "size": [width, height], "res": int(res), "path": str(out_path)}


def build_and_validate(
    execute: bool,
    confirm_real: bool,
    capture_shots: bool = True,
    bridge_root: Path | None = None,
    template_spp: Path | None = None,
) -> dict[str, Any]:
    methods = build_all_methods(ROOT_FRAME)
    lint_errs = validate_simtalk_syntax_offline(methods)
    if lint_errs:
        raise RuntimeError(f"SimTalk 1.0 offline lint failed: {lint_errs}")
    exported = export_simtalk_files(SIMTALK_DIR, ROOT_FRAME)

    cases = deterministic_cases()
    py_sim = DormElevatorSimulator(cfg=ElevatorConfig(capacity=9))
    py_results = {
        c["name"]: py_sim.run(
            c["trips"],
            ETAPolicy(use_load=False),
            tier="I0",
            horizon_s=float(c["horizon_s"]),
            cutoff_policy=str(c["cutoff_policy"]),
        )
        for c in cases
    }

    if not (execute and confirm_real):
        return {
            "mode": "offline_dry_run",
            "simtalk_exported_count": len(exported),
            "simtalk_lint_errors": lint_errs,
            "det_wait_tol_s": DET_WAIT_TOL_S,
            "python_cases": {
                k: {
                    "mean_wait_s": v["mean_wait_s"],
                    "n_arrived": v["n_arrived"],
                    "n_completed": v["n_completed"],
                    "n_onboard_at_end": v["n_onboard_at_end"],
                    "n_waiting_at_end": v["n_waiting_at_end"],
                    "conservation_ok": v["conservation_ok"],
                }
                for k, v in py_results.items()
            },
        }

    resolved_bridge = resolve_bridge_root(bridge_root)
    resolved_template = resolve_template_spp(template_spp)
    if not resolved_template.is_file():
        raise FileNotFoundError(
            f"Plant Simulation 13 3D template not found: {resolved_template}. "
            "Set PLANT_SIM_TEMPLATE_SPP or pass --template /path/to/CarbodyProduction.spp."
        )
    ensure_bridge_importable(resolved_bridge)
    from psbridge.com.executor import ComExecutor  # noqa: E402
    from psbridge.com.win32 import pythoncom_finalizer, pythoncom_initializer  # noqa: E402
    from psbridge.config import BridgeConfig  # noqa: E402
    from psbridge.core.ops import SafeOps  # noqa: E402

    run_dir = REPO / "plant_simulation" / "runs" / time.strftime("run_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    staged = run_dir / "staged_3d_template.spp"
    base_spp = MODELS_DIR / "baseline.spp"
    opt_spp = MODELS_DIR / "optimized.spp"
    shutil.copy2(resolved_template, staged)

    ps_root = REPO / "plant_simulation"
    backend = make_isolated_win32_backend(resolved_bridge, model_root=ps_root)
    cfg = BridgeConfig(
        work_dir=run_dir / "work",
        model_root=ps_root,
        com_timeout_s=45.0,
        operation_timeout_s=120.0,
        allow_model_write=True,
        auto_save_on_disconnect=False,
        backend="win32",
    )
    executor = ComExecutor(
        name="campuslift-ps13",
        initializer=pythoncom_initializer,
        finalizer=pythoncom_finalizer,
    )
    ops = SafeOps(backend=backend, executor=executor, config=cfg)

    cross_rows: list[dict[str, Any]] = []
    shots: dict[str, Any] = {}
    model_smoke: dict[str, Any] = {}
    ops.connect()
    try:
        ops.load_model(str(staged))
        # 1. 构建完整 7 子 Frame 3D 架构与全部 SimTalk 方法
        executor.call(backend.execute_simtalk, build_architecture_simtalk(ROOT_FRAME, n_floors=12))
        for full_path, body in methods.items():
            executor.call(backend.set_method_source, full_path, body)

        # 2. 8 类确定性微算例交叉验证（容限 <= 1e-3 s）
        for c in cases:
            set_ps13_params(
                executor,
                backend,
                strategy="B1_ETA_I0",
                cutoff_policy=str(c["cutoff_policy"]),
                horizon_s=float(c["horizon_s"]),
                enable_3d=0,
            )
            write_trips_to_ps13(executor, backend, c["trips"])
            executor.call(backend.execute_simtalk, f"{ROOT_FRAME}.EventController.reset;")
            end_t = float(c["horizon_s"]) if c["cutoff_policy"] == "truncate" else float(c["horizon_s"]) + 300.0
            executor.call(backend.execute_simtalk, f"{ROOT_FRAME}.EventController.End := {end_t:.2f};")
            executor.call(backend.execute_simtalk, f"{ROOT_FRAME}.EventController.start;")
            # 等待仿真跑完
            for _ in range(120):
                running = str(executor.call(backend.evaluate, f"to_str({ROOT_FRAME}.EventController.IsRunning)")).strip().lower()
                if running == "false":
                    break
                time.sleep(0.05)
            ps_sum = read_ps13_summary(executor, backend)
            py_res = py_results[c["name"]]
            ps_mean = round(float(ps_sum["mean_wait_s"]), 4)
            # 当 drain 全完成时使用精确未四舍五入的 sum_passenger_wait_s / n_arrived 比对（避免 Python 2 位舍入引入 0.0025s 伪差）
            if c["cutoff_policy"] == "drain" and int(py_res["n_arrived"]) > 0:
                py_mean = round(float(py_res["sum_passenger_wait_s"]) / int(py_res["n_arrived"]), 4)
            else:
                py_mean = round(float(py_res["mean_wait_s"]), 4)
            diff_s = round(abs(ps_mean - py_mean), 4)
            cons_match = (
                int(ps_sum["n_arrived"]) == int(py_res["n_arrived"])
                and int(ps_sum["n_completed"]) == int(py_res["n_completed"])
                and int(ps_sum["n_onboard"]) == int(py_res["n_onboard_at_end"])
                and int(ps_sum["n_waiting"]) == int(py_res["n_waiting_at_end"])
                and int(ps_sum["conservation_ok"]) == 1
            )
            cross_rows.append({
                "case": c["name"],
                "cutoff_policy": c["cutoff_policy"],
                "n_trips": len(c["trips"]),
                "ps13_mean_wait_s": ps_mean,
                "python_mean_wait_s": py_mean,
                "abs_diff_s": diff_s,
                "within_tol": bool(diff_s <= DET_WAIT_TOL_S + 1e-9),
                "ps13_completed": int(ps_sum["n_completed"]),
                "ps13_onboard_end": int(ps_sum["n_onboard"]),
                "ps13_waiting_end": int(ps_sum["n_waiting"]),
                "python_completed": int(py_res["n_completed"]),
                "conservation_match": bool(cons_match),
            })

        # 3. 载入早高峰 seed=1000 客流，独立生成并保存 baseline.spp 与 optimized.spp
        tidal = extract_tidal_summary()
        morning_trips = generate_peak_trips("morning_peak", np.random.default_rng(1000), summary=tidal)
        fc_fn = make_causal_forecast_fn("morning_peak", summary=tidal)
        write_trips_to_ps13(executor, backend, morning_trips)

        # 3a. baseline.spp (B1_ETA_I0) — 先在无界面高速模式下完成全早高峰跑测并保存
        set_ps13_params(executor, backend, strategy="B1_ETA_I0", cutoff_policy="drain", horizon_s=3300.0, enable_3d=0)
        executor.call(backend.execute_simtalk, f"{ROOT_FRAME}.EventController.reset;")
        executor.call(backend.execute_simtalk, f"{ROOT_FRAME}.EventController.End := 5100.0;")
        executor.call(backend.execute_simtalk, f"{ROOT_FRAME}.EventController.start;")
        for _ in range(400):
            if str(executor.call(backend.evaluate, f"to_str({ROOT_FRAME}.EventController.IsRunning)")).strip().lower() == "false":
                break
            time.sleep(0.05)
        base_sum = read_ps13_summary(executor, backend)
        py_base = py_sim.run(morning_trips, ETAPolicy(use_load=False), tier="I0", horizon_s=3300.0, forecast_fn=fc_fn)
        model_smoke["baseline_seed1000"] = {
            "ps13_mean_wait_s": round(float(base_sum["mean_wait_s"]), 2),
            "ps13_5f_wait_s": round(float(base_sum["mean_wait_5f_s"]), 2),
            "ps13_5f_bypasses": int(base_sum["bypasses_5f"]),
            "ps13_worst_floor_s": round(float(base_sum["worst_floor_wait_s"]), 2),
            "ps13_completed": int(base_sum["n_completed"]),
            "ps13_conservation_ok": bool(int(base_sum["conservation_ok"]) == 1),
            "python_mean_wait_s": py_base["mean_wait_s"],
            "python_5f_wait_s": py_base["mean_wait_5f_s"],
            "python_5f_bypasses": py_base["full_car_bypasses_5f"],
        }
        set_ps13_params(executor, backend, strategy="B1_ETA_I0", cutoff_policy="drain", horizon_s=3300.0, enable_3d=1)
        ops.save_model(str(base_spp))

        # 3b. optimized.spp (B3_MPC_I2) — 同在无界面高速模式下完成全早高峰跑测并保存
        set_ps13_params(executor, backend, strategy="B3_MPC_I2", cutoff_policy="drain", horizon_s=3300.0, enable_3d=0)
        executor.call(backend.execute_simtalk, f"{ROOT_FRAME}.EventController.reset;")
        executor.call(backend.execute_simtalk, f"{ROOT_FRAME}.EventController.End := 5100.0;")
        executor.call(backend.execute_simtalk, f"{ROOT_FRAME}.EventController.start;")
        for _ in range(400):
            if str(executor.call(backend.evaluate, f"to_str({ROOT_FRAME}.EventController.IsRunning)")).strip().lower() == "false":
                break
            time.sleep(0.05)
        opt_sum = read_ps13_summary(executor, backend)
        py_opt = py_sim.run(morning_trips, FairnessPredictiveMPCPolicy(), tier="I2", horizon_s=3300.0, forecast_fn=fc_fn)
        model_smoke["optimized_seed1000"] = {
            "ps13_mean_wait_s": round(float(opt_sum["mean_wait_s"]), 2),
            "ps13_5f_wait_s": round(float(opt_sum["mean_wait_5f_s"]), 2),
            "ps13_5f_bypasses": int(opt_sum["bypasses_5f"]),
            "ps13_worst_floor_s": round(float(opt_sum["worst_floor_wait_s"]), 2),
            "ps13_completed": int(opt_sum["n_completed"]),
            "ps13_conservation_ok": bool(int(opt_sum["conservation_ok"]) == 1),
            "python_mean_wait_s": py_opt["mean_wait_s"],
            "python_5f_wait_s": py_opt["mean_wait_5f_s"],
            "python_5f_bypasses": py_opt["full_car_bypasses_5f"],
        }
        set_ps13_params(executor, backend, strategy="B3_MPC_I2", cutoff_policy="drain", horizon_s=3300.0, enable_3d=1)
        ops.save_model(str(opt_spp))

        # 3c. 全部高速跑测完成后再开启可视化采集 2D 模块化图 + 3D 早高峰实时运行截图（t=1500s）
        if capture_shots:
            executor.call(backend._call, "SetVisible", True)
            try:
                executor.call(backend.execute_simtalk, f"{ROOT_FRAME}.openDialog;")
            except Exception:
                pass
            time.sleep(1.0)
            shots["2d_modular"] = capture_ps13_window(FIG_DIR / "ps13_2d_modular.png", "CampusLift")

            # Baseline 3D 截图 (t=1500s)
            set_ps13_params(executor, backend, strategy="B1_ETA_I0", cutoff_policy="drain", horizon_s=3300.0, enable_3d=1)
            executor.call(backend.execute_simtalk, f"{ROOT_FRAME}.EventController.reset;")
            executor.call(backend.execute_simtalk, f"{ROOT_FRAME}.EventController.End := 1500.0;")
            executor.call(backend.execute_simtalk, f"{ROOT_FRAME}.EventController.start;")
            for _ in range(300):
                if str(executor.call(backend.evaluate, f"to_str({ROOT_FRAME}.EventController.IsRunning)")).strip().lower() == "false":
                    break
                time.sleep(0.05)
            executor.call(backend.execute_simtalk, f"{ROOT_FRAME}.BuildingFrame._3D.openWindow;")
            time.sleep(1.2)
            shots["3d_baseline_peak"] = capture_ps13_window(FIG_DIR / "ps13_3d_baseline.png", "BuildingFrame")

            # Optimized 3D 截图 (t=1500s)
            set_ps13_params(executor, backend, strategy="B3_MPC_I2", cutoff_policy="drain", horizon_s=3300.0, enable_3d=1)
            executor.call(backend.execute_simtalk, f"{ROOT_FRAME}.EventController.reset;")
            executor.call(backend.execute_simtalk, f"{ROOT_FRAME}.EventController.End := 1500.0;")
            executor.call(backend.execute_simtalk, f"{ROOT_FRAME}.EventController.start;")
            for _ in range(300):
                if str(executor.call(backend.evaluate, f"to_str({ROOT_FRAME}.EventController.IsRunning)")).strip().lower() == "false":
                    break
                time.sleep(0.05)
            executor.call(backend.execute_simtalk, f"{ROOT_FRAME}.BuildingFrame._3D.openWindow;")
            time.sleep(1.2)
            shots["3d_optimized_peak"] = capture_ps13_window(FIG_DIR / "ps13_3d_optimized.png", "BuildingFrame")
    finally:
        ops.disconnect()
        executor.close()

    all_det_pass = all(r["within_tol"] and r["conservation_match"] for r in cross_rows)
    for shot in shots.values():
        if isinstance(shot, dict) and shot.get("path"):
            try:
                shot["path"] = str(Path(shot["path"]).resolve().relative_to(REPO.resolve())).replace("\\", "/")
            except ValueError:
                shot["path"] = Path(shot["path"]).name
    payload = {
        "provenance": "Plant Simulation 13.0.0.839 原生 3D 模块化运行 vs Python DES（8 类确定性微算例 + seed=1000 早高峰双模型对照）",
        "template_spp": "Examples/3D/CarbodyProduction.spp",
        "baseline_spp": str(base_spp.relative_to(REPO)).replace("\\", "/"),
        "optimized_spp": str(opt_spp.relative_to(REPO)).replace("\\", "/"),
        "det_wait_tol_s": DET_WAIT_TOL_S,
        "all_deterministic_passed": all_det_pass,
        "cases": cross_rows,
        "model_smoke": model_smoke,
        "screenshots": shots,
    }
    OUT_VALIDATION.parent.mkdir(parents=True, exist_ok=True)
    OUT_VALIDATION.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--confirm-real-machine", action="store_true")
    ap.add_argument("--no-shots", action="store_true")
    ap.add_argument("--bridge-root", type=Path, default=None)
    ap.add_argument("--template", type=Path, default=None)
    args = ap.parse_args()
    res = build_and_validate(
        args.execute,
        args.confirm_real_machine,
        capture_shots=not args.no_shots,
        bridge_root=args.bridge_root,
        template_spp=args.template,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
