"""Plant Simulation 13 原生批量实验、20 种子配对随机统计验证与全尺度 SCIP 闭环联动。

实验内容（全部在 Plant Simulation 13.0.0.839 中原生执行）：
  1. 20 种子配对随机跨仿真器验证（seeds 1000..1019，morning_peak，cap=9）：
     B1_ETA_I0 与 B3_MPC_I2 在 PS13 与 Python DES 同轨迹配对比较；
     预先冻结等价边界 STOCH_EQUIV_MARGIN_S，并以 TOST + 90% CI 判定等价性。
  2. 运力分析：1~3 部可用电梯（ActiveMask=1/3/7，含单梯退出故障压力测试）。
  3. 客流强度敏感性：40% / 60% / 80% / 100% / 120% 负载扫描（B1_ETA_I0 vs B3_MPC_I2）。
  4. 分楼层服务公平性：2F~12F 平均等待与满载过站分布（原生 PS13 CLFloorStats 导出）。
  5. 全尺度 PS13 <-> SCIP MIP-Rolling 闭环联动验证（完整早高峰 3 梯 2 核心筒）：
     PS13 读状态（3 梯 CLCars + 双核心筒 CLCallAges + CLWaiting 内选） ->
     SCIP solve_mip_exact（middle 双梯滚动窗口，β=1.0）-> 动作可行性检查 ->
     写回 Core 感知 CLMipAssign 与空闲预置 CLCars[13,ci] -> PS13 原生执行 -> 下一决策步。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

REPO = Path(__file__).resolve().parents[1]
BASE_SPP = REPO / "plant_simulation" / "models" / "baseline.spp"
OUT_EXP_JSON = REPO / "results" / "plant_simulation" / "ps13_experiments.json"
OUT_SCIP_JSON = REPO / "results" / "validation" / "ps13_scip_closed_loop.json"
OUT_FIG = REPO / "results" / "figures" / "ps13_experiments.png"

#: 随机跨环境配对均值等效性边界（s），在运行前固定；判定采用 TOST（alpha=0.05）
STOCH_EQUIV_MARGIN_S = 1.0
STOCH_TOST_ALPHA = 0.05
#: 全尺度闭环默认配置（与 Python 基准中的 MIP_Rolling_I2 最强配置一致）
CLOSED_LOOP_STEP_S = 10.0
CLOSED_LOOP_BETA = 1.0
CLOSED_LOOP_GAMMA = 0.05
CLOSED_LOOP_TIME_LIMIT_S = 0.25
CLOSED_LOOP_MAX_CALLS_PER_CAR = 3

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from demand_forecast.dorm_tidal_demand import extract_tidal_summary, generate_peak_trips, make_causal_forecast_fn  # noqa: E402
from elevator_sim.kinematics import ElevatorConfig  # noqa: E402
from elevator_sim.simulator import DormElevatorSimulator  # noqa: E402
from evaluation.equivalence import paired_tost  # noqa: E402
from optimization.mip_exact import solve_mip_exact  # noqa: E402
from optimization.mip_rolling import MIPRollingPolicy  # noqa: E402
from plant_simulation.bridge_utils import (  # noqa: E402
    ensure_bridge_importable,
    make_isolated_win32_backend,
    resolve_bridge_root,
)
from plant_simulation.build_campus_lift import (  # noqa: E402
    read_ps13_summary,
    set_ps13_params,
    write_trips_to_ps13,
)
from plant_simulation.simtalk_library import ROOT_FRAME  # noqa: E402
from policies.baselines import ETAPolicy  # noqa: E402
from policies.mpc_policy import FairnessPredictiveMPCPolicy  # noqa: E402


def _run_ps13_until_done(executor: Any, backend: Any, end_s: float) -> None:
    executor.call(backend.execute_simtalk, f"{ROOT_FRAME}.EventController.reset;")
    executor.call(backend.execute_simtalk, f"{ROOT_FRAME}.EventController.End := {end_s:.2f};")
    executor.call(backend.execute_simtalk, f"{ROOT_FRAME}.EventController.start;")
    for _ in range(400):
        if str(executor.call(backend.evaluate, f"to_str({ROOT_FRAME}.EventController.IsRunning)")).strip().lower() == "false":
            break
        time.sleep(0.03)


def _parse_sim_time(raw_t: str, fallback: float) -> float:
    text = str(raw_t).strip()
    try:
        return float(text)
    except ValueError:
        parts = text.split(":")
        if len(parts) == 2:
            return float(parts[0]) * 60.0 + float(parts[1])
        if len(parts) == 3:
            return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
        return float(fallback)


def _advance_ps13_to(executor: Any, backend: Any, t_end: float) -> None:
    executor.call(
        backend.execute_simtalk,
        f"{ROOT_FRAME}.EventController.End := {t_end:.4f};\n"
        f"{ROOT_FRAME}.EventController.start;",
    )
    for _ in range(300):
        if str(executor.call(backend.evaluate, f"to_str({ROOT_FRAME}.EventController.IsRunning)")).strip().lower() == "false":
            break
        time.sleep(0.02)


def _read_ps13_control_state(executor: Any, backend: Any, fallback_t: float) -> dict[str, Any]:
    """Read all three cars, both cores' active hall calls, and onboard destinations."""
    n_ages = int(float(str(executor.call(backend.evaluate, f"to_str({ROOT_FRAME}.GroupController.CLCallAges.yDim)")).strip() or "0"))
    car_rows = executor.call(backend.read_table_range, f"{ROOT_FRAME}.GroupController.CLCars", 1, 1, 3, 13)
    age_rows = (
        executor.call(backend.read_table_range, f"{ROOT_FRAME}.GroupController.CLCallAges", 1, 1, n_ages, 5)
        if n_ages > 0
        else ()
    )
    n_wt = int(float(str(executor.call(backend.evaluate, f"to_str({ROOT_FRAME}.GroupController.CLWaiting.yDim)")).strip() or "0"))
    wt_rows = (
        executor.call(backend.read_table_range, f"{ROOT_FRAME}.GroupController.CLWaiting", 1, 1, n_wt, 7)
        if n_wt > 0
        else ()
    )
    raw_t = str(executor.call(backend.evaluate, f"{ROOT_FRAME}.EventController.SimTime")).strip()
    t_now = _parse_sim_time(raw_t, fallback_t)

    car_calls_map: dict[int, list[int]] = {0: [], 1: [], 2: []}
    for wr in wt_rows:
        st = int(float(wr[6]))
        if st in (1, 2, 3):
            car_calls_map.setdefault(st - 1, []).append(int(float(wr[3])))

    cars: list[dict[str, Any]] = []
    for cr in car_rows:
        cid = int(float(cr[0]))
        cars.append({
            "car_id": cid,
            "core": str(cr[1]).strip(),
            "floor": int(float(cr[2])),
            "direction": int(float(cr[3])),
            "load_pax": int(float(cr[5])),
            "car_calls": sorted(set(car_calls_map.get(cid, []))),
            "available_delay_s": max(0.0, float(cr[4]) - t_now),
        })

    calls: dict[str, list[tuple[int, int]]] = {"wing": [], "middle": []}
    ages: dict[str, dict[tuple[int, int], float]] = {"wing": {}, "middle": {}}
    for ar in age_rows:
        core = str(ar[0]).strip()
        if core not in calls:
            continue
        key = (int(float(ar[1])), int(float(ar[2])))
        calls[core].append(key)
        ages[core][key] = max(0.0, t_now - float(ar[3]))

    return {
        "t_now": t_now,
        "cars": cars,
        "calls": calls,
        "ages": ages,
        "n_waiting_rows": n_wt,
    }


def _write_external_control(
    executor: Any,
    backend: Any,
    rows: list[tuple[str, int, int, int]],
    prep_targets: dict[int, int],
) -> None:
    """Write Core-aware CLMipAssign rows and idle prepositions, then invoke CLDispatch."""
    cmds = [
        f'var mp : object := str_to_obj("{ROOT_FRAME}.GroupController.CLMipAssign");',
        f'var cr : object := str_to_obj("{ROOT_FRAME}.GroupController.CLCars");',
        "while mp.yDim > 0 loop mp.cutRow(mp.yDim); end;",
        "mp.ColumnIndex := true;",
        'mp[1, 0] := "Core"; mp.setDataType(1, "string");',
        'mp[2, 0] := "CarID"; mp.setDataType(2, "integer");',
        'mp[3, 0] := "Floor"; mp.setDataType(3, "integer");',
        'mp[4, 0] := "Dir"; mp.setDataType(4, "integer");',
    ]
    for idx, (core, cid, fl, d) in enumerate(rows, start=1):
        cmds.append(
            f'mp[1, {idx}] := "{core}"; mp[2, {idx}] := {int(cid)}; '
            f'mp[3, {idx}] := {int(fl)}; mp[4, {idx}] := {int(d)};'
        )
    for cid, target in prep_targets.items():
        ci = int(cid) + 1
        cmds.append(f"cr[13, {ci}] := {int(target)};")
    cmds.append(f'str_to_obj("{ROOT_FRAME}.GroupController.CLDispatch").execute;')
    executor.call(backend.execute_simtalk, "\n".join(cmds))


def _select_control_action(
    state: dict[str, Any],
    cfg: ElevatorConfig,
    fc_fn: Any,
    cache: dict[str, Any],
    telemetry: dict[str, Any],
) -> tuple[list[tuple[str, int, int, int]], dict[int, int]]:
    """Apply the same rolling-window MIP policy semantics on a fixed control grid."""
    cars = state["cars"]
    calls = state["calls"]
    ages = state["ages"]

    assign: dict[int, list[tuple[int, int]]] = {int(c["car_id"]): [] for c in cars}
    # Single-car wing core: no assignment choice; all active wing calls go to car 0.
    assign[0] = list(calls["wing"])

    middle_cars = sorted([c for c in cars if c["core"] == "middle"], key=lambda c: c["car_id"])
    if calls["middle"] and middle_cars:
        if len(middle_cars) == 1:
            assign[int(middle_cars[0]["car_id"])] = list(calls["middle"])
        else:
            ages_mid = ages["middle"]
            ordered = sorted(calls["middle"], key=lambda h: ages_mid.get(h, 0.0), reverse=True)
            window_calls = ordered[:5]
            car_part = tuple(
                (
                    int(c["car_id"]),
                    int(c["floor"]),
                    int(c["direction"]),
                    int(c["load_pax"]),
                    tuple(sorted(int(f) for f in c["car_calls"])),
                    int(round(max(0.0, float(c["available_delay_s"])))),
                )
                for c in middle_cars
            )
            age_part = tuple(int(float(ages_mid.get(h, 0.0)) // 10.0) for h in window_calls)
            key = (tuple(window_calls), car_part, age_part)
            if cache.get("key") == key:
                telemetry["cache_hits"] += 1
                for cid, clist in cache["assign"].items():
                    assign[int(cid)] = list(clist)
            else:
                car_inputs = [
                    {
                        "car_id": int(c["car_id"]),
                        "floor": int(c["floor"]),
                        "direction": int(c["direction"]),
                        "load_pax": int(c["load_pax"]),
                        "car_calls": list(c["car_calls"]),
                        "available_delay_s": max(0.0, float(c["available_delay_s"])),
                    }
                    for c in middle_cars
                ]
                res = solve_mip_exact(
                    car_inputs,
                    window_calls,
                    call_ages_s=ages_mid,
                    cfg=cfg,
                    alpha=1.0,
                    beta=CLOSED_LOOP_BETA,
                    gamma=CLOSED_LOOP_GAMMA,
                    max_calls_per_car=CLOSED_LOOP_MAX_CALLS_PER_CAR,
                    time_limit_s=CLOSED_LOOP_TIME_LIMIT_S,
                )
                telemetry["scip_solves"] += 1
                if res["status"] == "optimal":
                    telemetry["scip_optimal_count"] += 1
                telemetry["solve_ms"].append(float(res["solve_time_s"]) * 1000.0)
                if res["feasible"] and float(res["max_cons_violation"]) == 0.0:
                    telemetry["feasibility_checks_passed"] += 1
                if res["feasible"] and any(res["assignments"].values()):
                    mid_assign = {int(cid): [tuple(x) for x in clist] for cid, clist in res["assignments"].items()}
                else:
                    telemetry["fallback_count"] += 1
                    mid_assign = {int(c["car_id"]): [] for c in middle_cars}
                    for h in window_calls:
                        best_c = min(
                            middle_cars,
                            key=lambda c: (
                                1000.0 if int(c["load_pax"]) >= cfg.capacity else 0.0
                            ) + abs(int(c["floor"]) - h[0]) * 2.0 + float(c["available_delay_s"]),
                        )
                        mid_assign[int(best_c["car_id"])].append(h)
                for cid, clist in mid_assign.items():
                    assign[int(cid)] = list(clist)
                cache["key"] = key
                cache["assign"] = {cid: list(v) for cid, v in assign.items()}

    rows: list[tuple[str, int, int, int]] = []
    for h in calls["wing"]:
        rows.append(("wing", 0, int(h[0]), int(h[1])))
    for cid, clist in assign.items():
        core_of = next((c["core"] for c in cars if int(c["car_id"]) == int(cid)), "middle")
        if core_of == "wing":
            continue
        for h in clist:
            rows.append(("middle", int(cid), int(h[0]), int(h[1])))

    prep: dict[int, int] = {}
    fc = fc_fn(float(state["t_now"])) if fc_fn is not None else {"down_rate": 0.0, "up_rate": 0.0}
    down_r = float(fc.get("down_rate", 0.0))
    up_r = float(fc.get("up_rate", 0.0))
    is_down_peak = down_r > up_r * 1.3 and down_r > 0.5
    is_up_peak = up_r > down_r * 1.3 and up_r > 0.5
    for core_name in ("wing", "middle"):
        core_cars = sorted([c for c in cars if c["core"] == core_name], key=lambda c: c["car_id"])
        for idx, c in enumerate(core_cars):
            cid = int(c["car_id"])
            if (
                int(c["direction"]) == 0
                and not assign.get(cid)
                and not c["car_calls"]
            ):
                target: int | None = None
                if is_down_peak:
                    target = 9 if core_name == "wing" else (11 if idx == 0 else 6)
                elif is_up_peak:
                    target = 1
                if target is not None:
                    prep[cid] = int(target)
    return rows, prep


def _aggregate_metrics(rows_list: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows_list:
        return {}
    return {
        "mean_wait_s": round(float(np.mean([r["mean_wait_s"] for r in rows_list])), 2),
        "mean_wait_5f_s": round(float(np.mean([r["mean_wait_5f_s"] for r in rows_list])), 2),
        "worst_floor_mean_wait_s": round(float(np.mean([r["worst_floor_wait_s"] for r in rows_list])), 2),
        "mean_bypasses_5f": round(float(np.mean([r["bypasses_5f"] for r in rows_list])), 1),
        "n_completed": int(sum(r["n_completed"] for r in rows_list)),
        "all_conservation_ok": bool(all(r["conservation_ok"] for r in rows_list)),
    }


def _run_full_scale_scip_closed_loop_ps13(
    executor: Any,
    backend: Any,
    seeds: list[int],
    tidal: dict[str, Any],
    step_s: float = CLOSED_LOOP_STEP_S,
) -> dict[str, Any]:
    """Full-scale morning-peak PS13 <-> SCIP closed loop across all 3 cars and 2 cores."""
    cfg = ElevatorConfig(capacity=9)
    fc_fn = make_causal_forecast_fn("morning_peak", summary=tidal)
    py_sim = DormElevatorSimulator(cfg=cfg)

    per_seed: list[dict[str, Any]] = []
    total = {
        "scip_solves": 0,
        "scip_optimal_count": 0,
        "feasibility_checks_passed": 0,
        "fallback_count": 0,
        "cache_hits": 0,
        "decision_epochs_with_calls": 0,
        "control_grid_epochs": 0,
        "solve_ms": [],
    }
    t_all = time.perf_counter()

    for seed in seeds:
        seed_t0 = time.perf_counter()
        trips = generate_peak_trips("morning_peak", np.random.default_rng(seed), summary=tidal)

        # --- Same-trajectory PS13 B1 baseline ---
        write_trips_to_ps13(executor, backend, trips)
        set_ps13_params(
            executor, backend, strategy="B1_ETA_I0", cutoff_policy="drain",
            horizon_s=3300.0, enable_3d=0, active_mask=7,
        )
        _run_ps13_until_done(executor, backend, 6900.0)
        b1_sum = read_ps13_summary(executor, backend)
        b1_rec = {
            "mean_wait_s": float(b1_sum["mean_wait_s"]),
            "mean_wait_5f_s": float(b1_sum["mean_wait_5f_s"]),
            "worst_floor_wait_s": float(b1_sum["worst_floor_wait_s"]),
            "bypasses_5f": int(b1_sum["bypasses_5f"]),
            "n_completed": int(b1_sum["n_completed"]),
            "conservation_ok": bool(int(b1_sum["conservation_ok"]) == 1),
        }

        # --- PS13 <-> SCIP full-scale closed loop ---
        write_trips_to_ps13(executor, backend, trips)
        set_ps13_params(
            executor, backend, strategy="MIP_EXTERNAL", cutoff_policy="drain",
            horizon_s=3300.0, enable_3d=0, active_mask=7,
        )
        executor.call(backend.execute_simtalk, f"{ROOT_FRAME}.EventController.reset;")
        telemetry = {
            "scip_solves": 0,
            "scip_optimal_count": 0,
            "feasibility_checks_passed": 0,
            "fallback_count": 0,
            "cache_hits": 0,
            "solve_ms": [],
            "decision_epochs_with_calls": 0,
            "control_grid_epochs": 0,
        }
        cache: dict[str, Any] = {"key": None, "assign": {}}
        # First start with End=step_s triggers Init at t=0 and advances to the first control epoch.
        t_target = float(step_s)
        max_t = 6900.0
        while t_target <= max_t:
            _advance_ps13_to(executor, backend, t_target)
            state = _read_ps13_control_state(executor, backend, fallback_t=t_target)
            telemetry["control_grid_epochs"] += 1
            has_calls = bool(state["calls"]["wing"] or state["calls"]["middle"])
            if has_calls:
                telemetry["decision_epochs_with_calls"] += 1
            rows, prep = _select_control_action(state, cfg, fc_fn, cache, telemetry)
            _write_external_control(executor, backend, rows, prep)

            done_now = int(float(str(executor.call(backend.evaluate, f"to_str({ROOT_FRAME}.StatisticsCenter.CLLog.yDim)")).strip() or "0"))
            if done_now >= len(trips):
                break
            t_target += step_s

        mip_sum = read_ps13_summary(executor, backend)
        mip_rec = {
            "mean_wait_s": float(mip_sum["mean_wait_s"]),
            "mean_wait_5f_s": float(mip_sum["mean_wait_5f_s"]),
            "worst_floor_wait_s": float(mip_sum["worst_floor_wait_s"]),
            "bypasses_5f": int(mip_sum["bypasses_5f"]),
            "n_completed": int(mip_sum["n_completed"]),
            "conservation_ok": bool(int(mip_sum["conservation_ok"]) == 1),
            "final_sim_time_s": round(float(_parse_sim_time(
                str(executor.call(backend.evaluate, f"{ROOT_FRAME}.EventController.SimTime")).strip(), max_t
            )), 2),
        }

        # --- Python DES reference on the same trips ---
        py_b1 = py_sim.run(trips, ETAPolicy(use_load=False), tier="I0", horizon_s=3300.0, forecast_fn=fc_fn)
        py_pol = MIPRollingPolicy(
            cfg=cfg, alpha=1.0, beta=CLOSED_LOOP_BETA, gamma=CLOSED_LOOP_GAMMA,
            time_limit_s=CLOSED_LOOP_TIME_LIMIT_S,
        )
        py_mip = py_sim.run(trips, py_pol, tier="I2", horizon_s=3300.0, forecast_fn=fc_fn)
        py_mip_rec = {
            "mean_wait_s": float(py_mip["mean_wait_s"]),
            "mean_wait_5f_s": float(py_mip["mean_wait_5f_s"]),
            "worst_floor_wait_s": float(py_mip["worst_floor_mean_wait_s"]),
            "bypasses_5f": int(py_mip["full_car_bypasses_5f"]),
            "n_completed": int(py_mip["n_completed"]),
            "conservation_ok": bool(py_mip["conservation_ok"]),
            "scip": py_pol.stats(),
        }

        seed_rec = {
            "seed": int(seed),
            "n_trips": int(len(trips)),
            "ps13_b1": b1_rec,
            "python_b1_mean_wait_s": float(py_b1["mean_wait_s"]),
            "ps13_scip_closed_loop": mip_rec,
            "python_mip_rolling_event_driven": py_mip_rec,
            "telemetry": {
                "control_grid_epochs": telemetry["control_grid_epochs"],
                "decision_epochs_with_calls": telemetry["decision_epochs_with_calls"],
                "scip_solves": telemetry["scip_solves"],
                "scip_optimal_count": telemetry["scip_optimal_count"],
                "scip_optimal_rate": round(telemetry["scip_optimal_count"] / max(1, telemetry["scip_solves"]), 4),
                "feasibility_checks_passed": telemetry["feasibility_checks_passed"],
                "fallback_count": telemetry["fallback_count"],
                "cache_hits": telemetry["cache_hits"],
                "mean_solve_ms": round(float(np.mean(telemetry["solve_ms"])), 3) if telemetry["solve_ms"] else 0.0,
                "wall_time_s": round(time.perf_counter() - seed_t0, 2),
            },
        }
        per_seed.append(seed_rec)
        print(
            f"  [CLOSED-LOOP seed={seed}] n={len(trips)} PS13_B1={b1_rec['mean_wait_s']:.2f}s "
            f"PS13_SCIP={mip_rec['mean_wait_s']:.2f}s Python_MIP={py_mip_rec['mean_wait_s']:.2f}s "
            f"solves={telemetry['scip_solves']} opt={telemetry['scip_optimal_count']} "
            f"wall={seed_rec['telemetry']['wall_time_s']:.1f}s",
            flush=True,
        )

        for k in ("scip_solves", "scip_optimal_count", "feasibility_checks_passed", "fallback_count", "cache_hits", "decision_epochs_with_calls", "control_grid_epochs"):
            total[k] += telemetry[k]
        total["solve_ms"].extend(telemetry["solve_ms"])

    ps_b1_rows = [r["ps13_b1"] for r in per_seed]
    ps_mip_rows = [r["ps13_scip_closed_loop"] for r in per_seed]
    py_mip_rows = [r["python_mip_rolling_event_driven"] for r in per_seed]
    b1_agg = _aggregate_metrics(ps_b1_rows)
    mip_agg = _aggregate_metrics(ps_mip_rows)
    py_mip_agg = _aggregate_metrics(py_mip_rows)
    wait_reduction = (
        100.0 * (b1_agg["mean_wait_s"] - mip_agg["mean_wait_s"]) / max(1e-6, b1_agg["mean_wait_s"])
        if b1_agg else 0.0
    )
    return {
        "provenance": (
            "Plant Simulation 13.0.0.839 <-> SCIP 6.2.1 COM closed-loop on full morning_peak "
            f"trajectories (3 cars, 2 cores, capacity=9, {len(seeds)} seed(s), fixed {step_s:g}s grid)"
        ),
        "protocol": {
            "scenario": "morning_peak",
            "horizon_s": 3300.0,
            "cutoff_policy": "drain",
            "capacity": 9,
            "seeds": [int(s) for s in seeds],
            "step_s": float(step_s),
            "middle_core_solver": "SCIP solve_mip_exact via pyscipopt",
            "alpha": 1.0,
            "beta": CLOSED_LOOP_BETA,
            "gamma": CLOSED_LOOP_GAMMA,
            "max_calls_per_car": CLOSED_LOOP_MAX_CALLS_PER_CAR,
            "window_size": 5,
            "time_limit_s": CLOSED_LOOP_TIME_LIMIT_S,
            "causal_forecast": "make_causal_forecast_fn('morning_peak')",
            "assignment_interface": "CLMipAssign(Core, CarID, Floor, Dir) + CLCars[13,ci] preposition",
            "grid_note": "Fixed 10 s external control grid (COM read-solve-write); decisions between grid points are frozen until next grid.",
        },
        "n_seeds": len(seeds),
        "n_trips_total": int(sum(r["n_trips"] for r in per_seed)),
        "control_grid_epochs": int(total["control_grid_epochs"]),
        "decision_epochs_with_calls": int(total["decision_epochs_with_calls"]),
        "scip_solves": int(total["scip_solves"]),
        "scip_optimal_count": int(total["scip_optimal_count"]),
        "scip_optimal_rate": round(total["scip_optimal_count"] / max(1, total["scip_solves"]), 4),
        "scip_mean_solve_ms": round(float(np.mean(total["solve_ms"])), 3) if total["solve_ms"] else 0.0,
        "scip_p95_solve_ms": round(float(np.percentile(total["solve_ms"], 95)), 3) if total["solve_ms"] else 0.0,
        "scip_max_solve_ms": round(float(np.max(total["solve_ms"])), 3) if total["solve_ms"] else 0.0,
        "feasibility_checks_passed": int(total["feasibility_checks_passed"]),
        "fallback_count": int(total["fallback_count"]),
        "cache_hits": int(total["cache_hits"]),
        "ps13_b1_eta_i0": b1_agg,
        "ps13_scip_closed_loop": mip_agg,
        "python_mip_rolling_event_driven": py_mip_agg,
        "wait_reduction_pct_vs_ps13_b1": round(float(wait_reduction), 2),
        "wall_time_s": round(time.perf_counter() - t_all, 2),
        "per_seed": per_seed,
    }


def _run_scip_closed_loop_ps13(
    executor: Any,
    backend: Any,
    seeds: list[int],
    tidal: dict[str, Any],
) -> dict[str, Any]:
    return _run_full_scale_scip_closed_loop_ps13(executor, backend, seeds, tidal)


def plot_ps13_experiments(exp: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2), dpi=160)

    # (1) 20-seed 配对随机跨环境一致性散点图（Python DES vs PS13）
    ax = axes[0, 0]
    for label, key, color, marker in [
        ("B1_ETA_I0 (现行)", "B1_ETA_I0", "#f59e0b", "s"),
        ("B3_MPC_I2 (优化)", "B3_MPC_I2", "#0f766e", "o"),
    ]:
        rows = exp["paired_stochastic_20seeds"][key]["per_seed"]
        xs = [r["python_mean_wait_s"] for r in rows]
        ys = [r["ps13_mean_wait_s"] for r in rows]
        ax.scatter(xs, ys, color=color, marker=marker, s=42, alpha=0.85, label=label)
    lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
    hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, alpha=0.6, label="y = x 完全一致线")
    ax.set_xlabel("Python DES 早高峰平均等待时间 (s)")
    ax.set_ylabel("Plant Simulation 13 原生平均等待时间 (s)")
    ax.set_title("20 种子配对跨仿真器一致性")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)

    # (2) 客流强度敏感性（40% ~ 120%，原生 PS13）
    ax = axes[0, 1]
    loads = [int(round(r["load_scale"] * 100)) for r in exp["load_sensitivity_ps13"]]
    ax.plot(loads, [r["b1_mean_wait_s"] for r in exp["load_sensitivity_ps13"]], "-s", color="#f59e0b", lw=2.0, label="PS13 现行 B1_ETA_I0")
    ax.plot(loads, [r["b3_mean_wait_s"] for r in exp["load_sensitivity_ps13"]], "-o", color="#0f766e", lw=2.0, label="PS13 优化 B3_MPC_I2")
    ax.set_xlabel("早高峰客流强度 (%)")
    ax.set_ylabel("全楼平均等待时间 (s)")
    ax.set_title("Plant Simulation 13 原生客流强度—等待曲线")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)

    # (3) 分楼层服务公平性（2F~12F，20 种子原生 PS13 均值）
    ax = axes[1, 0]
    floors = list(range(2, 13))
    x = np.arange(len(floors))
    w = 0.36
    b1_fl = [exp["floor_fairness_ps13"]["B1_ETA_I0"][str(f)]["mean_wait_s"] for f in floors]
    b3_fl = [exp["floor_fairness_ps13"]["B3_MPC_I2"][str(f)]["mean_wait_s"] for f in floors]
    ax.bar(x - w / 2, b1_fl, w, color="#f59e0b", label="PS13 现行 B1_ETA_I0")
    ax.bar(x + w / 2, b3_fl, w, color="#0f766e", label="PS13 优化 B3_MPC_I2")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{f}F" for f in floors], fontsize=8.5)
    ax.set_ylabel("分楼层平均等待时间 (s)")
    ax.set_title("Plant Simulation 13 原生分楼层公平性（2F~12F）")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)

    # (4) 运力分析与单梯故障压力测试（1~3 梯 + 中区单梯故障）
    ax = axes[1, 1]
    cap_rows = exp["capacity_and_outage_ps13"]
    labels = [r["scenario"] for r in cap_rows]
    y_b1 = [r["b1_mean_wait_s"] for r in cap_rows]
    y_b3 = [r["b3_mean_wait_s"] for r in cap_rows]
    x2 = np.arange(len(labels))
    ax.bar(x2 - w / 2, y_b1, w, color="#f59e0b", label="B1_ETA_I0")
    ax.bar(x2 + w / 2, y_b3, w, color="#0f766e", label="B3_MPC_I2")
    ax.set_xticks(x2)
    ax.set_xticklabels(labels, fontsize=8, rotation=12)
    ax.set_ylabel("平均等待时间 (s)")
    ax.set_title("PS13 原生运力配置与单梯退出压力测试")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)

    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG)
    plt.close(fig)


def run_experiments(
    execute: bool,
    confirm_real: bool,
    n_seeds: int = 20,
    bridge_root: Path | None = None,
    closed_loop_seeds: list[int] | None = None,
) -> dict[str, Any]:
    if not (execute and confirm_real):
        return {
            "mode": "offline_dry_run",
            "n_seeds": n_seeds,
            "stoch_equiv_margin_s": STOCH_EQUIV_MARGIN_S,
            "stoch_tost_alpha": STOCH_TOST_ALPHA,
            "base_spp_exists": BASE_SPP.exists(),
        }

    resolved_bridge = resolve_bridge_root(bridge_root)
    ensure_bridge_importable(resolved_bridge)
    from psbridge.com.executor import ComExecutor  # noqa: E402
    from psbridge.com.win32 import pythoncom_finalizer, pythoncom_initializer  # noqa: E402
    from psbridge.config import BridgeConfig  # noqa: E402
    from psbridge.core.ops import SafeOps  # noqa: E402

    tidal = extract_tidal_summary()
    cfg_py = ElevatorConfig(capacity=9)
    py_sim = DormElevatorSimulator(cfg=cfg_py)
    fc_fn = make_causal_forecast_fn("morning_peak", summary=tidal)

    ps_root = REPO / "plant_simulation"
    run_dir = ps_root / "runs" / time.strftime("exp_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    backend = make_isolated_win32_backend(resolved_bridge, model_root=ps_root)
    bcfg = BridgeConfig(
        work_dir=run_dir / "work",
        model_root=ps_root,
        com_timeout_s=45.0,
        operation_timeout_s=120.0,
        allow_model_write=True,
        auto_save_on_disconnect=False,
        backend="win32",
    )
    executor = ComExecutor(name="campuslift-ps13-exp", initializer=pythoncom_initializer, finalizer=pythoncom_finalizer)
    ops = SafeOps(backend=backend, executor=executor, config=bcfg)

    stoch_out: dict[str, Any] = {}
    floor_acc: dict[str, dict[str, list[float]]] = {
        "B1_ETA_I0": {str(f): [] for f in range(1, 13)},
        "B3_MPC_I2": {str(f): [] for f in range(1, 13)},
    }
    load_rows: list[dict[str, Any]] = []
    cap_rows: list[dict[str, Any]] = []
    scip_loop: dict[str, Any] = {}

    ops.connect()
    try:
        ops.load_model(str(BASE_SPP))

        # 1. 20 种子配对随机跨环境验证（B1_ETA_I0 + B3_MPC_I2）
        seed_trips = [
            generate_peak_trips("morning_peak", np.random.default_rng(1000 + i), summary=tidal)
            for i in range(n_seeds)
        ]
        for strat_name, py_pol, tier in [
            ("B1_ETA_I0", ETAPolicy(use_load=False), "I0"),
            ("B3_MPC_I2", FairnessPredictiveMPCPolicy(), "I2"),
        ]:
            per_seed = []
            for idx, tr in enumerate(seed_trips):
                seed = 1000 + idx
                write_trips_to_ps13(executor, backend, tr)
                set_ps13_params(executor, backend, strategy=strat_name, cutoff_policy="drain", horizon_s=3300.0, enable_3d=0, active_mask=7)
                _run_ps13_until_done(executor, backend, 5400.0)
                ps_s = read_ps13_summary(executor, backend)
                py_s = py_sim.run(tr, py_pol, tier=tier, horizon_s=3300.0, forecast_fn=fc_fn)
                for f_str, f_val in ps_s["per_floor"].items():
                    if f_val["count"] > 0:
                        floor_acc[strat_name][f_str].append(float(f_val["mean_wait_s"]))
                per_seed.append({
                    "seed": seed,
                    "ps13_mean_wait_s": round(float(ps_s["mean_wait_s"]), 2),
                    "python_mean_wait_s": float(py_s["mean_wait_s"]),
                    "diff_s": round(float(ps_s["mean_wait_s"]) - float(py_s["mean_wait_s"]), 3),
                    "ps13_5f_wait_s": round(float(ps_s["mean_wait_5f_s"]), 2),
                    "python_5f_wait_s": float(py_s["mean_wait_5f_s"]),
                    "ps13_5f_bypasses": int(ps_s["bypasses_5f"]),
                    "python_5f_bypasses": int(py_s["full_car_bypasses_5f"]),
                    "ps13_worst_floor_s": round(float(ps_s["worst_floor_wait_s"]), 2),
                    "ps13_conservation_ok": bool(int(ps_s["conservation_ok"]) == 1),
                })
            ps_arr = np.array([r["ps13_mean_wait_s"] for r in per_seed])
            py_arr = np.array([r["python_mean_wait_s"] for r in per_seed])
            diffs = ps_arr - py_arr
            tost = paired_tost(ps_arr, py_arr, margin_s=STOCH_EQUIV_MARGIN_S, alpha=STOCH_TOST_ALPHA)
            stoch_out[strat_name] = {
                "ps13_mean_wait_s": round(float(np.mean(ps_arr)), 2),
                "python_mean_wait_s": round(float(np.mean(py_arr)), 2),
                "paired_mean_diff_s": round(float(np.mean(diffs)), 3),
                "paired_abs_mean_diff_s": round(float(np.mean(np.abs(diffs))), 3),
                "paired_max_abs_diff_s": round(float(np.max(np.abs(diffs))), 3),
                "paired_ttest_t": tost["paired_ttest_t"],
                "paired_ttest_p": tost["paired_ttest_p"],
                "tost_margin_s": tost["margin_s"],
                "tost_p_value": tost["tost_p_value"],
                "tost_equivalent": tost["equivalent"],
                "ci90_lower_s": tost["ci90_lower_s"],
                "ci90_upper_s": tost["ci90_upper_s"],
                "ps13_5f_mean_wait_s": round(float(np.mean([r["ps13_5f_wait_s"] for r in per_seed])), 2),
                "ps13_5f_mean_bypasses": round(float(np.mean([r["ps13_5f_bypasses"] for r in per_seed])), 1),
                "ps13_worst_floor_mean_s": round(float(np.mean([r["ps13_worst_floor_s"] for r in per_seed])), 2),
                "all_conservation_ok": bool(all(r["ps13_conservation_ok"] for r in per_seed)),
                "within_predeclared_equiv_margin": bool(abs(float(np.mean(diffs))) <= STOCH_EQUIV_MARGIN_S),
                "per_seed": per_seed,
            }

        # 2. 原生 PS13 客流强度敏感性（40% ~ 120%，5 种子均值）
        for ls in (0.4, 0.6, 0.8, 1.0, 1.2):
            b1_ws, b3_ws, b1_5f, b3_5f = [], [], [], []
            for s_idx in range(5):
                tr = generate_peak_trips("morning_peak", np.random.default_rng(1100 + s_idx), summary=tidal, load_scale=ls)
                write_trips_to_ps13(executor, backend, tr)
                set_ps13_params(executor, backend, strategy="B1_ETA_I0", cutoff_policy="drain", horizon_s=3300.0, enable_3d=0, active_mask=7)
                _run_ps13_until_done(executor, backend, 6000.0)
                s1 = read_ps13_summary(executor, backend)
                b1_ws.append(float(s1["mean_wait_s"])); b1_5f.append(float(s1["mean_wait_5f_s"]))

                set_ps13_params(executor, backend, strategy="B3_MPC_I2", cutoff_policy="drain", horizon_s=3300.0, enable_3d=0, active_mask=7)
                _run_ps13_until_done(executor, backend, 6000.0)
                s3 = read_ps13_summary(executor, backend)
                b3_ws.append(float(s3["mean_wait_s"])); b3_5f.append(float(s3["mean_wait_5f_s"]))
            load_rows.append({
                "load_scale": ls,
                "b1_mean_wait_s": round(float(np.mean(b1_ws)), 2),
                "b3_mean_wait_s": round(float(np.mean(b3_ws)), 2),
                "b1_5f_wait_s": round(float(np.mean(b1_5f)), 2),
                "b3_5f_wait_s": round(float(np.mean(b3_5f)), 2),
            })

        # 3. 运力分析与单梯故障压力测试（中区 1 梯 vs 中区 2 梯 / 全楼 2 梯(故障) vs 3 梯正常，5 种子均值）
        fleet_specs = [
            ("3梯正常(1+2)", 7, 0, "all"),
            ("中区单梯故障(1+1)", 7, 3, "all"),
            ("仅中区2梯(0+2)", 6, 0, "middle_only"),
            ("仅中区1梯(0+1)", 2, 0, "middle_only"),
        ]
        for label, mask, dis_car, core_mode in fleet_specs:
            b1_ws, b3_ws = [], []
            for s_idx in range(5):
                tr = seed_trips[s_idx]
                if core_mode == "middle_only":
                    tr = [t for t in tr if t["core"] == "middle"]
                write_trips_to_ps13(executor, backend, tr)
                set_ps13_params(executor, backend, strategy="B1_ETA_I0", disabled_car=dis_car, cutoff_policy="drain", horizon_s=3300.0, enable_3d=0, active_mask=mask)
                _run_ps13_until_done(executor, backend, 7200.0)
                b1_ws.append(float(read_ps13_summary(executor, backend)["mean_wait_s"]))

                set_ps13_params(executor, backend, strategy="B3_MPC_I2", disabled_car=dis_car, cutoff_policy="drain", horizon_s=3300.0, enable_3d=0, active_mask=mask)
                _run_ps13_until_done(executor, backend, 7200.0)
                b3_ws.append(float(read_ps13_summary(executor, backend)["mean_wait_s"]))
            cap_rows.append({
                "scenario": label,
                "active_mask": mask,
                "disabled_car": dis_car,
                "b1_mean_wait_s": round(float(np.mean(b1_ws)), 2),
                "b3_mean_wait_s": round(float(np.mean(b3_ws)), 2),
            })

        # 4. 全尺度 PS13 <-> SCIP 闭环联动验证
        cl_seeds = closed_loop_seeds if closed_loop_seeds is not None else [1000 + i for i in range(min(n_seeds, 5))]
        scip_loop = _run_scip_closed_loop_ps13(executor, backend, cl_seeds, tidal)
    finally:
        ops.disconnect()
        executor.close()

    floor_fairness = {
        strat: {
            f: {"mean_wait_s": round(float(np.mean(vals)), 2) if vals else 0.0}
            for f, vals in fmap.items()
        }
        for strat, fmap in floor_acc.items()
    }

    exp_payload = {
        "provenance": f"Plant Simulation 13.0.0.839 原生批量实验（{n_seeds} 种子配对 CRN + 负载/运力/故障扫描）",
        "stoch_equiv_margin_s": STOCH_EQUIV_MARGIN_S,
        "stoch_tost_alpha": STOCH_TOST_ALPHA,
        "paired_stochastic_20seeds": stoch_out,
        "floor_fairness_ps13": floor_fairness,
        "load_sensitivity_ps13": load_rows,
        "capacity_and_outage_ps13": cap_rows,
    }
    OUT_EXP_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_EXP_JSON.write_text(json.dumps(exp_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_SCIP_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_SCIP_JSON.write_text(json.dumps(scip_loop, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_ps13_experiments(exp_payload)
    return {"experiments": exp_payload, "scip_closed_loop": scip_loop}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--confirm-real-machine", action="store_true")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--closed-loop-seeds", type=int, default=5)
    ap.add_argument("--bridge-root", type=Path, default=None)
    args = ap.parse_args()
    cl_seeds = [1000 + i for i in range(args.closed_loop_seeds)]
    out = run_experiments(
        args.execute,
        args.confirm_real_machine,
        n_seeds=args.seeds,
        bridge_root=args.bridge_root,
        closed_loop_seeds=cl_seeds,
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))
