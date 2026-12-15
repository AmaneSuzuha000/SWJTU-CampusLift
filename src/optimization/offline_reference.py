"""IDEAL OFFLINE OMNISCIENT REFERENCE ONLY — 小规模 2 梯“全知”离线参考。

.. warning::
   **IDEAL OFFLINE OMNISCIENT REFERENCE ONLY — non-causal（预先知道全部未来到达时刻与
   目的层）；NOT a fair online baseline。**

   本模块求解的是 **不可实现的理想全知参考**：它同时拥有
   1) 全部未来乘客到达时刻与目的地、2) 任意的轿厢—乘客分配决策、3) 任意接客顺序决策。
   任何在线策略（只能看到 I0/I1/I2 有限感知，且必须因果地逐个事件决策）都不可能达到该值。
   因此本模块的输出**只能**用于量化 **Value of Information (VoI) / Optimality Gap**：
   ``VoI = 在线策略平均等待 − 理想离线参考``，而不是用于证明在线策略优劣。

   精确性边界（诚实披露）：穷举覆盖全部 $2^n$ 个两梯分配与每部轿厢的全部 $|S|!$ 个接客
   顺序排列；在给定接客顺序后，乘客级事件推进采用固定规则（满载时先送最近的内选目的层；
   前往下一接客层途中顺路先下最近的内选乘客）。因此它是“全知分配+顺序搜索下的参考策略”，
   **不是**对所有物理可行运行图（例如任意内选送达穿插策略）的严格数学下界认证。
   文档中的 ``naive_release_lower_bound`` 才是可解析证明的（宽松）下界；
   ``offline_ideal`` 与在线策略的比较只作为经验性参考（6 个小实例上实测均不劣于在线）。

求解方式（穷举分配 × 穷举顺序，无启发式剪枝）
----------------------------------------------
对 2 部 ``middle`` 核心筒轿厢、``n`` 个乘客的小规模实例：

1. 对每一部轿厢与每一个乘客子集 ``S``，穷举 ``S`` 的全部接客顺序排列（``|S|!``），
   用与 ``elevator_sim`` 一致的 ``travel_time_s`` / ``dwell_time_s`` 物理逐事件推进，
   得到该子集在此规则下的最小合计等待 ``best_car(S)``；
2. 两梯之间除“每乘客恰好被分配一次”外无耦合（小规模实例 ``n < capacity``），
   联合搜索 = ``min_S [best_car(S) + best_car(全集的补集)]`` —— 对 ``2^n`` 个分配的
   **穷举**，且每个分配内部顺序也是 **穷举**，故是在该固定运行规则下的最小值。
3. 乘客被接走前必须先到达电梯厅（``arrival_s`` 为释放时间），轿厢可提前到位等待，
   因此不会出现“未来乘客被提前接走”的非法加速。

可穷举规模
----------
``n <= 8`` 时总评估次数为 ``Σ_k C(n,k)·k! ≈ e·n!``（n=8 时约 1.1e5 次事件推进），
在数秒内完成并可声明 ``exhaustive = True``。更大的 ``n`` 会显式抛错而不是静默给出
非最优的“伪参考”。

输出：``results/optimization/offline_reference.json``
（由 ``python -m src.optimization.offline_reference`` 生成）。
"""
from __future__ import annotations

import itertools
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from demand_forecast.dorm_tidal_demand import (
    extract_tidal_summary,
    make_causal_forecast_fn,
)
from elevator_sim.kinematics import ElevatorConfig, dwell_time_s, travel_time_s
from elevator_sim.simulator import DormElevatorSimulator
from optimization.mip_rolling import MIPRollingPolicy
from policies.baselines import ETAPolicy
from policies.mpc_policy import FairnessPredictiveMPCPolicy

REPO = Path(__file__).resolve().parents[2]
OUT_PATH = REPO / "results" / "optimization" / "offline_reference.json"

OMNISCIENT_LABEL = (
    "IDEAL OFFLINE OMNISCIENT REFERENCE ONLY — non-causal (knows full future arrival times "
    "& destinations); NOT a fair online baseline"
)

MAX_EXHAUSTIVE_TRIPS = 8
#: 小规模实例使用的楼层集合（4-6 层范围）
SMALL_FLOOR_SETS: dict[str, tuple[int, ...]] = {
    "low_zone": (1, 3, 4, 5, 6),
    "mid_zone": (1, 2, 4, 5, 6),
}


# ---------------------------------------------------------------------------
# 单轿厢精确事件推进（物理与 elevator_sim 完全一致）
# ---------------------------------------------------------------------------
def _serve_car_route(
    start_floor: int,
    ordered: list[dict[str, Any]],
    cfg: ElevatorConfig,
) -> tuple[float, dict[int, float]]:
    """按给定接客顺序推进单轿厢，返回 (合计等待 s, {trip_idx: 等待 s})。"""
    cap = cfg.capacity
    t = 0.0
    floor = int(start_floor)
    onboard: list[int] = []
    waits: dict[int, float] = {}
    pending = list(ordered)
    guard = 0
    limit = 8 * len(ordered) + 16

    while (pending or onboard) and guard < limit:
        guard += 1
        next_origin = int(pending[0]["origin"]) if pending else None
        onboard_full = len(onboard) >= cap and bool(onboard)

        if onboard_full:
            stop = min(onboard, key=lambda f: (abs(f - floor), f))
        elif next_origin is None:
            stop = min(onboard, key=lambda f: (abs(f - floor), f))
        elif next_origin == floor:
            stop = floor
        else:
            lo, hi = min(floor, next_origin), max(floor, next_origin)
            between = [f for f in onboard if lo <= f <= hi and f != floor]
            if between:
                stop = min(between, key=lambda f: (abs(f - floor), f))
            else:
                stop = next_origin

        # ---- 移动（仅空闲到“最早尚未到达”的该层乘客，已到达者立刻上客）----
        arr = t + travel_time_s(floor, stop, cfg)
        if next_origin is not None and stop == next_origin:
            not_yet = [
                float(tr["arrival_s"])
                for tr in pending
                if int(tr["origin"]) == stop and float(tr["arrival_s"]) > arr + 1e-9
            ]
            if not_yet:
                arr = max(arr, min(not_yet))
        t = arr
        floor = stop

        # ---- 下客 ----
        n_al = sum(1 for d in onboard if d == floor)
        if n_al:
            onboard = [d for d in onboard if d != floor]

        # ---- 上客（容量受限；同层已到达者全部上客）----
        n_bd = 0
        ready = [
            tr
            for tr in pending
            if int(tr["origin"]) == floor and float(tr["arrival_s"]) <= t + 1e-9
        ]
        for tr in ready:
            if len(onboard) >= cap:
                break
            pending.remove(tr)
            waits[int(tr["idx"])] = max(0.0, t - float(tr["arrival_s"]))
            onboard.append(int(tr["dest"]))
            n_bd += 1

        if n_al or n_bd:
            t += dwell_time_s(n_al, n_bd, cfg)

    if pending:
        raise RuntimeError("ideal offline DES failed to serve the given trip order")
    return float(sum(waits.values())), waits


def _best_car_plan(
    start_floor: int,
    subset: tuple[int, ...],
    trips: list[dict[str, Any]],
    cfg: ElevatorConfig,
) -> tuple[float, tuple[int, ...], dict[int, float]]:
    """穷举 ``subset`` 的全部接客顺序，返回该轿厢的精确最小合计等待。"""
    if not subset:
        return 0.0, (), {}
    best: tuple[float, tuple[int, ...], dict[int, float]] | None = None
    for perm in itertools.permutations(subset):
        ordered = [trips[i] for i in perm]
        tot, waits = _serve_car_route(start_floor, ordered, cfg)
        if best is None or tot < best[0] - 1e-12:
            best = (tot, perm, waits)
    assert best is not None
    return best


# ---------------------------------------------------------------------------
# 全知离线参考搜索（2 梯小规模；固定乘客级运行规则）
# ---------------------------------------------------------------------------
def solve_offline_exact_small(
    trips: list[dict[str, Any]],
    cfg: ElevatorConfig | None = None,
    start_floors: tuple[int, int] = (1, 1),
) -> dict[str, Any]:
    """求解 2 梯小规模“全知”离线参考（穷举分配 × 穷举接客顺序，固定运行规则）。

    .. warning::
       **IDEAL OFFLINE OMNISCIENT REFERENCE ONLY — non-causal; NOT a fair online baseline.**
       结果对应固定乘客级运行规则下的全知搜索，不是经证明的严格数学下界。

    Returns
    -------
    dict
        ``total_wait_s`` / ``mean_wait_s`` / ``max_wait_s`` / ``assignment`` /
        ``car_orders`` / ``wait_by_trip`` / ``n_assignment_evaluations`` /
        ``n_route_evaluations`` / ``exhaustive`` / ``label``。
    """
    cfg = cfg or ElevatorConfig(capacity=9)
    n = len(trips)
    if n > MAX_EXHAUSTIVE_TRIPS:
        raise ValueError(
            f"IDEAL OFFLINE OMNISCIENT REFERENCE ONLY supports n <= {MAX_EXHAUSTIVE_TRIPS} "
            f"(got n={n}); larger instances cannot be enumerated exhaustively and therefore must "
            "not be reported as an exact reference."
        )
    t0 = time.perf_counter()
    norm = [
        {
            "idx": i,
            "arrival_s": float(tr["arrival_s"]),
            "origin": int(tr["origin"]),
            "dest": int(tr["dest"]),
        }
        for i, tr in enumerate(trips)
    ]
    all_idx = tuple(range(n))
    cache: dict[tuple[int, tuple[int, ...]], tuple[float, tuple[int, ...], dict[int, float]]] = {}
    n_route_evals = 0

    def best_for(car_slot: int, subset: tuple[int, ...]):
        nonlocal n_route_evals
        key = (int(start_floors[car_slot]), tuple(subset))
        if key not in cache:
            k = len(subset)
            n_route_evals += 1 if k == 0 else int(math.factorial(k))
            cache[key] = _best_car_plan(int(start_floors[car_slot]), tuple(subset), norm, cfg)
        return cache[key]

    # 预先把所有子集的最优顺序算好（两梯起点相同则共享缓存，故只算一遍）
    for k in range(n + 1):
        for sub in itertools.combinations(all_idx, k):
            best_for(0, sub)
            if start_floors[0] != start_floors[1]:
                best_for(1, sub)

    best_total = float("inf")
    best_part: tuple[int, ...] = ()
    n_assign = 0
    for k in range(n + 1):
        for sub in itertools.combinations(all_idx, k):
            comp = tuple(i for i in all_idx if i not in sub)
            n_assign += 1
            tot = best_for(0, sub)[0] + best_for(1, comp)[0]
            if tot < best_total - 1e-12:
                best_total = tot
                best_part = sub

    comp = tuple(i for i in all_idx if i not in best_part)
    _, order_a, waits_a = best_for(0, best_part)
    _, order_b, waits_b = best_for(1, comp)
    wait_by_trip = {**waits_a, **waits_b}
    waits = [wait_by_trip[i] for i in range(n)]

    return {
        "label": OMNISCIENT_LABEL,
        "non_causal": True,
        "fair_online_baseline": False,
        "exhaustive": True,
        "n_trips": n,
        "n_assignment_evaluations": int(n_assign),
        "n_route_evaluations": int(n_route_evals),
        "solve_time_s": round(time.perf_counter() - t0, 4),
        "total_wait_s": round(best_total, 4),
        "mean_wait_s": round(float(np.mean(waits)), 4) if n else 0.0,
        "max_wait_s": round(float(np.max(waits)), 4) if n else 0.0,
        "assignment": {
            "car_1": [int(i) for i in best_part],
            "car_2": [int(i) for i in comp],
        },
        "car_orders": {
            "car_1": [int(i) for i in order_a],
            "car_2": [int(i) for i in order_b],
        },
        "wait_by_trip": {str(i): round(float(wait_by_trip[i]), 4) for i in range(n)},
        "start_floors": [int(start_floors[0]), int(start_floors[1])],
    }


def naive_release_lower_bound(
    trips: list[dict[str, Any]], cfg: ElevatorConfig | None = None, start_floors: tuple[int, int] = (1, 1)
) -> float:
    """无容量/无排队耦合的平凡下界：单乘客等待 >= max(0, 最近梯到其起始层耗时 - 到达时刻)。"""
    cfg = cfg or ElevatorConfig(capacity=9)
    if not trips:
        return 0.0
    vals = []
    for tr in trips:
        reach = min(travel_time_s(int(f), int(tr["origin"]), cfg) for f in start_floors)
        vals.append(max(0.0, reach - float(tr["arrival_s"])))
    return round(float(np.mean(vals)), 4)


# ---------------------------------------------------------------------------
# 小规模实例生成 + 在线策略对照（同一批场景）
# ---------------------------------------------------------------------------
def make_small_instance(
    seed: int,
    n_trips: int,
    floor_set: tuple[int, ...] = SMALL_FLOOR_SETS["low_zone"],
    spread_s: float = 60.0,
    down_share: float = 0.65,
) -> list[dict[str, Any]]:
    """生成 middle 核心筒小规模下行潮汐实例（严格确定性、可用 CRN 复现）。

    ``spread_s`` 控制全部到达时刻的紧致窗口；窗口越紧，全知下界越不平凡
    （两部梯无法同时出现在所有楼层，等待必然累积）。
    """
    rng = np.random.default_rng(seed)
    origins = tuple(f for f in floor_set if f != 1)
    trips: list[dict[str, Any]] = []
    for _ in range(n_trips):
        origin = int(origins[int(rng.integers(0, len(origins)))])
        if rng.random() < down_share:
            dest = 1
        else:
            dest = int(floor_set[int(rng.integers(0, len(floor_set)))])
            while dest == origin:
                dest = int(floor_set[int(rng.integers(0, len(floor_set)))])
        trips.append(
            {
                "arrival_s": round(float(rng.uniform(0.0, spread_s)), 2),
                "origin": origin,
                "dest": dest,
                "core": "middle",
            }
        )
    trips.sort(key=lambda x: x["arrival_s"])
    return trips


def _online_mean_wait(
    trips: list[dict[str, Any]],
    policy: Any,
    tier: str,
    cfg: ElevatorConfig,
    forecast_fn: Any,
) -> dict[str, Any]:
    sim = DormElevatorSimulator(cfg=cfg)
    last_arrival = max((float(t["arrival_s"]) for t in trips), default=0.0)
    run = sim.run(
        trips,
        policy,
        tier=tier,
        horizon_s=last_arrival + 900.0,
        forecast_fn=forecast_fn,
    )
    return {
        "mean_wait_s": float(run["mean_wait_s"]),
        "max_wait_s": float(run["max_wait_s"]),
        "completion_rate": float(run["completion_rate"]),
        "total_stops": int(run["total_stops"]),
    }


def run_reference(
    n_seeds: int = 2,
    trip_sizes: tuple[int, ...] = (6, 7, 8),
    seed_base: int = 2000,
) -> dict[str, Any]:
    """在完全相同的小规模实例上对比“全知离线理想下界”与三种在线策略。"""
    cfg = ElevatorConfig(capacity=9)
    summary = extract_tidal_summary()
    fc_fn = make_causal_forecast_fn("morning_peak", summary=summary)
    floor_sets = list(SMALL_FLOOR_SETS.values())

    rows: list[dict[str, Any]] = []
    for size_i, n_trips in enumerate(trip_sizes):
        for s_i in range(n_seeds):
            seed = seed_base + 100 * size_i + s_i
            floor_set = floor_sets[s_i % len(floor_sets)]
            trips = make_small_instance(seed, n_trips, floor_set=floor_set)
            offline = solve_offline_exact_small(trips, cfg=cfg, start_floors=(1, 1))
            lb = naive_release_lower_bound(trips, cfg=cfg, start_floors=(1, 1))

            online: dict[str, Any] = {}
            online["B1_ETA_I0"] = _online_mean_wait(trips, ETAPolicy(use_load=False), "I0", cfg, fc_fn)
            online["B1_ETA_I1"] = _online_mean_wait(trips, ETAPolicy(use_load=True), "I1", cfg, fc_fn)
            online["B3_MPC_I2"] = _online_mean_wait(
                trips, FairnessPredictiveMPCPolicy(), "I2", cfg, fc_fn
            )
            roll_pol = MIPRollingPolicy(cfg=cfg, alpha=1.0, beta=0.0, gamma=0.05)
            online["MIP-Rolling"] = _online_mean_wait(trips, roll_pol, "I2", cfg, fc_fn)
            online["MIP-Rolling"]["scip"] = roll_pol.stats()

            voi = {
                name: round(float(online[name]["mean_wait_s"]) - float(offline["mean_wait_s"]), 3)
                for name in online
            }
            rel_gap = {
                name: (
                    round(
                        100.0
                        * (float(online[name]["mean_wait_s"]) - float(offline["mean_wait_s"]))
                        / max(1e-9, float(offline["mean_wait_s"])),
                        2,
                    )
                    if float(offline["mean_wait_s"]) > 0
                    else 0.0
                )
                for name in online
            }
            rows.append(
                {
                    "instance": f"n{n_trips}_seed{seed}",
                    "seed": seed,
                    "n_trips": n_trips,
                    "floor_set": list(floor_set),
                    "trips": trips,
                    "offline_ideal": offline,
                    "naive_release_lower_bound_mean_wait_s": lb,
                    "online": online,
                    "value_of_information_s": voi,
                    "relative_gap_pct": rel_gap,
                }
            )

    def _agg(key: str) -> dict[str, float]:
        a = [float(r["online"][key]["mean_wait_s"]) for r in rows]
        return {"mean_wait_s": round(float(np.mean(a)), 3), "max_wait_s_of_means": round(float(np.max(a)), 3)}

    summary_out = {
        "n_instances": len(rows),
        "trip_sizes": list(trip_sizes),
        "offline_ideal_mean_wait_s": round(
            float(np.mean([float(r["offline_ideal"]["mean_wait_s"]) for r in rows])), 3
        ),
        "online_mean_wait_s": {k: _agg(k) for k in ("B1_ETA_I0", "B1_ETA_I1", "B3_MPC_I2", "MIP-Rolling")},
    }
    summary_out["value_of_information_s"] = {
        k: round(
            float(np.mean([float(r["value_of_information_s"][k]) for r in rows])), 3
        )
        for k in ("B1_ETA_I0", "B1_ETA_I1", "B3_MPC_I2", "MIP-Rolling")
    }

    payload = {
        "benchmark_label": OMNISCIENT_LABEL,
        "warning": (
            "non-causal ideal omniscient reference with full future knowledge; NOT a fair online "
            "baseline and not a certified lower bound over every physically admissible drop policy. "
            "Use only to quantify Value of Information / empirical optimality gap."
        ),
        "interpretation": {
            "certified_mathematical_lower_bound": False,
            "provable_loose_lower_bound": "naive_release_lower_bound_mean_wait_s",
            "exhaustive_over": "2^n car partitions x k! pickup-order permutations per car",
            "fixed_rule": "when onboard is full go to nearest onboard destination; between current floor and next pickup floor stop at nearest onboard destination first",
        },
        "provenance": (
            "SYN DES + exact exhaustive ordered-partition search over 2 middle-core cars "
            f"(capacity=9, n_trips in {list(trip_sizes)}, seeds {seed_base}.. , "
            "causal forecast = make_causal_forecast_fn)"
        ),
        "method": {
            "assignment": "exhaustive 2^n partitions",
            "ordering": "exhaustive k! pickup permutations per car under fixed passenger-level route rule",
            "physics": "elevator_sim.kinematics travel_time_s / dwell_time_s (identical to DES)",
            "release_time_respected": True,
            "max_exhaustive_trips": MAX_EXHAUSTIVE_TRIPS,
        },
        "summary": summary_out,
        "instances": rows,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    payload = run_reference()
    print(f"[{OMNISCIENT_LABEL}]")
    hdr = (
        f"{'instance':>16s} | {'offline':>8s} {'LB':>7s} | {'B1_I0':>7s} {'B1_I1':>7s} "
        f"{'B3_I2':>7s} {'MIP-R':>7s} | {'VoI(B3)':>8s} {'VoI(MIP)':>9s}"
    )
    print(hdr)
    for r in payload["instances"]:
        o = r["offline_ideal"]["mean_wait_s"]
        on = r["online"]
        print(
            f"{r['instance']:>16s} | {o:>8.2f} {r['naive_release_lower_bound_mean_wait_s']:>7.2f} | "
            f"{on['B1_ETA_I0']['mean_wait_s']:>7.2f} {on['B1_ETA_I1']['mean_wait_s']:>7.2f} "
            f"{on['B3_MPC_I2']['mean_wait_s']:>7.2f} {on['MIP-Rolling']['mean_wait_s']:>7.2f} | "
            f"{r['value_of_information_s']['B3_MPC_I2']:>8.2f} {r['value_of_information_s']['MIP-Rolling']:>9.2f}"
        )
    s = payload["summary"]
    print(
        f"\nmean over {s['n_instances']} instances: offline ideal={s['offline_ideal_mean_wait_s']:.2f}s | "
        + " | ".join(f"{k}={v['mean_wait_s']:.2f}s" for k, v in s["online_mean_wait_s"].items())
    )
    print("mean VoI(s):", s["value_of_information_s"])
    print(f"written -> {OUT_PATH}")


if __name__ == "__main__":
    main()