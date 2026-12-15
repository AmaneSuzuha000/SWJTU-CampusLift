"""M4 混合整数规划：可行方案选择模型（MIP-Exact，基于 SCIP / pyscipopt）与独立穷举验证器。

严格对应 research/math_model/MATHEMATICAL_MODEL.md §M4：
  - 变量：z_{er} in {0,1}，u_h in {0,1}，W_max >= 0
  - 约束：每梯选 1 条方案；每呼叫要么被恰好 1 梯覆盖要么记入 u_h；W_max 线性化上界
  - 多目标：alpha * sum(w_h * wait_h) + beta * W_max + gamma * sum(travel) + M_un * sum(u_h)

精确性范围（诚实披露）
======================
1. **精确的含义是“给定方案集 R_e 上的集合划分 MILP 精确求解”**：
   - ``build_feasible_routes`` 枚举每部轿厢的外呼子集（最多 ``max_calls_per_car`` 个），
     每个子集由 ``_evaluate_car_subset`` 生成一条确定性的方向性扫掠 FSM 路线，
     **不枚举同一子集的所有可能服务顺序排列**；
   - ``solve_brute_force`` 不调用 SCIP，独立枚举每个外呼的归属，再调用同一个
     ``_evaluate_car_subset`` 与同一目标式；因此 6/6 逐位一致验证的是 **MILP 建模 /
     线性化 / 约束与枚举搜索的一致性**，而不是独立验证 ``_evaluate_car_subset`` 的物理语义；
   - 物理语义由方向性扫掠探针、内选承诺探针以及 Python DES <-> Plant Simulation 13
     确定性/随机交叉验证共同约束。
2. **代理目的层与等待代理**：``_evaluate_car_subset`` 在外呼级信息模型下使用代理目的层
   （下行 -> 1F，上行 -> min(N_f, f+4)）与均摊下客规则。代理会影响 ``travel_cost_s``、
   方向锁，也会通过下客/驻留/容量释放影响后续外呼的 ``wait_by_call``；具体差异量化见
   ``src/optimization/proxy_audit.py`` -> ``results/optimization/proxy_wait_audit.json``。
   因此 MIP 的 wait 是路线级代理等待，不是逐乘客 DES 精确轨迹；在线滚动重规划与
   PS13 原生离散事件执行共同弥合模型—执行差异。

数值精度说明
=======================
1. **方向性扫掠物理对齐 ``simulator.next_stop_for_car``**：
   - 空梯（``est_load == 0`` 且无内选）：
     * 上行段存在 ``above_dn`` 但无 ``above_up`` 时，**先直达最高的下行外呼**
       ``max(above_dn)`` 再全程向下扫掠（这正是修正“下行扫掠被最小楼层截断”的核心）；
     * 下行段存在 ``below_up`` 但无 ``below_dn`` 时，**先直达最低的上行外呼**
       ``min(below_up)`` 再全程向上扫掠；
     * 同段同时存在同向与反向外呼时，按 ``pick_above`` / ``pick_below`` 规则
       先服务同向外呼（``min(above_up)`` / ``max(below_dn)``），绝不吞掉反向长距离外呼。
   - 载客梯（``car_calls`` 非空）：**绝不跳过/取消任何内选**；仅在 ``est_load < cap``
     时顺路接同向外呼，方向锁由剩余内选决定。
2. **真实下客人数**：``car_calls`` 剩 ``k`` 个目的地、机上 ``est_load`` 人时，到达某目的地
   的下客量为 ``est_load``（``k == 1``）或 ``max(1, round(est_load / k))``（并 clamp 到
   ``est_load``）。因此“9 人全部回 1F”的情况在 1F 一次性清空轿厢，不再残留 8 人阻塞后续接单。
3. ``RouteOption`` 增加 ``floors_traveled`` 与 ``stops_count`` 运动学代理。
4. ``solve_mip_exact`` / ``solve_brute_force`` 支持 ε-约束 ``max_w_cap`` 与 ``call_weights``。

ε-约束（ε-constraint）语义
--------------------------
``max_w_cap is not None`` 时模型额外强制 **全覆盖**（``u_h == 0``）并加入硬约束
``W_max <= max_w_cap``。若允许 ``u_h = 1`` 丢弃呼叫，则任何 ``max_w_cap >= 0`` 都恒可行，
ε-约束将退化失效；强制执行全覆盖后，过紧的 ε 会真实地暴露不可行性，
上层滚动控制器即可据此松弛 ε（见 ``optimization/mip_rolling.py``）。
"""
from __future__ import annotations

import itertools
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pyscipopt import Model, quicksum

from elevator_sim.kinematics import ElevatorConfig, dwell_time_s, travel_time_s

CallKey = tuple[int, int]  # (floor, direction)

REPO = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class RouteOption:
    """某轿厢承接某一外呼子集的完整服务方案（含可达等待与运动学代理）。"""

    car_id: int
    covered_calls: tuple[CallKey, ...]
    wait_by_call: dict[CallKey, float]
    travel_cost_s: float
    floors_traveled: int = 0
    stops_count: int = 0


def _evaluate_car_subset(
    car: dict[str, Any],
    subset: tuple[CallKey, ...],
    cfg: ElevatorConfig,
) -> RouteOption | None:
    """给定轿厢当前状态与外呼子集，按方向性扫掠有限状态机计算精确停靠时刻与运动学代理。

    ``None`` 表示该子集无法被此轿厢单趟完成（容量/几何上的真实不可行）。
    """
    cap = cfg.capacity
    load = int(car.get("load_pax", 0))

    cur_floor = int(car["floor"])
    cur_dir = int(car.get("direction", 0))
    t_s = max(0.0, float(car.get("available_delay_s", 0.0)))
    car_calls: set[int] = {int(f) for f in car.get("car_calls", [])}
    remaining: set[CallKey] = set(subset)
    wait_by_call: dict[CallKey, float] = {}
    est_load = load
    floors_traveled = 0
    stops_count = 0

    guard = 0
    while (car_calls or remaining) and guard < 64:
        guard += 1
        carrying = bool(car_calls) or est_load > 0
        nxt: int | None = None

        if carrying:
            # ---- 载客梯：方向锁 + 绝不跳过内选 ----
            if cur_dir >= 0 and any(f > cur_floor for f in car_calls):
                cur_dir = 1
            elif any(f < cur_floor for f in car_calls):
                cur_dir = -1
            elif any(f > cur_floor for f in car_calls):
                cur_dir = 1
            elif not car_calls:
                cur_dir = 0

            sdir_here = 1 if any(f > cur_floor for f in car_calls) else (-1 if car_calls else cur_dir)
            if cur_floor in car_calls:
                nxt = cur_floor
            elif est_load < cap and any(
                h[0] == cur_floor and (sdir_here == 0 or h[1] == sdir_here) for h in remaining
            ):
                nxt = cur_floor
            elif cur_dir == 1:
                stops = [f for f in car_calls if f > cur_floor]
                if est_load < cap:
                    stops += [h[0] for h in remaining if h[0] > cur_floor and h[1] == 1]
                if stops:
                    nxt = min(stops)
            elif cur_dir == -1:
                stops = [f for f in car_calls if f < cur_floor]
                if est_load < cap:
                    stops += [h[0] for h in remaining if h[0] < cur_floor and h[1] == -1]
                if stops:
                    nxt = max(stops)
            if nxt is None and car_calls:
                # 兜底：任何情况下都不丢弃内选
                nxt = min(car_calls, key=lambda f: (abs(f - cur_floor), f))
        else:
            # ---- 空梯：同段同向优先，否则直达最远端反向外呼后全程扫掠 ----
            up_calls = {h[0] for h in remaining if h[1] == 1}
            dn_calls = {h[0] for h in remaining if h[1] == -1}
            if cur_floor in up_calls or cur_floor in dn_calls:
                nxt = cur_floor
            else:
                above_up = [f for f in up_calls if f > cur_floor]
                above_dn = [f for f in dn_calls if f > cur_floor]
                below_dn = [f for f in dn_calls if f < cur_floor]
                below_up = [f for f in up_calls if f < cur_floor]

                def _pick_above() -> int | None:
                    if above_up:
                        return min(above_up)
                    return max(above_dn) if above_dn else None

                def _pick_below() -> int | None:
                    if below_dn:
                        return max(below_dn)
                    return min(below_up) if below_up else None

                if cur_dir >= 0 and (above_up or above_dn):
                    cur_dir = 1
                    nxt = _pick_above()
                elif cur_dir <= 0 and (below_dn or below_up):
                    cur_dir = -1
                    nxt = _pick_below()
                elif above_up or above_dn:
                    cur_dir = 1
                    nxt = _pick_above()
                elif below_dn or below_up:
                    cur_dir = -1
                    nxt = _pick_below()

        if nxt is None:
            break

        # ---- 移动 ----
        t_s += travel_time_s(cur_floor, nxt, cfg)
        floors_traveled += abs(nxt - cur_floor)
        cur_floor = nxt

        # ---- 下客：把机上人数均摊到剩余内选目的地，1F 等终点可一次性清空轿厢 ----
        n_al = 0
        if cur_floor in car_calls:
            k = len(car_calls)
            al = est_load if k <= 1 else max(1, int(round(est_load / k)))
            al = min(al, est_load)
            car_calls.discard(cur_floor)
            est_load = max(0, est_load - al)
            n_al = al
        if not car_calls:
            est_load = 0

        # ---- 上客：仅在 est_load < cap 时接单；载客中只接同向外呼 ----
        n_bd = 0
        if est_load < cap and remaining:
            cands = sorted(h for h in remaining if h[0] == cur_floor)
            if cands:
                if car_calls:
                    sdir = 1 if any(f > cur_floor for f in car_calls) else -1
                    cands = [h for h in cands if h[1] == sdir]
                elif cur_dir in (1, -1):
                    cands.sort(key=lambda h: (0 if h[1] == cur_dir else 1, h[1]))
                for h in cands:
                    if est_load >= cap:
                        break
                    wait_by_call[h] = t_s
                    remaining.discard(h)
                    est_load += 1
                    n_bd += 1
                    # 代理目的层：下行回 1F，上行去 +4 层（不越过顶层）
                    car_calls.add(1 if h[1] == -1 else min(cfg.n_floors, cur_floor + 4))
                    cur_dir = h[1]

        if n_al or n_bd:
            stops_count += 1
            t_s += dwell_time_s(n_al, n_bd, cfg)

    # 若仍有未接上的呼叫，说明该子集在单趟内不可行
    if remaining:
        return None

    return RouteOption(
        car_id=int(car["car_id"]),
        covered_calls=tuple(sorted(subset)),
        wait_by_call=wait_by_call,
        travel_cost_s=round(t_s, 4),
        floors_traveled=int(floors_traveled),
        stops_count=int(stops_count),
    )


def build_feasible_routes(
    cars: list[dict[str, Any]],
    hall_calls: list[CallKey],
    cfg: ElevatorConfig,
    max_calls_per_car: int | None = None,
) -> dict[int, list[RouteOption]]:
    """为每部电梯生成可行服务方案集合 R_e。"""
    routes: dict[int, list[RouteOption]] = {}
    m = len(hall_calls)
    kmax = m if max_calls_per_car is None else min(m, max_calls_per_car)
    for c in cars:
        cid = int(c["car_id"])
        opts: list[RouteOption] = []
        for k in range(0, kmax + 1):
            for sub in itertools.combinations(hall_calls, k):
                ro = _evaluate_car_subset(c, sub, cfg)
                if ro is not None:
                    opts.append(ro)
        routes[cid] = opts
    return routes


def _weight_map(
    hall_calls: list[CallKey], call_weights: dict[CallKey, float] | None
) -> dict[CallKey, float]:
    return {h: float(call_weights.get(h, 1.0)) if call_weights else 1.0 for h in hall_calls}


def _safe_num(fn: Any, default: Any = None) -> Any:
    try:
        v = float(fn())
    except Exception:  # noqa: BLE001 - SCIP 在 infeasible 状态下会抛异常
        return default
    if v != v or v in (float("inf"), float("-inf")):
        return default
    return v


def solve_mip_exact(
    cars: list[dict[str, Any]],
    hall_calls: list[CallKey],
    call_ages_s: dict[CallKey, float] | None = None,
    cfg: ElevatorConfig | None = None,
    alpha: float = 1.0,
    beta: float = 0.5,
    gamma: float = 0.05,
    unserved_penalty: float = 1000.0,
    max_calls_per_car: int | None = None,
    time_limit_s: float = 5.0,
    max_w_cap: float | None = None,
    call_weights: dict[CallKey, float] | None = None,
) -> dict[str, Any]:
    """用 SCIP 6.2.1 求解 M4 方案选择 MILP，并返回完整求解日志与最优方案。

    Parameters
    ----------
    max_w_cap:
        ε-约束上界。非 ``None`` 时强制全覆盖（``u_h == 0``）并加入 ``W_max <= max_w_cap``；
        不可行时干净返回 ``status="infeasible"``（不抛异常）。
    call_weights:
        每呼叫等待权重（默认 1.0），用于加权和 Pareto 扫描的目标定制。
    """
    t0 = time.perf_counter()
    cfg = cfg or ElevatorConfig()
    ages = call_ages_s or {}
    weights = _weight_map(hall_calls, call_weights)
    require_full = max_w_cap is not None
    routes = build_feasible_routes(cars, hall_calls, cfg, max_calls_per_car=max_calls_per_car)

    model = Model("CampusLift_M4_Exact")
    model.hideOutput()
    model.setParam("limits/time", float(time_limit_s))

    z = {}
    for c in cars:
        cid = int(c["car_id"])
        for r_idx in range(len(routes[cid])):
            z[cid, r_idx] = model.addVar(vtype="B", name=f"z_{cid}_{r_idx}")

    u = {h: model.addVar(vtype="B", name=f"u_{h[0]}_{h[1]}") for h in hall_calls}
    w_max = model.addVar(vtype="C", lb=0.0, name="W_max")

    # 约束 1：每梯选恰好 1 条方案
    for c in cars:
        cid = int(c["car_id"])
        model.addCons(
            quicksum(z[cid, r_idx] for r_idx in range(len(routes[cid]))) == 1, name=f"car_{cid}"
        )

    # 约束 2 & 3：呼叫覆盖 + W_max 线性化上界
    wait_expr_terms = []
    for h in hall_calls:
        age_h = float(ages.get(h, 0.0))
        cover_terms = []
        wait_terms = []
        for c in cars:
            cid = int(c["car_id"])
            for r_idx, ro in enumerate(routes[cid]):
                if h in ro.wait_by_call:
                    cover_terms.append(z[cid, r_idx])
                    wait_terms.append((age_h + ro.wait_by_call[h]) * z[cid, r_idx])
                    wait_expr_terms.append(weights[h] * (age_h + ro.wait_by_call[h]) * z[cid, r_idx])
        model.addCons(quicksum(cover_terms) + u[h] == 1, name=f"cov_{h[0]}_{h[1]}")
        model.addCons(
            w_max >= quicksum(wait_terms) - unserved_penalty * u[h],
            name=f"fair_{h[0]}_{h[1]}",
        )
        if require_full:
            # ε-约束语义：最坏等待必须覆盖全部激活外呼，否则 ε 上界可被“丢弃呼叫”架空
            model.addCons(u[h] == 0, name=f"fullcov_{h[0]}_{h[1]}")

    # 约束 4：ε-约束硬上界
    if max_w_cap is not None:
        model.addCons(w_max <= float(max_w_cap), name="eps_wmax")

    travel_expr = quicksum(
        ro.travel_cost_s * z[int(c["car_id"]), r_idx]
        for c in cars
        for r_idx, ro in enumerate(routes[int(c["car_id"])])
    )
    unserved_expr = quicksum(u[h] for h in hall_calls)
    model.setObjective(
        alpha * quicksum(wait_expr_terms) + beta * w_max + gamma * travel_expr + unserved_penalty * unserved_expr,
        sense="minimize",
    )

    model.optimize()
    dt = time.perf_counter() - t0
    status = str(model.getStatus())
    sol = model.getBestSol()

    assignments: dict[int, list[CallKey]] = {int(c["car_id"]): [] for c in cars}
    chosen: dict[int, RouteOption] = {}
    unserved: list[CallKey] = []
    if sol is not None:
        for c in cars:
            cid = int(c["car_id"])
            for r_idx, ro in enumerate(routes[cid]):
                if model.getSolVal(sol, z[cid, r_idx]) > 0.5:
                    chosen[cid] = ro
                    assignments[cid] = list(ro.covered_calls)
        for h in hall_calls:
            if model.getSolVal(sol, u[h]) > 0.5:
                unserved.append(h)

    w_max_val = _safe_num(lambda: model.getSolVal(sol, w_max), None) if sol is not None else None
    primal_obj = _safe_num(lambda: model.getObjVal(), None) if sol is not None else None
    dual_bound = _safe_num(lambda: model.getDualbound(), None)
    if dual_bound is not None and abs(dual_bound) >= 1e18:
        dual_bound = None
    gap = _safe_num(lambda: model.getGap(), None)
    if gap is not None and (gap >= 1e18 or not math.isfinite(gap)):
        gap = None
    if primal_obj is not None and dual_bound is not None:
        if status == "optimal" and abs(primal_obj - dual_bound) < 1e-6:
            dual_bound = round(float(dual_bound), 6)
            gap = 0.0
        elif gap is None and abs(primal_obj) > 1e-9:
            gap = max(0.0, abs(primal_obj - dual_bound) / abs(primal_obj))

    # ---- 独立约束违反校验（真实计算，而不是硬编码 0.0）----
    max_violation = 0.0
    coverage_count = {h: 0 for h in hall_calls}
    for cid, ro in chosen.items():
        for h in ro.covered_calls:
            coverage_count[h] = coverage_count.get(h, 0) + 1
            if h not in ro.wait_by_call:
                max_violation = max(max_violation, 1.0)
        if len(ro.covered_calls) > len(set(ro.covered_calls)):
            max_violation = max(max_violation, 1.0)
    for h in unserved:
        coverage_count[h] = coverage_count.get(h, 0) + 1
    for h in hall_calls:
        max_violation = max(max_violation, float(abs(coverage_count[h] - 1)))
    if max_w_cap is not None and w_max_val is not None and w_max_val > float(max_w_cap) + 1e-6:
        max_violation = max(max_violation, float(w_max_val - float(max_w_cap)))
    if require_full and unserved:
        max_violation = max(max_violation, float(len(unserved)))

    return {
        "solver": "SCIP (pyscipopt)",
        "status": status,
        "feasible": bool(sol is not None),
        "primal_obj": round(float(primal_obj), 6) if primal_obj is not None else None,
        "dual_bound": round(float(dual_bound), 6) if dual_bound is not None else None,
        "gap": round(float(gap), 6) if gap is not None else None,
        "solve_time_s": round(dt, 5),
        "w_max_s": round(float(w_max_val), 4) if w_max_val is not None else None,
        "max_w_cap": None if max_w_cap is None else round(float(max_w_cap), 4),
        "assignments": assignments,
        "unserved": unserved,
        "n_routes_total": sum(len(v) for v in routes.values()),
        "floors_traveled": int(sum(ro.floors_traveled for ro in chosen.values())),
        "stops_count": int(sum(ro.stops_count for ro in chosen.values())),
        "max_cons_violation": round(float(max_violation), 9),
    }


def solve_brute_force(
    cars: list[dict[str, Any]],
    hall_calls: list[CallKey],
    call_ages_s: dict[CallKey, float] | None = None,
    cfg: ElevatorConfig | None = None,
    alpha: float = 1.0,
    beta: float = 0.5,
    gamma: float = 0.05,
    unserved_penalty: float = 1000.0,
    max_w_cap: float | None = None,
    call_weights: dict[CallKey, float] | None = None,
) -> dict[str, Any]:
    """独立穷举搜索参考求解器（完全独立于 SCIP，用于验证集合划分 MILP 的 0.0000 目标一致）。

    与 ``solve_mip_exact`` 共享同一 ``_evaluate_car_subset`` 方案物理模型与同一目标函数，
    枚举每个外呼归属到某梯或 unserved（不调用任何 LP/MIP 库）。因此它验证的是 MILP
    建模/线性化相对于归属枚举的正确性；方案物理语义由独立探针与双仿真器交叉验证约束。
    同样支持 ε-约束 ``max_w_cap``（非 ``None`` 时强制全覆盖，不可行返回
    ``primal_obj=None`` / ``status="infeasible"``）。
    """
    cfg = cfg or ElevatorConfig()
    ages = call_ages_s or {}
    weights = _weight_map(hall_calls, call_weights)
    require_full = max_w_cap is not None

    car_ids = [int(c["car_id"]) for c in cars]
    car_map = {int(c["car_id"]): c for c in cars}
    choices = car_ids if require_full else car_ids + [-1]  # -1 表示 unserved

    best_obj = 1e18
    best_assign: dict[int, list[CallKey]] = {cid: [] for cid in car_ids}
    best_w_max: float | None = None
    feasible_count = 0

    for prod in itertools.product(choices, repeat=len(hall_calls)):
        by_car: dict[int, list[CallKey]] = {cid: [] for cid in car_ids}
        unserved_cnt = 0
        for h, ch in zip(hall_calls, prod):
            if ch == -1:
                unserved_cnt += 1
            else:
                by_car[ch].append(h)

        feasible = True
        tot_wait = 0.0
        tot_travel = 0.0
        w_max_val = 0.0
        for cid in car_ids:
            ro = _evaluate_car_subset(car_map[cid], tuple(sorted(by_car[cid])), cfg)
            if ro is None:
                feasible = False
                break
            tot_travel += ro.travel_cost_s
            for h, w in ro.wait_by_call.items():
                wh = float(ages.get(h, 0.0)) + w
                tot_wait += weights[h] * wh
                w_max_val = max(w_max_val, wh)
        if not feasible:
            continue
        if require_full and unserved_cnt:
            continue
        if max_w_cap is not None and w_max_val > float(max_w_cap) + 1e-9:
            continue

        feasible_count += 1
        obj = alpha * tot_wait + beta * w_max_val + gamma * tot_travel + unserved_penalty * unserved_cnt
        if obj < best_obj:
            best_obj = obj
            best_assign = {cid: list(v) for cid, v in by_car.items()}
            best_w_max = w_max_val

    feasible = feasible_count > 0
    return {
        "solver": "BruteForce",
        "status": "optimal" if feasible else "infeasible",
        "feasible": feasible,
        "primal_obj": round(float(best_obj), 6) if feasible else None,
        "w_max_s": round(float(best_w_max), 4) if feasible and best_w_max is not None else None,
        "assignments": best_assign if feasible else {cid: [] for cid in car_ids},
        "feasible_count": int(feasible_count),
        "max_w_cap": None if max_w_cap is None else round(float(max_w_cap), 4),
    }


# ---------------------------------------------------------------------------
# 6 用例验证套件（测试与 python -m src.optimization.mip_exact 共用）
# ---------------------------------------------------------------------------
VALIDATION_CASES: list[dict[str, Any]] = [
    {
        "case": 1,
        "name": "两梯竞争 3 个下行外呼（含 5F 老化）",
        "cars": [
            {"car_id": 1, "floor": 5, "direction": -1, "load_pax": 3, "car_calls": [1]},
            {"car_id": 2, "floor": 12, "direction": -1, "load_pax": 0, "car_calls": []},
        ],
        "calls": [(10, -1), (7, -1), (5, -1)],
        "ages": {(5, -1): 25.0},
        "max_w_cap": None,
    },
    {
        "case": 2,
        "name": "满载 9/9 轿厢不得再接新呼，第二梯服务 5F 与 7F",
        "cars": [
            {"car_id": 1, "floor": 9, "direction": -1, "load_pax": 9, "car_calls": [1]},
            {"car_id": 2, "floor": 2, "direction": 0, "load_pax": 0, "car_calls": []},
        ],
        "calls": [(5, -1), (7, -1)],
        "ages": {(5, -1): 15.0},
        "max_w_cap": None,
    },
    {
        "case": 3,
        "name": "双向混合外呼（上行 + 下行，共 4 呼）",
        "cars": [
            {"car_id": 1, "floor": 4, "direction": 1, "load_pax": 1, "car_calls": [8]},
            {"car_id": 2, "floor": 12, "direction": -1, "load_pax": 0, "car_calls": []},
        ],
        "calls": [(1, 1), (5, -1), (9, -1), (3, 1)],
        "ages": {(5, -1): 30.0, (1, 1): 10.0},
        "max_w_cap": None,
    },
    {
        "case": 4,
        "name": "1F 空梯面对 5F/10F 下行外呼：必须先直达 10F 再向下扫掠",
        "cars": [
            {"car_id": 1, "floor": 1, "direction": 0, "load_pax": 0, "car_calls": []},
            {"car_id": 2, "floor": 12, "direction": 0, "load_pax": 0, "car_calls": []},
        ],
        "calls": [(10, -1), (5, -1)],
        "ages": {},
        "max_w_cap": None,
        "sweep_probe": {
            "car_id": 1,
            "subset": [(5, -1), (10, -1)],
            "earlier": (10, -1),
            "later": (5, -1),
        },
    },
    {
        "case": 5,
        "name": "内选承诺保护：满载回 1F 一次性清空轿厢后方可折返接单",
        "cars": [
            {"car_id": 1, "floor": 9, "direction": -1, "load_pax": 9, "car_calls": [1]},
            {"car_id": 2, "floor": 12, "direction": 0, "load_pax": 0, "car_calls": []},
        ],
        "calls": [(5, -1), (6, -1)],
        "ages": {},
        "max_w_cap": None,
        "commit_probe": {
            "car_id": 1,
            "subset": [(5, -1), (6, -1)],
            "must_reach_before": (5, -1),
            "milestone_floor": 1,
        },
    },
    {
        "case": 6,
        "name": "ε-约束 max_w_cap=30s 的 SCIP/穷举精确一致（含不可行探测 eps=5s）",
        "cars": [
            {"car_id": 1, "floor": 1, "direction": 0, "load_pax": 0, "car_calls": []},
            {"car_id": 2, "floor": 1, "direction": 0, "load_pax": 0, "car_calls": []},
        ],
        "calls": [(12, -1), (5, -1)],
        "ages": {},
        "max_w_cap": 30.0,
        "infeasible_probe_cap": 5.0,
    },
]


def run_validation(cfg: ElevatorConfig | None = None, beta: float = 0.5) -> list[dict[str, Any]]:
    """逐用例比较 SCIP 与独立穷举求解器，返回可直接保存的结构化校验日志。"""
    cfg = cfg or ElevatorConfig(capacity=9)
    logs: list[dict[str, Any]] = []
    for spec in VALIDATION_CASES:
        calls = list(spec["calls"])
        ages = dict(spec.get("ages") or {})
        eps = spec.get("max_w_cap")
        scip = solve_mip_exact(
            spec["cars"], calls, call_ages_s=ages, cfg=cfg, beta=beta, max_w_cap=eps
        )
        bf = solve_brute_force(spec["cars"], calls, call_ages_s=ages, cfg=cfg, beta=beta, max_w_cap=eps)
        entry: dict[str, Any] = {
            "case": int(spec["case"]),
            "name": str(spec["name"]),
            "cars": spec["cars"],
            "calls": [list(h) for h in calls],
            "call_ages_s": {f"{k[0]},{k[1]}": v for k, v in ages.items()},
            "max_w_cap": eps,
            "scip": scip,
            "brute_force": bf,
            "brute_force_obj": bf["primal_obj"],
            "abs_obj_diff": (
                round(abs(float(scip["primal_obj"]) - float(bf["primal_obj"])), 9)
                if scip["primal_obj"] is not None and bf["primal_obj"] is not None
                else None
            ),
            "gap_zero": bool(scip["gap"] == 0.0),
        }

        if "sweep_probe" in spec:
            probe = spec["sweep_probe"]
            car = next(c for c in spec["cars"] if int(c["car_id"]) == int(probe["car_id"]))
            ro = _evaluate_car_subset(car, tuple(probe["subset"]), cfg)
            entry["sweep_probe"] = {
                "car_id": probe["car_id"],
                "subset": [list(h) for h in probe["subset"]],
                "wait_by_call": {f"{k[0]},{k[1]}": v for k, v in (ro.wait_by_call.items() if ro else [])},
                "earlier_honored": bool(
                    ro is not None
                    and ro.wait_by_call[tuple(probe["earlier"])] < ro.wait_by_call[tuple(probe["later"])]
                ),
                "feasible": ro is not None,
            }

        if "commit_probe" in spec:
            probe = spec["commit_probe"]
            car = next(c for c in spec["cars"] if int(c["car_id"]) == int(probe["car_id"]))
            ro = _evaluate_car_subset(car, tuple(probe["subset"]), cfg)
            inferred_first_floor = None
            if ro is not None:
                # 到达第一个停靠楼层所需时间反推：取最小等待对应楼层
                inferred_first_floor = min(ro.wait_by_call, key=lambda h: ro.wait_by_call[h])[0]
            entry["commit_probe"] = {
                "car_id": probe["car_id"],
                "subset": [list(h) for h in probe["subset"]],
                "route_feasible": ro is not None,
                "stops_count": int(ro.stops_count) if ro else None,
                "floors_traveled": int(ro.floors_traveled) if ro else None,
                "wait_by_call": {f"{k[0]},{k[1]}": v for k, v in (ro.wait_by_call.items() if ro else [])},
                "first_served_floor": int(inferred_first_floor) if inferred_first_floor is not None else None,
                "milestone_floor": int(probe["milestone_floor"]),
            }

        if "infeasible_probe_cap" in spec:
            eps_bad = float(spec["infeasible_probe_cap"])
            scip_bad = solve_mip_exact(
                spec["cars"], calls, call_ages_s=ages, cfg=cfg, beta=beta, max_w_cap=eps_bad
            )
            bf_bad = solve_brute_force(
                spec["cars"], calls, call_ages_s=ages, cfg=cfg, beta=beta, max_w_cap=eps_bad
            )
            entry["eps_infeasible_probe"] = {
                "max_w_cap": eps_bad,
                "scip_status": scip_bad["status"],
                "scip_feasible": scip_bad["feasible"],
                "brute_force_status": bf_bad["status"],
                "brute_force_feasible_count": bf_bad["feasible_count"],
                "agreed_infeasible": bool(
                    (not scip_bad["feasible"]) and (not bf_bad["feasible"])
                ),
            }

        logs.append(entry)
    return logs


def main() -> None:
    cfg = ElevatorConfig(capacity=9)
    logs = run_validation(cfg=cfg)
    out = REPO / "results" / "optimization" / "mip_exact_validation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(logs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"{'case':>4s} | {'SCIP obj':>10s} {'BF obj':>10s} {'dual':>10s} {'gap':>6s} "
        f"{'solve ms':>9s} {'w_max':>8s} | violation"
    )
    n_gap0 = 0
    for e in logs:
        s = e["scip"]
        n_gap0 += int(s["gap"] == 0.0)
        print(
            f"{e['case']:>4d} | {s['primal_obj']:>10.4f} {e['brute_force_obj']:>10.4f} "
            f"{s['dual_bound']:>10.4f} {s['gap']:>6.4f} {s['solve_time_s'] * 1000:>9.2f} "
            f"{s['w_max_s']:>8.2f} | {s['max_cons_violation']:.3e}"
        )
    print(f"\ncases with gap == 0.0 : {n_gap0}/{len(logs)}")
    print(f"written -> {out}")


if __name__ == "__main__":
    main()