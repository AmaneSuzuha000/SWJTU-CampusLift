"""12 层 1+2 双核心筒有限感知电梯离散事件仿真器（Python DES）。

物理结构：
  - 1..12 层，长走廊连通两个核心筒：
    - wing 核心筒：1 部梯（car_id = 0）
    - middle 核心筒：2 部梯（car_id = 1, 2）
  - 严格物理守恒：轿厢人数 <= capacity；满载时余下候梯乘客触发 full_car_bypass 计数并留站复呼。
  - 有限感知：策略只能看到 get_observation(tier) 返回的 I0/I1/I2 信息，禁止读取隐藏队列人数。
  - 精确队列长度积分：∫ q(t) dt 与 Σ(离队时刻 − 到达时刻) 必须逐秒一致，用于守恒校验。
  - 方向性 FSM：空梯先直达最远端反向外呼再全程同向扫掠（修正“下行扫掠被最小楼层截断”缺陷）。
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from elevator_sim.kinematics import ElevatorConfig, dwell_time_s, travel_time_s


@dataclass
class Passenger:
    pid: int
    arrival_s: float
    origin: int
    dest: int
    core: str
    direction: int  # +1 up, -1 down
    board_s: float | None = None
    alight_s: float | None = None
    bypasses: int = 0


@dataclass
class CarState:
    car_id: int
    core: str
    floor: int = 1
    direction: int = 0          # +1 up, -1 down, 0 idle
    available_at_s: float = 0.0
    onboard: list[Passenger] = field(default_factory=list)
    assigned_hall_calls: set[tuple[int, int]] = field(default_factory=set)  # (floor, dir)
    preposition_target: int | None = None

    def car_calls(self) -> set[int]:
        return {p.dest for p in self.onboard}


class DormElevatorSimulator:
    """事件驱动宿舍电梯群控仿真器。"""

    def __init__(
        self,
        cfg: ElevatorConfig | None = None,
        allow_corridor_spillover: bool = False,
        corridor_walk_s: float = 35.0,
    ) -> None:
        self.cfg = cfg or ElevatorConfig()
        self.allow_corridor_spillover = allow_corridor_spillover
        self.corridor_walk_s = corridor_walk_s

    def run(
        self,
        trips: list[dict[str, Any]],
        policy: Any,
        tier: str = "I0",
        horizon_s: float = 3300.0,
        forecast_fn: Callable[[float], dict[str, float]] | None = None,
        disabled_cars: set[int] | None = None,
        cutoff_policy: str = "drain",
    ) -> dict[str, Any]:
        """运行单次仿真并返回效率、公平性、守恒与运动学代理指标。

        disabled_cars: 故障/停用轿厢集合。停用梯恒停 1F、不出现在 ``obs["cars"]``、永不调度。
        cutoff_policy:
          - ``"drain"``   : 继续排空到 ``horizon_s + 3600 s``，``final_time_s = 最后一个事件时刻``；
          - ``"truncate"``: 严格在 ``horizon_s`` 截断（丢弃 > horizon 的事件），``final_time_s = horizon_s``。
        """
        if cutoff_policy not in ("drain", "truncate"):
            raise ValueError(f"Unknown cutoff_policy: {cutoff_policy}")
        disabled: set[int] = {int(x) for x in (disabled_cars or ())}
        stop_at_s = float(horizon_s) if cutoff_policy == "truncate" else float(horizon_s) + 3600.0

        cars = [
            CarState(car_id=0, core="wing", floor=1),
            CarState(car_id=1, core="middle", floor=1),
            CarState(car_id=2, core="middle", floor=1),
        ]
        # waiting[(core, floor, direction)] -> list[Passenger]
        waiting: dict[tuple[str, int, int], list[Passenger]] = {}
        call_pressed_at: dict[tuple[str, int, int], float] = {}
        passengers: list[Passenger] = []
        arrived: list[Passenger] = []

        # 事件堆：(time_s, seq, kind, payload)
        ev_heap: list[tuple[float, int, str, Any]] = []
        seq = 0

        for idx, t in enumerate(trips):
            orig = int(t["origin"])
            dest = int(t["dest"])
            d = 1 if dest > orig else -1
            p = Passenger(
                pid=idx,
                arrival_s=float(t["arrival_s"]),
                origin=orig,
                dest=dest,
                core=str(t["core"]),
                direction=d,
            )
            passengers.append(p)
            heapq.heappush(ev_heap, (p.arrival_s, seq, "ARRIVAL", p))
            seq += 1

        # ---- 精确队列长度积分器与运动学代理累加器 ----
        q_total = 0
        last_q_time_s = 0.0
        queue_wait_integral_s = 0.0
        q_terms: list[float] = []
        total_floors_traveled = 0
        total_stops = 0
        total_move_time_s = 0.0
        last_event_time_s = 0.0

        def _q_touch(t_s: float) -> None:
            """在队列人数变化瞬间结算 ∫ q dt 的一段矩形面积。"""
            nonlocal last_q_time_s, queue_wait_integral_s
            seg = q_total * (t_s - last_q_time_s)
            q_terms.append(seg)
            queue_wait_integral_s += seg
            last_q_time_s = t_s

        def active_calls_for_core(core: str) -> set[tuple[int, int]]:
            return {(f, d) for (c, f, d), q in waiting.items() if c == core and q}

        def build_obs(now_s: float, core: str) -> dict[str, Any]:
            core_cars = [c for c in cars if c.core == core and c.car_id not in disabled]
            active = sorted(active_calls_for_core(core))
            obs: dict[str, Any] = {
                "now_s": now_s,
                "core": core,
                "n_floors": self.cfg.n_floors,
                "capacity": self.cfg.capacity,
                "active_hall_calls": active,
                "call_ages_s": {
                    (f, d): round(now_s - call_pressed_at.get((core, f, d), now_s), 2)
                    for f, d in active
                },
                "cars": [
                    {
                        "car_id": c.car_id,
                        "floor": c.floor,
                        "direction": c.direction,
                        "available_at_s": c.available_at_s,
                        "car_calls": sorted(c.car_calls()),
                        "assigned_hall_calls": sorted(c.assigned_hall_calls),
                    }
                    for c in core_cars
                ],
            }
            if tier in ("I1", "I2"):
                for ci, c in enumerate(core_cars):
                    obs["cars"][ci]["load_pax"] = len(c.onboard)
            if tier == "I2":
                obs["forecast_5min"] = forecast_fn(now_s) if forecast_fn else {"down_rate": 0.0, "up_rate": 0.0}
            return obs

        def next_stop_for_car(c: CarState) -> int | None:
            """标准方向性 FSM：内选优先 → 同向外呼顺路 → 空梯直达最远端反向外呼扫掠。"""
            car_dests = c.car_calls()
            has_space = len(c.onboard) < self.cfg.capacity
            up_calls = {f for (f, d) in c.assigned_hall_calls if d == 1} if has_space else set()
            dn_calls = {f for (f, d) in c.assigned_hall_calls if d == -1} if has_space else set()

            if c.onboard:
                # 1. 服务方向：绝不跳过/取消任何内选；先锁定与当前方向一致的前方目标
                if c.direction >= 0 and any(f > c.floor for f in car_dests):
                    c.direction = 1
                elif any(f < c.floor for f in car_dests):
                    c.direction = -1
                elif any(f > c.floor for f in car_dests):
                    c.direction = 1
                # 2. 当前层下客
                if c.floor in car_dests:
                    return c.floor
                # 3. 当前层同向外呼上客
                if (
                    has_space
                    and (c.floor, c.direction) in c.assigned_hall_calls
                    and waiting.get((c.core, c.floor, c.direction))
                ):
                    return c.floor
                # 4. 沿服务方向前进（同向顺路）
                if c.direction == 1:
                    stops = [f for f in car_dests if f > c.floor]
                    if has_space:
                        stops += [f for f in up_calls if f > c.floor]
                    if stops:
                        return min(stops)
                elif c.direction == -1:
                    stops = [f for f in car_dests if f < c.floor]
                    if has_space:
                        stops += [f for f in dn_calls if f < c.floor]
                    if stops:
                        return max(stops)
                if car_dests:  # 兜底：任何情况下都不丢弃内选
                    return min(car_dests, key=lambda f: (abs(f - c.floor), f))

            # 空梯：优先服务当前层已指派且仍有候梯者的外呼
            dir_pref: list[int] = [c.direction] if c.direction in (1, -1) else []
            for d in dir_pref + [-1, 1]:
                if (c.floor, d) in c.assigned_hall_calls and waiting.get((c.core, c.floor, d)):
                    c.direction = d
                    return c.floor

            above_up = [f for f in up_calls if f > c.floor]
            above_dn = [f for f in dn_calls if f > c.floor]
            below_dn = [f for f in dn_calls if f < c.floor]
            below_up = [f for f in up_calls if f < c.floor]

            def pick_above() -> int | None:
                if above_up:
                    return min(above_up)
                return max(above_dn) if above_dn else None

            def pick_below() -> int | None:
                if below_dn:
                    return max(below_dn)
                return min(below_up) if below_up else None

            if c.direction >= 0 and (above_up or above_dn):
                c.direction = 1
                return pick_above()
            if c.direction <= 0 and (below_dn or below_up):
                c.direction = -1
                return pick_below()
            if above_up or above_dn:
                c.direction = 1
                return pick_above()
            if below_dn or below_up:
                c.direction = -1
                return pick_below()

            if c.preposition_target is not None and c.preposition_target != c.floor:
                c.direction = 1 if c.preposition_target > c.floor else -1
                return c.preposition_target
            c.direction = 0
            return None

        def schedule_car_if_ready(c: CarState, now_s: float) -> None:
            nonlocal seq, total_move_time_s
            if c.available_at_s > now_s + 1e-9:
                return
            nxt = next_stop_for_car(c)
            if nxt is None:
                return
            if nxt == c.floor:
                heapq.heappush(ev_heap, (now_s, seq, "CAR_ARRIVE", (c.car_id, nxt)))
                seq += 1
                c.available_at_s = now_s + 1e-6
            else:
                arr_t = now_s + travel_time_s(c.floor, nxt, self.cfg)
                total_move_time_s += arr_t - now_s
                c.available_at_s = arr_t
                heapq.heappush(ev_heap, (arr_t, seq, "CAR_ARRIVE", (c.car_id, nxt)))
                seq += 1

        def dispatch_core(core: str, now_s: float) -> None:
            core_cars = {c.car_id: c for c in cars if c.core == core and c.car_id not in disabled}
            if not core_cars:
                return
            obs = build_obs(now_s, core)
            actions = policy.decide(obs)
            for cid, assign in actions.get("assign", {}).items():
                if cid in core_cars:
                    core_cars[cid].assigned_hall_calls = set(tuple(x) for x in assign)
            for cid, prep in actions.get("preposition", {}).items():
                if cid in core_cars:
                    core_cars[cid].preposition_target = prep
            for c in core_cars.values():
                schedule_car_if_ready(c, now_s)

        def dispatch_all(now_s: float) -> None:
            """Run the group dispatcher for all cores, mirroring SimTalk CLDispatch."""
            for core_name in ("wing", "middle"):
                dispatch_core(core_name, now_s)

        # 初始化预部署
        dispatch_all(0.0)

        while ev_heap:
            now_s, _, kind, payload = heapq.heappop(ev_heap)
            if now_s > stop_at_s:
                break

            if kind == "ARRIVAL":
                p: Passenger = payload
                arrived.append(p)
                key = (p.core, p.origin, p.direction)
                q = waiting.setdefault(key, [])
                if not q:
                    call_pressed_at[key] = now_s
                q.append(p)
                _q_touch(now_s)
                q_total += 1
                dispatch_all(now_s)

            elif kind == "CAR_ARRIVE":
                cid, floor = payload
                if cid in disabled:
                    continue
                c = cars[cid]
                prev_floor = c.floor
                c.floor = floor
                total_floors_traveled += abs(floor - prev_floor)
                if c.preposition_target == floor:
                    c.preposition_target = None

                # 记录经过中间楼层时的满载过站（例如 10F 满载直下 1F 时经过 5F）
                if prev_floor != floor and len(c.onboard) >= self.cfg.capacity:
                    step_dir = 1 if floor > prev_floor else -1
                    lo, hi = min(prev_floor, floor), max(prev_floor, floor)
                    for mid_f in range(lo + 1, hi):
                        for left_pax in waiting.get((c.core, mid_f, step_dir), []):
                            left_pax.bypasses += 1

                # 1. 下客
                staying = [p for p in c.onboard if p.dest != floor]
                alighting = [p for p in c.onboard if p.dest == floor]
                for p in alighting:
                    p.alight_s = now_s
                c.onboard = staying

                # 2. 确定停站后服务方向（空梯优先服务已指派且仍有人候梯的方向）
                if not c.onboard:
                    up_q = waiting.get((c.core, floor, 1), [])
                    dn_q = waiting.get((c.core, floor, -1), [])
                    assigned_dirs = {
                        d
                        for (f, d) in c.assigned_hall_calls
                        if f == floor and waiting.get((c.core, floor, d))
                    }
                    if assigned_dirs:
                        if c.direction in assigned_dirs:
                            serve_dir = c.direction
                        elif -1 in assigned_dirs:
                            serve_dir = -1
                        else:
                            serve_dir = 1
                    elif c.direction == 1 and up_q:
                        serve_dir = 1
                    elif c.direction == -1 and dn_q:
                        serve_dir = -1
                    elif dn_q and not up_q:
                        serve_dir = -1
                    elif up_q and not dn_q:
                        serve_dir = 1
                    elif dn_q:
                        serve_dir = -1
                    elif up_q:
                        serve_dir = 1
                    else:
                        serve_dir = 0
                else:
                    serve_dir = 1 if any(p.dest > floor for p in c.onboard) else -1
                c.direction = serve_dir

                # 3. 上客（严格受 capacity 限制；满载留站记 full_car_bypass）
                n_board = 0
                if serve_dir != 0:
                    q = waiting.get((c.core, floor, serve_dir), [])
                    while q and len(c.onboard) < self.cfg.capacity:
                        pax = q.pop(0)
                        pax.board_s = now_s
                        c.onboard.append(pax)
                        _q_touch(now_s)
                        q_total -= 1
                        n_board += 1
                    if q:
                        # 满载留站：记录过站并解除本次指派，等下客后再重新派梯
                        for left_pax in q:
                            left_pax.bypasses += 1
                    else:
                        call_pressed_at.pop((c.core, floor, serve_dir), None)
                    c.assigned_hall_calls.discard((floor, serve_dir))
                else:
                    c.assigned_hall_calls.discard((floor, 1))
                    c.assigned_hall_calls.discard((floor, -1))

                # 4. 计算停站耗时并调度门关闭后的下一步
                if alighting or n_board:
                    total_stops += 1
                    dwell = dwell_time_s(len(alighting), n_board, self.cfg)
                else:
                    dwell = 0.0
                c.available_at_s = now_s + dwell
                heapq.heappush(ev_heap, (c.available_at_s, seq, "CAR_READY", c.core))
                seq += 1

            elif kind == "CAR_READY":
                dispatch_all(now_s)

            last_event_time_s = now_s

        # ---- 汇总指标 ----
        final_time_s = float(horizon_s) if cutoff_policy == "truncate" else float(last_event_time_s)
        _q_touch(final_time_s)
        queue_wait_integral_s = float(math.fsum(q_terms))
        sum_passenger_wait_s = float(
            math.fsum(
                (p.board_s if p.board_s is not None else final_time_s) - p.arrival_s for p in arrived
            )
        )
        queue_integral_abs_err_s = round(abs(queue_wait_integral_s - sum_passenger_wait_s), 9)

        completed = [p for p in arrived if p.alight_s is not None]
        n_arrived = len(arrived)
        n_onboard_at_end = sum(len(c.onboard) for c in cars)
        n_waiting_at_end = sum(len(q) for q in waiting.values())
        conservation_ok = n_arrived == len(completed) + n_onboard_at_end + n_waiting_at_end

        served = [p for p in passengers if p.board_s is not None]
        waits = np.array([p.board_s - p.arrival_s for p in served], dtype=float) if served else np.array([0.0])
        low_mid = [p.board_s - p.arrival_s for p in served if 2 <= p.origin <= 6]
        high = [p.board_s - p.arrival_s for p in served if 7 <= p.origin <= 12]
        f5 = [p.board_s - p.arrival_s for p in served if p.origin == 5]

        def _group_stats(keys: list[str], key_of: Callable[[Passenger], str]) -> dict[str, dict[str, Any]]:
            out: dict[str, dict[str, Any]] = {}
            for key in keys:
                grp = [p for p in arrived if key_of(p) == key]
                srv = [p for p in grp if p.board_s is not None]
                w = [p.board_s - p.arrival_s for p in srv]
                out[key] = {
                    "n_trips": len(grp),
                    "n_served": len(srv),
                    "mean_wait_s": round(float(np.mean(w)), 2) if w else 0.0,
                    "p95_wait_s": round(float(np.percentile(w, 95)), 2) if w else 0.0,
                    "bypasses": int(sum(p.bypasses for p in grp)),
                }
            return out

        per_floor = _group_stats([str(f) for f in range(1, self.cfg.n_floors + 1)], lambda p: str(p.origin))
        by_core = _group_stats(["wing", "middle"], lambda p: p.core)
        floor_means = [
            float(per_floor[str(f)]["mean_wait_s"])
            for f in range(2, self.cfg.n_floors + 1)
            if per_floor[str(f)]["n_served"] > 0
        ]

        return {
            "n_trips": len(passengers),
            "n_served": len(served),
            "completion_rate": round(len(served) / max(1, len(passengers)), 4),
            "mean_wait_s": round(float(np.mean(waits)), 2),
            "p95_wait_s": round(float(np.percentile(waits, 95)), 2),
            "max_wait_s": round(float(np.max(waits)), 2),
            "mean_wait_low_mid_2_6f_s": round(float(np.mean(low_mid)), 2) if low_mid else 0.0,
            "mean_wait_high_7_12f_s": round(float(np.mean(high)), 2) if high else 0.0,
            "mean_wait_5f_s": round(float(np.mean(f5)), 2) if f5 else 0.0,
            "fairness_gap_low_minus_high_s": round(
                (float(np.mean(low_mid)) if low_mid else 0.0) - (float(np.mean(high)) if high else 0.0), 2
            ),
            "full_car_bypasses_total": int(sum(p.bypasses for p in passengers)),
            "full_car_bypasses_low_mid": int(sum(p.bypasses for p in passengers if 2 <= p.origin <= 6)),
            "full_car_bypasses_5f": int(sum(p.bypasses for p in passengers if p.origin == 5)),
            # ---- 守恒校验 ----
            "n_arrived": n_arrived,
            "n_waiting_at_end": n_waiting_at_end,
            "n_onboard_at_end": n_onboard_at_end,
            "n_completed": len(completed),
            "conservation_ok": bool(conservation_ok),
            "final_time_s": round(float(final_time_s), 3),
            # ---- 精确队列长度积分 ----
            "queue_wait_integral_s": queue_wait_integral_s,
            "sum_passenger_wait_s": sum_passenger_wait_s,
            "queue_integral_abs_err_s": queue_integral_abs_err_s,
            # ---- 运动学/停站代理 ----
            "total_floors_traveled": int(total_floors_traveled),
            "total_stops": int(total_stops),
            "total_move_time_s": round(float(total_move_time_s), 3),
            # ---- 分层/分核心筒公平性 ----
            "per_floor": per_floor,
            "by_core": by_core,
            "worst_floor_mean_wait_s": round(float(max(floor_means)), 2) if floor_means else 0.0,
            "floor_wait_std_s": round(float(np.std(floor_means)), 2) if floor_means else 0.0,
        }