"""M5 随机滚动时域优化策略（MIP-Rolling，基于 SCIP 6.2.1 在线求解）。

严格遵守非预见性与有限感知
--------------------------------------------------
仅使用 **I2 合法字段**：
  - ``active_hall_calls``：当前已激活外呼集合；
  - ``call_ages_s``：外呼按压时长（秒）；
  - ``cars[*]``：``floor`` / ``direction`` / ``car_calls`` / ``load_pax`` / ``available_at_s``；
  - ``forecast_5min``：课表潮汐前向积分率（``make_causal_forecast_fn``）。
**绝不读取**未来到达、隐藏候车队列人数或任何非因果字段。

缓存键精度修正
----------------------
旧实现仅用 ``(calls, car_id/floor/direction/load)`` 作为缓存键，导致
1) 轿厢 ``available_at_s`` 变化（前一段行程耗时不同）不会触发重算、
2) 外呼老化（``call_ages_s``）增长不会改变 ``W_max`` 权重结构、
3) ``car_calls``（承诺目的层集合）变化被完全忽略。
现键包含：
  - ``round(available_delay_s)``：可用时刻延迟按 **1 s 取整**；
  - ``bucket(call_ages_s)``：按压时长按 **10 s 分桶**；
  - ``tuple(car_calls)``：内选承诺目的层集合。
因此老化与可用性变化会真实触发重新优化，而不再是陈旧的缓存指派。

ε-约束与可行性保证
--------------------------
构造参数 ``max_w_cap`` 非 ``None`` 时把 ε 上界下传给 ``solve_mip_exact``；若 SCIP 在该
上界下返回 infeasible（或解不可行），控制器会 **干净地** 以 ``max_w_cap=None`` 重新求解，
并累加 ``relaxation_count``，从而保证任何时刻都能输出可行指派。

校验遥测
--------
``total_solves`` / ``optimal_count`` / ``timelimit_count`` / ``relaxation_count`` /
``solve_times_s``（均值与 P95，毫秒）/ ``max_gap`` / ``mean_gap``，通过 ``stats()`` 导出。
"""
from __future__ import annotations

from typing import Any

import numpy as np

from elevator_sim.kinematics import ElevatorConfig
from optimization.mip_exact import solve_mip_exact

AGE_BUCKET_S = 10.0


class MIPRollingPolicy:
    """M5: SCIP 驱动的在线滚动时域优化调度器（非预见、ε-约束可选）。"""

    def __init__(
        self,
        cfg: ElevatorConfig | None = None,
        alpha: float = 1.0,
        beta: float = 0.8,
        gamma: float = 0.05,
        time_limit_s: float = 0.25,
        max_calls_window: int = 7,
        max_w_cap: float | None = None,
    ) -> None:
        self.cfg = cfg or ElevatorConfig()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.time_limit_s = time_limit_s
        self.max_calls_window = max_calls_window
        self.max_w_cap = max_w_cap
        self.solve_times_s: list[float] = []
        self.gaps: list[float] = []
        self.optimal_count: int = 0
        self.timelimit_count: int = 0
        self.relaxation_count: int = 0
        self.fallback_count: int = 0
        self.decision_count: int = 0
        self.total_solves: int = 0
        self._last_solve_key: tuple | None = None
        self._last_assign: dict[int, list[tuple[int, int]]] = {}

    # ------------------------------------------------------------------ #
    def _state_key(
        self,
        window_calls: list[tuple[int, int]],
        cars: list[dict[str, Any]],
        ages: dict[tuple[int, int], float],
        now_s: float,
    ) -> tuple:
        """包含可用延迟(1 s 取整)、老化(10 s 分桶)与内选承诺的完整状态指纹。"""
        car_part = tuple(
            (
                int(c["car_id"]),
                int(c["floor"]),
                int(c["direction"]),
                int(c.get("load_pax", 0)),
                tuple(sorted(int(f) for f in c["car_calls"])),
                int(round(max(0.0, float(c["available_at_s"]) - now_s))),
            )
            for c in cars
        )
        age_part = tuple(
            int(float(ages.get(h, 0.0)) // AGE_BUCKET_S) for h in window_calls
        )
        return (tuple(window_calls), car_part, age_part)

    # ------------------------------------------------------------------ #
    def _solve(self, car_inputs: list[dict[str, Any]], window_calls: list[tuple[int, int]],
               ages: dict[tuple[int, int], float]) -> dict[str, Any]:
        """带 ε-约束松弛与安全兜底保证的求解包装。"""
        self.decision_count += 1
        res = solve_mip_exact(
            car_inputs,
            window_calls,
            call_ages_s=ages,
            cfg=self.cfg,
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
            max_calls_per_car=3,
            time_limit_s=self.time_limit_s,
            max_w_cap=self.max_w_cap,
        )
        self.total_solves += 1
        if self.max_w_cap is not None and not res["feasible"]:
            # ε 过紧 -> 松弛并重算，保证可行性永不失守
            self.relaxation_count += 1
            res = solve_mip_exact(
                car_inputs,
                window_calls,
                call_ages_s=ages,
                cfg=self.cfg,
                alpha=self.alpha,
                beta=self.beta,
                gamma=self.gamma,
                max_calls_per_car=3,
                time_limit_s=self.time_limit_s,
                max_w_cap=None,
            )
            self.total_solves += 1

        self.solve_times_s.append(float(res["solve_time_s"]))
        if res["status"] == "optimal":
            self.optimal_count += 1
        elif res["status"] in ("timelimit", "nodelimit", "gaplimit"):
            self.timelimit_count += 1
        if res["gap"] is not None:
            self.gaps.append(float(res["gap"]))

        # 安全兜底：极端超时无 primal 解时，按最近可用梯分派以保障 100% 完成率
        if not res["feasible"] or not any(res["assignments"].values()):
            self.fallback_count += 1
            fb: dict[int, list[tuple[int, int]]] = {int(c["car_id"]): [] for c in car_inputs}
            for h in window_calls:
                best_c = min(
                    car_inputs,
                    key=lambda c: (
                        1000.0 if int(c.get("load_pax", 0)) >= self.cfg.capacity else 0.0
                    ) + abs(int(c["floor"]) - h[0]) * 2.0 + float(c.get("available_delay_s", 0.0)),
                )
                fb[int(best_c["car_id"])].append(h)
            res = dict(res)
            res["assignments"] = fb
        return res

    # ------------------------------------------------------------------ #
    def stats(self) -> dict[str, Any]:
        """导出 SCIP 求解校验遥测（时间单位：毫秒）。"""
        times_ms = [1000.0 * t for t in self.solve_times_s]
        denom = max(1, self.decision_count)
        return {
            "decision_count": int(self.decision_count),
            "total_solves": int(self.total_solves),
            "optimal_count": int(self.optimal_count),
            "timelimit_count": int(self.timelimit_count),
            "relaxation_count": int(self.relaxation_count),
            "fallback_count": int(self.fallback_count),
            "eps_strict_feasible_rate": round(1.0 - self.relaxation_count / denom, 4),
            "scip_optimal_rate": round(self.optimal_count / denom, 4),
            "scip_mean_solve_ms": round(float(np.mean(times_ms)), 3) if times_ms else 0.0,
            "scip_p95_solve_ms": round(float(np.percentile(times_ms, 95)), 3) if times_ms else 0.0,
            "scip_max_solve_ms": round(float(np.max(times_ms)), 3) if times_ms else 0.0,
            "max_gap": round(float(np.max(self.gaps)), 6) if self.gaps else 0.0,
            "mean_gap": round(float(np.mean(self.gaps)), 6) if self.gaps else 0.0,
            "max_w_cap": self.max_w_cap,
        }

    # ------------------------------------------------------------------ #
    def decide(self, obs: dict[str, Any]) -> dict[str, Any]:
        cars = sorted(obs["cars"], key=lambda c: c["car_id"])
        calls = [tuple(c) for c in obs["active_hall_calls"]]
        now_s = float(obs["now_s"])
        ages = {tuple(k): float(v) for k, v in obs.get("call_ages_s", {}).items()}
        fc = obs.get("forecast_5min", {"down_rate": 0.0, "up_rate": 0.0})
        down_r = float(fc.get("down_rate", 0.0))
        up_r = float(fc.get("up_rate", 0.0))
        is_down_peak = down_r > up_r * 1.3 and down_r > 0.5
        is_up_peak = up_r > down_r * 1.3 and up_r > 0.5

        assign: dict[int, list[tuple[int, int]]] = {c["car_id"]: [] for c in cars}
        if calls:
            if len(cars) == 1:
                assign[cars[0]["car_id"]] = list(calls)
            else:
                ordered = sorted(calls, key=lambda h: ages.get(h, 0.0), reverse=True)
                window_calls = ordered[: min(5, self.max_calls_window)]
                state_key = self._state_key(window_calls, cars, ages, now_s)
                if state_key == self._last_solve_key:
                    assign = {cid: list(v) for cid, v in self._last_assign.items()}
                else:
                    car_inputs = [
                        {
                            "car_id": c["car_id"],
                            "floor": c["floor"],
                            "direction": c["direction"],
                            "load_pax": c.get("load_pax", 0),
                            "car_calls": c["car_calls"],
                            "available_delay_s": max(0.0, float(c["available_at_s"]) - now_s),
                        }
                        for c in cars
                    ]
                    res = self._solve(car_inputs, window_calls, ages)
                    for cid, clist in res["assignments"].items():
                        assign[int(cid)] = [tuple(x) for x in clist]
                    self._last_solve_key = state_key
                    self._last_assign = {cid: list(v) for cid, v in assign.items()}

        prep: dict[int, int | None] = {}
        for idx, c in enumerate(cars):
            if c["direction"] == 0 and not assign[c["car_id"]] and not c["car_calls"]:
                if is_down_peak:
                    # 下行潮汐：高区梯驻 11F、低区梯驻 6F（守 5F），单梯驻 9F
                    prep[c["car_id"]] = (11 if idx == 0 else 6) if len(cars) >= 2 else 9
                elif is_up_peak:
                    prep[c["car_id"]] = 1
        return {"assign": assign, "preposition": prep}