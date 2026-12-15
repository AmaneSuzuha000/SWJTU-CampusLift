"""B3 公平性感知滚动预测调度策略（I2：外呼按钮计时 + 轿厢载荷 + 课表潮汐）。

物理动因（方向性扫掠 FSM）
--------------------------------------
修正后的空梯逻辑是“先直达本段最远端同向/反向外呼，再全程同向扫掠”。在下行早高峰，
一部空梯若被派到 11F/12F，会先把 9 人轿厢装满，然后满载直下 1F —— 沿途 2-6F
（尤其 5F）的下行外呼全部被“满载过站”跳过，形成 2-6F ≈ 251s vs 7-12F ≈ 78s 的
严重楼层不公平。因此本策略的核心不是“更快到端”，而是 **不让两部梯都在高层装满**。

三项机制（全部只用合法 I2 字段）
-----------------------------
1. **软分区协同（Soft Zone Partitioning）**：middle 双梯核心筒在强下行潮汐时，
   - idx 0（1 号梯）主责高区 ``7..12F``，空闲预部署 ``11F``；
   - idx 1（2 号梯）主责中低区 ``2..6F``，空闲预部署 ``6F``（守住 5F 痛点层）。
   分区是“软”的：仅用有界罚分（``+12.0`` / ``+14.0``）表达偏好，绝不硬性禁止跨区。
2. **外呼等待老化（Call Aging Override）**：当某外呼按压时长超过 ``90 s``，按
   ``min(12.0, (age-90)*0.15)`` 线性松弛分区罚分 —— 低区被压垮时高区空闲梯可以
   合法接管，反之亦然，避免任何楼层被饿死（starvation）。
3. **载荷感知 + 派单均衡**：满载 ``+80``、``cap-2`` 级 ``+24``、``cap-3`` 级 ``+10``，
   并对已承接任务多的轿厢加 ``+1.5*len(assign)``，防止单一轿厢被堆积成瓶颈。

所有信息均取自 I2 观测：``active_hall_calls`` / ``call_ages_s`` / ``cars``
（``floor``/``direction``/``car_calls``/``load_pax``）/ ``forecast_5min``。
绝不访问隐藏候梯队列人数。
"""
from __future__ import annotations

from typing import Any

from policies.baselines import _eta_score


class FairnessPredictiveMPCPolicy:
    """B3: 公平性感知预测驱动滚动调度（I2）。"""

    #: 软分区罚分（有界、可被老化松弛，绝不硬约束）
    HIGH_ZONE_STEAL_PENALTY = 12.0
    LOW_ZONE_STEAL_PENALTY = 14.0
    #: 老化触发阈值与松弛速率
    AGING_TRIGGER_S = 90.0
    AGING_RELAX_PER_S = 0.15
    AGING_RELAX_CAP = 12.0

    def __init__(self, zone_split_floor: int = 6, age_weight: float = 0.08) -> None:
        self.zone_split_floor = int(zone_split_floor)
        self.age_weight = float(age_weight)

    def _zone_penalty(self, idx: int, floor: int, direction: int, n_cars: int, age_s: float) -> float:
        """软分区罚分（仅下行外呼、仅双梯核心筒生效，并按外呼老化线性松弛）。"""
        if n_cars < 2 or direction != -1:
            return 0.0
        if floor <= self.zone_split_floor:
            # 中低区(2..6F，含 5F 痛点)外呼：高区梯(idx 0)让给低区梯
            pen = self.HIGH_ZONE_STEAL_PENALTY if idx == 0 else 0.0
        else:
            # 高区(7..12F)外呼：低区梯(idx 1)留在下方，别去高层装满再顺手跳过 5F
            pen = self.LOW_ZONE_STEAL_PENALTY if idx == 1 else 0.0
        if pen <= 0.0:
            return 0.0
        if age_s > self.AGING_TRIGGER_S:
            pen -= min(self.AGING_RELAX_CAP, (age_s - self.AGING_TRIGGER_S) * self.AGING_RELAX_PER_S)
        return max(0.0, pen)

    def decide(self, obs: dict[str, Any]) -> dict[str, Any]:
        cars = sorted(obs["cars"], key=lambda c: c["car_id"])
        n_cars = len(cars)
        n_floors = obs["n_floors"]
        cap = obs["capacity"]
        fc = obs.get("forecast_5min", {"down_rate": 0.0, "up_rate": 0.0})
        down_r = float(fc.get("down_rate", 0.0))
        up_r = float(fc.get("up_rate", 0.0))
        ages = obs.get("call_ages_s", {})
        is_down_peak = down_r > up_r * 1.3 and down_r > 0.5
        is_up_peak = up_r > down_r * 1.3 and up_r > 0.5

        assign: dict[int, list[tuple[int, int]]] = {c["car_id"]: [] for c in cars}
        # 按压时长最长的外呼优先分配：先救等得最久的人，杜绝饥饿
        ordered_calls = sorted(
            obs["active_hall_calls"],
            key=lambda x: float(ages.get(tuple(x), 0.0)),
            reverse=True,
        )

        for floor, d in ordered_calls:
            age_s = float(ages.get((floor, d), 0.0))
            best_cid = cars[0]["car_id"]
            best_cost = 1e9
            for idx, c in enumerate(cars):
                cost = _eta_score(c, floor, d, n_floors)

                # 1) 载荷感知（接近满载/满载的梯不再揽新客，避免满载空跑过站）
                load = int(c.get("load_pax", 0))
                if load >= cap:
                    cost += 80.0
                elif load >= cap - 2:
                    cost += 24.0
                elif load >= cap - 3:
                    cost += 10.0

                # 2) 软分区（强下行潮汐时段才启用）
                if is_down_peak:
                    cost += self._zone_penalty(idx, floor, d, n_cars, age_s)

                # 3) 派单均衡
                cost += 1.5 * len(assign[c["car_id"]])

                if cost < best_cost:
                    best_cost = cost
                    best_cid = c["car_id"]
            assign[best_cid].append((floor, d))

        prep: dict[int, int | None] = {}
        for idx, c in enumerate(cars):
            if c["direction"] == 0 and not assign[c["car_id"]] and not c["car_calls"]:
                if is_down_peak:
                    if n_cars >= 2:
                        # 高区梯驻 11F（服务 7-12F），低区梯驻 6F（守住 2-6F 含 5F）
                        prep[c["car_id"]] = 11 if idx == 0 else self.zone_split_floor
                    else:
                        prep[c["car_id"]] = 9
                elif is_up_peak:
                    prep[c["car_id"]] = 1
        return {"assign": assign, "preposition": prep}