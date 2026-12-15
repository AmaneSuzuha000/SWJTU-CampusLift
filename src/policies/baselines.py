"""有限感知基线调度策略：B0 集选控制、B1 ETA 派梯、B2 课表预测规则。

信息档位合规（严格 I0/I1/I2）：
  - ``B0_Collective_I0`` / ``B1_ETA_I0`` : 仅 I0（楼层、方向、内选），不使用载荷，不使用预测；
  - ``B1_ETA_I1``                       : I1（额外使用 ``load_pax`` 载荷）；
  - ``B2_Predictive_I2``                : I2（额外使用 ``forecast_5min`` 课表潮汐率）。
任何档位都绝不访问隐藏候梯队列人数（仿真器亦不提供该字段）。
"""
from __future__ import annotations

from typing import Any


def _eta_score(car: dict[str, Any], target_floor: int, target_dir: int, n_floors: int) -> float:
    """估算轿厢响应 ``(target_floor, target_dir)`` 的大致步数成本（仅用 I0 状态）。

    与 ``simulator.next_stop_for_car`` 修正后的方向性扫掠 FSM 保持一致：

    - 空闲（``cd == 0``）：直接取物理楼层差；
    - 上行（``cd == 1``）：
        * 若呼叫方向同为上行且在前方 -> 顺路直达，成本 = ``target - cf``；
        * 否则（反向呼叫，或下行呼叫在下方/上方）轿厢必须先扫到本段最高点
          ``top = max(cf, 内选, [target if 下行且 target > cf])``，再从 ``top`` 折返，附加 +2.0 折返换向惩罚；
    - 下行（``cd == -1``）：镜像逻辑，先扫到最低点 ``bot`` 再折返。
    """
    cf = float(car["floor"])
    cd = int(car["direction"])
    car_calls = [float(f) for f in car["car_calls"]]

    if cd == 0:
        return float(abs(cf - target_floor))

    if cd == 1:
        if target_dir == 1 and target_floor >= cf:
            return float(target_floor - cf)
        top = max([cf] + car_calls + ([float(target_floor)] if target_dir == -1 and target_floor > cf else []))
        return float((top - cf) + abs(top - target_floor) + 2.0)

    # cd == -1：下行扫掠
    if target_dir == -1 and target_floor <= cf:
        return float(cf - target_floor)
    bot = min([cf] + car_calls + ([float(target_floor)] if target_dir == 1 and target_floor < cf else []))
    return float((cf - bot) + abs(target_floor - bot) + 2.0)


class CollectivePolicy:
    """B0: 传统集选控制（各核心筒内全部轿厢共同响应全部同方向外呼，无预部署）。"""

    def decide(self, obs: dict[str, Any]) -> dict[str, Any]:
        calls = [tuple(c) for c in obs["active_hall_calls"]]
        assign = {c["car_id"]: list(calls) for c in obs["cars"]}
        return {"assign": assign, "preposition": {}}


class ETAPolicy:
    """B1: 最短 ETA 派梯（I0 仅看距离与方向；I1 对高载率轿厢加惩罚避免满载空跑）。"""

    def __init__(self, use_load: bool = False) -> None:
        self.use_load = use_load

    def decide(self, obs: dict[str, Any]) -> dict[str, Any]:
        cars = obs["cars"]
        n_floors = obs["n_floors"]
        cap = obs["capacity"]
        assign: dict[int, list[tuple[int, int]]] = {c["car_id"]: [] for c in cars}
        for floor, d in obs["active_hall_calls"]:
            best_cid = cars[0]["car_id"]
            best_cost = 1e9
            for c in cars:
                cost = _eta_score(c, floor, d, n_floors)
                if self.use_load and "load_pax" in c:
                    if c["load_pax"] >= cap:
                        cost += 40.0
                    elif c["load_pax"] >= cap - 1:
                        cost += 12.0
                if cost < best_cost:
                    best_cost = cost
                    best_cid = c["car_id"]
            assign[best_cid].append((floor, d))
        return {"assign": assign, "preposition": {}}


class PredictiveRulePolicy:
    """B2: I2 课表预测规则（空闲梯按潮汐方向预部署 + 满载感知防中低层过站）。

    - 下行潮汐为主时：空闲梯预部署到高/中低分层（2 梯组设为 10F 与 5F 分担），
      防止中低层(2-6F)反复被满载梯跳过；
    - 上行潮汐为主时：空闲梯自动回 1F 大堂待命；
    - 载荷惩罚：满载 ``+60``、接近满载（``cap-2``）``+18``，避免接近满载轿厢继续揽客空跑。
    """

    def decide(self, obs: dict[str, Any]) -> dict[str, Any]:
        cars = obs["cars"]
        n_floors = obs["n_floors"]
        cap = obs["capacity"]
        fc = obs.get("forecast_5min", {"down_rate": 0.0, "up_rate": 0.0})
        down_r = float(fc.get("down_rate", 0.0))
        up_r = float(fc.get("up_rate", 0.0))

        assign: dict[int, list[tuple[int, int]]] = {c["car_id"]: [] for c in cars}
        for floor, d in obs["active_hall_calls"]:
            best_cid = cars[0]["car_id"]
            best_cost = 1e9
            for c in cars:
                cost = _eta_score(c, floor, d, n_floors)
                load = int(c.get("load_pax", 0))
                if load >= cap:
                    cost += 60.0
                elif load >= cap - 2:
                    cost += 18.0
                # 若预测强下行且呼叫在中低层(2-6F)，优先派低载/空闲梯
                if down_r > up_r and 2 <= floor <= 6 and d == -1 and load <= 2:
                    cost -= 3.0
                if cost < best_cost:
                    best_cost = cost
                    best_cid = c["car_id"]
            assign[best_cid].append((floor, d))

        prep: dict[int, int | None] = {}
        idle_cars = [c for c in cars if c["direction"] == 0 and not assign[c["car_id"]] and not c["car_calls"]]
        if down_r > up_r * 1.3 and down_r > 0.5:
            # 下行潮汐：两梯核心筒分驻 10F 与 5F；单梯核心筒驻 9F
            targets = [10, 5] if len(cars) >= 2 else [9]
            for idx, c in enumerate(idle_cars):
                prep[c["car_id"]] = targets[idx % len(targets)]
        elif up_r > down_r * 1.3 and up_r > 0.5:
            # 上行潮汐：回 1F 大堂
            for c in idle_cars:
                prep[c["car_id"]] = 1
        return {"assign": assign, "preposition": prep}