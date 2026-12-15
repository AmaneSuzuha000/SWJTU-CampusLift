"""12 层宿舍电梯运动学与开关门时间模型。"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ElevatorConfig:
    n_floors: int = 12
    capacity: int = 9
    floor_height_m: float = 3.0
    cruise_speed_mps: float = 1.6
    accel_decel_penalty_s: float = 2.2
    door_open_s: float = 2.0
    door_close_s: float = 2.5
    board_s_per_pax: float = 1.0
    alight_s_per_pax: float = 0.8
    min_dwell_s: float = 2.0


def travel_time_s(f1: int, f2: int, cfg: ElevatorConfig) -> float:
    """从 f1 到 f2 的点对点运行时间（含加减速惩罚）。"""
    df = abs(f2 - f1)
    if df == 0:
        return 0.0
    return cfg.accel_decel_penalty_s + df * (cfg.floor_height_m / cfg.cruise_speed_mps)


def dwell_time_s(n_alight: int, n_board: int, cfg: ElevatorConfig) -> float:
    """单次停站开关门及上下客总耗时。"""
    transfer = max(cfg.min_dwell_s, n_alight * cfg.alight_s_per_pax + n_board * cfg.board_s_per_pax)
    return cfg.door_open_s + transfer + cfg.door_close_s
