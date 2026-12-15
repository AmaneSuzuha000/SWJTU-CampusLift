"""电梯运动学、方向性扫掠 FSM、容量守恒、队列积分恒等式、故障降级与 I0/I1/I2 信息隔离单元测试。"""
from __future__ import annotations

import numpy as np
import pytest

from demand_forecast.dorm_tidal_demand import (
    build_od_rate_matrix,
    extract_tidal_summary,
    generate_peak_trips,
    make_causal_forecast_fn,
)
from elevator_sim.kinematics import ElevatorConfig, dwell_time_s, travel_time_s
from elevator_sim.simulator import DormElevatorSimulator
from policies.baselines import CollectivePolicy, ETAPolicy, PredictiveRulePolicy
from policies.mpc_policy import FairnessPredictiveMPCPolicy


def test_kinematics_zero_and_positive():
    cfg = ElevatorConfig()
    assert travel_time_s(5, 5, cfg) == 0.0
    assert travel_time_s(1, 12, cfg) > travel_time_s(1, 2, cfg)
    assert dwell_time_s(0, 1, cfg) > cfg.door_open_s + cfg.door_close_s


def test_empty_car_sweeps_highest_down_call_first():
    """空梯在 1F 面对 5F/10F 两个下行外呼时，必须先去 10F 再下行扫到 5F（不得先停 5F）。"""
    cfg = ElevatorConfig()
    sim = DormElevatorSimulator(cfg=cfg)
    trips = [
        {"arrival_s": 0.0, "origin": 10, "dest": 1, "core": "wing"},
        {"arrival_s": 0.0, "origin": 5, "dest": 1, "core": "wing"},
    ]
    res = sim.run(trips, CollectivePolicy(), tier="I0", horizon_s=600.0)

    assert res["n_served"] == 2
    assert res["completion_rate"] == 1.0
    # 10F 乘客在其“首次到达时刻”即被接走（1F -> 10F 纯运行时间），5F 乘客必须等电梯折返
    wait_10 = res["per_floor"]["10"]["mean_wait_s"]
    wait_5 = res["per_floor"]["5"]["mean_wait_s"]
    assert wait_10 == pytest.approx(travel_time_s(1, 10, cfg), abs=0.1)
    assert wait_5 > wait_10
    # 轨迹：1F -> 10F -> 5F -> 1F
    assert res["total_floors_traveled"] == 18
    assert res["per_floor"]["10"]["n_served"] == 1 and res["per_floor"]["5"]["n_served"] == 1


def test_capacity_conservation_and_5f_full_car_bypass():
    """若 10F 同时下来 9 人坐满轿厢，5F 候梯乘客必须触发满载过站并等待下一趟。"""
    cfg = ElevatorConfig(capacity=9)
    sim = DormElevatorSimulator(cfg=cfg)
    trips = [
        {"arrival_s": 0.0, "origin": 10, "dest": 1, "core": "wing"}
        for _ in range(9)
    ] + [
        {"arrival_s": 5.0, "origin": 5, "dest": 1, "core": "wing"}
    ]
    res = sim.run(trips, CollectivePolicy(), tier="I0", horizon_s=600.0)
    assert res["n_trips"] == 10
    assert res["n_served"] == 10
    assert res["completion_rate"] == 1.0
    assert res["full_car_bypasses_5f"] >= 1
    assert res["queue_integral_abs_err_s"] < 1e-6
    assert res["conservation_ok"] is True
    assert res["n_arrived"] == res["n_completed"] + res["n_onboard_at_end"] + res["n_waiting_at_end"]
    # 分层/分核心筒指标结构
    for f in range(1, cfg.n_floors + 1):
        rec = res["per_floor"][str(f)]
        assert set(rec) == {"n_trips", "n_served", "mean_wait_s", "p95_wait_s", "bypasses"}
    for core in ("wing", "middle"):
        rec = res["by_core"][core]
        assert set(rec) == {"n_trips", "n_served", "mean_wait_s", "p95_wait_s", "bypasses"}
    assert res["by_core"]["wing"]["n_served"] == 10
    assert res["by_core"]["middle"]["n_served"] == 0
    assert res["total_stops"] >= 2
    assert res["total_move_time_s"] > 0.0
    assert res["worst_floor_mean_wait_s"] >= res["per_floor"]["5"]["mean_wait_s"]
    assert res["floor_wait_std_s"] >= 0.0


def test_queue_integral_identity_drain_and_truncate():
    """∫q(t)dt 必须精确等于 Σ(离队时刻−到达时刻)，drain 与 truncate 两种截断口径均成立。"""
    cfg = ElevatorConfig(capacity=9)
    sim = DormElevatorSimulator(cfg=cfg)
    trips = [{"arrival_s": 0.0, "origin": 12, "dest": 1, "core": "wing"} for _ in range(30)]

    for mode in ("drain", "truncate"):
        res = sim.run(trips, CollectivePolicy(), tier="I0", horizon_s=60.0, cutoff_policy=mode)
        assert res["conservation_ok"] is True
        assert res["n_arrived"] == 30
        assert res["n_arrived"] == res["n_completed"] + res["n_onboard_at_end"] + res["n_waiting_at_end"]
        assert res["queue_integral_abs_err_s"] < 1e-6
        assert abs(res["queue_wait_integral_s"] - res["sum_passenger_wait_s"]) < 1e-6

    drain = sim.run(trips, CollectivePolicy(), tier="I0", horizon_s=600.0, cutoff_policy="drain")
    assert drain["n_served"] == 30
    assert drain["n_waiting_at_end"] == 0 and drain["n_onboard_at_end"] == 0
    assert drain["conservation_ok"] is True and drain["queue_integral_abs_err_s"] < 1e-6

    trunc = sim.run(trips, CollectivePolicy(), tier="I0", horizon_s=60.0, cutoff_policy="truncate")
    assert trunc["final_time_s"] == pytest.approx(60.0)
    assert trunc["n_completed"] < 30  # 60 s 内不可能排空 30 人
    assert trunc["n_onboard_at_end"] + trunc["n_waiting_at_end"] > 0
    assert trunc["n_trips"] == 30  # 总量口径不变，仅未完成部分留在 end-of-horizon 计数里

    with pytest.raises(ValueError):
        sim.run(trips, CollectivePolicy(), horizon_s=60.0, cutoff_policy="bogus")


def test_disabled_car_outage_never_dispatched():
    """disabled_cars 中的轿厢恒停 1F、不出现在观测里、永不被调度（单梯退出压力测试）。"""
    seen: list[dict] = []

    class SpyPolicy:
        def decide(self, obs):
            seen.append(obs)
            return {
                "assign": {c["car_id"]: list(obs["active_hall_calls"]) for c in obs["cars"]},
                "preposition": {},
            }

    sim = DormElevatorSimulator()
    trips = [
        {"arrival_s": float(i), "origin": 2 + (i % 10), "dest": 1, "core": "wing" if i % 3 == 0 else "middle"}
        for i in range(18)
    ]

    res = sim.run(trips, SpyPolicy(), tier="I1", horizon_s=900.0, disabled_cars={2})
    assert seen, "策略至少被调用一次"
    car_ids = {c["car_id"] for obs in seen for c in obs["cars"]}
    assert car_ids == {0, 1}
    assert all(2 not in obs["active_hall_calls"] for obs in seen)
    assert res["completion_rate"] == 1.0
    assert res["conservation_ok"] is True
    assert res["by_core"]["middle"]["n_served"] == res["by_core"]["middle"]["n_trips"]

    # 唯一 wing 梯退出：wing 乘客无人承运（证明停用梯绝不参与调度）
    res_out = sim.run(trips, CollectivePolicy(), tier="I0", horizon_s=600.0, disabled_cars={0})
    assert res_out["by_core"]["wing"]["n_served"] == 0
    assert res_out["by_core"]["middle"]["n_served"] == res_out["by_core"]["middle"]["n_trips"]
    assert res_out["n_waiting_at_end"] == res_out["by_core"]["wing"]["n_trips"]
    assert res_out["conservation_ok"] is True
    assert res_out["queue_integral_abs_err_s"] < 1e-6


def test_information_tier_isolation():
    """确认 I0 观测不含 load_pax 与 forecast_5min，I1 不含 forecast_5min，且任何档位都不泄露隐藏队列人数。"""
    seen_tiers: dict[str, dict] = {}

    class SpyPolicy:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def decide(self, obs):
            seen_tiers.setdefault(self.tag, obs)
            return {"assign": {c["car_id"]: list(obs["active_hall_calls"]) for c in obs["cars"]}, "preposition": {}}

    sim = DormElevatorSimulator()
    trips = [{"arrival_s": 1.0, "origin": 5, "dest": 1, "core": "middle"}]
    for tier in ("I0", "I1", "I2"):
        sim.run(trips, SpyPolicy(tier), tier=tier, forecast_fn=lambda _: {"down_rate": 1.0, "up_rate": 0.1})

    assert "load_pax" not in seen_tiers["I0"]["cars"][0]
    assert "forecast_5min" not in seen_tiers["I0"]
    assert "load_pax" in seen_tiers["I1"]["cars"][0]
    assert "forecast_5min" not in seen_tiers["I1"]
    assert "load_pax" in seen_tiers["I2"]["cars"][0]
    assert "forecast_5min" in seen_tiers["I2"]

    forbidden = {"n_waiting", "queue_len", "queue_length", "waiting_pax", "n_boarded", "n_queue"}
    for tier, obs in seen_tiers.items():
        assert not (forbidden & set(obs)), f"{tier} 泄露隐藏队列计数"
        for car in obs["cars"]:
            assert not (forbidden & set(car)), f"{tier} 轿厢视图泄露隐藏队列计数"


def test_od_matrix_and_causal_forecast():
    """OD 率矩阵 12x12/零对角/层间需求，以及严格因果的 5 分钟预测积分。"""
    summary = extract_tidal_summary()
    assert "dorm_to_academic_walk_times" in summary
    assert summary["dorm_to_academic_walk_times"]["mean_walk_min_PUB"] == pytest.approx(10.76, abs=0.01)
    assert summary["dorm_walk_times"]["note"] == "canteen walk times"

    for scenario in ("morning_peak", "lunch_peak", "evening_peak"):
        lam = build_od_rate_matrix(scenario, 10.0, summary=summary)
        assert lam.shape == (12, 12)
        assert np.allclose(np.diag(lam), 0.0)
        assert float(lam.min()) >= 0.0
        assert bool(np.all(np.isfinite(lam)))

    morning = build_od_rate_matrix("morning_peak", 24.0, summary=summary)
    assert float(morning[1:, 0].sum()) > 0.0          # 下行潮汐
    assert float(morning[1:12, 1:12].sum()) > 0.0     # 层间需求 interfloor_rate_EST
    assert float(morning[1:12, 1:12].sum()) == pytest.approx(0.03, rel=1e-6)

    scaled = build_od_rate_matrix("morning_peak", 24.0, summary=summary, load_scale=2.0)
    assert float(scaled.sum()) == pytest.approx(2.0 * float(morning.sum()), rel=1e-9)

    fn = make_causal_forecast_fn("morning_peak", summary=summary)
    f0 = fn(0.0)
    assert set(f0) == {"down_rate", "up_rate", "interfloor_rate", "horizon_min"}
    assert f0["down_rate"] > 0.0
    assert f0["interfloor_rate"] > 0.0
    assert f0["horizon_min"] == pytest.approx(5.0)
    assert fn(0.0) == f0  # 确定性：预测只依赖课表先验，不依赖任何在线观测

    manual = sum(
        float(build_od_rate_matrix("morning_peak", 0.5 + k, summary=summary)[1:, 0].sum()) for k in range(5)
    ) / 5.0
    assert f0["down_rate"] == pytest.approx(manual)

    trips = generate_peak_trips("morning_peak", np.random.default_rng(7), summary=summary)
    assert trips and all(t["origin"] != t["dest"] for t in trips)
    arrivals = [t["arrival_s"] for t in trips]
    assert arrivals == sorted(arrivals)
    heavy = generate_peak_trips("morning_peak", np.random.default_rng(7), summary=summary, load_scale=2.0)
    assert 1.6 * len(trips) <= len(heavy) <= 2.4 * len(trips)


def test_baselines_serve_all_passengers():
    sim = DormElevatorSimulator()
    trips = [
        {"arrival_s": float(i * 4), "origin": 12 - (i % 10), "dest": 1, "core": "middle"}
        for i in range(25)
    ]
    for pol, tier in [
        (CollectivePolicy(), "I0"),
        (ETAPolicy(use_load=False), "I0"),
        (ETAPolicy(use_load=True), "I1"),
        (PredictiveRulePolicy(), "I2"),
        (FairnessPredictiveMPCPolicy(), "I2"),
    ]:
        res = sim.run(
            trips,
            pol,
            tier=tier,
            horizon_s=1200.0,
            forecast_fn=lambda _: {"down_rate": 1.2, "up_rate": 0.1, "interfloor_rate": 0.03, "horizon_min": 5.0},
        )
        assert res["completion_rate"] == 1.0
        assert res["conservation_ok"] is True
        assert res["queue_integral_abs_err_s"] < 1e-6