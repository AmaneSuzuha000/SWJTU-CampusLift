"""精确数学求解、滚动在线优化与离线参考界验证测试套件。"""
from __future__ import annotations

import numpy as np

from demand_forecast.dorm_tidal_demand import (
    extract_tidal_summary,
    generate_peak_trips,
    make_causal_forecast_fn,
)
from elevator_sim.kinematics import ElevatorConfig
from elevator_sim.simulator import DormElevatorSimulator
from optimization.mip_exact import (
    VALIDATION_CASES,
    _evaluate_car_subset,
    run_validation,
    solve_brute_force,
    solve_mip_exact,
)
from optimization.mip_rolling import MIPRollingPolicy
from optimization.offline_reference import make_small_instance, solve_offline_exact_small


def test_mip_exact_matches_brute_force_six_cases():
    """全部 6 个验证用例：SCIP 精确解与独立穷举误差 < 1e-4、gap == 0.0、约束违反 == 0.0。"""
    cfg = ElevatorConfig(capacity=9)
    logs = run_validation(cfg=cfg)
    assert len(logs) == 6
    assert len(VALIDATION_CASES) == 6
    for entry in logs:
        scip = entry["scip"]
        bf = entry["brute_force"]
        assert scip["status"] == "optimal"
        assert scip["feasible"] is True
        assert scip["gap"] == 0.0
        assert scip["max_cons_violation"] == 0.0
        assert bf["status"] == "optimal"
        assert abs(scip["primal_obj"] - bf["primal_obj"]) < 1e-4
        assert abs(scip["w_max_s"] - bf["w_max_s"]) < 1e-3

    # Case 4: 1F 空梯先直达 10F 再向下扫掠 5F
    c4 = logs[3]
    assert c4["sweep_probe"]["feasible"] is True
    assert c4["sweep_probe"]["earlier_honored"] is True

    # Case 5: 满载 9/9 回 1F 清空后再折返
    c5 = logs[4]
    assert c5["commit_probe"]["route_feasible"] is True
    assert c5["commit_probe"]["wait_by_call"]["6,-1"] < c5["commit_probe"]["wait_by_call"]["5,-1"]

    # Case 6: ε-约束可行上界与不可行探测完全一致
    c6 = logs[5]
    assert c6["scip"]["w_max_s"] <= 30.0 + 1e-6
    assert c6["eps_infeasible_probe"]["agreed_infeasible"] is True
    assert c6["eps_infeasible_probe"]["scip_status"] == "infeasible"
    assert c6["eps_infeasible_probe"]["brute_force_feasible_count"] == 0


def test_evaluate_car_subset_full_cabin_empties_at_single_car_call():
    """单目的地内选（9 人全往 1F）到达 1F 后应一次性清空轿厢，而非仅减 1 人。"""
    cfg = ElevatorConfig(capacity=9)
    car = {"car_id": 1, "floor": 9, "direction": -1, "load_pax": 9, "car_calls": [1]}
    ro = _evaluate_car_subset(car, ((5, -1), (6, -1)), cfg)
    assert ro is not None
    # 满载时必须先直达 1F 清空，再上到 6F 往下扫掠 5F 并送回 1F
    assert ro.wait_by_call[(6, -1)] < ro.wait_by_call[(5, -1)]
    assert ro.floors_traveled == (9 - 1) + (6 - 1) + (6 - 5) + (5 - 1)


def test_mip_exact_eps_constraint_infeasible_no_crash():
    cfg = ElevatorConfig(capacity=9)
    cars = [{"car_id": 1, "floor": 1, "direction": 0, "load_pax": 0, "car_calls": []}]
    calls = [(12, -1)]
    scip = solve_mip_exact(cars, calls, cfg=cfg, max_w_cap=3.0)
    bf = solve_brute_force(cars, calls, cfg=cfg, max_w_cap=3.0)
    assert scip["status"] == "infeasible"
    assert scip["feasible"] is False
    assert bf["status"] == "infeasible"
    assert bf["feasible_count"] == 0


def test_mip_rolling_online_feasibility_and_conservation():
    """验证 M5 MIPRollingPolicy 在线可行性、流量守恒、队列积分恒等式及高最优率。"""
    cfg = ElevatorConfig(capacity=9)
    summary = extract_tidal_summary()
    trips = generate_peak_trips("morning_peak", np.random.default_rng(1000), summary=summary, load_scale=0.6)
    fc_fn = make_causal_forecast_fn("morning_peak", summary=summary, load_scale=0.6)
    sim = DormElevatorSimulator(cfg=cfg)
    pol = MIPRollingPolicy(cfg=cfg, alpha=1.0, beta=0.5, gamma=0.05, time_limit_s=0.15)
    m = sim.run(trips, pol, tier="I2", horizon_s=3300.0, forecast_fn=fc_fn)
    assert m["completion_rate"] == 1.0
    assert m["conservation_ok"] is True
    assert m["queue_integral_abs_err_s"] < 1e-6
    diag = pol.stats()
    assert diag["total_solves"] > 0
    assert diag["scip_optimal_rate"] >= 0.9


def test_offline_reference_lower_bounds_online_policies():
    """小规模理想离线全知参考界的平均等待时间不得劣于因果在线策略。"""
    cfg = ElevatorConfig(capacity=9)
    summary = extract_tidal_summary()
    trips = make_small_instance(seed=2000, n_trips=6)
    offline = solve_offline_exact_small(trips, cfg=cfg)
    assert offline["non_causal"] is True
    assert offline["fair_online_baseline"] is False

    fc_fn = make_causal_forecast_fn("morning_peak", summary=summary)
    sim = DormElevatorSimulator(cfg=cfg)
    pol = MIPRollingPolicy(cfg=cfg, alpha=1.0, beta=0.5, gamma=0.05, time_limit_s=0.15)
    m_online = sim.run(trips, pol, tier="I2", horizon_s=300.0, forecast_fn=fc_fn)
    assert offline["mean_wait_s"] <= m_online["mean_wait_s"] + 1e-6
