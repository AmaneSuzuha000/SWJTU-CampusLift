"""Equivalence, process-isolation, and mathematical exactness audit tests."""
from __future__ import annotations

import copy

import numpy as np

from elevator_sim.kinematics import ElevatorConfig
from elevator_sim.simulator import DormElevatorSimulator
from evaluation.equivalence import paired_tost
from optimization.mip_exact import _evaluate_car_subset
from optimization.mip_rolling import MIPRollingPolicy
from optimization.proxy_audit import run_audit as run_proxy_audit
from plant_simulation.bridge_utils import (
    ProcessSnapshot,
    SessionIsolationError,
    verify_new_owned_process,
)
from policies.baselines import ETAPolicy


def test_paired_tost_equivalent_and_non_equivalent():
    ps = [10.0, 11.0, 12.0, 10.5, 11.5]
    py = [10.2, 10.8, 12.1, 10.4, 11.7]
    ok = paired_tost(ps, py, margin_s=1.0, alpha=0.05)
    assert ok["equivalent"] is True
    assert ok["tost_p_value"] < 0.05
    assert -1.0 <= ok["ci90_lower_s"] <= ok["ci90_upper_s"] <= 1.0

    bad = paired_tost(ps, [x + 3.0 for x in py], margin_s=1.0, alpha=0.05)
    assert bad["equivalent"] is False
    assert bad["tost_p_value"] >= 0.05
    assert bad["ci90_lower_s"] > 1.0 or bad["ci90_upper_s"] < -1.0

    identical = paired_tost([100.0, 100.0, 100.0], [100.0, 100.0, 100.0], margin_s=1.0)
    assert identical["equivalent"] is True
    assert identical["tost_p_value"] == 0.0
    assert identical["paired_mean_diff_s"] == 0.0


def test_new_owned_plant_simulation_process_can_coexist_with_user_gui():
    gui = ProcessSnapshot(77548, "PlantSimulation13.exe", r"E:\PS13\PlantSimulation13.exe", "t0")
    spawned = ProcessSnapshot(76448, "PlantSimulation13.exe", r"E:\PS13\PlantSimulation13.exe", "t1")
    owned = verify_new_owned_process([gui], [gui, spawned])
    assert owned.pid == 76448

    # Still rejects ambiguous or missing new process launches.
    try:
        verify_new_owned_process([gui], [gui])
        raise AssertionError("expected SessionIsolationError")
    except SessionIsolationError:
        pass
    try:
        verify_new_owned_process([gui], [gui, spawned, ProcessSnapshot(76449, "PlantSimulation13.exe", "", "t2")])
        raise AssertionError("expected SessionIsolationError")
    except SessionIsolationError:
        pass


def test_dispatch_runs_for_all_cores_on_every_event():
    seen: list[str] = []

    class SpyPolicy:
        def decide(self, obs):
            seen.append(str(obs["core"]))
            return {
                "assign": {c["car_id"]: list(obs["active_hall_calls"]) for c in obs["cars"]},
                "preposition": {},
            }

    sim = DormElevatorSimulator()
    trips = [{"arrival_s": 1.0, "origin": 5, "dest": 1, "core": "wing"}]
    sim.run(trips, SpyPolicy(), tier="I0", horizon_s=300.0)
    assert seen.count("wing") == seen.count("middle")
    assert seen.count("middle") >= 2  # init + arrival/car-ready events


def test_mip_rolling_non_anticipative_and_state_key_sensitivity():
    cfg = ElevatorConfig(capacity=9)
    obs = {
        "now_s": 100.0,
        "core": "middle",
        "active_hall_calls": [(5, -1), (8, -1)],
        "call_ages_s": {(5, -1): 42.0, (8, -1): 15.0},
        "forecast_5min": {"down_rate": 2.0, "up_rate": 0.1},
        "cars": [
            {"car_id": 1, "floor": 3, "direction": 1, "available_at_s": 105.0, "car_calls": [9], "load_pax": 2},
            {"car_id": 2, "floor": 10, "direction": 0, "available_at_s": 100.0, "car_calls": [], "load_pax": 0},
        ],
    }
    a1 = MIPRollingPolicy(cfg=cfg, beta=1.0, gamma=0.05, time_limit_s=0.2).decide(copy.deepcopy(obs))
    obs_future_changed = copy.deepcopy(obs)
    obs_future_changed["future_arrivals"] = [{"arrival_s": 150.0, "origin": 7, "dest": 1}]
    obs_future_changed["hidden_queue_lengths"] = {(5, -1): 99}
    a2 = MIPRollingPolicy(cfg=cfg, beta=1.0, gamma=0.05, time_limit_s=0.2).decide(obs_future_changed)
    assert a1 == a2

    pol = MIPRollingPolicy(cfg=cfg)
    cars = obs["cars"]
    ages = obs["call_ages_s"]
    k0 = pol._state_key(obs["active_hall_calls"], cars, ages, obs["now_s"])
    aged = dict(ages)
    aged[(5, -1)] = 55.0  # crosses 10 s bucket
    k_age = pol._state_key(obs["active_hall_calls"], cars, aged, obs["now_s"])
    assert k_age != k0
    cars_avail = copy.deepcopy(cars)
    cars_avail[0]["available_at_s"] = 118.0
    k_avail = pol._state_key(obs["active_hall_calls"], cars_avail, ages, obs["now_s"])
    assert k_avail != k0
    cars_cc = copy.deepcopy(cars)
    cars_cc[0]["car_calls"] = [9, 11]
    k_cc = pol._state_key(obs["active_hall_calls"], cars_cc, ages, obs["now_s"])
    assert k_cc != k0


def test_proxy_audit_quantifies_proxy_wait_mismatch():
    payload = run_proxy_audit()
    mixed = payload["mixed_case"]
    assert mixed["wait_8f_proxy_s"] < mixed["wait_8f_des_s"]
    assert mixed["wait_8f_difference_s"] > 1.0


def test_hall_call_assignment_is_reassignable_but_onboard_destination_is_not():
    cfg = ElevatorConfig(capacity=9)
    sim = DormElevatorSimulator(cfg=cfg)
    class ReassignPolicy:
        def __init__(self):
            self.n = 0
        def decide(self, obs):
            self.n += 1
            cars = obs["cars"]
            active = list(obs["active_hall_calls"])
            assign = {c["car_id"]: [] for c in cars}
            # Alternate hall-call assignment every dispatch while onboard car_calls stay untouched.
            if active and cars:
                target = cars[self.n % len(cars)]["car_id"]
                assign[target] = active
            return {"assign": assign, "preposition": {}}
    trips = [
        {"arrival_s": 0.0, "origin": 1, "dest": 12, "core": "middle"},
        {"arrival_s": 30.0, "origin": 8, "dest": 1, "core": "middle"},
    ]
    res = sim.run(trips, ReassignPolicy(), tier="I1", horizon_s=900.0)
    assert res["completion_rate"] == 1.0
    assert res["conservation_ok"] is True
