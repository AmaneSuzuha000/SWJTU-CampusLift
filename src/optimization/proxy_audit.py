"""Audit of the MIP proxy route evaluator vs passenger-level DES waits.

M4/M5 represent hall calls as (floor, direction) and use a proxy destination for
the route evaluator: down calls are assumed to alight at 1F, up calls at
``min(n_floors, floor + 4)``. This proxy is needed under the two-button (non-DCS)
information model, but it affects wait estimates beyond ``travel_cost_s`` and
direction locking: it changes when the car unloads, dwells, frees capacity, and
therefore when later hall calls are actually boarded.

This module writes a transparent quantitative audit to
``results/optimization/proxy_wait_audit.json``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from elevator_sim.kinematics import ElevatorConfig
from elevator_sim.simulator import DormElevatorSimulator
from optimization.mip_exact import _evaluate_car_subset
from policies.baselines import ETAPolicy

REPO = Path(__file__).resolve().parents[2]
OUT_PATH = REPO / "results" / "optimization" / "proxy_wait_audit.json"


def run_audit() -> dict[str, Any]:
    cfg = ElevatorConfig(capacity=9)
    sim = DormElevatorSimulator(cfg=cfg)

    # Mixed-direction pair: an up trip from 1F to 12F shares the wing car with an
    # 8F down call. The MIP proxy drops the up passenger at 5F (1F + 4), while
    # the actual passenger stays until 12F, delaying the 8F pickup.
    car = {
        "car_id": 0,
        "floor": 1,
        "direction": 0,
        "load_pax": 0,
        "car_calls": [],
        "available_delay_s": 0.0,
    }
    calls = [(1, 1), (8, -1)]
    proxy_route = _evaluate_car_subset(car, tuple(calls), cfg)
    assert proxy_route is not None

    trips = [
        {"arrival_s": 0.0, "origin": 1, "dest": 12, "core": "wing"},
        {"arrival_s": 0.0, "origin": 8, "dest": 1, "core": "wing"},
    ]
    des = sim.run(trips, ETAPolicy(use_load=False), tier="I0", horizon_s=600.0)
    proxy_wait_8f = float(proxy_route.wait_by_call[(8, -1)])
    actual_wait_8f = float(des["per_floor"]["8"]["mean_wait_s"])

    # Contrast case: pure down calls with destinations equal to the proxy (1F).
    pure_down_calls = [(5, -1), (10, -1)]
    proxy_down = _evaluate_car_subset(car, tuple(pure_down_calls), cfg)
    assert proxy_down is not None
    trips_down = [
        {"arrival_s": 0.0, "origin": 5, "dest": 1, "core": "wing"},
        {"arrival_s": 0.0, "origin": 10, "dest": 1, "core": "wing"},
    ]
    des_down = sim.run(trips_down, ETAPolicy(use_load=False), tier="I0", horizon_s=600.0)

    payload = {
        "purpose": (
            "Quantify that the MIP proxy destination changes wait_by_call in mixed-direction "
            "instances; proxy rule is a modeling approximation, not exact passenger-level DES."
        ),
        "proxy_destination_rule": {
            "down": "1F",
            "up": "min(n_floors, floor + 4)",
        },
        "mixed_case": {
            "car_state": car,
            "calls": [list(c) for c in calls],
            "trips": trips,
            "proxy_wait_by_call_s": {f"{k[0]},{k[1]}": round(v, 3) for k, v in proxy_route.wait_by_call.items()},
            "proxy_floors_traveled": int(proxy_route.floors_traveled),
            "proxy_stops_count": int(proxy_route.stops_count),
            "des_per_floor_wait_s": {str(f): float(des["per_floor"][str(f)]["mean_wait_s"]) for f in (1, 8)},
            "des_total_floors_traveled": int(des["total_floors_traveled"]),
            "des_total_stops": int(des["total_stops"]),
            "wait_8f_proxy_s": round(proxy_wait_8f, 3),
            "wait_8f_des_s": round(actual_wait_8f, 3),
            "wait_8f_difference_s": round(actual_wait_8f - proxy_wait_8f, 3),
        },
        "pure_down_case": {
            "calls": [list(c) for c in pure_down_calls],
            "proxy_wait_by_call_s": {f"{k[0]},{k[1]}": round(v, 3) for k, v in proxy_down.wait_by_call.items()},
            "des_per_floor_wait_s": {str(f): float(des_down["per_floor"][str(f)]["mean_wait_s"]) for f in (5, 10)},
            "note": "For pure down calls whose actual destination is 1F, proxy rule matches actual destinations.",
        },
        "conclusion": (
            "The proxy destination does affect wait_by_call when mixed directions share a car: "
            f"8F down-call proxy wait {proxy_wait_8f:.3f} s vs actual DES wait {actual_wait_8f:.3f} s "
            f"(+{actual_wait_8f - proxy_wait_8f:.3f} s). MIP wait estimates are route-level proxy "
            "waits under a canonical directional-sweep FSM, not exact passenger-level DES trajectories. "
            "MIP-Rolling mitigates model mismatch through online re-solving; PS13 closed-loop runs "
            "depend on the native discrete-event execution for reported performance."
        ),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    out = run_audit()
    print(json.dumps(out["mixed_case"], ensure_ascii=False, indent=2))
    print(f"written -> {OUT_PATH}")
