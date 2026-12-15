"""20 配对 CRN 种子基线评估：B0(集选) vs B1(ETA I0/I1) vs B2(课表预测规则 I2) vs B3(公平 MPC I2)。

严格因果预测：I2 档位使用的 ``forecast_5min`` 一律来自
``demand_forecast.dorm_tidal_demand.make_causal_forecast_fn``——该函数只对课表先验
OD 率做前向积分（``[now, now+5min]``），不含任何当期观测或隐藏队列信息，
因此“预测”与“实现”共用同一先验，不存在口径漂移。

输出：``results/baseline/baseline_summary.json``
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from demand_forecast.dorm_tidal_demand import (
    extract_tidal_summary,
    generate_peak_trips,
    make_causal_forecast_fn,
)
from elevator_sim.kinematics import ElevatorConfig
from elevator_sim.simulator import DormElevatorSimulator
from policies.baselines import CollectivePolicy, ETAPolicy, PredictiveRulePolicy
from policies.mpc_policy import FairnessPredictiveMPCPolicy

REPO = Path(__file__).resolve().parents[2]
OUT_PATH = REPO / "results" / "baseline" / "baseline_summary.json"

SEED_BASE = 1000
N_SEEDS = 20
SCENARIOS: list[tuple[str, float]] = [
    ("morning_peak", 3300.0),
    ("lunch_peak", 10500.0),
    ("evening_peak", 9600.0),
]


def _make_forecast_fn(scenario: str, summary: dict[str, Any] | None = None, load_scale: float = 1.0) -> Callable[
    [float], dict[str, float]
]:
    """向后兼容的薄包装：转发到严格因果的 ``make_causal_forecast_fn``。

    ``pareto_frontier.py`` 仍以 ``_make_forecast_fn("morning_peak")`` 调用本函数，
    语义保持一致（同一课表先验 + 同一 5 分钟前向积分窗口）。
    """
    return make_causal_forecast_fn(scenario, summary=summary, load_scale=load_scale)


# 场景 -> 每场景指定的"现行基线"策略名（公平性对照锚点）
BASELINE_REF = "B1_ETA_I0"


def _policy_factories() -> list[tuple[str, Callable[[], Any], str]]:
    return [
        ("B0_Collective_I0", lambda: CollectivePolicy(), "I0"),
        ("B1_ETA_I0", lambda: ETAPolicy(use_load=False), "I0"),
        ("B1_ETA_I1", lambda: ETAPolicy(use_load=True), "I1"),
        ("B2_Predictive_I2", lambda: PredictiveRulePolicy(), "I2"),
        ("B3_MPC_I2", lambda: FairnessPredictiveMPCPolicy(), "I2"),
    ]


_COMPARE_KEYS = (
    "mean_wait_s",
    "p95_wait_s",
    "mean_wait_5f_s",
    "mean_wait_low_mid_2_6f_s",
    "mean_wait_high_7_12f_s",
    "worst_floor_mean_wait_s",
    "floor_wait_std_s",
    "full_car_bypasses_total",
    "full_car_bypasses_low_mid",
    "full_car_bypasses_5f",
    "total_stops",
    "total_floors_traveled",
    "completion_rate",
)


def _summarise_runs(runs: list[dict[str, Any]], n_floors: int) -> dict[str, Any]:
    """把同一策略的 20 次配对 CRN 运行聚合成一行报告。"""
    out: dict[str, Any] = {}
    for k in _COMPARE_KEYS:
        vals = [float(r[k]) for r in runs]
        if k == "completion_rate":
            out[k] = round(float(np.mean(vals)), 4)
        elif k in ("full_car_bypasses_total", "full_car_bypasses_low_mid", "full_car_bypasses_5f", "total_stops", "total_floors_traveled"):
            out[k] = round(float(np.mean(vals)), 1)
        else:
            out[k] = round(float(np.mean(vals)), 2)
    out["max_queue_integral_err_s"] = float(max(float(r["queue_integral_abs_err_s"]) for r in runs))
    out["conservation_all_ok"] = bool(all(bool(r["conservation_ok"]) for r in runs))
    out["per_floor_mean_wait_s"] = {
        str(f): round(float(np.mean([float(r["per_floor"][str(f)]["mean_wait_s"]) for r in runs])), 2)
        for f in range(2, n_floors + 1)
    }
    return out


def run_benchmark(n_seeds: int = N_SEEDS, seed_base: int = SEED_BASE) -> dict[str, Any]:
    summary = extract_tidal_summary()
    cfg = ElevatorConfig(capacity=9)
    sim = DormElevatorSimulator(cfg=cfg)
    policies = _policy_factories()

    report: dict[str, Any] = {
        "provenance": (
            "合成客流 DES + 课表潮汐（PUB/PROXY） "
            f"(capacity=9, {n_seeds} paired CRN seeds {seed_base}..{seed_base + n_seeds - 1}, "
            "causal forecast = make_causal_forecast_fn)"
        ),
        "capacity_pax": cfg.capacity,
        "n_seeds": n_seeds,
        "seed_range": [seed_base, seed_base + n_seeds - 1],
        "forecast_model": "make_causal_forecast_fn (课表先验 OD 率 5 分钟前向积分，严格因果)",
        "scenarios": {},
    }

    for sc, horizon_s in SCENARIOS:
        fc_fn = _make_forecast_fn(sc, summary=summary)
        sc_res: dict[str, Any] = {}
        seed_trips = [
            generate_peak_trips(sc, np.random.default_rng(seed_base + i), summary=summary) for i in range(n_seeds)
        ]
        for pname, pfactory, tier in policies:
            runs = [
                sim.run(tr, pfactory(), tier=tier, horizon_s=horizon_s, forecast_fn=fc_fn) for tr in seed_trips
            ]
            sc_res[pname] = _summarise_runs(runs, cfg.n_floors)
        report["scenarios"][sc] = sc_res

    # B3 相对现行基线 B1_ETA_I0 的逐指标改善（正数 = 改善；bypass 类正数 = 过站减少）
    improvements: dict[str, Any] = {}
    for sc, _ in SCENARIOS:
        base = report["scenarios"][sc][BASELINE_REF]
        cand = report["scenarios"][sc]["B3_MPC_I2"]
        improvements[sc] = {
            k: round(float(base[k]) - float(cand[k]), 2)
            for k in (
                "mean_wait_s",
                "p95_wait_s",
                "mean_wait_5f_s",
                "mean_wait_low_mid_2_6f_s",
                "mean_wait_high_7_12f_s",
                "worst_floor_mean_wait_s",
                "full_car_bypasses_total",
                "full_car_bypasses_5f",
            )
        }
    report["b3_minus_b1_improvement"] = improvements

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    rep = run_benchmark()
    for sc, tbl in rep["scenarios"].items():
        print(f"\n=== {sc} (capacity={rep['capacity_pax']}, {rep['n_seeds']} paired CRN seeds) ===")
        print(
            f"  {'policy':20s} | {'mean':>7s} {'p95':>7s} | {'2-6F':>7s} {'5F':>7s} {'7-12F':>7s} "
            f"{'worst':>7s} {'std':>6s} | {'byp_tot':>7s} {'byp_lo':>7s} {'byp5F':>6s} | {'stops':>6s} {'floors':>7s} {'compl':>6s}"
        )
        for k, v in tbl.items():
            print(
                f"  {k:20s} | {v['mean_wait_s']:7.1f} {v['p95_wait_s']:7.1f} | "
                f"{v['mean_wait_low_mid_2_6f_s']:7.1f} {v['mean_wait_5f_s']:7.1f} {v['mean_wait_high_7_12f_s']:7.1f} "
                f"{v['worst_floor_mean_wait_s']:7.1f} {v['floor_wait_std_s']:6.1f} | "
                f"{v['full_car_bypasses_total']:7.1f} {v['full_car_bypasses_low_mid']:7.1f} {v['full_car_bypasses_5f']:6.1f} | "
                f"{v['total_stops']:6.1f} {v['total_floors_traveled']:7.1f} {v['completion_rate']:6.3f}"
            )
        print(
            f"  max_queue_integral_err_s = "
            f"{max(float(v['max_queue_integral_err_s']) for v in tbl.values()):.3e} (must be < 1e-6)"
        )
    print("\n=== B3_MPC_I2 vs B1_ETA_I0 (positive = improvement) ===")
    for sc, imp in rep["b3_minus_b1_improvement"].items():
        print(f"  {sc:14s} " + "  ".join(f"{k}={v:+.1f}" for k, v in imp.items()))


if __name__ == "__main__":
    main()