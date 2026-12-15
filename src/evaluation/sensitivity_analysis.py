"""结构化敏感性 / 消融实验与双幅对照图。

三组结构化实验（统一 20 配对 CRN 种子 1000..1019，``morning_peak``，严格因果预测）
--------------------------------------------------------------------------------
1. ``by_capacity``   : 单梯有效载客容量 ``capacity ∈ {8, 9, 10, 12}``；
2. ``by_load_scale`` : 客流强度 ``load_scale ∈ {0.4, 0.6, 0.8, 1.0, 1.2}``（=40%–120%），``capacity=9``；
3. ``outage_stress`` : 正常 vs 单梯故障（middle 核心筒 2 号梯退出，``disabled_cars={2}``），``capacity=9``。

I2 策略使用的 ``forecast_5min`` 全部来自 ``make_causal_forecast_fn``：只对课表先验 OD 率
做 ``[now, now+5min]`` 前向积分，严格因果、不含当期观测；``load_scale`` 同时作用于
需求生成与因果预测，保证“预测—实现”同分布。

输出
----
- ``results/baseline/sensitivity_ablation.json``
- ``results/figures/dorm_policy_comparison.png``（左：负荷强度 40%–120%；右：容量敏感性）
- ``results/figures/dorm_floor_fairness.png``（左：2F..12F 逐层公平性；右：早高峰效率 + 5F 过站 + 单梯故障）
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

REPO = Path(__file__).resolve().parents[2]
OUT_JSON = REPO / "results" / "baseline" / "sensitivity_ablation.json"
OUT_FIG_CMP = REPO / "results" / "figures" / "dorm_policy_comparison.png"
OUT_FIG_FAIR = REPO / "results" / "figures" / "dorm_floor_fairness.png"

SCENARIO = "morning_peak"
HORIZON_S = 3300.0
SEED_BASE = 1000
N_SEEDS = 20
CAP_GRID = [8, 9, 10, 12]
LOAD_GRID = [0.4, 0.6, 0.8, 1.0, 1.2]
BASE_CAP = 9

# 策略键 -> (工厂, 信息档位, 图例显示名, 颜色)
POLICY_SPEC: list[tuple[str, Callable[[], Any], str, str, str]] = [
    ("B0_Collective_I0", lambda: CollectivePolicy(), "I0", "B0 集选 (I0)", "#94a3b8"),
    ("B1_ETA_I0", lambda: ETAPolicy(use_load=False), "I0", "B1 就近ETA (I0 现行)", "#f59e0b"),
    ("B1_ETA_I1", lambda: ETAPolicy(use_load=True), "I1", "B1+载重 (I1)", "#3b82f6"),
    ("B2_Predictive_I2", lambda: PredictiveRulePolicy(), "I2", "B2 课表规则 (I2)", "#8b5cf6"),
    ("B3_MPC_I2", lambda: FairnessPredictiveMPCPolicy(), "I2", "B3 公平MPC (I2)", "#10b981"),
]
PKEYS = [p[0] for p in POLICY_SPEC]
MARKERS = ["o", "s", "^", "d", "o"]

_METRIC_KEYS = (
    "mean_wait_s",
    "p95_wait_s",
    "mean_wait_5f_s",
    "mean_wait_low_mid_2_6f_s",
    "mean_wait_high_7_12f_s",
    "worst_floor_mean_wait_s",
    "floor_wait_std_s",
    "full_car_bypasses_total",
    "full_car_bypasses_5f",
)


def _summarise(runs: list[dict[str, Any]], n_floors: int) -> dict[str, Any]:
    out: dict[str, Any] = {
        k: round(float(np.mean([float(r[k]) for r in runs])), 2) for k in _METRIC_KEYS
    }
    out["completion_rate"] = round(float(np.mean([float(r["completion_rate"]) for r in runs])), 4)
    out["max_queue_integral_err_s"] = (
        float(max(float(r["queue_integral_abs_err_s"]) for r in runs)) if runs else 0.0
    )
    out["per_floor_mean_wait_s"] = {
        str(f): round(float(np.mean([float(r["per_floor"][str(f)]["mean_wait_s"]) for r in runs])), 2)
        for f in range(2, n_floors + 1)
    }
    return out


def _run_grid(
    summary: dict[str, Any],
    seeds: list[list[dict[str, Any]]],
    capacity: int,
    fc_fn: Callable[[float], dict[str, float]],
    disabled_cars: set[int] | None = None,
) -> dict[str, Any]:
    cfg = ElevatorConfig(capacity=capacity)
    sim = DormElevatorSimulator(cfg=cfg)
    tbl: dict[str, Any] = {}
    for pname, pfactory, tier, _label, _color in POLICY_SPEC:
        runs = [
            sim.run(
                tr,
                pfactory(),
                tier=tier,
                horizon_s=HORIZON_S,
                forecast_fn=fc_fn,
                disabled_cars=disabled_cars,
            )
            for tr in seeds
        ]
        tbl[pname] = _summarise(runs, cfg.n_floors)
    return tbl


def run_ablation_and_sensitivity(n_seeds: int = N_SEEDS, seed_base: int = SEED_BASE) -> dict[str, Any]:
    summary = extract_tidal_summary()
    n_floors = ElevatorConfig().n_floors
    rngs = [np.random.default_rng(seed_base + i) for i in range(n_seeds)]

    # ---- 实验 1：容量敏感性（load_scale = 1.0）----
    seeds_ls1 = [generate_peak_trips(SCENARIO, r, summary=summary) for r in rngs]
    fc_ls1 = make_causal_forecast_fn(SCENARIO, summary=summary)
    by_capacity = {str(cap): _run_grid(summary, seeds_ls1, cap, fc_ls1) for cap in CAP_GRID}

    # ---- 实验 2：客流强度 40%–120%（capacity = 9）----
    by_load_scale: dict[str, Any] = {}
    for ls in LOAD_GRID:
        seeds_ls = [generate_peak_trips(SCENARIO, r, summary=summary, load_scale=ls) for r in rngs]
        fc_ls = make_causal_forecast_fn(SCENARIO, summary=summary, load_scale=ls)
        by_load_scale[f"{ls:.1f}"] = _run_grid(summary, seeds_ls, BASE_CAP, fc_ls)

    # ---- 实验 3：单梯故障（middle 核心筒 2 号梯退出，capacity = 9）----
    outage_normal = by_capacity[str(BASE_CAP)]
    outage_degraded = _run_grid(summary, seeds_ls1, BASE_CAP, fc_ls1, disabled_cars={2})

    payload: dict[str, Any] = {
        "provenance": (
            "合成客流 DES + 课表潮汐（PUB/PROXY，早高峰 07:20-08:15, 3300s, "
            f"{n_seeds} 配对 CRN 种子 {seed_base}..{seed_base + n_seeds - 1}, "
            "causal forecast = make_causal_forecast_fn）"
        ),
        "scenario": SCENARIO,
        "horizon_s": HORIZON_S,
        "n_seeds": n_seeds,
        "seed_range": [seed_base, seed_base + n_seeds - 1],
        "capacity_grid": CAP_GRID,
        "load_scale_grid": LOAD_GRID,
        "base_capacity": BASE_CAP,
        "policy_labels": {p[0]: p[3] for p in POLICY_SPEC},
        "by_capacity": by_capacity,
        "by_load_scale": by_load_scale,
        "outage_stress": {
            "normal": outage_normal,
            "single_car_outage_middle_car2": outage_degraded,
            "note": "disabled_cars={2}：middle 核心筒 2 号梯恒停 1F、不入观测、永不调度",
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    _plot_policy_comparison(payload)
    _plot_floor_fairness(payload, n_floors)
    return payload


# ----------------------------------------------------------------------------------
# 图 1：负荷强度 + 容量敏感性
# ----------------------------------------------------------------------------------
def _plot_policy_comparison(payload: dict[str, Any]) -> None:
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=160)

    # 左：load_scale 40%–120%
    xs = [ls * 100.0 for ls in LOAD_GRID]
    for idx, (pkey, _f, _t, label, color) in enumerate(POLICY_SPEC):
        ys = [payload["by_load_scale"][f"{ls:.1f}"][pkey]["mean_wait_s"] for ls in LOAD_GRID]
        axl.plot(xs, ys, marker=MARKERS[idx], linewidth=2.1, markersize=6.2, color=color, label=label)
    axl.set_xticks(xs)
    axl.set_xticklabels([f"{int(v)}%" for v in xs])
    axl.set_xlabel("客流强度（相对课表先验 OD 率的负荷比例）")
    axl.set_ylabel("早高峰全楼平均等待时间 (s)")
    axl.set_title(f"客流强度敏感性：40%–120%（capacity={BASE_CAP}, {payload['n_seeds']} 种子）")
    axl.grid(True, linestyle="--", alpha=0.4)
    axl.legend(fontsize=8.4, loc="upper left", framealpha=0.92)

    # 右：capacity {8,9,10,12}
    caps = payload["capacity_grid"]
    for idx, (pkey, _f, _t, label, color) in enumerate(POLICY_SPEC):
        ys = [payload["by_capacity"][str(c)][pkey]["mean_wait_s"] for c in caps]
        axr.plot(caps, ys, marker=MARKERS[idx], linewidth=2.1, markersize=6.2, color=color, label=label)
    axr.set_xticks(caps)
    axr.set_xlabel("单梯有效载客容量 (人/梯)")
    axr.set_ylabel("早高峰全楼平均等待时间 (s)")
    axr.set_title("有效载客容量敏感性：8 / 9 / 10 / 12 人")
    axr.grid(True, linestyle="--", alpha=0.4)
    axr.legend(fontsize=8.4, loc="upper right", framealpha=0.92)

    for ax in (axl, axr):
        ax.tick_params(axis="both", labelsize=9)
    fig.tight_layout()
    OUT_FIG_CMP.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG_CMP, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------------
# 图 2：逐层公平性 + 早高峰效率/5F 过站/故障
# ----------------------------------------------------------------------------------
def _plot_floor_fairness(payload: dict[str, Any], n_floors: int) -> None:
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=160)

    # ---- 左：2F..12F 逐层平均等待（B1_ETA_I0 现行 vs B3_MPC_I2 优化），高亮 5F ----
    floors = [str(f) for f in range(2, n_floors + 1)]
    base = payload["by_capacity"][str(BASE_CAP)]["B1_ETA_I0"]["per_floor_mean_wait_s"]
    opt = payload["by_capacity"][str(BASE_CAP)]["B3_MPC_I2"]["per_floor_mean_wait_s"]
    ys_base = [float(base[f]) for f in floors]
    ys_opt = [float(opt[f]) for f in floors]

    x = np.arange(len(floors), dtype=float)
    w = 0.38
    bars_b = axl.bar(x - w / 2, ys_base, width=w, color="#f59e0b", label="B1_ETA_I0 现行 (I0)")
    bars_o = axl.bar(x + w / 2, ys_opt, width=w, color="#10b981", label="B3_MPC_I2 优化 (I2)")

    # 高亮 5F 痛点层（第三组柱，索引 3）
    f5_idx = floors.index("5")
    for bars in (bars_b, bars_o):
        bars[f5_idx].set_edgecolor("#dc2626")
        bars[f5_idx].set_linewidth(2.2)
    ymax = max(max(ys_base), max(ys_opt))
    axl.axvspan(x[f5_idx] - 0.56, x[f5_idx] + 0.56, color="#dc2626", alpha=0.08, zorder=0)
    axl.annotate(
        f"5F 痛点层\n{ys_base[f5_idx]:.0f}s → {ys_opt[f5_idx]:.0f}s",
        xy=(x[f5_idx], ymax * 0.985),
        xytext=(x[f5_idx] + 1.4, ymax * 0.965),
        fontsize=9,
        color="#b91c1c",
        ha="left",
        va="top",
        arrowprops=dict(arrowstyle="->", color="#b91c1c", linewidth=1.4),
    )
    for xi, yb, yo in zip(x, ys_base, ys_opt):
        axl.text(xi - w / 2, yb + ymax * 0.012, f"{yb:.0f}", ha="center", va="bottom", fontsize=7.4, color="#92400e")
        axl.text(xi + w / 2, yo + ymax * 0.012, f"{yo:.0f}", ha="center", va="bottom", fontsize=7.4, color="#047857")
    axl.set_xticks(x)
    axl.set_xticklabels([f"{f}F" for f in floors], fontsize=9)
    axl.set_xlabel("候梯起始楼层（下行早高峰）")
    axl.set_ylabel("该层平均等待时间 (s)")
    axl.set_title("逐层公平性：2F–12F 平均等待（capacity=9）")
    axl.set_ylim(0, ymax * 1.16)
    axl.grid(axis="y", linestyle="--", alpha=0.4)
    axl.legend(fontsize=9, loc="upper right", framealpha=0.95)

    # ---- 右：5 策略早高峰 mean_wait + 5F 满载过站 + 单梯故障柱 ----
    normal = payload["by_capacity"][str(BASE_CAP)]
    outage_tbl = payload["outage_stress"]["single_car_outage_middle_car2"]
    means = [normal[k]["mean_wait_s"] for k in PKEYS] + [outage_tbl["B3_MPC_I2"]["mean_wait_s"]]
    byp5 = [normal[k]["full_car_bypasses_5f"] for k in PKEYS] + [outage_tbl["B3_MPC_I2"]["full_car_bypasses_5f"]]
    labels = ["B0 集选\n(I0)", "B1 就近ETA\n(I0 现行)", "B1+载重\n(I1)", "B2 课表规则\n(I2)", "B3 公平MPC\n(I2)", "B3 公平MPC\n单梯故障"]
    colors = [p[4] for p in POLICY_SPEC] + ["#dc2626"]
    xr = np.arange(len(means), dtype=float)
    bars = axr.bar(xr, means, width=0.58, color=colors)
    bars[-1].set_hatch("//")
    bars[-1].set_edgecolor("#7f1d1d")
    axr.set_xticks(xr)
    axr.set_xticklabels(labels, fontsize=8.6)
    axr.set_xlabel("调度策略（average over 20 paired CRN seeds）")
    axr.set_ylabel("早高峰全楼平均等待时间 (s)")
    axr.set_title("早高峰效率 + 5F 满载过站（含单梯故障压力）")
    ytop = max(means)
    axr.set_ylim(0, ytop * 1.30)
    axr.grid(axis="y", linestyle="--", alpha=0.4)
    # 柱内白色数值标签：为上方双轴折线数值腾出干净空间，彻底避免文字重叠
    for b, m in zip(bars, means):
        axr.text(
            b.get_x() + b.get_width() / 2,
            m - ytop * 0.02,
            f"{m:.1f}s",
            ha="center",
            va="top",
            fontsize=8.6,
            color="white",
            fontweight="bold",
        )

    axr2 = axr.twinx()
    axr2.plot(xr, byp5, color="#dc2626", marker="o", linewidth=2.0, markersize=6.0, label="5F 满载过站次数")
    axr2.set_ylabel("5F 满载过站次数 / 场", color="#dc2626")
    axr2.tick_params(axis="y", labelcolor="#dc2626", labelsize=9)
    axr2.set_ylim(0, max(byp5) * 1.45)
    for xi, v in zip(xr, byp5):
        axr2.annotate(
            f"{v:.0f}",
            xy=(xi, v),
            xytext=(0, 9),
            textcoords="offset points",
            fontsize=7.8,
            color="#b91c1c",
            ha="center",
            va="bottom",
        )
    axr2.legend(fontsize=8.6, loc="upper right", framealpha=0.95)

    fig.tight_layout()
    OUT_FIG_FAIR.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG_FAIR, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    res = run_ablation_and_sensitivity()
    print("\n=== by_capacity (morning_peak, 20 seeds) ===")
    for cap in res["capacity_grid"]:
        t = res["by_capacity"][str(cap)]
        print(f"  cap={cap:2d} " + " | ".join(f"{k}={t[k]['mean_wait_s']:6.1f}s" for k in PKEYS))
    print("\n=== by_load_scale (capacity=9) ===")
    for ls in res["load_scale_grid"]:
        t = res["by_load_scale"][f"{ls:.1f}"]
        print(
            f"  {int(ls * 100):3d}% " + " | ".join(f"{k}={t[k]['mean_wait_s']:6.1f}s" for k in PKEYS)
        )
    print("\n=== outage_stress (capacity=9) ===")
    for tag in ("normal", "single_car_outage_middle_car2"):
        t = res["outage_stress"][tag]
        print(
            f"  {tag:32s} "
            + " | ".join(
                f"{k}={t[k]['mean_wait_s']:6.1f}s(5Fbyp={t[k]['full_car_bypasses_5f']:4.1f})" for k in PKEYS
            )
        )
    print(f"\nfigures: {OUT_FIG_CMP.name}, {OUT_FIG_FAIR.name}")


if __name__ == "__main__":
    main()