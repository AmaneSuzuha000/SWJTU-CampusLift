"""多目标 Pareto 权衡：Method A（β 加权）与 Method B（ε-约束 ``max_w_cap``）。

输出：
  - ``results/optimization/pareto_frontier.json``
  - ``results/figures/pareto_frontier.png``（1x2 子图，中文字体，dpi=160）

实验设定
=======================
  - 场景：``morning_peak``（PUB 课表潮汐），``capacity = 9``；
  - 随机性：``10`` 个配对 CRN 种子（``1000..1009``），预测函数为严格因果的
    ``make_causal_forecast_fn``（同一课表先验 OD 率做 5 分钟前向积分）；
  - Method A（β 加权）：``alpha=1.0, beta in {0, .25, .5, 1, 2, 4}, gamma=0.05``；
  - Method B（ε-约束）：``alpha=1.0, beta=0, max_w_cap in {45,60,80,110,150}, gamma=0.05``，
    ε 由紧到松单调扫描最坏楼层等待；SCIP 在紧 ε 下不可行时由
    ``MIPRollingPolicy`` 松弛并累加 ``relaxation_count``；
  - 基线对照：``B1_ETA_I0``（现行）、``B1_ETA_I1``、``B3_MPC_I2``；
  - 遥测：``scip_optimal_rate`` / ``scip_mean_solve_ms`` / ``scip_p95_solve_ms`` /
    ``max_gap`` / ``mean_gap`` / ``relaxation_count``，全部来自求解日志。

注意：本模块全部为**在线**（因果、有限感知 I2）滚动求解，与
``optimization.offline_reference`` 的 **IDEAL OFFLINE OMNISCIENT REFERENCE**
（非因果、非公平）严格区分，二者不可直接比较。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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
from optimization.mip_rolling import MIPRollingPolicy
from policies.baselines import ETAPolicy
from policies.mpc_policy import FairnessPredictiveMPCPolicy

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

REPO = Path(__file__).resolve().parents[2]
OUT_JSON = REPO / "results" / "optimization" / "pareto_frontier.json"
OUT_FIG = REPO / "results" / "figures" / "pareto_frontier.png"

N_SEEDS = 10
SEED_BASE = 1000
BETAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
EPS_CAPS = [45.0, 60.0, 80.0, 110.0, 150.0]
GAMMA = 0.05

SIM_KEYS = (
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


def _mean_key(runs: list[dict[str, Any]], key: str, nd: int = 1) -> float:
    return round(float(np.mean([float(r[key]) for r in runs])), nd)


def _summarise(runs: list[dict[str, Any]], stats: dict[str, Any] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {k: _mean_key(runs, k, 2) for k in SIM_KEYS}
    out["total_stops"] = _mean_key(runs, "total_stops", 1)
    out["total_floors_traveled"] = _mean_key(runs, "total_floors_traveled", 1)
    out["full_car_bypasses_total"] = _mean_key(runs, "full_car_bypasses_total", 1)
    out["full_car_bypasses_low_mid"] = _mean_key(runs, "full_car_bypasses_low_mid", 1)
    out["full_car_bypasses_5f"] = _mean_key(runs, "full_car_bypasses_5f", 1)
    out["max_queue_integral_err_s"] = float(
        max(float(r["queue_integral_abs_err_s"]) for r in runs)
    )
    out["conservation_all_ok"] = bool(all(bool(r["conservation_ok"]) for r in runs))
    if stats is not None:
        out["scip"] = stats
        out["relaxation_count"] = stats.get("relaxation_count", 0)
    return out


def _nondominated(points: list[dict[str, Any]], x: str, y: str) -> list[bool]:
    """以 (x, y) 双目标极小化标记非支配点。"""
    flags: list[bool] = []
    for a in points:
        dom = False
        for b in points:
            if b is a:
                continue
            if (
                float(b[x]) <= float(a[x])
                and float(b[y]) <= float(a[y])
                and (float(b[x]) < float(a[x]) or float(b[y]) < float(a[y]))
            ):
                dom = True
                break
        flags.append(not dom)
    return flags


def run_pareto(n_seeds: int = N_SEEDS, seed_base: int = SEED_BASE) -> dict[str, Any]:
    summary = extract_tidal_summary()
    cfg = ElevatorConfig(capacity=9)
    sim = DormElevatorSimulator(cfg=cfg)
    fc_fn = make_causal_forecast_fn("morning_peak", summary=summary)
    seed_trips = [
        generate_peak_trips("morning_peak", np.random.default_rng(seed_base + i), summary=summary)
        for i in range(n_seeds)
    ]

    # ---- 基线对照 ----
    baselines: dict[str, Any] = {}
    eta0_runs = [
        sim.run(tr, ETAPolicy(use_load=False), tier="I0", horizon_s=3300.0, forecast_fn=fc_fn)
        for tr in seed_trips
    ]
    eta1_runs = [
        sim.run(tr, ETAPolicy(use_load=True), tier="I1", horizon_s=3300.0, forecast_fn=fc_fn)
        for tr in seed_trips
    ]
    b3_runs = [
        sim.run(tr, FairnessPredictiveMPCPolicy(), tier="I2", horizon_s=3300.0, forecast_fn=fc_fn)
        for tr in seed_trips
    ]
    baselines["B1_ETA_I0"] = _summarise(eta0_runs)
    baselines["B1_ETA_I1"] = _summarise(eta1_runs)
    baselines["B3_MPC_I2"] = _summarise(b3_runs)

    def _run_rolling(beta: float, max_w_cap: float | None) -> tuple[dict[str, Any], dict[str, Any]]:
        pol = MIPRollingPolicy(
            cfg=cfg, alpha=1.0, beta=beta, gamma=GAMMA, time_limit_s=0.25, max_w_cap=max_w_cap
        )
        runs = [
            sim.run(tr, pol, tier="I2", horizon_s=3300.0, forecast_fn=fc_fn) for tr in seed_trips
        ]
        return _summarise(runs, pol.stats()), runs

    # ---- Method A: β 加权扫描 ----
    method_a: list[dict[str, Any]] = []
    for beta in BETAS:
        row, _ = _run_rolling(beta=beta, max_w_cap=None)
        row["beta_fairness"] = beta
        method_a.append(row)

    # ---- Method B: ε-约束 max_w_cap 扫描 ----
    method_b: list[dict[str, Any]] = []
    for eps in EPS_CAPS:
        row, _ = _run_rolling(beta=0.0, max_w_cap=eps)
        row["eps_max_w_cap_s"] = eps
        method_b.append(row)

    payload = {
        "provenance": (
            "SCIP 6.2.1 MIP-Rolling + SYN DES + PUB 课表潮汐 (morning_peak, "
            f"capacity=9, {n_seeds} paired CRN seeds {seed_base}..{seed_base + n_seeds - 1}, "
            "causal forecast = make_causal_forecast_fn)"
        ),
        "n_seeds": n_seeds,
        "seed_base": seed_base,
        "method": {
            "A_beta_weighted": {
                "alpha": 1.0, "gamma": GAMMA, "betas": BETAS,
                "note": "beta 加权 W_max 项；max_calls_per_car=3, time_limit=0.25 s (250 ms) SCIP 预算",
            },
            "B_eps_constrained": {
                "alpha": 1.0, "beta": 0.0, "gamma": GAMMA, "eps_caps_s": EPS_CAPS,
                "note": "max_w_cap 硬约束 W_max <= eps 且强制全覆盖；time_limit=0.25 s；不可行时松弛并计入 relaxation_count",
            },
        },
        "baselines": baselines,
        "method_A_beta_sweep": method_a,
        "method_B_eps_sweep": method_b,
    }
    payload["pareto_nondominated_A"] = _nondominated(method_a, "mean_wait_s", "worst_floor_mean_wait_s")
    payload["pareto_nondominated_B"] = _nondominated(method_b, "mean_wait_s", "worst_floor_mean_wait_s")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    plot_pareto(payload)
    return payload


def plot_pareto(payload: dict[str, Any], out_fig: Path = OUT_FIG) -> None:
    """根据 Pareto 评估结果绘制 1x2 结果图（也可从已保存 JSON 重绘）。"""
    baselines = payload["baselines"]
    method_a = payload["method_A_beta_sweep"]
    method_b = payload["method_B_eps_sweep"]
    n_seeds = int(payload.get("n_seeds", N_SEEDS))

    # ---- 绘图：1x2（带局部放大子图，避免 MIP-Rolling 簇标签重叠）----
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=160)
    b1 = baselines["B1_ETA_I0"]
    b1_i1 = baselines["B1_ETA_I1"]
    b3 = baselines["B3_MPC_I2"]

    ax = axes[0]
    ax.plot(
        [p["mean_wait_s"] for p in method_a],
        [p["mean_wait_5f_s"] for p in method_a],
        "-o", color="#0f766e", linewidth=2.0, markersize=5.5, label="Method A: SCIP β 加权",
    )
    ax.plot(
        [p["mean_wait_s"] for p in method_b],
        [p["mean_wait_5f_s"] for p in method_b],
        "--s", color="#1d4ed8", linewidth=1.8, markersize=5.0, label="Method B: SCIP ε-约束",
    )
    ax.scatter([b1["mean_wait_s"]], [b1["mean_wait_5f_s"]], color="#f59e0b", marker="s", s=85, zorder=5, label=f"现行 B1_ETA_I0 ({b1['mean_wait_s']:.1f}s, {b1['mean_wait_5f_s']:.1f}s)")
    ax.scatter([b1_i1["mean_wait_s"]], [b1_i1["mean_wait_5f_s"]], color="#ea580c", marker="D", s=65, zorder=5, label=f"B1_ETA_I1 ({b1_i1['mean_wait_s']:.1f}s, {b1_i1['mean_wait_5f_s']:.1f}s)")
    ax.scatter([b3["mean_wait_s"]], [b3["mean_wait_5f_s"]], color="#dc2626", marker="^", s=85, zorder=5, label=f"B3_MPC_I2 ({b3['mean_wait_s']:.1f}s, {b3['mean_wait_5f_s']:.1f}s)")
    ax.set_xlabel("全楼早高峰平均等待时间 (s)")
    ax.set_ylabel("5 楼（痛点层）平均等待时间 (s)")
    ax.set_title(f"效率—5F 公平性 Pareto（{n_seeds} 种子配对 CRN）")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=7.8, loc="upper left")

    # 局部放大插图：展示 MIP-Rolling 簇内 β 与 ε 权衡
    axins = ax.inset_axes([0.46, 0.09, 0.50, 0.44])
    axins.plot([p["mean_wait_s"] for p in method_a], [p["mean_wait_5f_s"] for p in method_a], "-o", color="#0f766e", linewidth=1.6, markersize=4.5)
    axins.plot([p["mean_wait_s"] for p in method_b], [p["mean_wait_5f_s"] for p in method_b], "--s", color="#1d4ed8", linewidth=1.4, markersize=4.0)
    for idx_p, p in enumerate(method_a):
        dy = 4 if idx_p % 2 == 0 else -10
        axins.annotate(f"β={p['beta_fairness']:g}", (p["mean_wait_s"], p["mean_wait_5f_s"]), xytext=(3, dy), textcoords="offset points", fontsize=6.5, color="#0f766e")
    for idx_p, p in enumerate(method_b):
        if idx_p in (0, 2, 4):
            axins.annotate(f"ε={p['eps_max_w_cap_s']:.0f}", (p["mean_wait_s"], p["mean_wait_5f_s"]), xytext=(-24, 3), textcoords="offset points", fontsize=6.5, color="#1d4ed8")
    axins.set_title("MIP-Rolling 前沿局部放大", fontsize=7.5)
    axins.grid(True, linestyle=":", alpha=0.45)
    axins.tick_params(labelsize=6.8)

    ax = axes[1]
    ax.plot(
        [p["mean_wait_s"] for p in method_a],
        [p["worst_floor_mean_wait_s"] for p in method_a],
        "-o", color="#0f766e", linewidth=2.0, markersize=5.5, label="Method A: SCIP β 加权",
    )
    ax.plot(
        [p["mean_wait_s"] for p in method_b],
        [p["worst_floor_mean_wait_s"] for p in method_b],
        "--s", color="#1d4ed8", linewidth=1.8, markersize=5.0, label="Method B: SCIP ε-约束",
    )
    ax.scatter([b1["mean_wait_s"]], [b1["worst_floor_mean_wait_s"]], color="#f59e0b", marker="s", s=85, zorder=5, label=f"现行 B1_ETA_I0 ({b1['mean_wait_s']:.1f}s, {b1['worst_floor_mean_wait_s']:.1f}s)")
    ax.scatter([b1_i1["mean_wait_s"]], [b1_i1["worst_floor_mean_wait_s"]], color="#ea580c", marker="D", s=65, zorder=5, label=f"B1_ETA_I1 ({b1_i1['mean_wait_s']:.1f}s, {b1_i1['worst_floor_mean_wait_s']:.1f}s)")
    ax.scatter([b3["mean_wait_s"]], [b3["worst_floor_mean_wait_s"]], color="#dc2626", marker="^", s=85, zorder=5, label=f"B3_MPC_I2 ({b3['mean_wait_s']:.1f}s, {b3['worst_floor_mean_wait_s']:.1f}s)")
    best_a = min(method_a, key=lambda p: p["worst_floor_mean_wait_s"])
    ax.annotate(
        f"最优均衡 β={best_a['beta_fairness']:g}\n({best_a['mean_wait_s']:.1f}s, 最差层 {best_a['worst_floor_mean_wait_s']:.1f}s)\nSCIP 最优率 {best_a['scip']['scip_optimal_rate']*100:.1f}%, 均耗时 {best_a['scip']['scip_mean_solve_ms']:.1f}ms",
        xy=(best_a["mean_wait_s"], best_a["worst_floor_mean_wait_s"]),
        xytext=(best_a["mean_wait_s"] + 12.0, best_a["worst_floor_mean_wait_s"] + 25.0),
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.2},
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#f0fdfa", "ec": "#0f766e", "alpha": 0.92},
    )
    ax.set_xlabel("全楼早高峰平均等待时间 (s)")
    ax.set_ylabel("最差楼层平均等待时间 (s)")
    ax.set_title("效率—最差楼层公平性权衡与 SCIP 求解遥测")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=7.8, loc="upper left")

    fig.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig)
    plt.close(fig)

def main() -> None:
    payload = run_pareto()
    b1 = payload["baselines"]["B1_ETA_I0"]
    b3 = payload["baselines"]["B3_MPC_I2"]
    print(f"现行 B1_ETA_I0 : mean={b1['mean_wait_s']:7.1f} 5F={b1['mean_wait_5f_s']:6.1f} worst={b1['worst_floor_mean_wait_s']:7.1f} byp5F={b1['full_car_bypasses_5f']:5.1f}")
    print(f"B3_MPC_I2     : mean={b3['mean_wait_s']:7.1f} 5F={b3['mean_wait_5f_s']:6.1f} worst={b3['worst_floor_mean_wait_s']:7.1f} byp5F={b3['full_car_bypasses_5f']:5.1f}")
    print("\nMethod A: β 加权扫描")
    print(f"  {'beta':>5s} | {'mean':>7s} {'p95':>7s} {'5F':>6s} {'2-6F':>7s} {'7-12F':>7s} {'worst':>7s} {'std':>6s} {'byp5F':>6s} | {'solves':>6s} {'opt%':>6s} {'ms':>7s} {'p95ms':>7s} {'gap':>7s} {'relax':>5s}")
    for p in payload["method_A_beta_sweep"]:
        s = p["scip"]
        print(
            f"  {p['beta_fairness']:>5.2f} | {p['mean_wait_s']:>7.1f} {p['p95_wait_s']:>7.1f} {p['mean_wait_5f_s']:>6.1f} "
            f"{p['mean_wait_low_mid_2_6f_s']:>7.1f} {p['mean_wait_high_7_12f_s']:>7.1f} {p['worst_floor_mean_wait_s']:>7.1f} "
            f"{p['floor_wait_std_s']:>6.1f} {p['full_car_bypasses_5f']:>6.1f} | {s['total_solves']:>6d} {s['scip_optimal_rate'] * 100:>6.1f} "
            f"{s['scip_mean_solve_ms']:>7.2f} {s['scip_p95_solve_ms']:>7.2f} {s['max_gap']:>7.4f} {s['relaxation_count']:>5d}"
        )
    print("\nMethod B: ε-约束 max_w_cap 扫描")
    print(f"  {'eps':>5s} | {'mean':>7s} {'p95':>7s} {'5F':>6s} {'2-6F':>7s} {'7-12F':>7s} {'worst':>7s} {'std':>6s} {'byp5F':>6s} | {'solves':>6s} {'opt%':>6s} {'ms':>7s} {'gap':>7s} {'relax':>5s}")
    for p in payload["method_B_eps_sweep"]:
        s = p["scip"]
        print(
            f"  {p['eps_max_w_cap_s']:>5.0f} | {p['mean_wait_s']:>7.1f} {p['p95_wait_s']:>7.1f} {p['mean_wait_5f_s']:>6.1f} "
            f"{p['mean_wait_low_mid_2_6f_s']:>7.1f} {p['mean_wait_high_7_12f_s']:>7.1f} {p['worst_floor_mean_wait_s']:>7.1f} "
            f"{p['floor_wait_std_s']:>6.1f} {p['full_car_bypasses_5f']:>6.1f} | {s['total_solves']:>6d} {s['scip_optimal_rate'] * 100:>6.1f} "
            f"{s['scip_mean_solve_ms']:>7.2f} {s['max_gap']:>7.4f} {s['relaxation_count']:>5d}"
        )
    print(f"\nwritten -> {OUT_JSON}")
    print(f"figure  -> {OUT_FIG}")


if __name__ == "__main__":
    main()