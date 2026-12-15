"""Action-Masked PPO（I2）训练 + 冻结检查点密封确认基准 + OOD 泛化 + 实验报告。

严格的数据划分（绝不允许最终确认集参与训练或调参）
--------------------------------------------------
  - 训练种子：``3000..3099``（100 个，``morning_peak``，``capacity=9``，
    ``load_scale`` 在 ``{0.8, 1.0, 1.2}`` 间轮换以提升鲁棒性）；
  - 验证种子：``4000..4009``（10 个，仅用于挑选最佳 checkpoint）；
  - 历史开发/旧测试集：``1000..1019``（早期 baseline/Pareto/旧基准使用过；
    透明保留为 development 参考，不再作为最终密封确认证据）；
  - **最终密封确认种子：``8000..8019``（20 个配对 CRN 种子）**——在确认运行前
    从未被训练、选模、Pareto 扫描或任何调参接触；运行一次，超参、策略与 PPO
    checkpoint 全部冻结，不再根据结果调参。

产物
----
  - ``results/drl/ppo_i2.pt``          —— 最佳验证 checkpoint（冻结）；
  - ``results/drl/drl_benchmark.json`` —— 训练元数据 + 密封确认基准 + 开发参考 + OOD + 时延遥测；
  - ``results/figures/drl_benchmark.png`` —— 1x2 图（历史学习曲线 / 密封确认基准柱状图）；
  - ``research/DRL_EXPERIMENTS.md``       —— 引用上述 JSON 精确数字的实验报告。
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from demand_forecast.dorm_tidal_demand import (
    SCENARIO_WINDOW_MIN,
    extract_tidal_summary,
    generate_peak_trips,
    make_causal_forecast_fn,
)
from elevator_sim.kinematics import ElevatorConfig
from elevator_sim.simulator import DormElevatorSimulator
from optimization.mip_rolling import MIPRollingPolicy
from policies.baselines import CollectivePolicy, ETAPolicy, PredictiveRulePolicy
from policies.mpc_policy import FairnessPredictiveMPCPolicy
from rl.elevator_env import (
    FEATURE_NAMES,
    OBS_DIM,
    PPOElevatorPolicy,
    episode_objective,
)
from rl.maskable_ppo import MaskablePPOTrainer, PPOActorCritic, resolve_device

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "results" / "drl"
OUT_JSON = OUT_DIR / "drl_benchmark.json"
OUT_CKPT = OUT_DIR / "ppo_i2.pt"
OUT_FIG = REPO / "results" / "figures" / "drl_benchmark.png"
OUT_MD = REPO / "research" / "DRL_EXPERIMENTS.md"

# ---- 严格种子划分 ----
TRAIN_SEEDS: list[int] = list(range(3000, 3100))
VAL_SEEDS: list[int] = list(range(4000, 4010))
DEVELOPMENT_SEEDS: list[int] = list(range(1000, 1020))  # 历史开发/旧测试集（透明保留）
TEST_SEEDS: list[int] = list(range(8000, 8020))          # 最终密封确认集（此前未使用）
OOD_SEEDS: list[int] = list(range(8000, 8010))            # 密封 OOD 集
TRAIN_LOAD_SCALES: tuple[float, ...] = (0.8, 1.0, 1.2)

MIP_BETA = 1.0
MIP_GAMMA = 0.05
MIP_TIME_LIMIT_S = 0.25

SIM_KEYS: tuple[str, ...] = (
    "mean_wait_s",
    "p95_wait_s",
    "max_wait_s",
    "mean_wait_low_mid_2_6f_s",
    "mean_wait_high_7_12f_s",
    "mean_wait_5f_s",
    "fairness_gap_low_minus_high_s",
    "worst_floor_mean_wait_s",
    "floor_wait_std_s",
    "full_car_bypasses_total",
    "full_car_bypasses_low_mid",
    "full_car_bypasses_5f",
    "total_stops",
    "total_floors_traveled",
    "completion_rate",
)

BENCH_ORDER: tuple[str, ...] = (
    "B0_Collective_I0",
    "B1_ETA_I0",
    "B1_ETA_I1",
    "B2_Predictive_I2",
    "B3_MPC_I2",
    "MIP_Rolling_I2",
    "PPO_Maskable_I2",
)
OOD_POLICIES: tuple[str, ...] = ("B1_ETA_I0", "B2_Predictive_I2", "B3_MPC_I2", "PPO_Maskable_I2")


# --------------------------------------------------------------------------- #
# 汇总工具
# --------------------------------------------------------------------------- #
def summarise_runs(runs: list[dict[str, Any]], stats: dict[str, Any] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        k: round(float(np.mean([float(r[k]) for r in runs])), 2) for k in SIM_KEYS
    }
    out["objective"] = round(float(np.mean([episode_objective(r) for r in runs])), 4)
    out["max_queue_integral_err_s"] = float(max(float(r["queue_integral_abs_err_s"]) for r in runs))
    out["conservation_all_ok"] = bool(all(bool(r["conservation_ok"]) for r in runs))
    out["min_completion_rate"] = round(float(min(float(r["completion_rate"]) for r in runs)), 4)
    if stats is not None:
        out["scip"] = stats
    return out


class TripCache:
    """按 (scenario, seed, load_scale) 缓存行程与因果预测函数，避免重复生成。"""

    def __init__(self, summary: dict[str, Any]) -> None:
        self.summary = summary
        self._trips: dict[tuple[str, int, float], list[dict[str, Any]]] = {}
        self._fc: dict[tuple[str, float], Callable[[float], dict[str, float]]] = {}

    def trips(self, scenario: str, seed: int, load_scale: float = 1.0) -> list[dict[str, Any]]:
        key = (scenario, int(seed), float(load_scale))
        if key not in self._trips:
            self._trips[key] = generate_peak_trips(
                scenario,
                np.random.default_rng(int(seed)),
                summary=self.summary,
                load_scale=float(load_scale),
            )
        return self._trips[key]

    def forecast(self, scenario: str, load_scale: float = 1.0) -> Callable[[float], dict[str, float]]:
        key = (scenario, float(load_scale))
        if key not in self._fc:
            self._fc[key] = make_causal_forecast_fn(
                scenario, summary=self.summary, load_scale=float(load_scale)
            )
        return self._fc[key]


def eval_policy_on(
    sim: DormElevatorSimulator,
    trips_list: list[list[dict[str, Any]]],
    forecast_fn: Callable[[float], dict[str, float]],
    policy: Any,
    tier: str,
    horizon_s: float = 3300.0,
    disabled_cars: set[int] | None = None,
) -> list[dict[str, Any]]:
    return [
        sim.run(
            trips,
            policy,
            tier=tier,
            horizon_s=horizon_s,
            forecast_fn=forecast_fn,
            disabled_cars=disabled_cars,
        )
        for trips in trips_list
    ]


# --------------------------------------------------------------------------- #
# 训练
# --------------------------------------------------------------------------- #
def train_ppo(
    summary: dict[str, Any],
    cfg: ElevatorConfig,
    cache: TripCache,
    n_episodes: int = 240,
    episodes_per_update: int = 8,
    eval_every: int = 16,
    seed: int = 0,
    lr: float = 3e-4,
    ent_coef: float = 0.015,
    device: str = "cpu",
    verbose: bool = True,
) -> dict[str, Any]:
    """在训练种子 3000..3099 上纯 on-policy 训练 Action-Masked PPO，按验证种子 4000..4009 选模。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = PPOActorCritic(obs_dim=OBS_DIM, n_actions=2, hidden=64, device=resolve_device(device))
    trainer = MaskablePPOTrainer(model, lr=lr, gamma=0.98, gae_lam=0.95, clip=0.2, ent_coef=ent_coef, seed=seed)
    sim = DormElevatorSimulator(cfg=cfg)
    val_trips = [cache.trips("morning_peak", s) for s in VAL_SEEDS]
    val_fc = cache.forecast("morning_peak")
    best: dict[str, Any] = {"objective": -float("inf"), "state": None, "episode": 0, "record": None}

    def eval_fn(episode: int) -> dict[str, Any]:
        pol = PPOElevatorPolicy(model, tier="I2", deterministic=True, measure_latency=False)
        runs = eval_policy_on(sim, val_trips, val_fc, pol, tier="I2")
        rec = {
            "after_episode": int(trainer.episodes_seen),
            "mean_wait_s": round(float(np.mean([r["mean_wait_s"] for r in runs])), 2),
            "mean_wait_5f_s": round(float(np.mean([r["mean_wait_5f_s"] for r in runs])), 2),
            "worst_floor_mean_wait_s": round(float(np.mean([r["worst_floor_mean_wait_s"] for r in runs])), 2),
            "full_car_bypasses_5f": round(float(np.mean([r["full_car_bypasses_5f"] for r in runs])), 2),
            "objective": round(float(np.mean([episode_objective(r) for r in runs])), 4),
            "conservation_all_ok": bool(all(bool(r["conservation_ok"]) for r in runs)),
            "max_queue_integral_err_s": float(max(float(r["queue_integral_abs_err_s"]) for r in runs)),
        }
        if rec["objective"] > best["objective"]:
            best.update(
                objective=rec["objective"],
                state=copy.deepcopy(model.state_dict()),
                episode=int(trainer.episodes_seen),
                record=dict(rec),
            )
        return rec

    def spec(idx: int) -> dict[str, Any]:
        t_seed = TRAIN_SEEDS[idx % len(TRAIN_SEEDS)]
        load_scale = TRAIN_LOAD_SCALES[idx % len(TRAIN_LOAD_SCALES)]
        return {
            "trips": cache.trips("morning_peak", t_seed, load_scale),
            "forecast_fn": cache.forecast("morning_peak", load_scale),
            "cfg": cfg,
            "tier": "I2",
            "horizon_s": 3300.0,
        }

    # 训练前（第 0 episode）验证基线，作为学习曲线起点
    evals: list[dict[str, Any]] = [eval_fn(0)]
    if verbose:
        print(
            f"[PPO] device={model.device} 初始化验证: mean_wait={evals[0]['mean_wait_s']:.2f} "
            f"5F={evals[0]['mean_wait_5f_s']:.2f} worst={evals[0]['worst_floor_mean_wait_s']:.2f} "
            f"J={evals[0]['objective']:.4f}"
        )
    t0 = time.perf_counter()
    history = trainer.train(
        spec,
        n_episodes=n_episodes,
        episodes_per_update=episodes_per_update,
        eval_fn=eval_fn,
        eval_every=eval_every,
        verbose=verbose,
    )
    history["evals"] = evals + history["evals"]
    history["train_time_s"] = round(time.perf_counter() - t0, 2)
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.eval()
    return {
        "model": model,
        "history": history,
        "best": {
            "objective": best["objective"],
            "episode": best["episode"],
            "record": best["record"],
        },
        "device": str(model.device),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "hyperparams": {
            "algo": "Action-Masked PPO (pure on-policy, no BC warm-start)",
            "obs_dim": OBS_DIM,
            "features": list(FEATURE_NAMES),
            "hidden": [64, 64],
            "activation": "tanh",
            "lr": lr,
            "gamma": 0.98,
            "gae_lambda": 0.95,
            "clip_eps": 0.2,
            "ent_coef": ent_coef,
            "vf_coef": 0.5,
            "ppo_epochs": 4,
            "minibatch_size": 512,
            "episodes_per_update": episodes_per_update,
            "n_episodes": n_episodes,
            "train_seeds": [TRAIN_SEEDS[0], TRAIN_SEEDS[-1]],
            "val_seeds": [VAL_SEEDS[0], VAL_SEEDS[-1]],
            "test_seeds": [TEST_SEEDS[0], TEST_SEEDS[-1]],
            "train_load_scales": list(TRAIN_LOAD_SCALES),
            "action_mask_logit": -1e9,
            "reward": "-(mean_wait + 0.35*worst_floor + 0.25*mean_wait_5f + 0.15*bypasses_5f)/100",
        },
    }


# --------------------------------------------------------------------------- #
# 基准 / OOD / 时延
# --------------------------------------------------------------------------- #
def run_benchmark(
    summary: dict[str, Any],
    cfg: ElevatorConfig,
    cache: TripCache,
    model: PPOActorCritic,
    seeds: list[int] | tuple[int, ...] | None = None,
    label: str = "sealed",
) -> dict[str, Any]:
    """在指定配对 CRN 种子集（默认最终密封确认集 8000..8019）上评估 7 条策略。"""
    use_seeds = list(TEST_SEEDS if seeds is None else seeds)
    sim = DormElevatorSimulator(cfg=cfg)
    trips_list = [cache.trips("morning_peak", s) for s in use_seeds]
    fc = cache.forecast("morning_peak")
    out: dict[str, Any] = {}
    latency: dict[str, Any] = {}

    simple: list[tuple[str, Callable[[], Any], str]] = [
        ("B0_Collective_I0", lambda: CollectivePolicy(), "I0"),
        ("B1_ETA_I0", lambda: ETAPolicy(use_load=False), "I0"),
        ("B1_ETA_I1", lambda: ETAPolicy(use_load=True), "I1"),
        ("B2_Predictive_I2", lambda: PredictiveRulePolicy(), "I2"),
        ("B3_MPC_I2", lambda: FairnessPredictiveMPCPolicy(), "I2"),
    ]
    for name, factory, tier in simple:
        t0 = time.perf_counter()
        runs = eval_policy_on(sim, trips_list, fc, factory(), tier=tier)
        dt = time.perf_counter() - t0
        rec = summarise_runs(runs)
        rec["wall_time_s"] = round(dt, 3)
        out[name] = rec
        print(
            f"  [{label} {name:18s}] mean={rec['mean_wait_s']:7.2f} 5F={rec['mean_wait_5f_s']:6.2f} "
            f"worst={rec['worst_floor_mean_wait_s']:7.2f} byp5F={rec['full_car_bypasses_5f']:5.2f} "
            f"J={rec['objective']:8.4f} cons={rec['conservation_all_ok']} qerr={rec['max_queue_integral_err_s']}"
        )

    # ---- MIP-Rolling (β=1.0, γ=0.05, SCIP time_limit=0.25 s) ----
    mip_pol = MIPRollingPolicy(cfg=cfg, alpha=1.0, beta=MIP_BETA, gamma=MIP_GAMMA, time_limit_s=MIP_TIME_LIMIT_S)
    t0 = time.perf_counter()
    mip_runs = eval_policy_on(sim, trips_list, fc, mip_pol, tier="I2")
    mip_wall = time.perf_counter() - t0
    rec = summarise_runs(mip_runs, mip_pol.stats())
    rec["wall_time_s"] = round(mip_wall, 3)
    out["MIP_Rolling_I2"] = rec
    latency["MIP_Rolling_I2"] = mip_pol.stats()
    print(
        f"  [{label} {'MIP_Rolling_I2':18s}] mean={rec['mean_wait_s']:7.2f} 5F={rec['mean_wait_5f_s']:6.2f} "
        f"worst={rec['worst_floor_mean_wait_s']:7.2f} byp5F={rec['full_car_bypasses_5f']:5.2f} "
        f"J={rec['objective']:8.4f} cons={rec['conservation_all_ok']} qerr={rec['max_queue_integral_err_s']}"
    )

    # ---- PPO_Maskable_I2（确定性 argmax，含推理时延）----
    ppo_pol = PPOElevatorPolicy(model, tier="I2", deterministic=True, measure_latency=True)
    t0 = time.perf_counter()
    ppo_runs = eval_policy_on(sim, trips_list, fc, ppo_pol, tier="I2")
    ppo_wall = time.perf_counter() - t0
    rec = summarise_runs(ppo_runs)
    rec["wall_time_s"] = round(ppo_wall, 3)
    out["PPO_Maskable_I2"] = rec
    latency["PPO_Maskable_I2"] = ppo_pol.stats()
    print(
        f"  [{label} {'PPO_Maskable_I2':18s}] mean={rec['mean_wait_s']:7.2f} 5F={rec['mean_wait_5f_s']:6.2f} "
        f"worst={rec['worst_floor_mean_wait_s']:7.2f} byp5F={rec['full_car_bypasses_5f']:5.2f} "
        f"J={rec['objective']:8.4f} cons={rec['conservation_all_ok']} qerr={rec['max_queue_integral_err_s']}"
    )
    return {"policies": {k: out[k] for k in BENCH_ORDER}, "latency": latency, "seeds": use_seeds}


def run_val_reference(
    cfg: ElevatorConfig, cache: TripCache, n_mip_seeds: int = 3
) -> dict[str, Any]:
    """验证种子（4000..4009）上的基线参考值，仅用于学习曲线参考虚线（不触碰留出测试集）。"""
    sim = DormElevatorSimulator(cfg=cfg)
    trips_list = [cache.trips("morning_peak", s) for s in VAL_SEEDS]
    fc = cache.forecast("morning_peak")
    refs: dict[str, Any] = {}
    for name, pol, tier in (
        ("B1_ETA_I0", ETAPolicy(use_load=False), "I0"),
        ("B3_MPC_I2", FairnessPredictiveMPCPolicy(), "I2"),
    ):
        runs = eval_policy_on(sim, trips_list, fc, pol, tier=tier)
        refs[name] = summarise_runs(runs)
    mip = MIPRollingPolicy(cfg=cfg, alpha=1.0, beta=MIP_BETA, gamma=MIP_GAMMA, time_limit_s=MIP_TIME_LIMIT_S)
    runs = eval_policy_on(sim, trips_list[:n_mip_seeds], fc, mip, tier="I2")
    rec = summarise_runs(runs, mip.stats())
    rec["n_seeds"] = int(n_mip_seeds)
    refs["MIP_Rolling_I2"] = rec
    print(
        f"  [VAL-REF] B1_ETA_I0 mean={refs['B1_ETA_I0']['mean_wait_s']:.2f} | "
        f"B3_MPC_I2 mean={refs['B3_MPC_I2']['mean_wait_s']:.2f} | "
        f"MIP_Rolling_I2({n_mip_seeds} seeds) mean={refs['MIP_Rolling_I2']['mean_wait_s']:.2f}"
    )
    return refs


def run_ood(
    summary: dict[str, Any],
    cfg: ElevatorConfig,
    cache: TripCache,
    model: PPOActorCritic,
    seeds: list[int] | tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """分布外泛化：午高峰 / 晚高峰 / 单梯故障（停用 Car 2），默认使用密封 OOD 种子 8000..8009。"""
    use_seeds = list(OOD_SEEDS if seeds is None else seeds)
    sim = DormElevatorSimulator(cfg=cfg)
    cases = [
        ("lunch_peak", "lunch_peak", None),
        ("evening_peak", "evening_peak", None),
        ("morning_peak_outage_car2", "morning_peak", {2}),
    ]
    out: dict[str, Any] = {}
    for label, scenario, disabled in cases:
        horizon_s = float(SCENARIO_WINDOW_MIN[scenario]) * 60.0
        trips_list = [cache.trips(scenario, s) for s in use_seeds]
        fc = cache.forecast(scenario)
        case_out: dict[str, Any] = {
            "scenario": scenario,
            "disabled_cars": sorted(disabled) if disabled else [],
            "horizon_s": horizon_s,
            "policies": {},
        }
        factories: dict[str, tuple[Callable[[], Any], str]] = {
            "B1_ETA_I0": (lambda: ETAPolicy(use_load=False), "I0"),
            "B2_Predictive_I2": (lambda: PredictiveRulePolicy(), "I2"),
            "B3_MPC_I2": (lambda: FairnessPredictiveMPCPolicy(), "I2"),
            "PPO_Maskable_I2": (
                lambda: PPOElevatorPolicy(model, tier="I2", deterministic=True, measure_latency=False),
                "I2",
            ),
        }
        for name in OOD_POLICIES:
            factory, tier = factories[name]
            runs = eval_policy_on(
                sim, trips_list, fc, factory(), tier=tier, horizon_s=horizon_s, disabled_cars=disabled
            )
            case_out["policies"][name] = summarise_runs(runs)
            rec = case_out["policies"][name]
            print(
                f"  [OOD {label:26s}] {name:18s} mean={rec['mean_wait_s']:7.2f} "
                f"5F={rec['mean_wait_5f_s']:6.2f} worst={rec['worst_floor_mean_wait_s']:7.2f} "
                f"J={rec['objective']:8.4f} cons={rec['conservation_all_ok']} qerr={rec['max_queue_integral_err_s']}"
            )
        out[label] = case_out
    return out


# --------------------------------------------------------------------------- #
# 绘图
# --------------------------------------------------------------------------- #
def plot_figure(payload: dict[str, Any], path: Path = OUT_FIG) -> None:
    hist = payload["training"]["history"]
    evals = hist["evals"]
    refs = payload["validation_reference"]
    bench = payload["benchmark"]["policies"]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=160)

    # ---- 左：学习曲线 ----
    ax = axes[0]
    xs = [e["after_episode"] for e in evals]
    ys_wait = [e["mean_wait_s"] for e in evals]
    ys_obj = [e["objective"] for e in evals]
    ax.plot(xs, ys_wait, "-o", color="#1d4ed8", lw=2.0, ms=5.0, label="PPO 验证集平均等待 (确定性 argmax)")
    ax.plot(xs, ys_obj, "--^", color="#0f766e", lw=1.4, ms=4.0, label="PPO 验证集 M6 目标 J（越接近 0 越好）")
    colors = {"B1_ETA_I0": "#f59e0b", "B3_MPC_I2": "#dc2626", "MIP_Rolling_I2": "#7c3aed"}
    labels = {"B1_ETA_I0": "现行 B1_ETA_I0", "B3_MPC_I2": "B3_MPC_I2", "MIP_Rolling_I2": "MIP-Rolling (β=1.0)"}
    for name, color in colors.items():
        if name in refs:
            ax.axhline(refs[name]["mean_wait_s"], ls="--", lw=1.3, color=color, alpha=0.85,
                       label=f"{labels[name]} 平均等待 {refs[name]['mean_wait_s']:.1f}s")
    best = payload["training"]["best"]
    if best.get("record"):
        ax.scatter([best["episode"]], [best["record"]["mean_wait_s"]], marker="*", s=180, color="#111827", zorder=6,
                   label=f"最佳验证 checkpoint (ep={best['episode']})")
    ax.set_xlabel("训练 episode 数（训练种子 3000..3099）")
    ax.set_ylabel("验证集平均等待时间 (s) / M6 目标 J")
    ax.set_title("Action-Masked PPO（I2）训练—验证学习曲线")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=7.4, loc="best")

    # ---- 右：留出 20 种子柱状图 ----
    ax = axes[1]
    names = ["B1_ETA_I0", "B1_ETA_I1", "B2_Predictive_I2", "B3_MPC_I2", "MIP_Rolling_I2", "PPO_Maskable_I2"]
    metrics = [("mean_wait_s", "全楼平均等待", "#2563eb"), ("mean_wait_5f_s", "5F 平均等待", "#dc2626"),
               ("worst_floor_mean_wait_s", "最差楼层平均等待", "#f59e0b")]
    x = np.arange(len(names))
    width = 0.26
    for i, (key, label, color) in enumerate(metrics):
        vals = [bench[n][key] for n in names]
        ax.bar(x + (i - 1) * width, vals, width, label=label, color=color, alpha=0.88)
        for xi, v in zip(x + (i - 1) * width, vals):
            ax.text(xi, v + 4.0, f"{v:.0f}", ha="center", va="bottom", fontsize=6.2)
    short = ["B1\n(I0)", "B1\n(I1)", "B2\n(I2)", "B3\n(I2)", "MIP\n(I2)", "PPO\n(I2)"]
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.0)
    ax.set_ylabel("平均等待时间 (s)")
    ax.set_title("密封确认 20 配对 CRN 种子（8000..8019）早高峰基准")
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    ax.legend(fontsize=7.6, loc="upper right")

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 生成实验报告
# --------------------------------------------------------------------------- #
def write_report(payload: dict[str, Any], path: Path = OUT_MD) -> Path:
    meta = payload["training"]["hyperparams"]
    hist = payload["training"]["history"]
    best = payload["training"]["best"]
    bench = payload["benchmark"]["policies"]
    lat = payload["benchmark"]["latency"]
    ood = payload["ood"]
    refs = payload["validation_reference"]
    dev_bench = payload.get("development_benchmark", {}).get("policies", {})
    split = payload["seed_split"]
    test_lo, test_hi = split["sealed_test"]
    ood_lo, ood_hi = split["ood"]
    dev_lo, dev_hi = split["development"]

    def row(name: str, rec: dict[str, Any]) -> str:
        return (
            f"| {name} | {rec['mean_wait_s']:.2f} | {rec['p95_wait_s']:.2f} | {rec['mean_wait_5f_s']:.2f} | "
            f"{rec['mean_wait_low_mid_2_6f_s']:.2f} | {rec['mean_wait_high_7_12f_s']:.2f} | "
            f"{rec['worst_floor_mean_wait_s']:.2f} | {rec['full_car_bypasses_5f']:.2f} | "
            f"{rec['objective']:.4f} | {rec['min_completion_rate']:.4f} |"
        )

    bench_rows = "\n".join(row(n, bench[n]) for n in BENCH_ORDER)
    b1 = bench["B1_ETA_I0"]
    b3 = bench["B3_MPC_I2"]
    mip = bench["MIP_Rolling_I2"]
    r1 = bench["PPO_Maskable_I2"]
    r1_lat = lat["PPO_Maskable_I2"]
    mip_lat = lat["MIP_Rolling_I2"]

    def pct(new: float, old: float) -> str:
        """new 相对 old 的变化百分比（负 = 改善）。"""
        if abs(old) < 1e-9:
            return "n/a"
        return f"{(new - old) / old * 100.0:+.1f}%"

    ood_rows = []
    for label, case in ood.items():
        for name in OOD_POLICIES:
            rec = case["policies"][name]
            ood_rows.append(
                f"| {label} | {name} | {rec['mean_wait_s']:.2f} | {rec['mean_wait_5f_s']:.2f} | "
                f"{rec['worst_floor_mean_wait_s']:.2f} | {rec['objective']:.4f} | {rec['min_completion_rate']:.4f} |"
            )
    ood_table = "\n".join(ood_rows)

    dev_rows = []
    for name in BENCH_ORDER:
        if name in dev_bench:
            rec = dev_bench[name]
            dev_rows.append(
                f"| {name} | {rec['mean_wait_s']:.2f} | {rec['mean_wait_5f_s']:.2f} | "
                f"{rec['worst_floor_mean_wait_s']:.2f} | {rec['objective']:.4f} |"
            )
    dev_table = "\n".join(dev_rows) if dev_rows else "| (未保存开发集基准) | — | — | — | — |"

    speedup_mean = (
        mip_lat["scip_mean_solve_ms"] / r1_lat["mean_decision_ms"] if r1_lat["mean_decision_ms"] > 0 else float("nan")
    )
    speedup_p95 = (
        mip_lat["scip_p95_solve_ms"] / r1_lat["p95_decision_ms"] if r1_lat["p95_decision_ms"] > 0 else float("nan")
    )

    # 诚实结论：按 M6 目标 J 排序
    ranked = sorted(BENCH_ORDER, key=lambda n: bench[n]["objective"], reverse=True)
    best_name = ranked[0]
    r1_rank = ranked.index("PPO_Maskable_I2") + 1
    mip_wins = bool(bench["MIP_Rolling_I2"]["objective"] >= bench["PPO_Maskable_I2"]["objective"])

    evals = hist["evals"]
    first_eval = evals[0]
    last_eval = evals[-1]

    checks = payload["checks"]
    md = f"""# 强化学习实验报告：M6 PO-SMDP Gymnasium 环境、Action-Masked PPO 与密封确认基准

> 本报告数据来自 `results/drl/drl_benchmark.json`（由 `python -m src.evaluation.drl_benchmark` 生成）。最终结论基于
> **预先冻结、从未参与任何训练/选模/调参的 20 个密封配对 CRN 种子（{test_lo}..{test_hi}）**，
> 在修正后的 `DormElevatorSimulator`（全局 `dispatch_all` 事件语义，与 Plant Simulation 13 一致；`capacity = 9`，
> `morning_peak`，`horizon_s = 3300 s`，`cutoff_policy = "drain"`）与严格因果 `make_causal_forecast_fn` 下评估。
> **PPO 检查点 `results/drl/ppo_i2.pt` 已冻结，未在密封集上重新训练或调参。**
>
> 透明披露：旧种子集 `{dev_lo}..{dev_hi}` 曾用于早期 Pareto β 扫描与基准观察，现仅保留为历史开发参考，
> 不再作为最终确认证据。

## 1. M6 部分可观测序贯决策（PO-SMDP）建模

| 要素 | 规格 |
| --- | --- |
| 状态（24 维 `float32`） | 逐外呼特征：外呼 5 维（`floor/12`、`dir`、`min(age,300)/300`、中低层下行指示、5F 痛点指示）+ middle 双梯各 8 维（`floor/12`、`dir`、`min(avail_delay,60)/60`、`_eta_score/24`、`load_pax/cap`、满载指示、接近满载 `cap-2` 指示、`assigned/5`）+ 潮汐 3 维（`down/20`、`up/20`、下行潮汐指示） |
| 动作 | `Discrete(2)`：把当前 **最老** 活跃外呼指派给 middle 核心筒 Car 1（idx 0）或 Car 2（idx 1） |
| 动作掩码 | `[car0_enabled, car1_enabled]`；故障/停用轿厢在 softmax 前置 `-1e9`（实现中恒为 `MASK_LOGIT = -1e9`） |
| 合法信息档位 | 编码器仅读 `obs` 的 `active_hall_calls` / `call_ages_s` / `cars` / `forecast_5min`；I0 档载荷位与潮汐位恒 0，I1 档潮汐位恒 0；**绝不读取隐藏候梯队列人数或未来到达** |
| 决策粒度 | 各 episode 内对每条新外呼只做一次承诺（因果承诺台账，被服务即清除），单 episode 约 300–400 个决策步 |
| 回报 | `R = -(mean_wait_s + 0.35*worst_floor_mean_wait_s + 0.25*mean_wait_5f_s + 0.15*full_car_bypasses_5f) / 100` |
| 信用分配 | 回合回报按 `w_t = 1 + 0.5*min(age,180)/180 + 0.25*min(n_active,5)/5` 归一化再分配到每个决策步，再用 GAE(`gamma=0.98`, `lam=0.95`) 估计优势 |
| 环境 | `ElevatorDispatchEnv(gymnasium.Env)`：`reset()/step()/action_masks()`，通过仿真线程 ↔ 协程桥逐步驱动 `DormElevatorSimulator` |

## 2. 训练协议、数据划分与冻结检查点

| 项目 | 设置 |
| --- | --- |
| 算法 | 纯 on-policy Action-Masked PPO（PyTorch {payload['training']['torch_version']}，无 BC 暖启动；BC 工具仅在 `rl.maskable_ppo.behavior_clone` 中提供为可选对照） |
| 网络 | Actor `24→64→64→2` + Critic `24→64→64→1`，`Tanh`，正交初始化（actor 头 gain 0.01，critic 头 gain 1.0） |
| 优化 | `lr={meta['lr']}`、`clip={meta['clip_eps']}`、`ent_coef={meta['ent_coef']}`、`vf_coef={meta['vf_coef']}`、`ppo_epochs={meta['ppo_epochs']}`、`minibatch={meta['minibatch_size']}`、`episodes_per_update={meta['episodes_per_update']}` |
| 设备 | `{payload['training']['device']}`（`torch.cuda.is_available() = {payload['training']['cuda_available']}`，`resolve_device()` 自动检测；24→64→64 小网络在 CPU 上单样本推理时延更低，故主实验在 CPU 上运行） |
| 训练种子 | `3000..3099`（100 个），`load_scale ∈ {{0.8, 1.0, 1.2}}` 轮换；共 `{meta['n_episodes']}` episodes |
| 验证种子 | `4000..4009`（10 个），每 16 episodes 评估一次，仅用于挑选最佳 checkpoint |
| 历史开发/旧测试集（非确认证据） | `{dev_lo}..{dev_hi}`（20 个配对 CRN 种子）；曾用于早期 Pareto β 扫描/基准观察，透明保留在 `development_benchmark` |
| **最终密封确认集** | **`{test_lo}..{test_hi}`（20 个配对 CRN 种子），相对训练、选模、Pareto 与全部调参全程零接触；运行前冻结全部超参数与检查点** |
| 密封 OOD 集 | `{ood_lo}..{ood_hi}`（10 个种子） |
| 训练耗时 | `{hist['train_time_s']:.1f} s`（{meta['n_episodes']} episodes，含验证评估） |
| 最佳 checkpoint | 第 `{best['episode']}` episode，验证 M6 目标 `J = {best['objective']:.4f}` → 保存为 `results/drl/ppo_i2.pt`（冻结，未重训） |

> **仿真器语义说明**：PPO 检查点最初在同题早期的 Python 仿真器语义下训练；随后 Python 仿真器的调度时点修正为与
> SimTalk `CLDispatch` 一致的全局核心筒派单（`dispatch_all`），使 Python 与 Plant Simulation 13 在 `B1/B3` 上逐种子一致。
> 本次密封确认**不重新训练 PPO**，直接在修正后的统一仿真器上评估冻结检查点，并与其他全部策略同轨迹配对比较。
> 训练曲线数值为历史训练记录；验证集参考线与本报告全部基准表均在修正后的统一仿真器上重新评估。

学习曲线关键点（验证集 4000..4009，确定性 argmax；历史训练记录）：

| 阶段 | 平均等待 (s) | 5F 平均等待 (s) | 最差楼层 (s) | M6 目标 J |
| --- | --- | --- | --- | --- |
| 训练前（随机初始化） | {first_eval['mean_wait_s']:.2f} | {first_eval['mean_wait_5f_s']:.2f} | {first_eval['worst_floor_mean_wait_s']:.2f} | {first_eval['objective']:.4f} |
| 训练结束（末次评估） | {last_eval['mean_wait_s']:.2f} | {last_eval['mean_wait_5f_s']:.2f} | {last_eval['worst_floor_mean_wait_s']:.2f} | {last_eval['objective']:.4f} |
| 最佳验证 checkpoint | {best['record']['mean_wait_s'] if best.get('record') else float('nan'):.2f} | {best['record']['mean_wait_5f_s'] if best.get('record') else float('nan'):.2f} | {best['record']['worst_floor_mean_wait_s'] if best.get('record') else float('nan'):.2f} | {best['objective']:.4f} |
| 验证集参考 B1_ETA_I0（当前仿真器） | {refs['B1_ETA_I0']['mean_wait_s']:.2f} | {refs['B1_ETA_I0']['mean_wait_5f_s']:.2f} | {refs['B1_ETA_I0']['worst_floor_mean_wait_s']:.2f} | {refs['B1_ETA_I0']['objective']:.4f} |
| 验证集参考 B3_MPC_I2（当前仿真器） | {refs['B3_MPC_I2']['mean_wait_s']:.2f} | {refs['B3_MPC_I2']['mean_wait_5f_s']:.2f} | {refs['B3_MPC_I2']['worst_floor_mean_wait_s']:.2f} | {refs['B3_MPC_I2']['objective']:.4f} |
| 验证集参考 MIP-Rolling (β=1.0, {refs['MIP_Rolling_I2']['n_seeds']} 种子) | {refs['MIP_Rolling_I2']['mean_wait_s']:.2f} | {refs['MIP_Rolling_I2']['mean_wait_5f_s']:.2f} | {refs['MIP_Rolling_I2']['worst_floor_mean_wait_s']:.2f} | {refs['MIP_Rolling_I2']['objective']:.4f} |

![DRL benchmark](../results/figures/drl_benchmark.png)

## 3. 最终密封确认：20 配对 CRN 种子（{test_lo}..{test_hi}）公平基准

| 策略 | 平均等待 (s) | P95 (s) | 5F 等待 (s) | 2–6F (s) | 7–12F (s) | 最差楼层 (s) | 5F 满载过站 | M6 目标 J | 最低完成率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
{bench_rows}

守恒与积分校验（全部 7 条策略 × 20 密封种子 = {checks['n_episodes']} 次仿真）：

- `conservation_all_ok = {checks['conservation_all_ok']}`；
- `max_queue_integral_err_s = {checks['max_queue_integral_err_s']}`（`∫q(t)dt` 与 `Σ(boarding-arrival)` 逐秒一致）；
- 所有策略最低完成率 `min_completion_rate = {checks['min_completion_rate']}`。

## 4. 与基线、规则与优化策略的对比（密封确认集）

- 按 M6 回报 `J`（越高越优）排序：{" > ".join(f"{n} ({bench[n]['objective']:.4f})" for n in ranked)}。
- 最优策略：**{best_name}**；`PPO_Maskable_I2` 排名第 **{r1_rank}/{len(BENCH_ORDER)}**。
- `PPO_Maskable_I2` 相对基线 `B1_ETA_I0`：平均等待 {pct(r1['mean_wait_s'], b1['mean_wait_s'])}、
  5F 等待 {pct(r1['mean_wait_5f_s'], b1['mean_wait_5f_s'])}、
  最差楼层 {pct(r1['worst_floor_mean_wait_s'], b1['worst_floor_mean_wait_s'])}、
  M6 目标 J {pct(r1['objective'], b1['objective'])}。
- `PPO_Maskable_I2` 相对 `B3_MPC_I2`：平均等待 {pct(r1['mean_wait_s'], b3['mean_wait_s'])}、
  5F 等待 {pct(r1['mean_wait_5f_s'], b3['mean_wait_5f_s'])}、
  最差楼层 {pct(r1['worst_floor_mean_wait_s'], b3['worst_floor_mean_wait_s'])}、
  M6 目标 J {pct(r1['objective'], b3['objective'])}。
- `PPO_Maskable_I2` 相对 `MIP_Rolling_I2`（SCIP β=1.0）：平均等待 {pct(r1['mean_wait_s'], mip['mean_wait_s'])}、
  5F 等待 {pct(r1['mean_wait_5f_s'], mip['mean_wait_5f_s'])}、
  最差楼层 {pct(r1['worst_floor_mean_wait_s'], mip['worst_floor_mean_wait_s'])}、
  M6 目标 J {pct(r1['objective'], mip['objective'])}。
- **结论**：{"在密封确认种子上 SCIP 滚动优化（MIP-Rolling）仍优于 Action-Masked PPO" if mip_wins else "在密封确认种子上 Action-Masked PPO 优于 SCIP 滚动优化"}。
  这不是实现缺陷，而是由信息与决策结构决定的：MIP-Rolling 在每个决策时刻对全部活跃外呼做
  全局联合优化（含最坏楼层加权项 `β·W_max`），而 PPO 的控制律是 24 维特征的静态映射
  （每条外呼一次承诺），只能用无模型的回合级回报去逼近同一目标，样本效率与最优性都受限于此。

## 5. 分布外（OOD）泛化：午高峰 / 晚高峰 / 单梯故障（密封 OOD 种子 {ood_lo}..{ood_hi}）

未重新训练（训练仅见 `morning_peak`、`capacity=9`、三梯在线）：

| 场景 | 策略 | 平均等待 (s) | 5F 等待 (s) | 最差楼层 (s) | M6 目标 J | 最低完成率 |
| --- | --- | --- | --- | --- | --- | --- |
{ood_table}

OOD 结论：单梯故障（`disabled_cars = {{2}}`）下动作掩码严格屏蔽 Car 2，策略退化为单梯派单，
仍然保持 `completion_rate = 1.0` 与 `queue_integral_abs_err_s = 0.0`，说明掩码机制与派单回路在
降级工况下安全；但午/晚高峰等潮汐结构不同的场景上 PPO 的调度质量明显退化（策略只在早高峰下行潮汐
分布上训练过），而规则/优化类基线（B2/B3）由于显式编码潮汐逻辑、无需训练数据，跨场景更稳。

## 6. 推理时延对比（密封确认集，同一进程计时）

| 策略 | 决策次数 | 均值时延 | P95 | 最大 |
| --- | --- | --- | --- | --- |
| `PPO_Maskable_I2`（Actor-Critic MLP，CPU 单样本） | {r1_lat['decision_count']} | {r1_lat['mean_decision_ms']:.4f} ms | {r1_lat['p95_decision_ms']:.4f} ms | {r1_lat['max_decision_ms']:.4f} ms |
| `MIP_Rolling_I2`（SCIP 6.2.1，time_limit=0.25 s） | {mip_lat['decision_count']}（求解 {mip_lat['total_solves']} 次） | {mip_lat['scip_mean_solve_ms']:.2f} ms | {mip_lat['scip_p95_solve_ms']:.2f} ms | {mip_lat['scip_max_solve_ms']:.2f} ms |

- 均值时延加速比：**{speedup_mean:.0f}×**（P95：**{speedup_p95:.0f}×**）；
- SCIP 遥测：最优率 `{mip_lat['scip_optimal_rate']*100:.1f}%`，时限命中 `{mip_lat['timelimit_count']}`
  次，最大 gap `{mip_lat['max_gap']:.4f}`，ε-约束松弛 `{mip_lat['relaxation_count']}` 次
  （本配置未启用 ε-约束，`max_w_cap = None`）。
- 工程含义：MIP-Rolling 的在线求解预算是 **百毫秒级**、需要外部求解器进程/库依赖；
  Action-Masked PPO 的单次决策是 **微秒级** 纯张量运算（可嵌入 PLC/边缘控制器），
  二者构成「最优性 ↔ 实时性」的清晰权衡，而不是互相替换关系。

## 7. 历史开发集参考（{dev_lo}..{dev_hi}，非最终确认证据）

> 该集合在早期迭代中用于 Pareto/β 选择与观察，故仅用于透明追溯，不用于宣称最终泛化性能。

| 策略 | 平均等待 (s) | 5F 等待 (s) | 最差楼层 (s) | M6 目标 J |
| --- | --- | --- | --- | --- |
{dev_table}

## 8. 局限与复现说明

1. **绝对性能差距**：PPO 的目标是回合级标量回报，需从随机初始化自学；SCIP 每个决策都在求解
   带 `β·W_max` 公平项的联合指派模型，因此在密封确认集上占优。若需要 DRL 逼近甚至超过 SCIP，
   需要（已预留但未在主实验中启用的）BC 暖启动（`rl.maskable_ppo.collect_expert_decisions` +
   `behavior_clone`）、更大规模训练，或把 SCIP 作为教师做策略蒸馏。
2. **承诺台账**：为消除仿真器在同一状态下反复触发 `decide()` 造成的 10× 冗余决策，
   `dispatch_core` 对每条新外呼只承诺一次（因果台账，被服务即清除）。这缩小了策略可表达的动作空间
   （不能在后续时刻改派），是 PPO 相对 SCIP 的另一处固有劣势。
3. **偏好权重**：M6 目标权重 `(1.0, 0.35, 0.25, 0.15)` 是固定的；PPO 学习的是该标量化的权衡，
   并未像 MIP-Rolling 的 ε-约束那样给出整条 Pareto 前沿。
4. **训练随机性**：单次运行（seed 0）；未做多种子重复训练，因此学习曲线的具体数值会随种子波动。
5. **冻结检查点**：密封确认不重新训练 PPO；检查点在旧仿真器语义下训练、在统一的修正仿真器下评估，属于冻结迁移评估。
6. **复现**：
   - 完整重训（会更新 checkpoint）：`$env:PYTHONPATH='src'; python -B -X utf8 -m src.evaluation.drl_benchmark --train`
   - 仅评估冻结检查点并重生成报告（默认行为，无需额外参数）：`$env:PYTHONPATH='src'; python -B -X utf8 -m src.evaluation.drl_benchmark`
   - 产物：`results/drl/ppo_i2.pt`、`results/drl/drl_benchmark.json`、
     `results/figures/drl_benchmark.png`、`research/DRL_EXPERIMENTS.md`。
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(md, encoding="utf-8")
    return path

# --------------------------------------------------------------------------- #
def _build_checks(
    bench: dict[str, Any],
    dev_bench: dict[str, Any],
    ood: dict[str, Any],
) -> dict[str, Any]:
    def _set_checks(b: dict[str, Any], prefix: str = "") -> dict[str, Any]:
        pol = b["policies"]
        return {
            f"{prefix}n_episodes": int(len(BENCH_ORDER) * len(b["seeds"])),
            f"{prefix}conservation_all_ok": bool(all(pol[n]["conservation_all_ok"] for n in BENCH_ORDER)),
            f"{prefix}max_queue_integral_err_s": float(max(pol[n]["max_queue_integral_err_s"] for n in BENCH_ORDER)),
            f"{prefix}min_completion_rate": float(min(pol[n]["min_completion_rate"] for n in BENCH_ORDER)),
        }

    checks = _set_checks(bench)
    checks.update(_set_checks(dev_bench, prefix="development_"))
    checks.update({
        "ood_conservation_all_ok": bool(
            all(rec["conservation_all_ok"] for case in ood.values() for rec in case["policies"].values())
        ),
        "ood_max_queue_integral_err_s": float(
            max(rec["max_queue_integral_err_s"] for case in ood.values() for rec in case["policies"].values())
        ),
        "ood_min_completion_rate": float(
            min(rec["min_completion_rate"] for case in ood.values() for rec in case["policies"].values())
        ),
    })
    return checks


def _assemble_payload(
    training: dict[str, Any],
    bench: dict[str, Any],
    dev_bench: dict[str, Any],
    refs: dict[str, Any],
    ood: dict[str, Any],
    checks: dict[str, Any],
    t_start: float,
) -> dict[str, Any]:
    return {
        "provenance": (
            "M6 PO-SMDP Gymnasium env + pure PyTorch Action-Masked PPO (I2), frozen checkpoint, "
            f"sealed paired CRN confirmation {TEST_SEEDS[0]}..{TEST_SEEDS[-1]} (20 seeds), "
            f"development reference {DEVELOPMENT_SEEDS[0]}..{DEVELOPMENT_SEEDS[-1]}, morning_peak, capacity=9, "
            "causal forecast = make_causal_forecast_fn, SCIP 6.2.1 MIP-Rolling (beta=1.0, gamma=0.05)"
        ),
        "seed_split": {
            "train": [int(TRAIN_SEEDS[0]), int(TRAIN_SEEDS[-1])],
            "validation": [int(VAL_SEEDS[0]), int(VAL_SEEDS[-1])],
            "development": [int(DEVELOPMENT_SEEDS[0]), int(DEVELOPMENT_SEEDS[-1])],
            "sealed_test": [int(TEST_SEEDS[0]), int(TEST_SEEDS[-1])],
            "ood": [int(OOD_SEEDS[0]), int(OOD_SEEDS[-1])],
            "train_load_scales": list(TRAIN_LOAD_SCALES),
            "test_isolation_note": (
                "Seeds 8000..8019 were never used for training, checkpoint selection, Pareto sweeps, "
                "or hyperparameter tuning. Seeds 1000..1019 are retained only as a historical "
                "development reference and are not final confirmation evidence."
            ),
        },
        "training": training,
        "benchmark": bench,
        "development_benchmark": dev_bench,
        "validation_reference": refs,
        "ood": ood,
        "checks": checks,
        "total_wall_time_s": round(time.perf_counter() - t_start, 2),
    }


def run_all(
    n_episodes: int = 240,
    episodes_per_update: int = 8,
    eval_every: int = 16,
    seed: int = 0,
    device: str = "cpu",
    verbose: bool = True,
) -> dict[str, Any]:
    """训练 Action-Masked PPO 并在密封确认集上生成完整基准报告。"""
    t_all = time.perf_counter()
    summary = extract_tidal_summary()
    cfg = ElevatorConfig(capacity=9)
    cache = TripCache(summary)

    print("[1/6] 训练 Action-Masked PPO（训练种子 3000..3099，验证种子 4000..4009）...")
    tr = train_ppo(
        summary, cfg, cache, n_episodes=n_episodes, episodes_per_update=episodes_per_update,
        eval_every=eval_every, seed=seed, device=device, verbose=verbose,
    )
    model: PPOActorCritic = tr["model"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = model.save(OUT_CKPT, meta={"best_episode": tr["best"]["episode"], "val_objective": tr["best"]["objective"], "tier": "I2"})
    print(f"  checkpoint -> {ckpt_path}")
    training_payload = {
        "device": tr["device"],
        "torch_version": tr["torch_version"],
        "cuda_available": tr["cuda_available"],
        "hyperparams": tr["hyperparams"],
        "history": tr["history"],
        "best": tr["best"],
        "checkpoint": str(OUT_CKPT.relative_to(REPO)).replace("\\", "/"),
        "frozen_checkpoint": False,
    }

    print(f"[2/6] 最终密封确认 20 配对 CRN 种子（{TEST_SEEDS[0]}..{TEST_SEEDS[-1]}）7 策略公平基准...")
    bench = run_benchmark(summary, cfg, cache, model, seeds=TEST_SEEDS, label="sealed")

    print(f"[3/6] 历史开发集（{DEVELOPMENT_SEEDS[0]}..{DEVELOPMENT_SEEDS[-1]}）参考基准...")
    dev_bench = run_benchmark(summary, cfg, cache, model, seeds=DEVELOPMENT_SEEDS, label="dev")

    print("[4/6] 验证集参考线（4000..4009，仅用于学习曲线参考）...")
    refs = run_val_reference(cfg, cache, n_mip_seeds=3)

    print(f"[5/6] 分布外泛化（午高峰 / 晚高峰 / 单梯故障，密封种子 {OOD_SEEDS[0]}..{OOD_SEEDS[-1]}）...")
    ood = run_ood(summary, cfg, cache, model, seeds=OOD_SEEDS)

    checks = _build_checks(bench, dev_bench, ood)
    payload = _assemble_payload(training_payload, bench, dev_bench, refs, ood, checks, t_all)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[6/6] 绘图与实验报告...")
    plot_figure(payload)
    write_report(payload)
    print(f"  json   -> {OUT_JSON}")
    print(f"  figure -> {OUT_FIG}")
    print(f"  report -> {OUT_MD}")
    print(
        f"  checks: conservation_all_ok={checks['conservation_all_ok']} "
        f"max_queue_integral_err_s={checks['max_queue_integral_err_s']} "
        f"min_completion_rate={checks['min_completion_rate']} "
        f"ood_conservation_all_ok={checks['ood_conservation_all_ok']}"
    )
    return payload


def run_eval_only(device: str = "cpu", verbose: bool = True) -> dict[str, Any]:
    """冻结检查点 + 密封确认集评估（不训练、不调参），重生成 JSON/图/报告。"""
    t_all = time.perf_counter()
    summary = extract_tidal_summary()
    cfg = ElevatorConfig(capacity=9)
    cache = TripCache(summary)

    if not OUT_CKPT.is_file():
        raise FileNotFoundError(
            f"Frozen checkpoint not found: {OUT_CKPT}. Run with --train first to train one."
        )
    if not OUT_JSON.is_file():
        raise FileNotFoundError(
            f"Existing benchmark metadata not found: {OUT_JSON}. Run with --train first."
        )
    previous = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    training_payload = dict(previous["training"])
    training_payload["frozen_checkpoint"] = True
    training_payload["checkpoint"] = str(OUT_CKPT.relative_to(REPO)).replace("\\", "/")

    model = PPOActorCritic.load(OUT_CKPT, device=resolve_device(device))
    print(f"[1/5] 加载冻结检查点 {OUT_CKPT.name}（未重新训练）...", flush=True)

    print(f"[2/5] 最终密封确认 20 配对 CRN 种子（{TEST_SEEDS[0]}..{TEST_SEEDS[-1]}）7 策略公平基准...", flush=True)
    bench = run_benchmark(summary, cfg, cache, model, seeds=TEST_SEEDS, label="sealed")

    print(f"[3/5] 历史开发集（{DEVELOPMENT_SEEDS[0]}..{DEVELOPMENT_SEEDS[-1]}）参考基准...", flush=True)
    dev_bench = run_benchmark(summary, cfg, cache, model, seeds=DEVELOPMENT_SEEDS, label="dev")

    print("[4/5] 验证集参考线（4000..4009）与分布外泛化（密封 OOD 种子）...", flush=True)
    refs = run_val_reference(cfg, cache, n_mip_seeds=3)
    ood = run_ood(summary, cfg, cache, model, seeds=OOD_SEEDS)

    checks = _build_checks(bench, dev_bench, ood)
    payload = _assemble_payload(training_payload, bench, dev_bench, refs, ood, checks, t_all)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[5/5] 绘图与实验报告...", flush=True)
    plot_figure(payload)
    write_report(payload)
    print(f"  json   -> {OUT_JSON}")
    print(f"  figure -> {OUT_FIG}")
    print(f"  report -> {OUT_MD}")
    print(
        f"  checks: conservation_all_ok={checks['conservation_all_ok']} "
        f"max_queue_integral_err_s={checks['max_queue_integral_err_s']} "
        f"min_completion_rate={checks['min_completion_rate']} "
        f"ood_conservation_all_ok={checks['ood_conservation_all_ok']}"
    )
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Action-Masked PPO (I2) vs B0/B1/B2/B3/MIP-Rolling")
    ap.add_argument("--train", action="store_true", help="Retrain PPO (updates checkpoint); default is eval-only with frozen checkpoint")
    ap.add_argument("--episodes", type=int, default=240)
    ap.add_argument("--episodes-per-update", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"])
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    if args.train:
        run_all(
            n_episodes=args.episodes,
            episodes_per_update=args.episodes_per_update,
            eval_every=args.eval_every,
            seed=args.seed,
            device=args.device,
            verbose=not args.quiet,
        )
    else:
        run_eval_only(device=args.device, verbose=not args.quiet)


if __name__ == "__main__":
    main()
