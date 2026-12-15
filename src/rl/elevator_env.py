"""M6 部分可观测序贯决策（PO-SMDP）Gymnasium 环境与严格合法 I2 特征编码。

严格信息档位合规（I0 / I1 / I2）
--------------------------------
本模块 **只** 读取 ``DormElevatorSimulator`` 通过 ``policy.decide(obs)`` 下发的
``obs`` 字典字段：

  - ``now_s`` / ``core`` / ``n_floors`` / ``capacity``                （I0 合法）
  - ``active_hall_calls`` / ``call_ages_s``                          （I0 合法）
  - ``cars[*]`` 的 ``car_id`` / ``floor`` / ``direction`` /
    ``available_at_s`` / ``car_calls`` / ``assigned_hall_calls``      （I0 合法）
  - ``cars[*]["load_pax"]``                                          （仅 I1/I2；I0 编码位恒 0）
  - ``forecast_5min``                                                （仅 I2；I0/I1 编码位恒 0）

**绝不读取**隐藏候梯队列人数、未来到达、或任何非因果字段。任何档位下，
若有人在 ``obs`` 中额外塞入隐藏字段（如 ``n_waiting``），特征向量逐位不变。

24 维逐外呼特征布局（``float32``）
----------------------------------
===========  =====================================================
索引          含义
===========  =====================================================
0            ``floor / 12``
1            ``float(dir)``
2            ``min(age_s, 300) / 300``
3            ``1`` 若 ``2 <= floor <= 6 and dir == -1``（中低层下行）
4            ``1`` 若 ``floor == 5``（5F 痛点层）
5..12        轿厢 Car 1（``car_id = 1``，middle 核心筒 idx 0）8 维
13..20       轿厢 Car 2（``car_id = 2``，middle 核心筒 idx 1）8 维
21           ``min(down_rate, 20) / 20``（仅 I2，否则 0）
22           ``min(up_rate, 20) / 20``（仅 I2，否则 0）
23           ``1`` 若 ``down_rate > 1.3 * up_rate and down_rate > 0.5``（仅 I2，否则 0）
===========  =====================================================

每部轿厢 8 维：``floor/12``、``float(direction)``、``min(avail_delay_s, 60)/60``、
``min(_eta_score, 48)/24``（合法 I0 运动学 ETA）、``load_pax / capacity``（I1/I2）、
``load_pax >= capacity``（I1/I2）、``load_pax >= capacity - 2``（I1/I2）、
``assigned_counts[cid] / 5``。

动作空间 ``Discrete(2)``：把当前 **最老** 的活跃外呼 ``(floor, dir)`` 指派给
middle 核心筒的 ``car_idx = 0``（Car 1）或 ``car_idx = 1``（Car 2）。
动作掩码 ``[float(car0_enabled), float(car1_enabled)]``：若某梯停用/不存在，
其可用位为 0，网络侧在 softmax 前严格置 ``-1e9``。
"""
from __future__ import annotations

import queue
import threading
import time
from typing import Any, Callable, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from demand_forecast.dorm_tidal_demand import (
    extract_tidal_summary,
    generate_peak_trips,
    make_causal_forecast_fn,
)
from elevator_sim.kinematics import ElevatorConfig
from elevator_sim.simulator import DormElevatorSimulator
from policies.baselines import _eta_score

# --------------------------------------------------------------------------- #
# 特征布局常量
# --------------------------------------------------------------------------- #
CALL_FEATURE_NAMES: tuple[str, ...] = (
    "call_floor_norm",
    "call_dir",
    "call_age_norm",
    "call_is_lowmid_down",
    "call_is_5f",
)
CAR_FEATURE_NAMES: tuple[str, ...] = (
    "floor_norm",
    "dir",
    "avail_delay_norm",
    "eta_norm",
    "load_frac",
    "is_full",
    "is_near_full",
    "assigned_norm",
)
TIDAL_FEATURE_NAMES: tuple[str, ...] = ("fc_down_norm", "fc_up_norm", "fc_down_peak")

FEATURE_NAMES: tuple[str, ...] = (
    CALL_FEATURE_NAMES
    + tuple(f"car0_{n}" for n in CAR_FEATURE_NAMES)
    + tuple(f"car1_{n}" for n in CAR_FEATURE_NAMES)
    + TIDAL_FEATURE_NAMES
)
OBS_DIM = len(FEATURE_NAMES)  # 24
assert OBS_DIM == 24

MIDDLE_CAR_IDS: tuple[int, int] = (1, 2)

#: M6 PO-SMDP 终止目标权重（效率 + 最差楼层公平 + 5F 痛点 + 满载过站）
W_WORST = 0.35
W_5F = 0.25
W_BYPASS = 0.15
REWARD_SCALE = 100.0


# --------------------------------------------------------------------------- #
# 合法观测工具
# --------------------------------------------------------------------------- #
def age_of(obs: dict[str, Any], call: tuple[int, int]) -> float:
    """从 ``call_ages_s`` 读取外呼按压时长（同时兼容 tuple / list 键）。"""
    ages = obs.get("call_ages_s") or {}
    val = ages.get(call)
    if val is None:
        val = ages.get([call[0], call[1]])
    if val is None:
        val = ages.get((float(call[0]), float(call[1])))
    try:
        return max(0.0, float(val)) if val is not None else 0.0
    except (TypeError, ValueError):  # pragma: no cover - 防御
        return 0.0


def middle_cars(obs: dict[str, Any]) -> list[dict[str, Any] | None]:
    """返回 middle 核心筒两部轿厢（``car_id = 1, 2``）的观测视图，缺失位为 ``None``。"""
    by_id = {int(c["car_id"]): c for c in obs.get("cars", [])}
    return [by_id.get(MIDDLE_CAR_IDS[0]), by_id.get(MIDDLE_CAR_IDS[1])]


def action_mask(obs: dict[str, Any], tier: str | None = None) -> np.ndarray:
    """合法动作掩码 ``[car0_enabled, car1_enabled]``（``float32``，1.0 = 可选）。"""
    del tier  # 掩码只依赖「哪部梯在服役」，与信息档位无关
    slots = middle_cars(obs)
    return np.array([1.0 if s is not None else 0.0 for s in slots], dtype=np.float32)


def encode_call_features(
    obs: dict[str, Any],
    call: Sequence[Any],
    assigned_counts: dict[int, int] | None = None,
    tier: str = "I2",
) -> np.ndarray:
    """把一条外呼编码为 24 维严格合法特征向量（``float32``）。

    Parameters
    ----------
    obs : dict
        ``DormElevatorSimulator`` 下发的观测字典（唯一信息来源）。
    call : (floor, dir)
        当前正在决策的外呼。
    assigned_counts : dict
        本轮 ``decide`` 中已累积指派给各 ``car_id`` 的外呼条数（自回归派单用）。
    tier : {"I0", "I1", "I2"}
        信息档位；低于 I1 时载荷位恒 0，低于 I2 时潮汐位恒 0。
    """
    if tier not in ("I0", "I1", "I2"):
        raise ValueError(f"Unknown information tier: {tier!r}")
    floor = int(call[0])
    direction = int(call[1])
    cap = max(1.0, float(obs.get("capacity", 9)))
    n_floors = max(1.0, float(obs.get("n_floors", 12)))
    now_s = float(obs.get("now_s", 0.0))
    use_load = tier in ("I1", "I2")
    use_forecast = tier == "I2"
    counts = assigned_counts or {}

    feats = np.zeros(OBS_DIM, dtype=np.float32)
    # ---- 外呼自身（5 维，全部 I0 合法）----
    feats[0] = floor / 12.0
    feats[1] = float(direction)
    feats[2] = min(age_of(obs, (floor, direction)), 300.0) / 300.0
    feats[3] = 1.0 if (2 <= floor <= 6 and direction == -1) else 0.0
    feats[4] = 1.0 if floor == 5 else 0.0

    # ---- 两部 middle 轿厢（各 8 维）----
    for idx, car in enumerate(middle_cars(obs)):
        if car is None:
            continue
        base = len(CALL_FEATURE_NAMES) + idx * len(CAR_FEATURE_NAMES)
        cid = int(car["car_id"])
        car_floor = float(car["floor"])
        car_dir = int(car["direction"])
        avail_delay = max(0.0, float(car["available_at_s"]) - now_s)
        eta = float(_eta_score(car, floor, direction, int(n_floors)))
        feats[base + 0] = car_floor / 12.0
        feats[base + 1] = float(car_dir)
        feats[base + 2] = min(avail_delay, 60.0) / 60.0
        feats[base + 3] = min(max(eta, 0.0), 48.0) / 24.0
        if use_load:
            load = float(car.get("load_pax", 0))
            feats[base + 4] = load / cap
            feats[base + 5] = 1.0 if load >= cap else 0.0
            feats[base + 6] = 1.0 if load >= cap - 2.0 else 0.0
        feats[base + 7] = float(counts.get(cid, 0)) / 5.0

    # ---- 课表潮汐预测（3 维，仅 I2）----
    if use_forecast:
        fc = obs.get("forecast_5min") or {}
        down_r = float(fc.get("down_rate", 0.0))
        up_r = float(fc.get("up_rate", 0.0))
        feats[21] = min(max(down_r, 0.0), 20.0) / 20.0
        feats[22] = min(max(up_r, 0.0), 20.0) / 20.0
        feats[23] = 1.0 if (down_r > up_r * 1.3 and down_r > 0.5) else 0.0

    if not np.all(np.isfinite(feats)):  # pragma: no cover - 防御
        feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return feats.astype(np.float32, copy=False)


def episode_objective(
    result: dict[str, Any],
    w_worst: float = W_WORST,
    w_5f: float = W_5F,
    w_bypass: float = W_BYPASS,
    reward_scale: float = REWARD_SCALE,
) -> float:
    """M6 PO-SMDP 终止回报：效率 + 最差楼层公平 + 5F 痛点 + 满载过站惩罚（越小越好 → 负）。"""
    return -(
        float(result["mean_wait_s"])
        + w_worst * float(result["worst_floor_mean_wait_s"])
        + w_5f * float(result["mean_wait_5f_s"])
        + w_bypass * float(result["full_car_bypasses_5f"])
    ) / float(reward_scale)


def default_preposition(
    obs: dict[str, Any],
    cars: list[dict[str, Any]],
    assign: dict[int, list[tuple[int, int]]],
    tier: str = "I2",
) -> dict[int, int | None]:
    """I2 因果空闲预部署（严格只用 ``forecast_5min``）：下行 11F/6F、上行 1F，单梯 9F/1F。"""
    if tier != "I2":
        return {}
    fc = obs.get("forecast_5min") or {}
    down_r = float(fc.get("down_rate", 0.0))
    up_r = float(fc.get("up_rate", 0.0))
    is_down = down_r > up_r * 1.3 and down_r > 0.5
    is_up = up_r > down_r * 1.3 and up_r > 0.5
    if not (is_down or is_up):
        return {}
    prep: dict[int, int | None] = {}
    for c in cars:
        cid = int(c["car_id"])
        if int(c["direction"]) != 0 or assign.get(cid) or c["car_calls"]:
            continue
        if is_down:
            if len(cars) >= 2:
                prep[cid] = 11 if cid == MIDDLE_CAR_IDS[0] else 6
            else:
                prep[cid] = 9
        else:
            prep[cid] = 1
    return prep


# --------------------------------------------------------------------------- #
# 共享派单核心（所有路径共用同一份自回归派单逻辑）
# --------------------------------------------------------------------------- #
def dispatch_core(
    obs: dict[str, Any],
    tier: str,
    decide_fn: Callable[[np.ndarray, np.ndarray, dict[str, Any]], int],
    ledger: dict[tuple[int, int], int] | None = None,
) -> dict[str, Any]:
    """middle 双梯核心筒逐条最老外呼派单；单梯核心筒与空外呼走确定性合法路径。

    ``decide_fn(features, mask, meta) -> action``，其中 ``meta`` 含
    ``{"call", "now_s", "age_s", "n_active_calls", "assigned_counts"}``。

    ``ledger``（可选，因果承诺台账）：外呼首次出现时向网络询问一次并登记，
    之后同一 episode 内重复的 ``decide`` 直接复用已登记动作，不再产生新的决策步。
    台账只保留当前仍在活跃的外呼集合，被服务后立即清除 —— 该机制只使用过去/当前
    合法观测，不引入任何非因果信息，并把冗余的「同状态重复决策」压缩成
    「每条外呼一次承诺」的半马尔可夫 PO-SMDP。
    """
    cars = sorted(obs["cars"], key=lambda c: int(c["car_id"]))
    calls = [(int(c[0]), int(c[1])) for c in obs.get("active_hall_calls", [])]
    now_s = float(obs.get("now_s", 0.0))
    assign: dict[int, list[tuple[int, int]]] = {int(c["car_id"]): [] for c in cars}
    slots = middle_cars(obs)
    both_middle = slots[0] is not None and slots[1] is not None

    # 单梯核心筒（wing 或 middle 故障降级）与无外呼：确定性合法指派，不占用决策步
    if not calls or not both_middle:
        if ledger is not None:
            ledger.clear()
        if len(cars) == 1:
            assign[int(cars[0]["car_id"])] = list(calls)
        return {"assign": assign, "preposition": default_preposition(obs, cars, assign, tier)}

    ordered = sorted(calls, key=lambda h: (-age_of(obs, h), h))
    active_set = set(ordered)
    if ledger is not None:
        for stale in [k for k in ledger if k not in active_set]:
            del ledger[stale]

    assigned_counts: dict[int, int] = {cid: 0 for cid in assign}
    if ledger:
        for act_prev in ledger.values():
            cid_prev = MIDDLE_CAR_IDS[int(act_prev)]
            assigned_counts[cid_prev] = assigned_counts.get(cid_prev, 0) + 1
    mask = action_mask(obs)
    for call in ordered:
        if ledger is not None and call in ledger:
            act = int(ledger[call])
        else:
            feats = encode_call_features(obs, call, assigned_counts, tier=tier)
            meta = {
                "call": call,
                "now_s": now_s,
                "age_s": age_of(obs, call),
                "n_active_calls": len(ordered),
                "assigned_counts": dict(assigned_counts),
            }
            act = int(decide_fn(feats, mask, meta))
            if not (0 <= act < 2 and mask[act] > 0.5):
                act = int(np.argmax(mask))
            if ledger is not None:
                ledger[call] = act
            cid_new = MIDDLE_CAR_IDS[act]
            assigned_counts[cid_new] = assigned_counts.get(cid_new, 0) + 1
        assign[MIDDLE_CAR_IDS[act]].append(call)
    return {"assign": assign, "preposition": default_preposition(obs, cars, assign, tier)}


# --------------------------------------------------------------------------- #
# 单线程快速采样：把 (features, mask, action, meta) 逐决策记录下来
# --------------------------------------------------------------------------- #
class TrajectoryRecorderPolicy:
    """把每个派单决策的 ``(obs_vec, mask, action, meta)`` 记录成轨迹的仿真器策略。"""

    def __init__(
        self,
        action_fn: Callable[[np.ndarray, np.ndarray, dict[str, Any]], int],
        tier: str = "I2",
    ) -> None:
        self.action_fn = action_fn
        self.tier = tier
        self.states: list[np.ndarray] = []
        self.masks: list[np.ndarray] = []
        self.actions: list[int] = []
        self.ages: list[float] = []
        self.n_actives: list[float] = []
        self.calls: list[tuple[int, int]] = []
        self.times: list[float] = []
        self.trivial_decides = 0
        self.ledger: dict[tuple[int, int], int] = {}

    def _cb(self, feats: np.ndarray, mask: np.ndarray, meta: dict[str, Any]) -> int:
        act = int(self.action_fn(feats, mask, meta))
        self.states.append(np.asarray(feats, dtype=np.float32))
        self.masks.append(np.asarray(mask, dtype=np.float32))
        self.actions.append(act)
        self.ages.append(float(meta["age_s"]))
        self.n_actives.append(float(meta["n_active_calls"]))
        self.calls.append(tuple(meta["call"]))
        self.times.append(float(meta["now_s"]))
        return act

    def decide(self, obs: dict[str, Any]) -> dict[str, Any]:
        return dispatch_core(obs, self.tier, self._cb, ledger=self.ledger)


def rollout_episode(
    trips: list[dict[str, Any]],
    action_fn: Callable[[np.ndarray, np.ndarray, dict[str, Any]], int],
    *,
    cfg: ElevatorConfig | None = None,
    tier: str = "I2",
    horizon_s: float = 3300.0,
    forecast_fn: Callable[[float], dict[str, float]] | None = None,
    disabled_cars: set[int] | None = None,
    sim: DormElevatorSimulator | None = None,
    recorder_cls: type[TrajectoryRecorderPolicy] = TrajectoryRecorderPolicy,
) -> dict[str, Any]:
    """单线程跑完一次仿真并返回完整轨迹（快速采样路径，与 Gym 环境逐步路径等价）。"""
    rec = recorder_cls(action_fn, tier=tier)
    simulator = sim if sim is not None else DormElevatorSimulator(cfg=cfg)
    result = simulator.run(
        trips,
        rec,
        tier=tier,
        horizon_s=horizon_s,
        forecast_fn=forecast_fn,
        disabled_cars=disabled_cars,
    )
    return {
        "states": np.stack(rec.states) if rec.states else np.zeros((0, OBS_DIM), dtype=np.float32),
        "masks": np.stack(rec.masks) if rec.masks else np.zeros((0, 2), dtype=np.float32),
        "actions": np.asarray(rec.actions, dtype=np.int64),
        "ages": np.asarray(rec.ages, dtype=np.float64),
        "n_actives": np.asarray(rec.n_actives, dtype=np.float64),
        "calls": rec.calls,
        "times": rec.times,
        "result": result,
        "n_steps": len(rec.actions),
        "episode_reward": episode_objective(result),
    }


# --------------------------------------------------------------------------- #
# 仿真器线程 ↔ Gym step 协程桥
# --------------------------------------------------------------------------- #
_ABORT = object()


class _EpisodeAborted(Exception):
    """私有信号：环境主动中止当前仿真（truncate / reset 抢占）。"""


class _CoroutineDispatchPolicy:
    """在仿真线程内运行的阻塞式策略：每个外呼决策交给主线程 ``step()``。"""

    def __init__(self, env: "ElevatorDispatchEnv") -> None:
        self._env = env

    def decide(self, obs: dict[str, Any]) -> dict[str, Any]:
        return self._env._decide_inside_sim(obs)


class ElevatorDispatchEnv(gym.Env):
    """宿舍电梯群控 M6 PO-SMDP Gymnasium 环境（middle 双梯核心筒逐外呼派单）。

    - ``observation_space`` : ``Box(-inf, inf, (24,), float32)``（严格合法 I2 特征）
    - ``action_space``      : ``Discrete(2)``（0 → Car 1，1 → Car 2）
    - ``action_masks()``    : 当前步的合法动作掩码（停用梯严格不可选）
    - ``reward``            : 中间步 0，终止步为 M6 终止回报
      ``-(mean_wait + 0.35*worst_floor + 0.25*mean_wait_5f + 0.15*bypasses_5f)/100``；
      训练时由 PPO 采样器按「外呼按压时长 + 活跃外呼数加权的回报再分配 + GAE」
      给出低方差信用分配（见 ``rl.maskable_ppo``）。
    - 一个 episode = 一次完整 ``DormElevatorSimulator.run``（默认
      ``morning_peak``，``horizon_s = 3300``，``cutoff_policy = "drain"``）。
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        cfg: ElevatorConfig | None = None,
        tier: str = "I2",
        scenario: str = "morning_peak",
        load_scale: float = 1.0,
        horizon_s: float = 3300.0,
        seed: int = 0,
        summary: dict[str, Any] | None = None,
        forecast_fn: Callable[[float], dict[str, float]] | None = None,
        trips: list[dict[str, Any]] | None = None,
        disabled_cars: set[int] | None = None,
        max_decisions: int = 20000,
        w_worst: float = W_WORST,
        w_5f: float = W_5F,
        w_bypass: float = W_BYPASS,
        reward_scale: float = REWARD_SCALE,
    ) -> None:
        super().__init__()
        if tier not in ("I0", "I1", "I2"):
            raise ValueError(f"Unknown information tier: {tier!r}")
        self.cfg = cfg or ElevatorConfig(capacity=9)
        self.tier = tier
        self.scenario = scenario
        self.load_scale = float(load_scale)
        self.horizon_s = float(horizon_s)
        self.disabled_cars = {int(x) for x in (disabled_cars or ())}
        self.max_decisions = int(max_decisions)
        self.w_worst = float(w_worst)
        self.w_5f = float(w_5f)
        self.w_bypass = float(w_bypass)
        self.reward_scale = float(reward_scale)

        self._summary = summary if summary is not None else extract_tidal_summary()
        self._fixed_trips = trips
        self._fixed_forecast = forecast_fn
        self._seed = int(seed)
        self._trips: list[dict[str, Any]] = []
        self._forecast_fn: Callable[[float], dict[str, float]] | None = forecast_fn
        self._sim = DormElevatorSimulator(cfg=self.cfg)

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(2)

        # 运行态
        self._to_main: queue.Queue | None = None
        self._from_main: queue.Queue | None = None
        self._worker: threading.Thread | None = None
        self._status: str | None = None
        self._obs = np.zeros(OBS_DIM, dtype=np.float32)
        self._mask = np.ones(2, dtype=np.float32)
        self._pending: dict[str, Any] | None = None
        self._result: dict[str, Any] | None = None
        self._error: BaseException | None = None
        self._episode_reward = 0.0
        self._n_decisions = 0
        self._mask_violations = 0
        self._truncated = False
        self._ledger: dict[tuple[int, int], int] = {}

    # ------------------------------------------------------------------ #
    # 数据准备
    # ------------------------------------------------------------------ #
    def _build_episode_data(self) -> None:
        if self._fixed_trips is not None:
            self._trips = self._fixed_trips
        else:
            self._trips = generate_peak_trips(
                self.scenario,
                np.random.default_rng(self._seed),
                summary=self._summary,
                load_scale=self.load_scale,
            )
        if self._fixed_forecast is not None:
            self._forecast_fn = self._fixed_forecast
        elif self.tier == "I2":
            self._forecast_fn = make_causal_forecast_fn(
                self.scenario, summary=self._summary, load_scale=self.load_scale
            )
        else:
            self._forecast_fn = None

    # ------------------------------------------------------------------ #
    # 仿真线程
    # ------------------------------------------------------------------ #
    def _sim_worker(self) -> None:
        assert self._to_main is not None
        try:
            res = self._sim.run(
                self._trips,
                _CoroutineDispatchPolicy(self),
                tier=self.tier,
                horizon_s=self.horizon_s,
                forecast_fn=self._forecast_fn,
                disabled_cars=self.disabled_cars,
            )
            self._to_main.put(("done", res))
        except _EpisodeAborted:
            self._to_main.put(("aborted", None))
        except BaseException as exc:  # pragma: no cover - 透传异常
            self._to_main.put(("error", exc))

    def _decide_inside_sim(self, obs: dict[str, Any]) -> dict[str, Any]:
        """仿真线程内的派单协程：逐条最老外呼向主线程索取动作。"""
        assert self._to_main is not None and self._from_main is not None

        def _cb(feats: np.ndarray, mask: np.ndarray, meta: dict[str, Any]) -> int:
            self._to_main.put(  # type: ignore[union-attr]
                (
                    "decide",
                    {
                        "features": feats,
                        "mask": mask,
                        "call": meta["call"],
                        "now_s": meta["now_s"],
                        "age_s": meta["age_s"],
                        "n_active_calls": meta["n_active_calls"],
                    },
                )
            )
            reply = self._from_main.get()  # type: ignore[union-attr]
            if reply is _ABORT:
                raise _EpisodeAborted()
            return int(reply)

        return dispatch_core(obs, self.tier, _cb, ledger=self._ledger)

    # ------------------------------------------------------------------ #
    # Gym API
    # ------------------------------------------------------------------ #
    def action_masks(self) -> np.ndarray:
        """返回当前步的合法动作掩码（1.0 = 可选，0.0 = 严格屏蔽）。"""
        if self._status != "awaiting":
            return np.ones(2, dtype=np.float32)
        return self._mask.copy()

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if options:
            if "trips" in options:
                self._fixed_trips = options["trips"]
            if "disabled_cars" in options:
                self.disabled_cars = {int(x) for x in (options["disabled_cars"] or ())}
        if seed is not None and self._fixed_trips is None:
            self._seed = int(seed)
        self._abort_current()
        self._build_episode_data()
        self._to_main = queue.Queue()
        self._from_main = queue.Queue()
        self._status = "running"
        self._obs = np.zeros(OBS_DIM, dtype=np.float32)
        self._mask = np.ones(2, dtype=np.float32)
        self._pending = None
        self._result = None
        self._error = None
        self._episode_reward = 0.0
        self._n_decisions = 0
        self._mask_violations = 0
        self._truncated = False
        self._ledger = {}
        self._worker = threading.Thread(target=self._sim_worker, daemon=True)
        self._worker.start()
        self._wait_next()
        return self._obs.copy(), self._info()

    def step(self, action: int):
        if self._status != "awaiting":
            if self._status == "done":
                raise RuntimeError("Episode already finished; call reset() first.")
            if self._status == "error":
                raise RuntimeError(f"Simulation worker failed: {self._error!r}")
            raise RuntimeError("Call reset() before step().")
        assert self._from_main is not None
        act = int(action)
        if not (0 <= act < 2 and self._mask[act] > 0.5):
            # 被屏蔽的轿厢不可选：安全钳位到首个合法动作并计数（网络侧已用 -1e9 严格屏蔽）
            self._mask_violations += 1
            act = int(np.argmax(self._mask))
        self._n_decisions += 1
        self._from_main.put(act)
        self._wait_next()

        truncated = False
        if self._status == "awaiting" and self._n_decisions >= self.max_decisions:
            self._from_main.put(_ABORT)
            self._drain_worker()
            truncated = True
        self._truncated = truncated

        if self._status == "error":
            raise RuntimeError(f"Simulation worker failed: {self._error!r}")
        terminated = self._status == "done"
        reward = float(self._episode_reward) if terminated else 0.0
        obs = self._obs.copy() if self._status == "awaiting" else np.zeros(OBS_DIM, dtype=np.float32)
        return obs, reward, bool(terminated), bool(truncated), self._info()

    # ------------------------------------------------------------------ #
    # 线程消息泵
    # ------------------------------------------------------------------ #
    def _wait_next(self, timeout_s: float = 60.0) -> None:
        assert self._to_main is not None
        kind, payload = self._to_main.get(timeout=timeout_s)
        if kind == "decide":
            self._status = "awaiting"
            self._pending = payload
            self._obs = np.asarray(payload["features"], dtype=np.float32)
            self._mask = np.asarray(payload["mask"], dtype=np.float32)
        elif kind == "done":
            self._status = "done"
            self._result = payload
            self._pending = None
            self._obs = np.zeros(OBS_DIM, dtype=np.float32)
            self._mask = np.ones(2, dtype=np.float32)
            self._episode_reward = episode_objective(
                payload,
                w_worst=self.w_worst,
                w_5f=self.w_5f,
                w_bypass=self.w_bypass,
                reward_scale=self.reward_scale,
            )
        elif kind in ("aborted", "error"):
            self._status = kind
            self._error = payload
            self._pending = None
            self._obs = np.zeros(OBS_DIM, dtype=np.float32)
            self._mask = np.ones(2, dtype=np.float32)

    def _drain_worker(self, timeout_s: float = 30.0) -> None:
        """等待仿真线程收敛到 done/aborted/error（避免悬挂）。"""
        assert self._to_main is not None
        while self._status in ("awaiting", "running"):
            try:
                kind, payload = self._to_main.get(timeout=timeout_s)
            except queue.Empty:  # pragma: no cover - 防御
                self._status = "aborted"
                return
            if kind == "decide":
                if self._from_main is not None:
                    self._from_main.put(_ABORT)
                continue
            self._status = kind
            if kind == "done":
                self._result = payload
                self._episode_reward = episode_objective(
                    payload,
                    w_worst=self.w_worst,
                    w_5f=self.w_5f,
                    w_bypass=self.w_bypass,
                    reward_scale=self.reward_scale,
                )
            else:
                self._error = payload

    def _abort_current(self) -> None:
        if self._status in ("awaiting", "running") and self._from_main is not None:
            self._from_main.put(_ABORT)
            self._drain_worker()
        self._worker = None
        self._status = None

    def _info(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "step": int(self._n_decisions),
            "status": self._status,
            "mask": self._mask.copy(),
            "mask_violations": int(self._mask_violations),
        }
        if self._pending is not None:
            info["call"] = tuple(self._pending["call"])
            info["now_s"] = float(self._pending["now_s"])
            info["age_s"] = float(self._pending["age_s"])
            info["n_active_calls"] = int(self._pending["n_active_calls"])
        if self._status == "done" and self._result is not None:
            info["result"] = self._result
            info["episode_reward"] = float(self._episode_reward)
            info["n_decisions"] = int(self._n_decisions)
        return info

    # ------------------------------------------------------------------ #
    def close(self) -> None:
        self._abort_current()
        super().close()


# --------------------------------------------------------------------------- #
# 与 DormElevatorSimulator 兼容的 PPO 策略适配器
# --------------------------------------------------------------------------- #
class PPOElevatorPolicy:
    """把训练好的 Action-Masked PPO Actor 包装成 ``DormElevatorSimulator`` 策略。

    - 仅使用 ``obs`` 中的合法字段（默认 ``tier = "I2"``）；
    - middle 双梯核心筒：按外呼按压时长降序逐条自回归派单（每条 = 1 次网络决策）；
    - 单梯核心筒 / 单梯故障降级：全部外呼指派给唯一在役轿厢（掩码保证不派给停用梯）；
    - 空闲预部署：与 I2 因果预部署完全一致（下行 11F/6F、上行 1F，单梯 9F/1F）；
    - 记录每次决策的推理时延（``stats()`` 中的 ``mean_decision_ms`` 等）。
    """

    def __init__(
        self,
        actor: Any,
        tier: str = "I2",
        deterministic: bool = True,
        name: str = "PPO_Maskable_I2",
        measure_latency: bool = True,
        use_commitment_ledger: bool = True,
    ) -> None:
        if tier not in ("I0", "I1", "I2"):
            raise ValueError(f"Unknown information tier: {tier!r}")
        self.actor = actor
        self.tier = tier
        self.deterministic = bool(deterministic)
        self.name = name
        self.measure_latency = bool(measure_latency)
        self.decision_count = 0
        self.decision_latency_ms: list[float] = []
        self.masked_decisions = 0
        self.trivial_decides = 0
        self.use_commitment_ledger = bool(use_commitment_ledger)
        self._ledger: dict[tuple[int, int], int] = {}
        self._last_now_s = -1.0

    # ------------------------------------------------------------------ #
    def _cb(self, feats: np.ndarray, mask: np.ndarray, meta: dict[str, Any]) -> int:
        del meta
        t0 = time.perf_counter()
        act, _, _ = self.actor.act(feats, mask, deterministic=self.deterministic)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        act = int(act)
        if not (0 <= act < 2 and mask[act] > 0.5):
            self.masked_decisions += 1
            act = int(np.argmax(mask))
        self.decision_count += 1
        if self.measure_latency:
            self.decision_latency_ms.append(elapsed_ms)
        return act

    def decide(self, obs: dict[str, Any]) -> dict[str, Any]:
        cars = sorted(obs["cars"], key=lambda c: int(c["car_id"]))
        slots = middle_cars(obs)
        both_middle = slots[0] is not None and slots[1] is not None
        calls = obs.get("active_hall_calls", [])
        if not calls or not both_middle:
            self.trivial_decides += 1
        now_s = float(obs.get("now_s", 0.0))
        if now_s < self._last_now_s - 1e-9:  # 检测到新 episode（时间回卷）→ 清空承诺台账
            self._ledger.clear()
        self._last_now_s = now_s
        ledger = self._ledger if self.use_commitment_ledger else None
        return dispatch_core(obs, self.tier, self._cb, ledger=ledger)

    # ------------------------------------------------------------------ #
    def stats(self) -> dict[str, Any]:
        lat = np.asarray(self.decision_latency_ms, dtype=float)
        return {
            "name": self.name,
            "tier": self.tier,
            "deterministic": self.deterministic,
            "decision_count": int(self.decision_count),
            "trivial_decides": int(self.trivial_decides),
            "masked_decisions": int(self.masked_decisions),
            "mean_decision_ms": round(float(lat.mean()), 5) if lat.size else 0.0,
            "p95_decision_ms": round(float(np.percentile(lat, 95)), 5) if lat.size else 0.0,
            "max_decision_ms": round(float(lat.max()), 5) if lat.size else 0.0,
            "total_decision_s": round(float(lat.sum()) / 1000.0, 5) if lat.size else 0.0,
        }
