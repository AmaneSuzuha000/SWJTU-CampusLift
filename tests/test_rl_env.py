"""DRL 单元测试：I0/I1/I2 观测合法性、动作掩码、守恒/积分恒等式、PPO 冒烟训练。"""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from elevator_sim.kinematics import ElevatorConfig
from elevator_sim.simulator import DormElevatorSimulator
from rl.elevator_env import (
    FEATURE_NAMES,
    OBS_DIM,
    ElevatorDispatchEnv,
    PPOElevatorPolicy,
    action_mask,
    encode_call_features,
    episode_objective,
    rollout_episode,
)
from rl.maskable_ppo import MASK_LOGIT, MaskablePPOTrainer, PPOActorCritic, mask_logits

FC = lambda _t: {"down_rate": 1.5, "up_rate": 0.2, "interfloor_rate": 0.03, "horizon_min": 5.0}  # noqa: E731


def _obs_middle(load1: float = 4, load2: float = 9):
    """构造一份 middle 双梯核心筒的合法 I2 观测（与 simulator.build_obs 同构）。"""
    return {
        "now_s": 100.0,
        "core": "middle",
        "n_floors": 12,
        "capacity": 9,
        "active_hall_calls": [(5, -1), (11, -1)],
        "call_ages_s": {(5, -1): 12.0, (11, -1): 40.0},
        "cars": [
            {
                "car_id": 1,
                "floor": 10,
                "direction": -1,
                "available_at_s": 104.0,
                "car_calls": [1],
                "assigned_hall_calls": [],
                "load_pax": load1,
            },
            {
                "car_id": 2,
                "floor": 6,
                "direction": 0,
                "available_at_s": 100.0,
                "car_calls": [],
                "assigned_hall_calls": [],
                "load_pax": load2,
            },
        ],
        "forecast_5min": {"down_rate": 3.0, "up_rate": 0.4, "interfloor_rate": 0.03, "horizon_min": 5.0},
    }


def _small_trips() -> list[dict]:
    """16 人、集中在 middle 双梯核心筒的小规模行程（测试用，保证有 2 梯同时在役）。"""
    trips: list[dict] = []
    for i in range(16):
        origin = 2 + (i % 10)
        slow = 1 if i % 5 == 4 else 0
        trips.append(
            {
                "arrival_s": float(i * 3),
                "origin": origin,
                "dest": 1 + slow,
                "core": "middle",
            }
        )
    return trips


# --------------------------------------------------------------------------- #
def test_feature_layout_is_24d_and_float32():
    assert OBS_DIM == 24 and len(FEATURE_NAMES) == 24
    feats = encode_call_features(_obs_middle(), (5, -1), {1: 1, 2: 0}, tier="I2")
    assert feats.shape == (24,)
    assert feats.dtype == np.float32
    assert np.all(np.isfinite(feats))
    # 外呼自身特征（I0 合法）
    assert feats[0] == pytest.approx(5 / 12.0)
    assert feats[1] == pytest.approx(-1.0)
    assert feats[2] == pytest.approx(12.0 / 300.0)
    assert feats[3] == 1.0  # 2..6F 下行
    assert feats[4] == 1.0  # 5F 痛点
    # 潮汐潮峰指示
    assert feats[21] == pytest.approx(3.0 / 20.0)
    assert feats[22] == pytest.approx(0.4 / 20.0)
    assert feats[23] == 1.0
    # 指派计数位
    assert feats[5 + 7] == pytest.approx(1 / 5.0)
    assert feats[13 + 7] == pytest.approx(0.0)


def test_tier_isolation_never_reads_hidden_fields():
    obs = _obs_middle(load1=4, load2=9)
    f0 = encode_call_features(obs, (5, -1), {1: 1, 2: 0}, tier="I0")
    f1 = encode_call_features(obs, (5, -1), {1: 1, 2: 0}, tier="I1")
    f2 = encode_call_features(obs, (5, -1), {1: 1, 2: 0}, tier="I2")
    load_pos = [5 + 4, 5 + 5, 5 + 6, 13 + 4, 13 + 5, 13 + 6]
    # I0 不得使用载荷/潮汐
    assert f0[load_pos].sum() == 0.0
    assert f0[21:24].sum() == 0.0
    # I1 可用载荷，但不得使用潮汐
    assert f1[5 + 4] == pytest.approx(4 / 9.0)
    assert f1[5 + 5] == 0.0 and f1[13 + 5] == 1.0
    assert f1[13 + 6] == 1.0
    assert f1[21:24].sum() == 0.0
    # I2 全部可用
    assert f2[load_pos].sum() > 0.0 and f2[21:24].sum() > 0.0

    # 隐藏字段（候梯队列人数等）绝不进入特征
    obs_hidden = copy.deepcopy(obs)
    obs_hidden["n_waiting"] = 99
    obs_hidden["queue_len"] = 42
    obs_hidden["waiting_pax"] = 7
    obs_hidden["cars"][0]["n_queue"] = 5
    for tier, ref in (("I0", f0), ("I1", f1), ("I2", f2)):
        np.testing.assert_array_equal(
            encode_call_features(obs_hidden, (5, -1), {1: 1, 2: 0}, tier=tier), ref
        )
    # 非法档位直接报错
    with pytest.raises(ValueError):
        encode_call_features(obs, (5, -1), None, tier="I3")
    # 不同外呼 / 不同按压时长必须给出不同特征
    f_11 = encode_call_features(obs, (11, -1), None, tier="I2")
    assert f_11[4] == 0.0 and f_11[3] == 0.0
    assert f_11[2] == pytest.approx(40.0 / 300.0)


def test_action_mask_and_strict_masked_logits():
    obs = _obs_middle()
    mask = action_mask(obs)
    assert mask.shape == (2,) and mask.dtype == np.float32
    np.testing.assert_array_equal(mask, np.array([1.0, 1.0], dtype=np.float32))

    # 停用/不存在的轿厢（Car 2 故障）→ 掩码位为 0，且其特征位全 0
    obs_out = copy.deepcopy(obs)
    obs_out["cars"] = [c for c in obs_out["cars"] if c["car_id"] == 2 - 1]
    obs_out["cars"][0]["load_pax"] = 3
    assert obs_out["cars"][0]["car_id"] == 1  # 仅保留 Car 1
    mask_out = action_mask(obs_out)
    np.testing.assert_array_equal(mask_out, np.array([1.0, 0.0], dtype=np.float32))
    f_out = encode_call_features(obs_out, (5, -1), None, tier="I2")
    assert f_out[13:21].sum() == 0.0  # Car 2 槽位保持中性 0

    # wing 单梯核心筒：cars 只有 car_id=0 → 两个动作都不可用? 不 —— 单梯路径不进入 PPO 决策，
    # 掩码由 middle 槽位决定（均为 None 时返回 [0, 0]，派单核心走确定性单梯分支）
    obs_wing = copy.deepcopy(obs)
    obs_wing["core"] = "wing"
    obs_wing["cars"] = [{"car_id": 0, "floor": 1, "direction": 0, "available_at_s": 0.0,
                         "car_calls": [], "assigned_hall_calls": [], "load_pax": 0}]
    np.testing.assert_array_equal(action_mask(obs_wing), np.array([0.0, 0.0], dtype=np.float32))

    # 网络侧：不可用动作 logit 被严格置为 -1e9
    logits = torch.zeros(1, 2)
    ml = mask_logits(logits, torch.tensor([[1.0, 0.0]]))
    assert float(ml[0, 0]) == 0.0
    assert float(ml[0, 1]) == pytest.approx(MASK_LOGIT)
    probs = torch.softmax(ml, dim=-1)
    assert float(probs[0, 1]) == 0.0 and float(probs[0, 0]) == pytest.approx(1.0)

    model = PPOActorCritic(obs_dim=OBS_DIM, n_actions=2, hidden=16, device="cpu")
    feats = encode_call_features(obs, (5, -1), None, tier="I2")
    sampled = {model.act(feats, np.array([1.0, 0.0], dtype=np.float32), deterministic=False) for _ in range(20)}
    assert {a for a, _, _ in sampled} == {0}
    assert all(lp == pytest.approx(0.0, abs=1e-6) for _, lp, _ in sampled)
    # 双梯可选时两种动作都可能被采样到
    sampled_both = {model.act(feats, np.array([1.0, 1.0], dtype=np.float32), deterministic=False)[0] for _ in range(60)}
    assert sampled_both.issubset({0, 1})


def test_gym_env_episode_conservation_and_objective():
    cfg = ElevatorConfig(capacity=9)
    env = ElevatorDispatchEnv(
        cfg=cfg, tier="I2", trips=_small_trips(), horizon_s=1800.0, forecast_fn=FC, seed=7
    )
    obs, info = env.reset(seed=7)
    assert obs.shape == (24,) and obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert info["status"] == "awaiting"
    np.testing.assert_array_equal(env.action_masks(), np.array([1.0, 1.0], dtype=np.float32))

    total_reward = 0.0
    steps = 0
    while True:
        assert env.action_masks().shape == (2,)
        obs, reward, terminated, truncated, info = env.step(int(np.argmax(env.action_masks())))
        total_reward += reward
        steps += 1
        assert obs.shape == (24,)
        if terminated or truncated:
            break
    assert terminated and not truncated
    res = info["result"]
    assert steps == info["n_decisions"] and steps > 0
    assert res["conservation_ok"] is True
    assert res["queue_integral_abs_err_s"] == 0.0
    assert res["completion_rate"] == 1.0
    assert total_reward == pytest.approx(episode_objective(res), rel=0, abs=1e-9)
    # reset 后 episode 可重跑（时间回卷/台账清空）
    obs2, info2 = env.reset(seed=7)
    assert info2["status"] == "awaiting" and obs2.shape == (24,)
    env.close()


def test_gym_env_truncation_is_safe():
    cfg = ElevatorConfig(capacity=9)
    env = ElevatorDispatchEnv(
        cfg=cfg, tier="I2", trips=_small_trips(), horizon_s=1800.0, forecast_fn=FC, max_decisions=2
    )
    env.reset(seed=3)
    for _ in range(2):
        obs, reward, terminated, truncated, info = env.step(0)
    assert truncated is True and terminated is False
    assert reward == 0.0
    env.close()


def test_ppo_policy_adapter_conservation_and_outage():
    cfg = ElevatorConfig(capacity=9)
    sim = DormElevatorSimulator(cfg=cfg)
    trips = _small_trips()
    model = PPOActorCritic(obs_dim=OBS_DIM, n_actions=2, hidden=16, device="cpu")

    pol = PPOElevatorPolicy(model, tier="I2", deterministic=True)
    res = sim.run(trips, pol, tier="I2", horizon_s=1800.0, forecast_fn=FC)
    assert res["conservation_ok"] is True
    assert res["queue_integral_abs_err_s"] == 0.0
    assert res["completion_rate"] == 1.0
    st = pol.stats()
    assert st["decision_count"] > 0
    assert st["masked_decisions"] == 0
    assert st["mean_decision_ms"] >= 0.0 and st["p95_decision_ms"] >= 0.0

    # 单梯故障降级：停用 Car 2，掩码保证绝不指派给它且剩余乘客 100% 完成
    pol_out = PPOElevatorPolicy(model, tier="I2", deterministic=True)
    res_out = sim.run(trips, pol_out, tier="I2", horizon_s=1800.0, forecast_fn=FC, disabled_cars={2})
    assert res_out["conservation_ok"] is True
    assert res_out["queue_integral_abs_err_s"] == 0.0
    assert res_out["completion_rate"] == 1.0
    assert pol_out.stats()["masked_decisions"] == 0
    assert res_out["by_core"]["middle"]["n_served"] == res_out["by_core"]["middle"]["n_trips"]


def test_fast_rollout_path_conservation():
    cfg = ElevatorConfig(capacity=9)
    trips = _small_trips()

    def _action_fn(feats, mask, meta):
        return 0 if feats[5] <= feats[13] else 1

    traj = rollout_episode(trips, _action_fn, cfg=cfg, tier="I2", horizon_s=1800.0, forecast_fn=FC)
    assert traj["n_steps"] > 0
    assert traj["states"].shape[1] == OBS_DIM
    assert traj["masks"].shape == (traj["n_steps"], 2)
    res = traj["result"]
    assert res["conservation_ok"] is True
    assert res["queue_integral_abs_err_s"] == 0.0
    assert res["completion_rate"] == 1.0
    assert traj["episode_reward"] == pytest.approx(episode_objective(res))


def test_ppo_two_episode_smoke_training():
    """快速 2-episode PPO 冒烟：reward 有限、参数被更新、两种采样路径都可用。"""
    torch.manual_seed(0)
    cfg = ElevatorConfig(capacity=9)
    trips = _small_trips()

    # (a) Gymnasium 逐步路径
    env = ElevatorDispatchEnv(cfg=cfg, tier="I2", trips=trips, horizon_s=1800.0, forecast_fn=FC)
    model = PPOActorCritic(obs_dim=OBS_DIM, n_actions=2, hidden=16, device="cpu")
    before = {k: v.clone() for k, v in model.state_dict().items()}
    trainer = MaskablePPOTrainer(model, seed=0, epochs=2, minibatch_size=64, ent_coef=0.015)
    history = trainer.train(env, n_episodes=2, episodes_per_update=2, eval_fn=None, verbose=False)
    env.close()
    assert len(history["updates"]) == 1
    upd = history["updates"][0]
    assert upd["n_samples"] > 0
    for key in ("policy_loss", "value_loss", "entropy", "approx_kl"):
        assert np.isfinite(upd[key]), key
    assert history["train_episode_reward"] and all(np.isfinite(history["train_episode_reward"]))
    changed = any(not torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert changed, "PPO 更新必须改变网络参数"

    # (b) 单线程快速滚动路径
    model2 = PPOActorCritic(obs_dim=OBS_DIM, n_actions=2, hidden=16, device="cpu")
    trainer2 = MaskablePPOTrainer(model2, seed=1, epochs=2, minibatch_size=64)
    spec = lambda _i: {"trips": trips, "forecast_fn": FC, "cfg": cfg, "tier": "I2", "horizon_s": 1800.0}  # noqa: E731
    hist2 = trainer2.train(spec, n_episodes=2, episodes_per_update=2, verbose=False)
    assert len(hist2["updates"]) == 1 and hist2["updates"][0]["n_samples"] > 0
    # 回合回报必须等于 M6 终止目标（训练日志与仿真结果同口径）
    rollout = trainer2.collect_rollout(trips, cfg=cfg, tier="I2", horizon_s=1800.0, forecast_fn=FC)
    assert rollout["episode_reward"] == pytest.approx(episode_objective(rollout["result"]))
    assert rollout["advantages"].shape[0] == rollout["n_steps"]
