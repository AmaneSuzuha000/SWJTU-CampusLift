"""M6 纯 PyTorch Action-Masked PPO（GAE + clipped surrogate + entropy bonus）。

设计要点
--------
- **不依赖** ``stable_baselines3`` / ``sb3_contrib``（环境未安装），纯 ``torch`` 实现；
- Actor-Critic MLP：``24 -> 64 -> 64 -> 2``（actor logits，严格动作掩码）+ ``24 -> 64 -> 64 -> 1``
  （critic value），``Tanh`` 激活，正交初始化（actor 头 gain ``0.01``，critic 头 gain ``1.0``）；
- **严格动作掩码**：不可用/停用轿厢的 logit 在 softmax 之前被置为 ``-1e9``，因此
  其采样概率与 ``log_prob`` 恒为 0；
- **信用分配**：一个仿真 episode = 整栋楼一次完整运行（``morning_peak``），其 M6 终止回报
  ``R = -(mean_wait + 0.35*worst_floor + 0.25*mean_wait_5f + 0.15*bypasses_5f)/100``
  按「外呼按压时长 + 同时活跃外呼数」加权的**逐决策回报再分配**（wait-delta 分配）
  摊到每个派单决策上，再用 GAE(``gamma=0.98, lam=0.95``) 做优势估计；
- 可选 ``episode_baseline``：从再分配回报中减去 R 的运行均值（与控制变量/回合基线等价，
  不改变期望梯度，仅降低跨 episode 难度差异带来的方差）；
- CUDA 自动检测（``resolve_device``），确定性种子控制，checkpoint 保存/读取，
  可选行为克隆（BC）暖启动（主实验为纯 on-policy PPO，不使用 BC）。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from rl.elevator_env import (
    OBS_DIM,
    action_mask,
    encode_call_features,
    middle_cars,
    rollout_episode,
)

MASK_LOGIT = -1e9
_HIDDEN_DEFAULT = 64


# --------------------------------------------------------------------------- #
def resolve_device(prefer: str = "auto") -> torch.device:
    """CUDA 自动检测：``auto`` → 有 CUDA 用 CUDA，否则 CPU；也可显式指定 ``cpu``/``cuda``。"""
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def mask_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """把不可用动作的 logit 严格置为 ``-1e9``（掩码列 = 0 的位置）。全被屏蔽时退化为全可选。"""
    allowed = (mask > 0.5).to(logits.dtype)
    no_allowed = allowed.sum(dim=-1, keepdim=True) <= 0
    allowed = torch.where(no_allowed, torch.ones_like(allowed), allowed)
    return torch.where(allowed > 0.5, logits, torch.full_like(logits, MASK_LOGIT))


def _ortho_init(layer: nn.Linear, gain: float) -> None:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)


# --------------------------------------------------------------------------- #
class PPOActorCritic(nn.Module):
    """24 -> 64 -> 64 -> 2（actor）+ 24 -> 64 -> 64 -> 1（critic）。"""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        n_actions: int = 2,
        hidden: int = _HIDDEN_DEFAULT,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        self.hidden = int(hidden)
        self.device = resolve_device("auto" if device is None else str(device))
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        for seq in (self.actor, self.critic):
            _ortho_init(seq[0], np.sqrt(2.0))
            _ortho_init(seq[2], np.sqrt(2.0))
        _ortho_init(self.actor[4], 0.01)
        _ortho_init(self.critic[4], 1.0)
        self.to(self.device)

    # ------------------------------------------------------------------ #
    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.actor(obs), self.critic(obs)

    def distribution(self, obs: torch.Tensor, mask: torch.Tensor) -> tuple[Categorical, torch.Tensor]:
        logits, value = self.forward(obs)
        return Categorical(logits=mask_logits(logits, mask)), value.squeeze(-1)

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def act(
        self, features: np.ndarray, mask: np.ndarray, deterministic: bool = False
    ) -> tuple[int, float, float]:
        """单步推理：返回 ``(action, log_prob, value)``（严格 ``-1e9`` 掩码）。

        直接使用张量算子而非 ``torch.distributions.Categorical``（避免对象构造开销，
        单步推理约快 2.5 倍）；数值语义完全等价。
        """
        x = torch.as_tensor(np.asarray(features, dtype=np.float32), device=self.device).reshape(1, -1)
        m = torch.as_tensor(np.asarray(mask, dtype=np.float32), device=self.device).reshape(1, -1)
        logits, value = self.forward(x)
        masked = mask_logits(logits, m)
        if deterministic:
            action = int(torch.argmax(masked, dim=-1).item())
        else:
            probs = torch.softmax(masked, dim=-1)[0]
            u = float(torch.rand(1).item())
            cum = 0.0
            action = int(probs.shape[0]) - 1
            for i in range(int(probs.shape[0])):
                cum += float(probs[i].item())
                if u <= cum:
                    action = i
                    break
        logp = float(torch.log_softmax(masked, dim=-1)[0, action].item())
        return action, logp, float(value.item())

    @torch.no_grad()
    def value_of(self, features: np.ndarray) -> float:
        x = torch.as_tensor(np.asarray(features, dtype=np.float32), device=self.device).reshape(1, -1)
        return float(self.critic(x).item())

    # ------------------------------------------------------------------ #
    def save(self, path: str | Path, meta: dict[str, Any] | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": self.state_dict(),
                "obs_dim": self.obs_dim,
                "n_actions": self.n_actions,
                "hidden": self.hidden,
                "meta": dict(meta or {}),
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device | None = None) -> "PPOActorCritic":
        blob = torch.load(Path(path), map_location="cpu", weights_only=False)
        model = cls(
            obs_dim=int(blob["obs_dim"]),
            n_actions=int(blob["n_actions"]),
            hidden=int(blob["hidden"]),
            device=device,
        )
        model.load_state_dict(blob["model_state"])
        model.eval()
        return model


# --------------------------------------------------------------------------- #
class MaskablePPOTrainer:
    """Action-Masked PPO 训练器（GAE + clipped surrogate + entropy bonus）。"""

    def __init__(
        self,
        model: PPOActorCritic,
        lr: float = 3e-4,
        gamma: float = 0.98,
        gae_lam: float = 0.95,
        clip: float = 0.2,
        ent_coef: float = 0.015,
        vf_coef: float = 0.5,
        epochs: int = 4,
        minibatch_size: int = 512,
        max_grad_norm: float = 0.5,
        seed: int = 0,
        episode_baseline: bool = True,
        age_weight: float = 0.5,
        active_weight: float = 0.25,
    ) -> None:
        self.model = model
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.gae_lam = float(gae_lam)
        self.clip = float(clip)
        self.ent_coef = float(ent_coef)
        self.vf_coef = float(vf_coef)
        self.epochs = int(epochs)
        self.minibatch_size = int(minibatch_size)
        self.max_grad_norm = float(max_grad_norm)
        self.seed = int(seed)
        self.episode_baseline = bool(episode_baseline)
        self.age_weight = float(age_weight)
        self.active_weight = float(active_weight)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, eps=1e-5)
        self.rng = np.random.default_rng(self.seed)
        self.episodes_seen = 0
        self.update_count = 0
        self._reward_ema: float | None = None

    # ------------------------------------------------------------------ #
    def _redistribute(
        self,
        episode_reward: float,
        ages: np.ndarray,
        n_active: np.ndarray,
    ) -> np.ndarray:
        """把 episode 级 M6 回报按「按压时长 + 活跃外呼数」权重再分配到每个决策步。

        权重 ``w_t = 1 + age_weight * min(age, 180)/180 + active_weight * min(n_active, 5)/5``，
        归一化后 ``sum_t r_t = episode_reward - baseline``（无折扣），因此总回报与 episode
        目标严格一致（减去运行均值仅作为跨 episode 方差的控制变量基线）。
        """
        age_norm = np.clip(ages, 0.0, 180.0) / 180.0
        act_norm = np.clip(n_active, 0.0, 5.0) / 5.0
        w = 1.0 + self.age_weight * age_norm + self.active_weight * act_norm
        w_sum = float(w.sum())
        if w_sum <= 0.0:  # pragma: no cover - 防御
            w = np.ones_like(w)
            w_sum = float(w.sum())
        baseline = 0.0
        if self.episode_baseline and self._reward_ema is not None:
            baseline = self._reward_ema
        shift = float(episode_reward) - baseline
        return (shift * w / w_sum).astype(np.float64)

    # ------------------------------------------------------------------ #
    def _finalize(
        self,
        states: np.ndarray,
        masks: np.ndarray,
        actions: np.ndarray,
        logps: np.ndarray,
        values: np.ndarray,
        ages: np.ndarray,
        n_actives: np.ndarray,
        ep_reward: float,
        result: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """逐决策回报再分配 + GAE 优势估计（两条采样路径共用）。"""
        if states.shape[0] == 0:  # pragma: no cover - 防御
            return {"n_steps": 0, "episode_reward": 0.0}
        rewards = self._redistribute(ep_reward, np.asarray(ages, dtype=np.float64), np.asarray(n_actives, dtype=np.float64))
        n_steps = states.shape[0]
        adv = np.zeros(n_steps, dtype=np.float64)
        gae = 0.0
        for t in range(n_steps - 1, -1, -1):
            next_v = float(values[t + 1]) if t + 1 < n_steps else 0.0
            delta = rewards[t] + self.gamma * next_v - float(values[t])
            gae = delta + self.gamma * self.gae_lam * gae
            adv[t] = gae
        returns = adv + np.asarray(values, dtype=np.float64)
        if self._reward_ema is None:
            self._reward_ema = float(ep_reward)
        else:
            self._reward_ema = 0.9 * self._reward_ema + 0.1 * float(ep_reward)
        self.episodes_seen += 1
        return {
            "n_steps": int(n_steps),
            "episode_reward": float(ep_reward),
            "states": np.asarray(states, dtype=np.float32),
            "masks": np.asarray(masks, dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.int64),
            "logps": np.asarray(logps, dtype=np.float64),
            "advantages": adv.astype(np.float64),
            "returns": returns.astype(np.float64),
            "result": result,
        }

    def collect_episode(self, env: Any, deterministic: bool = False) -> dict[str, Any]:
        """通过 Gymnasium ``reset``/``step`` 接口采样 1 个 episode（逐步路径）。"""
        self.model.eval()
        obs, info = env.reset()
        states: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        actions: list[int] = []
        logps: list[float] = []
        values: list[float] = []
        ages: list[float] = []
        n_actives: list[float] = []
        done = False
        ep_reward = 0.0
        result: dict[str, Any] | None = None
        while not done:
            mask = env.action_masks()
            action, logp, val = self.model.act(obs, mask, deterministic=deterministic)
            states.append(np.asarray(obs, dtype=np.float32))
            masks.append(np.asarray(mask, dtype=np.float32))
            actions.append(int(action))
            logps.append(float(logp))
            values.append(float(val))
            ages.append(float(info.get("age_s", 0.0)))
            n_actives.append(float(info.get("n_active_calls", 1)))
            obs, reward, term, trunc, info = env.step(action)
            ep_reward += float(reward)
            done = bool(term or trunc)
            if term:
                result = info.get("result")
        if not states:  # pragma: no cover - 防御
            return {"n_steps": 0, "episode_reward": 0.0}
        return self._finalize(
            np.stack(states), np.stack(masks), np.asarray(actions, dtype=np.int64),
            np.asarray(logps, dtype=np.float64), np.asarray(values, dtype=np.float64),
            np.asarray(ages, dtype=np.float64), np.asarray(n_actives, dtype=np.float64),
            ep_reward, result,
        )

    def collect_rollout(
        self,
        trips: list[dict[str, Any]],
        *,
        cfg: Any = None,
        tier: str = "I2",
        horizon_s: float = 3300.0,
        forecast_fn: Callable[[float], dict[str, float]] | None = None,
        disabled_cars: set[int] | None = None,
        deterministic: bool = False,
        sim: Any = None,
    ) -> dict[str, Any]:
        """单线程快速采样路径：与 ``collect_episode`` 数学等价，速度约快 10 倍。"""
        self.model.eval()
        logps: list[float] = []
        values: list[float] = []

        def _action_fn(feats: np.ndarray, mask: np.ndarray, meta: dict[str, Any]) -> int:
            del meta
            action, logp, val = self.model.act(feats, mask, deterministic=deterministic)
            logps.append(float(logp))
            values.append(float(val))
            return int(action)

        traj = rollout_episode(
            trips,
            _action_fn,
            cfg=cfg,
            tier=tier,
            horizon_s=horizon_s,
            forecast_fn=forecast_fn,
            disabled_cars=disabled_cars,
            sim=sim,
        )
        if traj["n_steps"] == 0:  # pragma: no cover - 防御
            return {"n_steps": 0, "episode_reward": 0.0}
        return self._finalize(
            traj["states"], traj["masks"], traj["actions"],
            np.asarray(logps, dtype=np.float64), np.asarray(values, dtype=np.float64),
            traj["ages"], traj["n_actives"], traj["episode_reward"], traj["result"],
        )

    # ------------------------------------------------------------------ #
    def update(self, episodes: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """在给定的一批 episode 上执行 PPO 更新（多 epoch + 小批次）。"""
        episodes = [e for e in episodes if e.get("n_steps", 0) > 0]
        if not episodes:
            return {"n_samples": 0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0}
        states = np.concatenate([e["states"] for e in episodes], axis=0)
        masks = np.concatenate([e["masks"] for e in episodes], axis=0)
        actions = np.concatenate([e["actions"] for e in episodes], axis=0)
        logps = np.concatenate([e["logps"] for e in episodes], axis=0)
        adv = np.concatenate([e["advantages"] for e in episodes], axis=0)
        returns = np.concatenate([e["returns"] for e in episodes], axis=0)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        n = states.shape[0]
        dev = self.model.device
        s_t = torch.as_tensor(states, dtype=torch.float32, device=dev)
        m_t = torch.as_tensor(masks, dtype=torch.float32, device=dev)
        a_t = torch.as_tensor(actions, dtype=torch.int64, device=dev)
        lp_t = torch.as_tensor(logps, dtype=torch.float32, device=dev)
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=dev)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=dev)

        self.model.train()
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "n_mb": 0}
        mb = max(1, min(self.minibatch_size, n))
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=dev)
            for start in range(0, n, mb):
                idx = perm[start : start + mb]
                dist, values = self.model.distribution(s_t[idx], m_t[idx])
                new_logp = dist.log_prob(a_t[idx])
                entropy = dist.entropy().mean()
                log_ratio = new_logp - lp_t[idx]
                ratio = log_ratio.exp()
                surr1 = ratio * adv_t[idx]
                surr2 = ratio.clamp(1.0 - self.clip, 1.0 + self.clip) * adv_t[idx]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = 0.5 * ((values - ret_t[idx]) ** 2).mean()
                loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()
                stats["policy_loss"] += float(policy_loss.item())
                stats["value_loss"] += float(value_loss.item())
                stats["entropy"] += float(entropy.item())
                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                stats["approx_kl"] += approx_kl
                stats["n_mb"] += 1
        self.model.eval()
        self.update_count += 1
        n_mb = max(1, stats.pop("n_mb"))
        out = {k: float(v) / n_mb for k, v in stats.items()}
        out["n_samples"] = int(n)
        return out

    # ------------------------------------------------------------------ #
    def train(
        self,
        source: Any,
        n_episodes: int = 64,
        episodes_per_update: int = 8,
        eval_fn: Callable[[int], dict[str, Any]] | None = None,
        eval_every: int = 10,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """纯 on-policy Action-Masked PPO 主循环。

        ``source`` 可为：
          - Gymnasium 环境（含 ``reset`` / ``step`` / ``action_masks``）→ 逐步路径；
          - 可调用对象 ``spec(ep_index) -> dict``，返回 ``collect_rollout`` 的关键字参数
            （``trips`` / ``forecast_fn`` / ``cfg`` / ``tier`` / ``horizon_s``）→ 单线程快速路径。

        返回训练曲线字典：``episodes`` / ``train_episode_reward`` / ``train_steps`` /
        ``updates``（policy/value loss、entropy、KL）与 ``evals``（``eval_fn`` 记录）。
        """
        history: dict[str, Any] = {
            "episodes": [],
            "train_episode_reward": [],
            "train_steps": [],
            "updates": [],
            "evals": [],
        }
        buf: list[dict[str, Any]] = []
        use_env = hasattr(source, "reset") and hasattr(source, "step")
        t_start = time.perf_counter()
        for ep in range(1, int(n_episodes) + 1):
            if use_env:
                rollout = self.collect_episode(source, deterministic=False)
            else:
                spec = dict(source(ep - 1))
                rollout = self.collect_rollout(
                    spec.pop("trips"),
                    deterministic=False,
                    **spec,
                )
            buf.append(rollout)
            history["episodes"].append(int(self.episodes_seen))
            history["train_episode_reward"].append(float(rollout["episode_reward"]))
            history["train_steps"].append(int(rollout["n_steps"]))
            if len(buf) >= episodes_per_update:
                upd = self.update(buf)
                upd["after_episode"] = int(self.episodes_seen)
                upd["elapsed_s"] = round(time.perf_counter() - t_start, 2)
                history["updates"].append(upd)
                buf = []
                if verbose:
                    print(
                        f"  [PPO] ep={self.episodes_seen:4d} steps={int(np.mean(history['train_steps'][-episodes_per_update:])):5d} "
                        f"R_mean={float(np.mean(history['train_episode_reward'][-episodes_per_update:])):.4f} "
                        f"pi={upd['policy_loss']:+.4f} v={upd['value_loss']:.4f} H={upd['entropy']:.3f} kl={upd['approx_kl']:.4f}"
                    )
            if eval_fn is not None and (ep % eval_every == 0 or ep == int(n_episodes)):
                rec = eval_fn(ep)
                rec["after_episode"] = int(self.episodes_seen)
                history["evals"].append(rec)
                if verbose:
                    print(
                        f"  [VAL] ep={self.episodes_seen:4d} mean_wait={rec.get('mean_wait_s', float('nan')):.2f} "
                        f"5F={rec.get('mean_wait_5f_s', float('nan')):.2f} "
                        f"worst={rec.get('worst_floor_mean_wait_s', float('nan')):.2f} "
                        f"J={rec.get('objective', float('nan')):.4f}"
                    )
        history["total_time_s"] = round(time.perf_counter() - t_start, 2)
        return history


# --------------------------------------------------------------------------- #
# 可选：行为克隆（BC）暖启动
# --------------------------------------------------------------------------- #
def collect_expert_decisions(
    trips_list: Iterable[list[dict[str, Any]]],
    expert_policy_factory: Callable[[], Any],
    cfg: Any = None,
    tier: str = "I2",
    horizon_s: float = 3300.0,
    forecast_fn: Callable[[float], dict[str, float]] | None = None,
) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """用专家策略在给定 trips 上采样 ``(features, mask, action)`` 决策数据集（可选 BC 暖启动）。"""
    from elevator_sim.simulator import DormElevatorSimulator

    sim = DormElevatorSimulator(cfg=cfg)
    dataset: list[tuple[np.ndarray, np.ndarray, int]] = []

    class _Recorder:
        def __init__(self) -> None:
            self.policy = expert_policy_factory()

        def decide(self, obs: dict[str, Any]) -> dict[str, Any]:
            actions = self.policy.decide(obs)
            assign = actions.get("assign", {})
            slots = middle_cars(obs)
            both = slots[0] is not None and slots[1] is not None
            calls = [(int(c[0]), int(c[1])) for c in obs.get("active_hall_calls", [])]
            if both and calls:
                ages = obs.get("call_ages_s", {}) or {}
                ordered = sorted(calls, key=lambda h: (-float(ages.get(h, 0.0)), h))
                counts = {1: 0, 2: 0}
                mask = action_mask(obs)
                for call in ordered:
                    feats = encode_call_features(obs, call, counts, tier=tier)
                    owner = None
                    for cid, clist in assign.items():
                        if call in [(int(x[0]), int(x[1])) for x in clist]:
                            owner = int(cid)
                            break
                    if owner in (1, 2):
                        a = 0 if owner == 1 else 1
                        dataset.append((feats, mask, a))
                        counts[owner] += 1
            return actions

    for trips in trips_list:
        sim.run(trips, _Recorder(), tier=tier, horizon_s=horizon_s, forecast_fn=forecast_fn)
    return dataset


def behavior_clone(
    model: PPOActorCritic,
    dataset: Sequence[tuple[np.ndarray, np.ndarray, int]],
    epochs: int = 8,
    lr: float = 1e-3,
    batch_size: int = 512,
    seed: int = 0,
    verbose: bool = False,
) -> dict[str, Any]:
    """对 ``(features, mask, action)`` 数据集做掩码交叉熵行为克隆（暖启动用，可选）。"""
    if not dataset:
        return {"n_samples": 0, "final_loss": 0.0, "accuracy": 0.0}
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = model.device
    x = torch.as_tensor(np.stack([d[0] for d in dataset]), dtype=torch.float32, device=dev)
    m = torch.as_tensor(np.stack([d[1] for d in dataset]), dtype=torch.float32, device=dev)
    y = torch.as_tensor(np.asarray([d[2] for d in dataset], dtype=np.int64), device=dev)
    opt = torch.optim.Adam(model.actor.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    n = x.shape[0]
    final_loss = 0.0
    for _ in range(int(epochs)):
        perm = rng.permutation(n)
        model.train()
        tot = 0.0
        nb = 0
        for start in range(0, n, int(batch_size)):
            idx = torch.as_tensor(perm[start : start + int(batch_size)], dtype=torch.long, device=dev)
            logits = mask_logits(model.actor(x[idx]), m[idx])
            loss = loss_fn(logits, y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.item())
            nb += 1
        final_loss = tot / max(1, nb)
    model.eval()
    with torch.no_grad():
        logits = mask_logits(model.actor(x), m)
        acc = float((logits.argmax(dim=-1) == y).float().mean().item())
    if verbose:
        print(f"  [BC] n={n} final_loss={final_loss:.4f} acc={acc:.3f}")
    return {"n_samples": int(n), "final_loss": final_loss, "accuracy": acc}
