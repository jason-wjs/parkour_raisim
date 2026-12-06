"""Multi-head PPO (finite horizon, per-reward-component critic) with L/R symmetry, bf16 and Muon."""

from collections import defaultdict

import torch
from torch import nn
from torch.nn import functional as F

from loco import contract as C
from .muon import Muon
from .symmetry import mirror_critic_obs, mirror_joints, mirror_joints_abs, mirror_obs

DEFAULTS = dict(
    num_steps=24, epochs=5, num_mini_batches=4, clip=0.2, gamma=0.99, lam=0.95,
    value_coef=1.0, clipped_value_loss=True, renorm_max_value_loss=100.0,
    entropy_coef=0.004, ent_coef_decay=0.9999, min_ent_coef=0.001,
    optimizer="muon", lr=1.0e-3, lr_min=1.0e-5, lr_max=1.0e-2, weight_decay=0.0,
    schedule="adaptive", desired_kl=0.01, max_grad_norm=1.0,
    bf16=True, finite_horizon=True, normalize_advantage_per_mini_batch=False,
    critic_symmetry=True, actor_mirror_coef=0.5, actor_mirror_start_iter=0, actor_mirror_ramp_iters=200,
    actor_symmetry_aug=False,
)


ACTOR_KEYS = ("prop", "cmd", "map", "lin_vel")


def actor_inputs(obs: dict):
    """(prop, cmd, map, lin_vel) positional inputs of LocoActor from an observation dict."""
    return obs["prop"], obs["cmd"], obs.get("map"), obs.get("lin_vel")


class ObservationNoise:
    """Uniform additive actor-observation noise (AME-2 levels), on GPU.

    The map z noise is scaled by ``map_level`` in [0, 1] (curriculum, set by the trainer).
    """

    def __init__(self, ang_vel=0.2, proj_g=0.05, q=0.01, dq=1.5, lin_vel=0.1, map_z=0.05, device="cuda",
                 enabled=True, **_):
        s = C.PROP_SLICES
        scale = torch.zeros(C.PROP_DIM)
        scale[s["ang_vel"]], scale[s["proj_g"]], scale[s["q"]], scale[s["dq"]] = ang_vel, proj_g, q, dq
        k = float(enabled)
        self.prop_scale = (k * scale).to(device)
        self.lin_vel_scale, self.map_z, self.map_level = k * lin_vel, k * map_z, 1.0

    @staticmethod
    def _u(x, scale):
        return x + (2.0 * torch.rand_like(x) - 1.0) * scale

    def prop(self, p):
        return self._u(p, self.prop_scale)

    def lin_vel(self, v):
        return self._u(v, self.lin_vel_scale) if self.lin_vel_scale > 0 else v

    def map(self, m):
        amp = self.map_z * self.map_level
        if amp <= 0:
            return m
        z = self._u(m[..., 2:3], amp)
        return torch.cat([m[..., :2], z, m[..., 3:]], dim=-1)


class RolloutStorage:
    def __init__(self, num_steps, num_envs, num_actions, num_rewards, device):
        t, n, a, k = num_steps, num_envs, num_actions, num_rewards
        z = lambda *s, dtype=torch.float32: torch.zeros(*s, device=device, dtype=dtype)  # noqa: E731
        self.num_steps, self.num_envs, self.device = t, n, device
        self.obs: dict = {}
        self.actions, self.mean, self.std = z(t, n, a), z(t, n, a), z(t, n, a)
        self.log_prob = z(t, n)
        self.values, self.rewards, self.returns = z(t, n, k), z(t, n, k), z(t, n, k)
        self.ended, self.truncated = z(t, n, dtype=torch.bool), z(t, n, dtype=torch.bool)
        self.advantages = z(t, n)
        self.step = 0

    def add(self, obs, actions, log_prob, mean, std, values):
        i = self.step
        if i >= self.num_steps:
            raise RuntimeError("rollout storage overflow: call update() before more act()")
        for key, v in obs.items():
            if key not in self.obs:
                self.obs[key] = torch.zeros(self.num_steps, *v.shape, device=self.device, dtype=v.dtype)
            self.obs[key][i].copy_(v)
        self.actions[i], self.log_prob[i], self.mean[i], self.std[i], self.values[i] = \
            actions, log_prob, mean, std, values

    def minibatches(self, num_mini_batches, epochs, extra=None):
        b = self.num_steps * self.num_envs
        size = b // num_mini_batches
        flat = lambda x: x.flatten(0, 1)  # noqa: E731
        obs = {k: flat(v) for k, v in self.obs.items()}
        rest = dict(actions=flat(self.actions), old_log_prob=flat(self.log_prob), old_mean=flat(self.mean),
                    old_std=flat(self.std), values=flat(self.values), returns=flat(self.returns),
                    advantages=flat(self.advantages), **(extra or {}))
        for _ in range(epochs):
            perm = torch.randperm(b, device=self.device)
            for j in range(num_mini_batches):
                idx = perm[j * size:(j + 1) * size]
                mb = {k: v[idx] for k, v in rest.items()}
                mb["obs"] = {k: v[idx] for k, v in obs.items()}
                yield mb


class MultiHeadPPO:
    """PPO with a K-head critic (one value per reward term).

    * GAE per component on (T, N, K); combined advantage = sum_k(returns - values),
      normalized once per rollout. ``finite_horizon``: timeouts are true terminals
      (no bootstrap); otherwise timeouts bootstrap with gamma * V(s_t).
    * Critic L/R symmetry augmentation (2x batch); actor mirror loss
      ``|| mean(mirror(o)) - mirror(mean(o)) ||^2`` weighted by ``actor_mirror_coef``.
    * ``actor_symmetry_aug``: the actor (surrogate, PPO-IL targets) trains on the batch plus
      its mirror image ``(mirror(o), mirror(a), same old log-prob and advantage)``; this replaces
      the mirror loss. The adaptive LR uses the original-half KL; ``kl_mirror`` logs the rest.
    * bf16 autocast for forward + loss; fp32 weights, backward, clipping and step.
    """

    def __init__(self, actor, critic, num_envs: int, cfg: dict | None = None, device="cuda"):
        self.cfg = c = {**DEFAULTS, **(cfg or {})}
        self.device, self.device_type = device, torch.device(device).type
        self.actor, self.critic = actor.to(device), critic.to(device)
        params = list(self.actor.parameters()) + list(self.critic.parameters())
        if c["optimizer"] == "muon":
            self.optimizer = Muon(params, lr=c["lr"], weight_decay=c["weight_decay"])
        elif c["optimizer"] == "adamw":
            self.optimizer = torch.optim.AdamW(params, lr=c["lr"], weight_decay=c["weight_decay"])
        else:
            raise ValueError(f"optimizer must be muon|adamw, got {c['optimizer']!r}")
        self.storage = RolloutStorage(c["num_steps"], num_envs, actor.num_actions, critic.num_heads, device)
        self.lr, self.entropy_coef, self.update_cnt = c["lr"], c["entropy_coef"], 0
        self.amp = bool(c["bf16"]) and self.device_type == "cuda"

    def _autocast(self):
        return torch.amp.autocast(self.device_type, dtype=torch.bfloat16, enabled=self.amp)

    def set_lr(self, lr: float):
        self.lr = lr
        for g in self.optimizer.param_groups:
            g["lr"] = lr

    # ------------------------------------------------------------------ rollout
    @torch.no_grad()
    def act(self, obs: dict) -> torch.Tensor:
        with self._autocast():
            mean = self.actor(*actor_inputs(obs)).float()
            values = self.critic(obs["critic"]).float()
        std = self.actor.std.detach().expand_as(mean)
        actions = mean + std * torch.randn_like(mean)
        self.storage.add(obs, actions, self.actor.log_prob(mean, actions), mean, std, values)
        return actions

    def process_env_step(self, rewards_k, done, truncated):
        s = self.storage
        s.rewards[s.step], s.ended[s.step], s.truncated[s.step] = rewards_k, done | truncated, truncated
        s.step += 1

    @torch.no_grad()
    def compute_returns(self, last_obs: dict):
        s, g, lam = self.storage, self.cfg["gamma"], self.cfg["lam"]
        with self._autocast():
            next_v = self.critic(last_obs["critic"]).float()
        rewards = s.rewards
        if not self.cfg["finite_horizon"]:
            rewards = rewards + g * s.values * s.truncated.unsqueeze(-1)
        adv = torch.zeros_like(next_v)
        for t in reversed(range(s.num_steps)):
            alive = (~s.ended[t]).float().unsqueeze(-1)
            delta = rewards[t] + g * alive * next_v - s.values[t]
            adv = delta + g * lam * alive * adv
            s.returns[t] = adv + s.values[t]
            next_v = s.values[t]
        a = (s.returns - s.values).sum(-1)
        s.advantages = a if self.cfg["normalize_advantage_per_mini_batch"] else (a - a.mean()) / (a.std() + 1e-8)

    # ------------------------------------------------------------------ hooks (PPO-IL)
    def _on_update_start(self):
        pass

    def rl_coef(self) -> float:
        return 1.0

    def _pre_minibatch(self, obs):
        return None

    def _extra_loss(self, targets, mean, local, glob):
        return None, {}

    # ------------------------------------------------------------------ update
    def update(self) -> dict:
        c = self.cfg
        self.update_cnt += 1
        self._on_update_start()
        rl_coef = self.rl_coef()
        stats = defaultdict(list)
        sym_aug = c["actor_symmetry_aug"]
        m_start, m_ramp = int(c["actor_mirror_start_iter"]), max(1, int(c["actor_mirror_ramp_iters"]))
        mirror_coef = c["actor_mirror_coef"] * min(1.0, max(0.0, (self.update_cnt - m_start) / m_ramp)) \
            if self.update_cnt > m_start else 0.0
        mirror = mirror_coef > 0 and not sym_aug
        extra_mb = None
        if sym_aug:
            # Evaluate the frozen pre-update policy on mirrored obs so ratio == 1.0 at epoch 0
            # (reusing unmirrored old_log_prob creates a one-sided gradient that inflates action std).
            with torch.no_grad(), self._autocast():
                flat_obs = {k: v.flatten(0, 1) for k, v in self.storage.obs.items() if k != "critic"}
                flat_act = self.storage.actions.flatten(0, 1)
                total = flat_act.shape[0]
                chunk = max(1, total // c["num_mini_batches"])
                lp_parts = []
                for s0 in range(0, total, chunk):
                    m_o = mirror_obs({k: v[s0:s0 + chunk] for k, v in flat_obs.items()})
                    m_mean = self.actor(*actor_inputs(m_o)).float()
                    lp_parts.append(self.actor.log_prob(m_mean, mirror_joints(flat_act[s0:s0 + chunk])))
                extra_mb = {"old_log_prob_m": torch.cat(lp_parts)}
        for mb in self.storage.minibatches(c["num_mini_batches"], c["epochs"], extra=extra_mb):
            obs, b = mb["obs"], mb["actions"].shape[0]
            actions, old_lp, old_mean, old_std = mb["actions"], mb["old_log_prob"], mb["old_mean"], mb["old_std"]
            adv = mb["advantages"]
            if c["normalize_advantage_per_mini_batch"]:
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            a_obs = obs
            if sym_aug:
                m_obs = mirror_obs({k: v for k, v in obs.items() if k != "critic"})
                a_obs = {k: torch.cat([obs[k], v]) for k, v in m_obs.items()}
                del m_obs
                actions = torch.cat([actions, mirror_joints(actions)])
                old_lp, adv = torch.cat([old_lp, mb["old_log_prob_m"]]), torch.cat([adv, adv])
                old_mean = torch.cat([old_mean, mirror_joints(old_mean)])
                old_std = torch.cat([old_std, mirror_joints_abs(old_std)])
            n = actions.shape[0]
            targets = self._pre_minibatch(a_obs)
            with self._autocast():
                a_in = actor_inputs(a_obs)
                if mirror:
                    m_in = actor_inputs(mirror_obs({k: obs[k] for k in ACTOR_KEYS if k in obs}))
                    a_in = tuple(None if x is None else torch.cat([x, y]) for x, y in zip(a_in, m_in))
                mean_all, local, glob, aux = self.actor(*a_in, return_latent=True)
                mean_all = mean_all.float()
                mean = mean_all[:n]
                log_prob = self.actor.log_prob(mean, actions)
                entropy = self.actor.entropy()
                loss = torch.zeros((), device=self.device)
                if rl_coef > 0:
                    ratio = torch.exp(torch.clamp(log_prob - old_lp, -20.0, 20.0))
                    surrogate = torch.max(-adv * ratio, -adv * ratio.clamp(1 - c["clip"], 1 + c["clip"])).mean()
                    loss = loss + rl_coef * (surrogate - self.entropy_coef * entropy)
                    stats["surrogate"].append(surrogate.detach())
                # critic (L/R augmented)
                cobs, ret, old_v = obs["critic"], mb["returns"], mb["values"]
                if c["critic_symmetry"]:
                    cobs = torch.cat([cobs, mirror_critic_obs(cobs)])
                values = self.critic(cobs).float()
                value_loss = (values[:b] - ret).square()
                if c["clipped_value_loss"]:
                    v_clip = old_v + (values[:b] - old_v).clamp(-c["clip"], c["clip"])
                    value_loss = torch.max(value_loss, (v_clip - ret).square())
                value_loss = value_loss.mean()
                if c["critic_symmetry"]:
                    value_loss = 0.5 * (value_loss + F.mse_loss(values[b:], ret))
                cap = c["renorm_max_value_loss"]
                if cap:
                    value_loss = value_loss * torch.clamp(cap / value_loss.detach(), max=1.0)
                loss = loss + c["value_coef"] * value_loss
                if aux is not None:
                    loss = loss + aux.float()
                    stats["aux"].append(aux.detach().float())
                if mirror_coef > 0:
                    mirror_loss = F.mse_loss(mean[b:], mirror_joints(mean[:b])) if sym_aug else F.mse_loss(
                        mean_all[n:], mirror_joints(mean))
                    loss = loss + mirror_coef * mirror_loss
                    stats["mirror"].append(mirror_loss.detach())
                extra, extra_stats = self._extra_loss(
                    targets, mean, None if local is None else local[:n].float(),
                    None if glob is None else glob[:n].float())
                if extra is not None:
                    loss = loss + extra
                for k, v in extra_stats.items():
                    stats[k].append(v.detach())

            if rl_coef > 0 and c["schedule"] == "adaptive" and c["desired_kl"]:
                with torch.no_grad():
                    kl_all = self.actor.kl_divergence(old_mean, old_std, mean.detach(),
                                                      self.actor.std.detach().expand_as(mean))
                # The mirrored half measures policy asymmetry, not step size: schedule on the original half.
                kl = kl_all[:b].mean().item()
                if sym_aug:
                    stats["kl_mirror"].append(kl_all[b:].mean())
                if kl > 2.0 * c["desired_kl"]:
                    self.set_lr(max(c["lr_min"], self.lr / 1.5))
                elif 0.0 < kl < 0.5 * c["desired_kl"]:
                    self.set_lr(min(c["lr_max"], self.lr * 1.5))
                stats["kl"].append(torch.tensor(kl))

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), c["max_grad_norm"])
            nn.utils.clip_grad_norm_(self.critic.parameters(), c["max_grad_norm"])
            self.optimizer.step()
            stats["value"].append(value_loss.detach())
            stats["entropy"].append(entropy.detach())
            stats["loss"].append(loss.detach())

        self.storage.step = 0
        self.entropy_coef = max(c["min_ent_coef"], self.entropy_coef * c["ent_coef_decay"])
        out = {k: torch.stack([x.float().cpu() for x in v]).mean().item() for k, v in stats.items()}
        out.update(lr=self.lr, entropy_coef=self.entropy_coef, rl_coef=rl_coef, action_std=self.actor.std.mean().item())
        return out

    # ------------------------------------------------------------------ checkpoint
    def state_dict(self) -> dict:
        return dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                    optimizer=self.optimizer.state_dict(), lr=self.lr, entropy_coef=self.entropy_coef,
                    update_cnt=self.update_cnt)

    def load_state_dict(self, sd: dict, load_optimizer: bool = True):
        self.actor.load_state_dict(sd["actor"])
        ckpt_heads = sd["critic"]["b3.0"].shape[-1] if "b3.0" in sd["critic"] else sd["critic"]["mlp.4.bias"].shape[-1]
        if ckpt_heads != self.critic.num_heads:
            raise ValueError(
                f"checkpoint critic has {ckpt_heads} reward heads, expected {self.critic.num_heads}; "
                "start a fresh run when the reward contract changes")
        self.critic.load_state_dict(sd["critic"])
        if load_optimizer and "optimizer" in sd:
            self.optimizer.load_state_dict(sd["optimizer"])
            self.set_lr(sd.get("lr", self.lr))
            self.entropy_coef = sd.get("entropy_coef", self.entropy_coef)
            self.update_cnt = sd.get("update_cnt", 0)
