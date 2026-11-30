"""PPO + teacher-student distillation (AME-2 PPO_IL) on top of MultiHeadPPO.

Loss = rl_coef * (surrogate - ent * H) + value_coef * V + imitation_coef * NLL(a_teacher | student)
       + repr_coef * (MSE(local_S, local_T) + MSE(global_S, global_T)) + aux + mirror.
``rl_coef`` is 0 until ``rl_switch_point`` updates, then the LR switches to ``switched_lr``
and PPO fine-tuning (with the adaptive-KL schedule) is enabled.

When a teacher checkpoint was trained with a different ``env.q0`` / ``env.action_scale`` than the
student env (``student_q0`` / ``student_action_scale``), its proprioception is re-centred on the
teacher nominal and its actions are converted into the student action space.
"""

import numpy as np
import torch
from torch.nn import functional as F

from loco import contract as C
from loco.models.actor import LocoActor
from .ppo import MultiHeadPPO

IL_DEFAULTS = dict(teacher_path=None, imitation_coef=0.02, repr_coef=0.2, rl_switch_point=4001, switched_lr=1.0e-5,
                   student_q0=None, student_action_scale=None)


def _load_teacher(path: str, device="cuda"):
    """-> (frozen teacher, teacher env cfg or None for TorchScript exports)."""
    env_cfg = None
    try:
        teacher = torch.jit.load(path, map_location=device)
    except RuntimeError:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        actor = LocoActor.from_config(ckpt["cfg"]["actor"])
        actor.load_state_dict(ckpt["actor"])
        teacher = actor.export_module(with_latent=True)
        env_cfg = ckpt["cfg"].get("env", {})
    teacher = teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher, env_cfg


def load_teacher(path: str, device="cuda") -> torch.nn.Module:
    """Frozen teacher: forward(prop, cmd, map_4d, lin_vel) -> (actions, local, global).

    Accepts a TorchScript export (``ExportedActor(with_latent=True)``) or a train.py
    checkpoint (``{"actor": state_dict, "cfg": cfg}``)."""
    return _load_teacher(path, device)[0]


class PPOIL(MultiHeadPPO):
    """Student obs keys: prop (B,T,75), cmd, map; teacher obs keys: teacher_prop (B,75),
    teacher_lin_vel, teacher_map (B,26,15,3) (cmd is shared)."""

    def __init__(self, actor, critic, num_envs: int, cfg: dict | None = None, device="cuda", teacher=None):
        cfg = {**IL_DEFAULTS, **(cfg or {})}
        super().__init__(actor, critic, num_envs, cfg, device)
        teacher_env = None
        if teacher is None:
            teacher, teacher_env = _load_teacher(cfg["teacher_path"], device)
        self.teacher = teacher
        q0_s = np.asarray(C.Q0 if cfg["student_q0"] is None else cfg["student_q0"], dtype=np.float32)
        scale_s = float(C.ACTION_SCALE if cfg["student_action_scale"] is None else cfg["student_action_scale"])
        # TorchScript exports and injected teachers carry no env cfg: assume the student's joint frame.
        q0_t, scale_t = q0_s, scale_s
        if teacher_env is not None:
            q0_t = np.asarray(teacher_env.get("q0", C.Q0), dtype=np.float32)
            scale_t = float(teacher_env.get("action_scale", C.ACTION_SCALE))
        self._remap = None
        if not (np.allclose(q0_t, q0_s, atol=1e-6) and np.isclose(scale_t, scale_s)):
            print(f"[PPOIL] teacher q0/action_scale differ from the student (max |dq0| "
                  f"{np.abs(q0_t - q0_s).max():.3f} rad, scale {scale_t} -> {scale_s}): remapping teacher I/O")
            t = lambda x: torch.as_tensor(x, device=device)  # noqa: E731
            self._remap = (t(q0_s), t(q0_t), scale_s, scale_t)

    def _on_update_start(self):
        if self.update_cnt == self.cfg["rl_switch_point"]:
            print(f"[PPOIL] switch point {self.update_cnt}: RL on, lr -> {self.cfg['switched_lr']}")
            self.set_lr(self.cfg["switched_lr"])

    def rl_coef(self) -> float:
        return 1.0 if self.update_cnt >= self.cfg["rl_switch_point"] else 0.0

    @torch.no_grad()
    def _pre_minibatch(self, obs):
        prop = obs["teacher_prop"]
        if self._remap is not None:
            q0_s, q0_t, scale_s, scale_t = self._remap
            s = C.PROP_SLICES
            prop = prop.clone()
            prop[..., s["q"]] += q0_s - q0_t
            prop[..., s["last_action"]] = (q0_s + scale_s * prop[..., s["last_action"]] - q0_t) / scale_t
        tmap = obs.get("teacher_map")
        if tmap is None:
            tmap = prop.new_zeros(prop.shape[0], *C.MAP_SHAPE, C.TEACHER_MAP_DIM)
        a, local, glob = self.teacher(prop, obs["cmd"], tmap, obs["teacher_lin_vel"])
        a = a.float()
        if self._remap is not None:
            a = (q0_t + scale_t * a - q0_s) / scale_s
        return a, local.float(), glob.float()

    def _extra_loss(self, targets, mean, local, glob):
        a_t, local_t, glob_t = targets
        imit = -self.actor.log_prob(mean, a_t).mean()
        repr_loss = torch.zeros((), device=mean.device)
        if local is not None and local.shape == local_t.shape:
            repr_loss = repr_loss + F.mse_loss(local, local_t)
        if glob is not None and glob.shape == glob_t.shape:
            repr_loss = repr_loss + F.mse_loss(glob, glob_t)
        loss = self.cfg["imitation_coef"] * imit + self.cfg["repr_coef"] * repr_loss
        return loss, {"imitation": imit, "representation": repr_loss}
