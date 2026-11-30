"""Unified locomotion actor: proprio hub + pluggable terrain encoder + Gaussian head."""

import copy
import math
from typing import Optional, Tuple

import torch
from torch import nn

from .encoders import build_encoder
from .proprio import MLP_512, LSIOProprio, TeacherProprio

Tensor = torch.Tensor
LOG_2PI_E = 0.5 * math.log(2.0 * math.pi * math.e)


class LocoActor(nn.Module):
    """``mode="teacher"``: prop (B,75) + lin_vel (B,3) + cmd -> TeacherProprio.
    ``mode="student"``: prop history (B,T,75) + cmd -> LSIOProprio (no lin_vel).

    Head input is [local, prop_emb(128), global] (AME-2 order); absent parts are skipped.
    The action distribution is N(mean, exp(log_std)) with a state-independent log_std.
    """

    def __init__(self, mode: str = "teacher", encoder_name: str = "none", dmap: int = 3, hist_len: int = 20,
                 init_noise_std: float = 1.0, num_actions: int = 23, prop_dim: int = 75, cmd_dim: int = 4,
                 **enc_kwargs):
        super().__init__()
        if mode not in ("teacher", "student"):
            raise ValueError(f"mode must be teacher|student, got {mode!r}")
        self.mode, self.encoder_name, self.dmap, self.hist_len = mode, encoder_name, dmap, hist_len
        self.num_actions = num_actions
        self.proprio = (TeacherProprio(prop_dim, 3, cmd_dim) if mode == "teacher"
                        else LSIOProprio(prop_dim, hist_len, cmd_dim))
        self.encoder = build_encoder(encoder_name, dmap, **enc_kwargs)
        self.local_dim, self.global_dim = self.encoder.local_dim, self.encoder.global_dim
        self.head = MLP_512(self.local_dim + self.proprio.out_dim + self.global_dim, num_actions)
        self.log_std = nn.Parameter(torch.full((num_actions,), math.log(init_noise_std)))

    @classmethod
    def from_config(cls, a: dict) -> "LocoActor":
        """Build from the ``actor:`` config section."""
        return cls(mode=a.get("mode", "teacher"), encoder_name=a.get("encoder", "none"), dmap=a.get("dmap", 3),
                   hist_len=a.get("hist_len", 20), init_noise_std=a.get("init_noise_std", 1.0),
                   **(a.get("encoder_kwargs") or {}))

    @property
    def uses_map(self) -> bool:
        return self.encoder_name != "none"

    def forward(self, prop: Tensor, cmd: Tensor, map_4d: Optional[Tensor] = None, lin_vel: Optional[Tensor] = None,
                return_latent: bool = False):
        """Action mean, or (mean, local, global, aux_loss) with ``return_latent``."""
        if self.mode == "teacher":
            assert lin_vel is not None, "teacher actor needs lin_vel"
            emb = self.proprio(prop, cmd, lin_vel)
        else:
            emb = self.proprio(prop, cmd)
        local, glob, aux = self.encoder(emb, map_4d)
        feats = [emb]
        if local is not None:
            feats.insert(0, local)
        if glob is not None:
            feats.append(glob)
        mean = self.head(torch.cat(feats, dim=-1))
        if return_latent:
            return mean, local, glob, aux
        return mean

    # ---- Gaussian policy helpers (fp32) ----
    @property
    def std(self) -> Tensor:
        return self.log_std.exp()

    def act_stochastic(self, *inputs, **kw) -> Tuple[Tensor, Tensor, Tensor]:
        """Sample: returns (actions, log_prob [B], mean)."""
        mean = self.forward(*inputs, **kw).float()
        actions = mean + self.std * torch.randn_like(mean)
        return actions, self.log_prob(mean, actions), mean

    def log_prob(self, mean: Tensor, actions: Tensor) -> Tensor:
        z = (actions - mean) / self.std
        return (-0.5 * z.square() - self.log_std - 0.5 * math.log(2 * math.pi)).sum(-1)

    def entropy(self) -> Tensor:
        """Entropy of the (state-independent) distribution, summed over actions."""
        return (LOG_2PI_E + self.log_std).sum()

    @staticmethod
    def kl_divergence(old_mean: Tensor, old_std: Tensor, new_mean: Tensor, new_std: Tensor) -> Tensor:
        """KL(old || new) per sample, summed over actions."""
        return (torch.log(new_std / old_std) + (old_std.square() + (old_mean - new_mean).square())
                / (2.0 * new_std.square()) - 0.5).sum(-1)

    def export_module(self, with_latent: bool = False) -> nn.Module:
        """Deterministic, tensor-in/tensor-out copy for TorchScript / ONNX (see ``ExportedActor``)."""
        return ExportedActor(self, with_latent).eval()


class ExportedActor(nn.Module):
    """forward(prop, cmd, map_4d, lin_vel) -> actions [or (actions, local, global)].

    Always the same 4 inputs (unused ones are ignored, pass zeros): prop is (B,75) for a
    teacher or (B,T,75) for a student; map_4d is (B,26,15,dmap); lin_vel is (B,3).
    Absent latents are returned as (B,0) tensors.
    """

    def __init__(self, actor: LocoActor, with_latent: bool = False):
        super().__init__()
        self.mode, self.encoder_name, self.dmap = actor.mode, actor.encoder_name, actor.dmap
        self.hist_len, self.with_latent = actor.hist_len, with_latent
        self.is_teacher, self.uses_map = actor.mode == "teacher", actor.uses_map
        self.proprio = copy.deepcopy(actor.proprio)
        self.encoder = copy.deepcopy(actor.encoder)
        self.head = copy.deepcopy(actor.head)

    def forward(self, prop: Tensor, cmd: Tensor, map_4d: Tensor, lin_vel: Tensor):
        if self.is_teacher:
            emb = self.proprio(prop, cmd, lin_vel)
        else:
            emb = self.proprio(prop, cmd)
        local, glob, _aux = self.encoder(emb, map_4d)
        b = emb.shape[0]
        empty = emb.new_zeros(b, 0)
        local_t = local if local is not None else empty
        glob_t = glob if glob is not None else empty
        actions = self.head(torch.cat([local_t, emb, glob_t], dim=-1))
        if self.with_latent:
            return actions, local_t, glob_t
        return actions
