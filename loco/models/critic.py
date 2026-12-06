"""Privileged multi-head critic: one value per reward component (no terrain encoder)."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _uniform_linear(n: int, fan_in: int, *shape) -> nn.ParameterList:
    """``n`` parameters with nn.Linear's default init bound 1/sqrt(fan_in)."""
    bound = 1.0 / math.sqrt(fan_in)
    return nn.ParameterList([nn.Parameter(torch.empty(*shape).uniform_(-bound, bound)) for _ in range(n)])


class MultiHeadCritic(nn.Module):
    """obs (B, obs_dim) -> values (B, num_heads).

    ``num_experts == 1``: plain obs -> H -> H -> K ELU MLP.
    ``num_experts > 1``: AME-2-style soft MoE; a router MLP gives softmax weights over E
    expert MLPs evaluated together with batched einsums. Expert weights are kept as
    per-expert 2-D parameters (stacked in forward) so Muon orthogonalizes each matrix.
    """

    def __init__(self, obs_dim: int = 497, num_heads: int = 26, hidden_dim: int = 512, num_experts: int = 4):
        super().__init__()
        self.obs_dim, self.num_heads, self.num_experts = obs_dim, num_heads, num_experts
        h, e = hidden_dim, num_experts
        if e == 1:
            self.mlp = nn.Sequential(nn.Linear(obs_dim, h), nn.ELU(), nn.Linear(h, h), nn.ELU(),
                                     nn.Linear(h, num_heads))
            return
        self.router = nn.Sequential(nn.Linear(obs_dim, h), nn.ELU(), nn.Linear(h, h), nn.ELU(), nn.Linear(h, e))
        self.w1, self.b1 = _uniform_linear(e, obs_dim, obs_dim, h), _uniform_linear(e, obs_dim, h)
        self.w2, self.b2 = _uniform_linear(e, h, h, h), _uniform_linear(e, h, h)
        self.w3, self.b3 = _uniform_linear(e, h, h, num_heads), _uniform_linear(e, h, num_heads)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if self.num_experts == 1:
            return self.mlp(obs)
        stack = lambda ps: torch.stack(list(ps))  # noqa: E731
        x = F.elu(torch.einsum("bi,eih->beh", obs, stack(self.w1)) + stack(self.b1))
        x = F.elu(torch.einsum("beh,ehk->bek", x, stack(self.w2)) + stack(self.b2))
        x = torch.einsum("beh,ehk->bek", x, stack(self.w3)) + stack(self.b3)
        gate = torch.softmax(self.router(obs).float(), dim=-1)
        return (gate.unsqueeze(-1) * x.float()).sum(1)
