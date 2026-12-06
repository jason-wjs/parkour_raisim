"""Proprioceptive encoders producing the 128-d embedding shared by all actors."""

import torch
from torch import nn


class MLP_512(nn.Module):
    """AME-2 MLP: in -> 512 -> 512 -> out with ELU."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 512), nn.ELU(), nn.Linear(512, 512), nn.ELU(),
                                 nn.Linear(512, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TeacherProprio(nn.Module):
    """Privileged single frame: [lin_vel(3), prop(75), cmd(4)] -> MLP_512 -> 128."""

    def __init__(self, prop_dim: int = 75, lin_vel_dim: int = 3, cmd_dim: int = 4, out_dim: int = 128):
        super().__init__()
        self.out_dim = out_dim
        self.mlp = MLP_512(lin_vel_dim + prop_dim + cmd_dim, out_dim)

    def forward(self, prop: torch.Tensor, cmd: torch.Tensor, lin_vel: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([lin_vel, prop, cmd], dim=-1))


class LSIOProprio(nn.Module):
    """AME-2 long/short IO hub on a (B, T, 75) history (oldest first, newest last).

    Conv1d(75->16, k5) over T -> Linear(16*(T-4) -> 64); newest 3 frames -> Linear(225 -> 60);
    concat with cmd(4) -> 128 -> MLP_512 -> 128.
    """

    def __init__(self, prop_dim: int = 75, hist_len: int = 20, cmd_dim: int = 4, out_dim: int = 128):
        super().__init__()
        assert 64 + 60 + cmd_dim == 128, "LSIO concat must be 128-d"
        self.prop_dim, self.hist_len, self.out_dim = prop_dim, hist_len, out_dim
        self.hist_encoder = nn.Sequential(
            nn.Conv1d(prop_dim, 16, kernel_size=5), nn.ELU(), nn.Flatten(),
            nn.Linear(16 * (hist_len - 4), 64), nn.ELU())
        self.recent_encoder = nn.Sequential(nn.Linear(3 * prop_dim, 60), nn.ELU())
        self.mlp = MLP_512(64 + 60 + cmd_dim, out_dim)

    def forward(self, prop_hist: torch.Tensor, cmd: torch.Tensor) -> torch.Tensor:
        b = prop_hist.shape[0]
        hist = self.hist_encoder(prop_hist.transpose(1, 2))
        recent = self.recent_encoder(prop_hist[:, -3:, :].reshape(b, 3 * self.prop_dim))
        return self.mlp(torch.cat([hist, recent, cmd], dim=-1))
