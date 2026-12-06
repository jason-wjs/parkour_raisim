"""Pluggable terrain encoders with one signature:

    forward(prop_emb [B,128], map_4d [B,H,W,C]) -> (local_feat, global_feat, aux_loss)

``local_dim`` / ``global_dim`` tell the actor how wide its head input is (0 means the
corresponding output is ``None``). ``aux_loss`` is an already-weighted scalar or ``None``.
Map channels: [x, y, z(+0.74 offset), (log_unc)] on the yaw-aligned 26x15 grid,
rows = x in [-0.5, 1.5] m, cols = y in [-0.56, 0.56] m.
"""

from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .proprio import MLP_512

Tensor = torch.Tensor
EncOut = Tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor]]


@torch.jit.unused
def _mha_math_kernel(mha: nn.MultiheadAttention, q: Tensor, kv: Tensor) -> Tensor:
    # bf16 fused SDPA backward faults for head_dim 3 at large batch*heads; math is exact everywhere.
    with sdpa_kernel(SDPBackend.MATH):
        return mha(q, kv, kv, need_weights=False)[0]


def mha_math(mha: nn.MultiheadAttention, q: Tensor, kv: Tensor) -> Tensor:
    if torch.jit.is_scripting():
        return mha(q, kv, kv, need_weights=False)[0]
    return _mha_math_kernel(mha, q, kv)


class NullEncoder(nn.Module):
    """Blind policy: no terrain features."""

    local_dim, global_dim = 0, 0

    def forward(self, prop_emb: Tensor, map_4d: Optional[Tensor] = None) -> EncOut:
        return None, None, None


class _AME2Local(nn.Module):
    """AME-2 per-cell features: FC(all C -> 16) || CNN(z[,unc] -> 8 -> 48, k5) -> Linear(64 -> 96)."""

    def _build_local(self, dmap: int):
        self.dmap = dmap
        self.fc_part = nn.Sequential(nn.Linear(dmap, 16), nn.ELU())
        self.cnn_part = nn.Sequential(
            nn.Conv2d(dmap - 2, 8, kernel_size=5, padding=2), nn.ELU(),
            nn.Conv2d(8, 48, kernel_size=5, padding=2), nn.ELU())
        self.local_proj = nn.Sequential(nn.Linear(16 + 48, 96), nn.ELU())

    def _local(self, m: Tensor) -> Tensor:
        b, h, w = m.shape[0], m.shape[1], m.shape[2]
        fc = self.fc_part(m)
        cnn = self.cnn_part(m[..., 2:].permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return self.local_proj(torch.cat([fc, cnn], dim=-1)).reshape(b, h * w, 96)


class AME2DenseEncoder(_AME2Local):
    """AME-2 teacher encoder: max-pooled global context (64) + 32-head MHA over all cells (96)."""

    local_dim, global_dim = 96, 64

    def __init__(self, dmap: int = 3, num_heads: int = 32, prop_dim: int = 128):
        super().__init__()
        self._build_local(dmap)
        self.global_pool_mlp = nn.Sequential(nn.Linear(96, 64), nn.ELU(), nn.Linear(64, 64))
        self.query_mlp = MLP_512(prop_dim + 64, 96)
        self.mha = nn.MultiheadAttention(96, num_heads, batch_first=True)

    def forward(self, prop_emb: Tensor, map_4d: Optional[Tensor] = None) -> EncOut:
        assert map_4d is not None
        local = self._local(map_4d)
        glob = torch.amax(self.global_pool_mlp(local), dim=1)
        query = self.query_mlp(torch.cat([prop_emb, glob], dim=-1)).unsqueeze(1)
        return mha_math(self.mha, query, local).squeeze(1), glob, None


class AME2GazeEncoder(_AME2Local):
    """TAGA-style active gaze (arXiv:2606.05880) with AME-2 crop attention.

    Stage 1: dilated 3x3 CNN over the whole map -> spatial max-pool -> 64-d context;
    gaze head on [context; prop_emb] -> crop center in (0,1)^2. A crop_x x crop_y
    window is cut with a straight-through crop (forward: exact integer-aligned values,
    backward: bilinear gradients w.r.t. the center). Stage 2: AME-2 cell features on
    the crop + 32-head MHA. ``aux_loss`` is the TAGA L_roi boundary hinge.
    """

    local_dim, global_dim = 96, 64

    def __init__(self, dmap: int = 3, map_shape=(26, 15), crop_x: int = 12, crop_y: int = 10,
                 num_heads: int = 32, roi_coef: float = 0.01, roi_margin: float = 0.45, prop_dim: int = 128):
        super().__init__()
        if crop_x > map_shape[0] or crop_y > map_shape[1]:
            raise ValueError(f"gaze crop {crop_x}x{crop_y} exceeds map {tuple(map_shape)}")
        self.crop_x, self.crop_y = crop_x, crop_y
        self.roi_coef, self.roi_margin = roi_coef, roi_margin
        self._build_local(dmap)
        self.global_cnn = nn.Sequential(
            nn.Conv2d(dmap, 8, kernel_size=3), nn.ELU(),
            nn.Conv2d(8, 32, kernel_size=3, dilation=2), nn.ELU())
        self.global_proj = nn.Sequential(nn.Linear(32, 64), nn.ELU())
        self.gaze_head = nn.Sequential(nn.Linear(64 + prop_dim, 64), nn.ELU(), nn.Linear(64, 2))
        self.query_mlp = MLP_512(prop_dim + 64, 96)
        self.mha = nn.MultiheadAttention(96, num_heads, batch_first=True)

    def _window(self, cx: Tensor, cy: Tensor, h: int, w: int) -> Tuple[Tensor, Tensor]:
        ox = torch.clamp(torch.round(cx - (self.crop_x - 1) / 2.0).long(), 0, h - self.crop_x)
        oy = torch.clamp(torch.round(cy - (self.crop_y - 1) / 2.0).long(), 0, w - self.crop_y)
        return ox, oy

    def _hard_crop(self, m: Tensor, cx: Tensor, cy: Tensor) -> Tensor:
        b, h, w, c = m.shape[0], m.shape[1], m.shape[2], m.shape[3]
        ox, oy = self._window(cx, cy, h, w)
        rows = ox.unsqueeze(1) + torch.arange(self.crop_x, device=m.device).unsqueeze(0)
        cols = oy.unsqueeze(1) + torch.arange(self.crop_y, device=m.device).unsqueeze(0)
        idx = (rows.unsqueeze(2) * w + cols.unsqueeze(1)).reshape(b, -1, 1).expand(-1, -1, c)
        return m.reshape(b, h * w, c).gather(1, idx).reshape(b, self.crop_x, self.crop_y, c)

    @torch.jit.unused
    def _ste_crop(self, m: Tensor, cx: Tensor, cy: Tensor) -> Tensor:
        b, h, w, _ = m.shape
        hard = self._hard_crop(m, cx, cy)
        u = torch.arange(self.crop_x, device=m.device, dtype=cx.dtype) - (self.crop_x - 1) / 2.0
        v = torch.arange(self.crop_y, device=m.device, dtype=cy.dtype) - (self.crop_y - 1) / 2.0
        px = (cx.view(b, 1, 1) + u.view(1, -1, 1)).expand(b, self.crop_x, self.crop_y)
        py = (cy.view(b, 1, 1) + v.view(1, 1, -1)).expand(b, self.crop_x, self.crop_y)
        grid = torch.stack([2.0 * py / (w - 1) - 1.0, 2.0 * px / (h - 1) - 1.0], dim=-1)
        # native kernel: cuDNN's grid sampler fails beyond ~1e5 rows (large PPO minibatches)
        with torch.backends.cudnn.flags(enabled=False):
            soft = F.grid_sample(m.permute(0, 3, 1, 2), grid.to(m.dtype), mode="bilinear",
                                 align_corners=True).permute(0, 2, 3, 1)
        return hard + (soft - soft.detach())  # forward == hard crop bitwise

    def gaze(self, prop_emb: Tensor, map_4d: Tensor) -> Tuple[Tensor, Tensor]:
        """Return (global_feat [B,64], r [B,2] in (0,1)^2)."""
        pooled = torch.amax(self.global_cnn(map_4d.permute(0, 3, 1, 2)).flatten(2), dim=2)
        glob = self.global_proj(pooled)
        r = torch.sigmoid(self.gaze_head(torch.cat([glob, prop_emb], dim=-1)).float())
        return glob, r

    def forward(self, prop_emb: Tensor, map_4d: Optional[Tensor] = None) -> EncOut:
        assert map_4d is not None
        h, w = map_4d.shape[1], map_4d.shape[2]
        glob, r = self.gaze(prop_emb, map_4d)
        cx = (self.crop_x - 1) / 2.0 + r[:, 0] * float(h - self.crop_x)
        cy = (self.crop_y - 1) / 2.0 + r[:, 1] * float(w - self.crop_y)
        if torch.jit.is_scripting():
            patch = self._hard_crop(map_4d, cx, cy)
        elif self.training and torch.is_grad_enabled():
            patch = self._ste_crop(map_4d, cx, cy)
        else:
            patch = self._hard_crop(map_4d, cx, cy)
        local = self._local(patch)
        query = self.query_mlp(torch.cat([prop_emb, glob], dim=-1)).unsqueeze(1)
        attn = mha_math(self.mha, query, local).squeeze(1)
        aux = self.roi_coef * ((r - 0.5).abs() - self.roi_margin).clamp(min=0.0).square().mean()
        return attn, glob, aux


# ----------------------------------------------------------------------------
# DELTA (equations 5-14), generalized to an arbitrary metric grid and C in {3, 4}
# ----------------------------------------------------------------------------
def _mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.ELU(), nn.Linear(h, o))


def _patch_offsets(size: int, res: float) -> Tensor:
    axis = (torch.arange(size, dtype=torch.float32) - size // 2) * res
    return torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1).reshape(-1, 2)


def _sample_patches(terrain: Tensor, centers: Tensor, offsets: Tensor, half: Tensor) -> Tuple[Tensor, Tensor]:
    """Sample normalized [B,C,H,W] maps at metric (x,y) centers [B,heads,points,2] (relative to
    the grid center) plus metric offsets [P,2]. Rows (H) are x, cols (W) are y, so grid_sample
    gets (y/y_half, x/x_half). Returns per-pixel features [B,heads,points,P,C-2] = (z - z_center
    [, log_unc]) and the center sample [B,heads,points,C]."""
    b, nh, npt = centers.shape[0], centers.shape[1], centers.shape[2]
    p, c = offsets.shape[0], terrain.shape[1]
    loc = centers.unsqueeze(-2) + offsets
    grid = torch.stack((loc[..., 1] / half[1], loc[..., 0] / half[0]), dim=-1).reshape(b, nh * npt, p, 2)
    patches = F.grid_sample(terrain, grid.to(terrain.dtype), mode="bilinear", padding_mode="zeros",
                            align_corners=True)
    patches = patches.permute(0, 2, 3, 1).reshape(b, nh, npt, p, c)
    center = patches[:, :, :, p // 2, :]
    rel_z = (patches[..., 2] - center[..., 2].unsqueeze(-1)).unsqueeze(-1)
    pix = torch.cat([rel_z, patches[..., 3:]], dim=-1) if c > 3 else rel_z
    return pix, center


class _DeltaLayer(nn.Module):
    def __init__(self, adaptive: bool, dmap: int):
        super().__init__()
        pc, feat = dmap - 2, 64 - dmap  # per-pixel channels; token = feat || center sample (64)
        self.adaptive = adaptive
        self.offset = nn.Linear(64, 4 * 8 * 2, bias=False)               # eq. 5
        self.scout = _mlp(9 * pc, 64, feat)                               # eq. 6
        self.refine = _mlp(128, 64, 2)                                    # eq. 7
        mask = torch.zeros(9, 9, dtype=torch.bool)
        mask[3:6, 3:6] = True
        if adaptive:                                                      # eqs. 8-10
            self.center = _mlp(9 * pc, 64, feat)
            self.context = _mlp(72 * pc, 64, feat)
            self.context_projection = nn.Linear(feat, feat, bias=False)
            self.gate = nn.Linear(2 * feat, 1)
        self.register_buffer("center_indices", mask.flatten().nonzero().flatten(), persistent=False)
        self.register_buffer("context_indices", (~mask).flatten().nonzero().flatten(), persistent=False)
        self.key = nn.Linear(64, 16, bias=False)                          # eq. 12 (shared over heads)
        self.value = nn.Linear(64, 16, bias=False)
        self.output = nn.Linear(64, 64, bias=False)                       # eqs. 13-14
        self.norm_attention = nn.LayerNorm(64)
        self.ffn = _mlp(64, 256, 64)
        self.norm_ffn = nn.LayerNorm(64)

    def forward(self, query: Tensor, raw_refs: Tensor, terrain: Tensor, bounds: Tensor, half: Tensor,
                scout_offsets: Tensor, final_offsets: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        b = query.shape[0]
        raw_scout = raw_refs + 0.25 * self.offset(query).reshape(b, 4, 8, 2).tanh()
        scout_centers = bounds * (raw_scout / bounds).tanh()
        pix, ctr = _sample_patches(terrain, scout_centers, scout_offsets, half)
        scout_tokens = torch.cat((self.scout(pix.flatten(-2)), ctr), dim=-1)
        q = query[:, None, None, :].expand(-1, 4, 8, -1)
        raw_next = raw_scout + 0.25 * self.refine(torch.cat((q, scout_tokens), -1)).tanh()
        centers = bounds * (raw_next / bounds).tanh()
        if self.adaptive:
            pix, ctr = _sample_patches(terrain, centers, final_offsets, half)
            center = self.center(pix.index_select(3, self.center_indices).flatten(-2))
            context = self.context(pix.index_select(3, self.context_indices).flatten(-2))
            gate = self.gate(torch.cat((center, context), dim=-1)).sigmoid()
            features = center + gate * self.context_projection(context)
        else:
            pix, ctr = _sample_patches(terrain, centers, scout_offsets, half)
            features = self.scout(pix.flatten(-2))
        tokens = torch.cat((features, ctr.to(features.dtype)), dim=-1)    # eq. 11
        keys = self.key(tokens)
        values = self.value(tokens)
        values = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-8)
        heads = query.reshape(b, 4, 16)
        attention = ((heads.unsqueeze(-2) * keys).sum(-1) / 4.0).softmax(-1)
        context_vec = (attention.unsqueeze(-1) * values).sum(-2).reshape(b, 64)
        query = self.norm_attention(query + self.output(context_vec))
        query = self.norm_ffn(query + self.ffn(query))
        return query, raw_next, centers


class DeltaEncoder(nn.Module):
    """DELTA deformable terrain attention (3 layers, 4 heads x 8 candidates, 3x3 scout and
    adaptive 9x9 final patch, 0.25*tanh offsets, RMS-normed values), on a metric grid with
    rows x in ``x_range`` and cols y in ``y_range``. ``dmap=4`` samples log_unc next to the
    relative height in every patch. Query = LayerNorm(MLP(prop_emb)) (64-d). Returns
    (local_64, None, None)."""

    local_dim, global_dim = 64, 0

    def __init__(self, dmap: int = 3, map_shape=(26, 15), x_range=(-0.5, 1.5), y_range=(-0.56, 0.56),
                 prop_dim: int = 128, z_clip: float = 0.8, z_scale: float = 0.6):
        super().__init__()
        if dmap not in (3, 4):
            raise ValueError("DeltaEncoder supports dmap 3 (x,y,z) or 4 (x,y,z,log_unc)")
        h, w = map_shape
        res = (x_range[1] - x_range[0]) / (h - 1)
        if abs((y_range[1] - y_range[0]) / (w - 1) - res) > 1e-6:
            raise ValueError("DeltaEncoder needs a square-cell grid")
        self.dmap, self.map_shape, self.z_clip, self.z_scale = dmap, tuple(map_shape), z_clip, z_scale
        self.query = nn.Sequential(_mlp(prop_dim, 64, 64), nn.LayerNorm(64))
        self.layers = nn.ModuleList([_DeltaLayer(adaptive=i == 2, dmap=dmap) for i in range(3)])
        center = torch.tensor([(x_range[0] + x_range[1]) / 2, (y_range[0] + y_range[1]) / 2])
        half = torch.tensor([(x_range[1] - x_range[0]) / 2, (y_range[1] - y_range[0]) / 2])
        bounds = half - 4 * res  # keep the whole final 9x9 patch inside the grid
        self.register_buffer("grid_center", center)
        self.register_buffer("half_extent", half)
        self.register_buffer("center_bounds", bounds)
        self.register_buffer("scout_offsets", _patch_offsets(3, res))
        self.register_buffer("final_offsets", _patch_offsets(9, res))
        x, y = torch.meshgrid(torch.linspace(-float(bounds[0]), float(bounds[0]), 4),
                              torch.linspace(-float(bounds[1]), float(bounds[1]), 2), indexing="ij")
        refs = torch.stack((x, y), dim=-1).reshape(1, 8, 2).repeat(4, 1, 1)
        refs += 0.01 * (2 * torch.rand_like(refs) - 1)
        self.register_buffer("initial_refs", refs)

    def _normalize(self, m: Tensor) -> Tensor:
        """Raw [B,H,W,C] -> normalized [B,C,H,W] features (x,y to ~[-0.8,0.8], z clipped)."""
        x = (m[..., 0] - self.grid_center[0]) / (1.25 * self.half_extent[0])
        y = (m[..., 1] - self.grid_center[1]) / (1.25 * self.half_extent[1])
        z = m[..., 2].clamp(-self.z_clip, self.z_clip) / self.z_scale
        return torch.cat([torch.stack((x, y, z), dim=-1), m[..., 3:]], dim=-1).permute(0, 3, 1, 2).float()

    def _run(self, prop_emb: Tensor, map_4d: Tensor) -> Tuple[Tensor, Tensor]:
        terrain = self._normalize(map_4d)
        query = self.query(prop_emb)
        raw = self.initial_refs.unsqueeze(0).expand(prop_emb.shape[0], -1, -1, -1)
        centers = []
        for layer in self.layers:
            query, raw, c = layer(query, raw, terrain, self.center_bounds, self.half_extent,
                                  self.scout_offsets, self.final_offsets)
            centers.append(c)
        return query, torch.stack(centers, dim=1)

    def forward(self, prop_emb: Tensor, map_4d: Optional[Tensor] = None) -> EncOut:
        assert map_4d is not None
        return self._run(prop_emb, map_4d)[0], None, None

    @torch.jit.unused
    def sample_points(self, prop_emb: Tensor, map_4d: Tensor) -> Tensor:
        """Absolute yaw-frame (x, y) sampling centers [B, layers=3, heads=4, points=8, 2]."""
        return self._run(prop_emb, map_4d)[1] + self.grid_center


ENCODERS = {"none": NullEncoder, "ame_dense": AME2DenseEncoder, "ame_gaze": AME2GazeEncoder, "delta": DeltaEncoder}


def build_encoder(name: str, dmap: int = 3, **kwargs) -> nn.Module:
    if name not in ENCODERS:
        raise KeyError(f"unknown encoder {name!r}; choose from {sorted(ENCODERS)}")
    return NullEncoder() if name == "none" else ENCODERS[name](dmap=dmap, **kwargs)
