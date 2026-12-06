"""Mid-360 neural height mapping without Isaac Lab (batched GPU, B=512 training or B=1 deploy).

Port of AME-2 ``LivoxGlobalProbWinnerPipeline`` + ``LivoxNeuralMapSensor``:

1. ``update_from_em`` (10 Hz): the per-scan elevation grid ``em`` (201x101 @ 0.03 m, centered at
   the lidar xy, axes = base yaw, heights relative to the lidar z, empty = -3) goes through the
   per-frame TorchScript model (mean + log-variance), then is fused into a per-env world-aligned
   6x6 m map by nearest write + probabilistic winner, anchored at the lidar pose.
2. ``query_obs`` (50 Hz): sample the map on the 26x15 policy grid at the current base pose ->
   [x, y, clip(z + 0.74, -2, 2), 0.5 * log(clip(var, 0.01, 2)) + 0.5].

Poses are (B, 4) ``[x, y, z, yaw]`` in world: ``lidar_pose`` = lidar origin xyz + base yaw,
``base_pose`` = base (pelvis) xyz + base yaw.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F

from loco import contract as C

DEFAULT_MODEL = os.path.join(os.path.dirname(__file__), "..", "..", "assets", "neural_map",
                             "g1LivoxMapping_perframe.pt")
HOLE = C.LIDAR_HOLE


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _local_to_world(xl, yl, x, y, yaw):
    """Shared (L, W) local mesh -> per-env (B, L, W) world mesh."""
    c, s = torch.cos(yaw).view(-1, 1, 1), torch.sin(yaw).view(-1, 1, 1)
    return c * xl - s * yl + x.view(-1, 1, 1), s * xl + c * yl + y.view(-1, 1, 1)


class GlobalGrid:
    """Per-env world-aligned square grids: mean/var (B, 1, N, N), per-env origin (x_min, y_min)."""

    def __init__(self, batch_size: int, size_m: float, res: float, init_var: float, h_bias: float, device):
        self.res, self.size_m, self.init_var, self.h_bias, self.device = res, size_m, init_var, h_bias, device
        self.n = int(round(size_m / res))
        start = -0.5 * size_m + 0.5 * res
        self.x_min = torch.full((batch_size,), start, device=device)
        self.y_min = torch.full((batch_size,), start, device=device)
        self.mean = torch.full((batch_size, 1, self.n, self.n), h_bias, device=device)
        self.var = torch.full((batch_size, 1, self.n, self.n), init_var, device=device)
        self.halfspan = 0.5 * (self.n - 1) * res

    def centers(self):
        return self.x_min + self.halfspan, self.y_min + self.halfspan

    def world_to_norm(self, xw, yw):
        x = 2.0 * (xw - self.x_min.view(-1, 1, 1)) / (self.res * (self.n - 1)) - 1.0
        y = 2.0 * (yw - self.y_min.view(-1, 1, 1)) / (self.res * (self.n - 1)) - 1.0
        return torch.stack([x, y], dim=-1)

    @torch.no_grad()
    def recenter(self, mask, cx, cy):
        """Roll masked maps by whole cells so (cx, cy) is (within half a cell of) the center;
        uncovered stripes become (h_bias, init_var). Vectorized torch.roll + fill."""
        ids = mask.nonzero().flatten()
        if ids.numel() == 0:
            return
        sx = torch.round((self.x_min[ids] - (cx[ids] - self.halfspan)) / self.res).long()
        sy = torch.round((self.y_min[ids] - (cy[ids] - self.halfspan)) / self.res).long()
        self.x_min[ids] -= sx * self.res
        self.y_min[ids] -= sy * self.res
        n, ar = self.n, torch.arange(self.n, device=self.device)
        iy, ix = ar.unsqueeze(0) - sy.unsqueeze(1), ar.unsqueeze(0) - sx.unsqueeze(1)  # roll: out[i] = in[i - s]
        valid = ((iy >= 0) & (iy < n)).unsqueeze(2) & ((ix >= 0) & (ix < n)).unsqueeze(1)
        iy = iy.clamp(0, n - 1).unsqueeze(2).expand(-1, -1, n)
        ix = ix.clamp(0, n - 1).unsqueeze(1).expand(-1, n, -1)
        for buf, fill in ((self.mean, self.h_bias), (self.var, self.init_var)):
            rolled = buf[ids, 0].gather(1, iy).gather(2, ix)
            buf[ids, 0] = torch.where(valid, rolled, torch.full_like(rolled, fill))

    @torch.no_grad()
    def reset(self, mask, cx, cy):
        self.x_min[mask] = cx[mask] - self.halfspan
        self.y_min[mask] = cy[mask] - self.halfspan
        self.mean[mask] = self.h_bias
        self.var[mask] = self.init_var

    @torch.no_grad()
    def stamp_floor_square(self, ids, cx, cy, yaw, z, half_m: float, var: float):
        """Confident floor square (mean z, var) around (cx, cy), rotated to yaw. Args are (n,)."""
        k = int(round(half_m / self.res))
        if k <= 0 or ids.numel() == 0:
            return
        offs = torch.arange(-k, k + 1, device=self.device, dtype=self.mean.dtype) * self.res
        ox, oy = (t.reshape(1, -1) for t in torch.meshgrid(offs, offs, indexing="ij"))
        c, s = torch.cos(yaw).unsqueeze(1), torch.sin(yaw).unsqueeze(1)
        wx, wy = cx.unsqueeze(1) + c * ox - s * oy, cy.unsqueeze(1) + s * ox + c * oy
        ix = torch.round((wx - self.x_min[ids].unsqueeze(1)) / self.res).long().clamp_(0, self.n - 1)
        iy = torch.round((wy - self.y_min[ids].unsqueeze(1)) / self.res).long().clamp_(0, self.n - 1)
        env = ids.unsqueeze(1).expand_as(ix)
        self.mean[env, 0, iy, ix] = z.unsqueeze(1).expand_as(ix).to(self.mean.dtype)
        self.var[env, 0, iy, ix] = var


class LivoxGlobalProbWinnerPipeline:
    """Fuser co-designed with the Mid-360 mode-selection model: unseen = HOLE (-3), hole predictions
    never fuse, optional anti-erase guard, nearest export clamped to [-3, 2], OOB -> unseen."""

    def __init__(self, xs_local, ys_local, *, batch_size: int, res=C.LIDAR_RES, size_m=6.0, init_var=10.0,
                 tau_min=0.5, recenter_margin_ratio=0.3, overwrite_drop_m=0.0, overwrite_std_max=0.2,
                 ground_reject_slope=0.8, device="cuda", deterministic_fuse: bool = False):
        if not isinstance(deterministic_fuse, bool):
            raise ValueError("deterministic_fuse must be a bool")
        self.deterministic_fuse = deterministic_fuse
        self.device = device
        self.grid = GlobalGrid(batch_size, size_m, res, init_var, HOLE, device)
        self.xs_local, self.ys_local = xs_local.to(device), ys_local.to(device)
        self.tau_min, self.recenter_margin_ratio = tau_min, recenter_margin_ratio
        self.overwrite_drop_m, self.overwrite_std_max = overwrite_drop_m, overwrite_std_max
        self.ground_reject_slope = ground_reject_slope
        self.x, self.y, self.z, self.yaw = (torch.zeros(batch_size, device=device) for _ in range(4))

    def set_pose(self, pose, ids=None):
        """pose (n, 4) [x, y, z, yaw] for env ids (None = all)."""
        sel = slice(None) if ids is None else ids
        self.x[sel], self.y[sel], self.z[sel], self.yaw[sel] = pose.unbind(-1)

    def _auto_recenter(self):
        cx, cy = self.grid.centers()
        lim = (0.5 - self.recenter_margin_ratio) * self.grid.size_m
        self.grid.recenter(((self.x - cx).abs() > lim) | ((self.y - cy).abs() > lim), self.x, self.y)

    def reset(self, mask):
        self.grid.reset(mask, self.x, self.y)

    def seed_episode(self, ids, pose, floor_xy=None, floor_z=None, floor_half_m=0.0, floor_var=0.04):
        self.set_pose(pose, ids)
        mask = torch.zeros(self.x.shape[0], dtype=torch.bool, device=self.device)
        mask[ids] = True
        self.grid.reset(mask, self.x, self.y)
        if floor_half_m > 0.0 and floor_xy is not None:
            self.grid.stamp_floor_square(ids, floor_xy[:, 0], floor_xy[:, 1], self.yaw[ids], floor_z,
                                         floor_half_m, floor_var)

    @torch.no_grad()
    def step(self, delta, mu, logv, ids):
        """delta (n, 4) [dx_b, dy_b, dz, dyaw] in the previous scan's yaw frame; mu/logv (n, Ls, Ws)
        lidar-z-relative heights / log-variances (holes = -3 never fuse)."""
        n, ls, ws = mu.shape
        nn_ = self.grid.n
        valid_pix = mu > HOLE + 0.1
        x, y, z, yaw = self.x[ids], self.y[ids], self.z[ids], self.yaw[ids]
        c, s = torch.cos(yaw), torch.sin(yaw)
        x, y = x + c * delta[:, 0] - s * delta[:, 1], y + s * delta[:, 0] + c * delta[:, 1]
        z, yaw = z + delta[:, 2], _wrap(yaw + delta[:, 3])
        self.x[ids], self.y[ids], self.z[ids], self.yaw[ids] = x, y, z, yaw
        mu = mu + z.view(n, 1, 1)
        self._auto_recenter()
        xw, yw = _local_to_world(self.xs_local, self.ys_local, x, y, yaw)
        ix = torch.round((xw - self.grid.x_min[ids].view(-1, 1, 1)) / self.grid.res).long()
        iy = torch.round((yw - self.grid.y_min[ids].view(-1, 1, 1)) / self.grid.res).long()
        inb = (ix >= 0) & (ix < nn_) & (iy >= 0) & (iy < nn_) & valid_pix
        lin = (ids.view(n, 1, 1) * nn_ * nn_ + iy * nn_ + ix)[inb]
        if lin.numel() == 0:
            return
        mean_flat, var_flat = self.grid.mean.view(-1), self.grid.var.view(-1)
        r_meas = logv[inb].exp()
        # Resolve collisions before the probabilistic update, breaking variance ties by source index.
        min_var = torch.full_like(var_flat, torch.inf)
        min_var.scatter_reduce_(0, lin, r_meas, reduce="amin")
        count = lin.numel()
        src = torch.arange(count, dtype=torch.int32, device=lin.device)
        candidate = torch.where(r_meas == min_var[lin], src, count)
        winner = torch.full_like(var_flat, count, dtype=src.dtype)
        winner.scatter_reduce_(0, lin, candidate, reduce="amin")
        selected = src == winner[lin]
        lin, r_meas = lin[selected], r_meas[selected]
        m_prior, p_prior = mean_flat[lin], var_flat[lin]
        m_meas = mu[inb][selected]
        eps = torch.finfo(m_meas.dtype).eps
        r_eff = torch.maximum(r_meas, self.tau_min * p_prior)
        better = (r_eff < p_prior * 1.25) | (r_eff < 0.04)
        prec_e, prec_p = 1.0 / (r_eff + eps), 1.0 / (p_prior + eps)
        p_meas = torch.where(better, prec_e / (prec_e + prec_p + eps), torch.zeros_like(r_eff))
        take = p_meas >= 0.5 if self.deterministic_fuse else torch.rand_like(p_meas) < p_meas
        if self.overwrite_drop_m > 0.0:  # protect a confident higher surface from a steep close "ground" hit
            protected = (m_prior > HOLE + 0.1) & (p_prior < self.overwrite_std_max ** 2) \
                & ((m_prior - m_meas) >= self.overwrite_drop_m)
            ex = lambda v: v.view(n, 1, 1).expand(n, ls, ws)[inb][selected]  # noqa: E731
            horiz = torch.sqrt((xw[inb][selected] - ex(x)) ** 2 + (yw[inb][selected] - ex(y)) ** 2)
            take &= ~(protected & ((ex(z) - m_meas) > self.ground_reject_slope * horiz))
        mean_flat[lin] = torch.where(take, m_meas, m_prior)
        var_flat[lin] = torch.where(take, r_eff, p_prior)

    @torch.no_grad()
    def export_to_base(self, xb, yb, drift_xy=None):
        """Sample at the current tracked pose (set_pose first) -> pose-z-relative mean, var (B, Lb, Wb)."""
        xw, yw = _local_to_world(xb, yb, self.x, self.y, self.yaw)
        if drift_xy is not None:
            xw, yw = xw + drift_xy[:, 0].view(-1, 1, 1), yw + drift_xy[:, 1].view(-1, 1, 1)
        grid = self.grid.world_to_norm(xw, yw)
        mean = F.grid_sample(self.grid.mean, grid, mode="nearest", padding_mode="zeros", align_corners=True)[:, 0]
        var = F.grid_sample(self.grid.var, grid, mode="nearest", padding_mode="zeros", align_corners=True)[:, 0]
        mean = (mean - self.z.view(-1, 1, 1)).clamp(HOLE, 2.0)
        oob = (grid.abs() > 1.0).any(dim=-1)
        return (torch.where(oob, torch.full_like(mean, HOLE), mean),
                torch.where(oob, torch.full_like(var, self.grid.init_var), var))


class NeuralMapPipeline:
    """Batched Mid-360 neural mapping: ``reset`` / ``update_from_em`` / ``query_obs``."""

    def __init__(self, batch_size: int = 1, device="cuda", model_path: str = DEFAULT_MODEL, chunk: int = 256,
                 size_m=6.0, init_var=10.0, tau_min=0.5, overwrite_drop_m=0.0, overwrite_std_max=0.2,
                 ground_reject_slope=0.8, void_std=2.7, filter_std=None, floor_square_m=0.0, floor_var=0.04,
                 drift_xyz=0.03, outlier_ratio=0.01, clean_source_ratio=0.0, clean_source_noise=0.02,
                 clean_source_unc=0.05, deterministic_fuse: bool = False, **_):
        if not isinstance(deterministic_fuse, bool):
            raise ValueError("deterministic_fuse must be a bool")
        if not 0.0 <= clean_source_ratio <= 1.0:
            raise ValueError("clean_source_ratio must be in [0, 1]")
        if not math.isfinite(clean_source_noise) or clean_source_noise < 0.0:
            raise ValueError("clean_source_noise must be finite and >= 0")
        if not math.isfinite(clean_source_unc) or clean_source_unc <= 0.0:
            raise ValueError("clean_source_unc must be finite and > 0")
        self.clean_source_ratio, self.clean_source_noise = clean_source_ratio, clean_source_noise
        self.clean_source_unc = clean_source_unc
        self.b, self.device, self.chunk = batch_size, device, chunk
        model = torch.jit.load(os.path.abspath(model_path), map_location=device).eval()
        try:
            model = torch.jit.freeze(model)
        except RuntimeError:
            pass
        self.model = model
        self.void_logv, self.filter_std = math.log(void_std ** 2), filter_std
        self.floor_half, self.floor_var = 0.5 * floor_square_m, floor_var
        self.drift_xyz, self.outlier_ratio = drift_xyz, outlier_ratio
        ar = lambda r, res: torch.arange(r[0], r[1] + 1e-9, res, dtype=torch.float32, device=device)  # noqa: E731
        xs, ys = torch.meshgrid(ar(C.LIDAR_X_RANGE, C.LIDAR_RES), ar(C.LIDAR_Y_RANGE, C.LIDAR_RES), indexing="ij")
        assert tuple(xs.shape) == C.LIDAR_SHAPE
        xy = torch.as_tensor(C.map_grid_xy(), device=device)
        self.xb, self.yb = xy[..., 0], xy[..., 1]
        self.fuser = LivoxGlobalProbWinnerPipeline(
            xs, ys, batch_size=batch_size, size_m=size_m, init_var=init_var, tau_min=tau_min,
            overwrite_drop_m=overwrite_drop_m, overwrite_std_max=overwrite_std_max,
            ground_reject_slope=ground_reject_slope, device=device, deterministic_fuse=deterministic_fuse)
        self.last_pose = torch.zeros(batch_size, 4, device=device)
        self.first = torch.ones(batch_size, dtype=torch.bool, device=device)
        self.is_clean = torch.zeros(batch_size, dtype=torch.bool, device=device)
        self._clean_gen = torch.Generator(device=device)
        self._clean_gen.manual_seed(int(torch.initial_seed()) & 0x7FFFFFFF)
        self.drift = torch.zeros(batch_size, 3, device=device)

    def _t(self, x):
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def reset(self, mask, base_pose=None):
        """Wipe masked maps (all unseen); the spawn-aligned seeding happens at their next scan."""
        mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
        if not mask.any():
            return
        if base_pose is not None:
            ids = mask.nonzero().flatten()
            self.fuser.set_pose(self._t(base_pose)[ids], ids)
        self.fuser.reset(mask)
        self.first[mask] = True
        k = int(mask.sum())
        self.drift[mask] = (2 * torch.rand(k, 3, device=self.device) - 1) * self.drift_xyz
        if self.clean_source_ratio > 0.0:
            self.is_clean[mask] = torch.rand(k, device=self.device, generator=self._clean_gen) < self.clean_source_ratio
        else:
            self.is_clean[mask] = False

    @torch.no_grad()
    def predict(self, em):
        """em (n, 201, 101) -> (mean, logv) (n, 201, 101); chunked, padded to power-of-two
        buckets (the TorchScript fuser re-specializes per batch shape)."""
        preds, logvs = [], []
        with torch.inference_mode():
            for i in range(0, em.shape[0], self.chunk):
                x = em[i:i + self.chunk]
                b = x.shape[0]
                bucket = min(1 << (b - 1).bit_length(), self.chunk)
                if bucket > b:
                    x = torch.cat([x, x.new_full((bucket - b, *x.shape[1:]), HOLE)])
                p, lv = self.model(x.unsqueeze(1))
                preds.append(p[:b, 0])
                logvs.append(lv[:b, 0])
        return torch.cat(preds).clone(), torch.cat(logvs).clone()

    @torch.no_grad()
    def update_from_em(self, em, lidar_pose, base_pose, ids=None):
        """Fuse one scan. em (n, 201*101) or (n, 201, 101); lidar_pose/base_pose (n, 4); ids (n,) or None."""
        lidar_pose, base_pose = self._t(lidar_pose), self._t(base_pose)
        em = self._t(em).reshape(-1, *C.LIDAR_SHAPE)
        ids = torch.arange(self.b, device=self.device) if ids is None else torch.as_tensor(ids, device=self.device)
        pred, logv = self.predict(em)
        is_void = pred <= HOLE + 0.1
        logv = torch.where(is_void, torch.full_like(logv, self.void_logv), logv)
        if self.filter_std is not None:
            unc = torch.exp(0.5 * logv) > self.filter_std
            pred = torch.where(unc, torch.full_like(pred, HOLE), pred)
            logv = torch.where(unc, torch.full_like(logv, self.void_logv), logv)
        first = self.first[ids]
        if first.any():
            sid = ids[first]
            self.last_pose[sid] = lidar_pose[first]
            self.fuser.seed_episode(sid, lidar_pose[first], floor_xy=base_pose[first, :2],
                                    floor_z=base_pose[first, 2] - C.MAP_Z_OFFSET,
                                    floor_half_m=self.floor_half, floor_var=self.floor_var)
            self.first[sid] = False
        last = self.last_pose[ids]
        d = lidar_pose - last
        prev_yaw = last[:, 3]
        c, s = torch.cos(-prev_yaw), torch.sin(-prev_yaw)
        delta = torch.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1], d[:, 2], _wrap(d[:, 3])], -1)
        self.fuser.set_pose(last, ids)
        self.fuser.step(delta, pred, logv, ids)
        self.last_pose[ids] = lidar_pose

    @torch.no_grad()
    def query_obs(self, base_pose, add_dr: bool = False, clean_z=None):
        """(B, 26, 15, 4) policy map [x, y, clip(z + 0.74, -2, 2), 0.5 log(clip(var, .01, 2)) + .5].
        With training DR, selected episodes use base-relative ``clean_z`` before adding outlier pixels."""
        self.fuser.set_pose(self._t(base_pose))
        mean, var = self.fuser.export_to_base(self.xb, self.yb, self.drift[:, :2] if add_dr else None)
        if add_dr:
            mean = mean - self.drift[:, 2].view(-1, 1, 1)
            if clean_z is not None and self.clean_source_ratio > 0.0 and self.is_clean.any():
                idx = self.is_clean.nonzero(as_tuple=True)[0]
                cz = self._t(clean_z)[idx]
                if self.clean_source_noise > 0.0:
                    cz = cz + torch.randn_like(cz) * self.clean_source_noise
                finite = torch.isfinite(cz)
                mean[idx] = torch.where(finite, cz.clamp(HOLE, 2.0), mean[idx])
                var[idx] = torch.where(finite, torch.full_like(cz, self.clean_source_unc), var[idx])
            if self.outlier_ratio > 0:
                bad = torch.rand_like(mean) < self.outlier_ratio
                mean = torch.where(bad, torch.rand_like(mean) * 0.5 - 0.7, mean)
                var = torch.where(bad, torch.rand_like(var) + 0.3, var)
        b = mean.shape[0]
        z = (mean + C.MAP_Z_OFFSET).clamp(-2.0, 2.0)
        u = 0.5 * torch.log(var.clamp(0.01, 2.0)) + 0.5
        return torch.stack([self.xb.expand(b, -1, -1), self.yb.expand(b, -1, -1), z, u], dim=-1)
