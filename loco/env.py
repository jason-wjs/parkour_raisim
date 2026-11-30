"""GPU-side wrapper around ``loco_native.Batch`` (RaiSim, C++/OpenMP).

Owns pinned host buffers shared zero-copy with C++ (nanobind Eigen::Ref on numpy views),
the student proprio history, actor-observation noise and the Mid-360 neural map.
Maps cross the binding as 2-D row-major float32 ((N, 26*15*3), (N, 201*101)) and are
viewed as 4-D / 3-D tensors here. ``done`` / ``truncated`` are numpy bool vectors.
"""

from __future__ import annotations

import os

import numpy as np
import torch
import yaml

from loco import contract as C

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


class _MiniYamlDumper(yaml.SafeDumper):
    def increase_indent(self, flow=False, indentless=False):
        return super().increase_indent(flow, indentless=False)


def dump_mini_yaml(d):
    """Serialize native config with indented block sequences for RaiSim."""
    return yaml.dump(d, Dumper=_MiniYamlDumper, default_flow_style=False, sort_keys=False)


def load_native():
    try:
        from loco import loco_native  # type: ignore[attr-defined]
    except ImportError:
        import loco_native  # type: ignore[no-redef]
    return loco_native


class NativeVecEnv:
    """obs dict keys: critic (N,497), cmd (N,4), prop ((N,75) teacher | (N,T,75) student),
    lin_vel (teacher), map ((N,26,15,3) teacher | (N,26,15,4) student neural map),
    and for PPO-IL the clean teacher_prop / teacher_lin_vel / teacher_map."""

    def __init__(self, cfg: dict, device="cuda", noise=None, batch=None):
        e, a = cfg["env"], cfg["actor"]
        self.cfg, self.device, self.noise = cfg, device, noise
        self.num_envs = n = int(e["num_envs"])
        self.teacher = a.get("mode", "teacher") == "teacher"
        self.uses_map = a.get("encoder", "none") != "none"
        self.hist_len = int(a.get("hist_len", 20))
        self.teacher_obs = cfg.get("algo", {}).get("name", "ppo") == "ppo_il"
        if self.teacher_obs and float(e.get("tmap_drift_xy", 0.0)) > 0.0:
            raise ValueError("ppo_il requires env.tmap_drift_xy == 0 for clean teacher distillation targets")
        if batch is None:
            native = load_native()
            assert native.NUM_REWARDS == C.NUM_REWARDS, "native reward width differs from loco.contract"
            assert native.NUM_METRICS == C.NUM_METRICS, "native metric width differs from loco.contract"
            assert native.NUM_TERRAINS == C.NUM_TERRAINS, "native terrain count differs from loco.contract"
            batch = native.Batch(ROOT, dump_mini_yaml(e))
        self.batch = batch
        self.q0 = np.asarray(e.get("q0", C.Q0), dtype=np.float64)
        self.action_scale = float(e.get("action_scale", C.ACTION_SCALE))
        algo = cfg.get("algo", {})
        if algo.get("actor_symmetry_aug") or algo.get("critic_symmetry", True):
            mirrored = self.q0[C.JOINT_MIRROR_PERM] * C.JOINT_MIRROR_SIGN
            if not np.allclose(self.q0, mirrored, atol=1e-5):
                raise ValueError("env.q0 must be L/R mirror-symmetric when actor_symmetry_aug or critic_symmetry "
                                 f"is enabled; max mismatch {np.abs(self.q0 - mirrored).max():.4g} rad")
        pin = torch.device(device).type == "cuda"

        def buf(*shape, dtype=torch.float32):
            t = torch.zeros(*shape, dtype=dtype, pin_memory=pin)
            return t, t.numpy()

        self.t_prop, self.prop = buf(n, C.PROP_DIM)
        self.t_lin_vel, self.lin_vel = buf(n, C.LIN_VEL_DIM)
        self.t_cmd, self.cmd = buf(n, C.CMD_DIM)
        self.t_critic, self.critic = buf(n, C.CRITIC_DIM)
        self.t_tmap, self.tmap = buf(n, C.MAP_SHAPE[0] * C.MAP_SHAPE[1] * C.TEACHER_MAP_DIM)
        self.t_act, self.act = buf(n, C.NUM_JOINTS)
        self.t_rew, self.rew = buf(n, C.NUM_REWARDS)
        self.t_done, self.done = buf(n, dtype=torch.bool)
        self.t_trunc, self.trunc = buf(n, dtype=torch.bool)
        self.t_metrics, self.metrics = buf(n, C.NUM_METRICS)
        self.hist = torch.zeros(n, self.hist_len, C.PROP_DIM, device=device)
        self.global_step = 0

        p = dict(cfg.get("perception", {}))
        if "model_path" in p:
            p["model_path"] = os.path.join(ROOT, p["model_path"])
        self.perception = None
        if not self.teacher and self.uses_map:
            from loco.perception import NeuralMapPipeline
            self.perception = NeuralMapPipeline(batch_size=n, device=device, **p)
            self.lidar_period = int(p.get("period_steps", C.LIDAR_PERIOD_STEPS))
            self.map_dr = bool(p.get("add_dr", True))
            self.t_em, self.em = buf(n, C.LIDAR_SHAPE[0] * C.LIDAR_SHAPE[1])
            self.t_lidar_pose, self.lidar_pose = buf(n, 4)
            self.t_base_pose, self.base_pose = buf(n, 4)

    def _gpu(self, t):
        return t.to(self.device, non_blocking=True)

    def reset(self, seed: int = 0) -> dict:
        self.batch.reset(int(seed), self.prop, self.lin_vel, self.cmd, self.critic, self.tmap, int(self.global_step))
        everyone = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        return self._observe(everyone)

    def step(self, actions: torch.Tensor):
        """-> obs, rewards_k (N,C.NUM_REWARDS), done (N,) bool, truncated (N,) bool, metrics (N,M). Envs auto-reset."""
        self.t_act.copy_(actions.detach().float())
        self.batch.step(self.act, self.rew, self.done, self.trunc, self.prop, self.lin_vel, self.cmd,
                        self.critic, self.tmap, self.metrics, int(self.global_step))
        self.global_step += 1
        done, trunc = self._gpu(self.t_done), self._gpu(self.t_trunc)
        obs = self._observe(done | trunc)
        return obs, self._gpu(self.t_rew), done, trunc, self._gpu(self.t_metrics)

    def _observe(self, new_episode: torch.Tensor) -> dict:
        prop, lin_vel, cmd = self._gpu(self.t_prop), self._gpu(self.t_lin_vel), self._gpu(self.t_cmd)
        tmap = self._gpu(self.t_tmap).view(-1, *C.MAP_SHAPE, C.TEACHER_MAP_DIM)
        nz = self.noise
        p_obs = nz.prop(prop) if nz else prop
        obs = {"critic": self._gpu(self.t_critic), "cmd": cmd}
        if self.teacher:
            obs["prop"], obs["lin_vel"] = p_obs, (nz.lin_vel(lin_vel) if nz else lin_vel)
            if self.uses_map:
                obs["map"] = nz.map(tmap) if nz else tmap
        else:
            fresh = p_obs.unsqueeze(1)
            hist = torch.cat([self.hist[:, 1:], fresh], dim=1)
            self.hist = torch.where(new_episode.view(-1, 1, 1), fresh.expand_as(hist), hist)
            obs["prop"] = self.hist
            if self.perception is not None:
                obs["map"] = self._neural_map(new_episode, clean_z=tmap[..., 2] - C.MAP_Z_OFFSET)
        if self.teacher_obs:
            obs.update(teacher_prop=prop, teacher_lin_vel=lin_vel, teacher_map=tmap)
        return obs

    def _neural_map(self, new_episode: torch.Tensor, clean_z: torch.Tensor) -> torch.Tensor:
        pm = self.perception
        if self.global_step % self.lidar_period == 0:
            self.batch.scan_lidar(self.em, self.lidar_pose, self.base_pose)
        else:
            self.batch.get_base_pose(self.base_pose)
        base = self._gpu(self.t_base_pose)
        pm.reset(new_episode, base)
        if self.global_step % self.lidar_period == 0:
            pm.update_from_em(self._gpu(self.t_em), self._gpu(self.t_lidar_pose), base)
        return pm.query_obs(base, add_dr=self.map_dr, clean_z=clean_z)
