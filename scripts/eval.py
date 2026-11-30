#!/usr/bin/env python
"""Evaluate a checkpoint or ONNX bundle on seeded RaiSim and MuJoCo courses."""

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from deploy import metrics  # noqa: E402
from deploy.runtime import resolve_pose  # noqa: E402
from loco import contract as C  # noqa: E402
from loco.env import dump_mini_yaml, load_native  # noqa: E402

TERRAINS = C.TERRAINS
EPISODE_SECONDS = 16.0
PROBE_UNAVAILABLE = ("torso_ang_vel_rms", "forearm_vertical_angle_deg_left", "forearm_vertical_angle_deg_right",
                     "foot_contact_force_p95", "foot_slip_rms", "torque_saturation_rate", "cadence_hz",
                     "step_length_m", "lr_stance_diff", "stance_knee_min_deg", "wbam_rms", "impact_vz_mps",
                     "peak_grf_bw", "cot_pos", "landing_area_frac")


class Policy:
    def __init__(self, checkpoint, bundle):
        if bundle is not None:
            import onnxruntime as ort

            self.meta = json.loads((bundle / "policy.json").read_text())
            if self.meta["joint_names"] != list(C.JOINT_NAMES):
                raise ValueError("bundle joint order differs from loco.contract")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            self.session = ort.InferenceSession(str(bundle / "policy.onnx"), opts, providers=["CPUExecutionProvider"])
            self.actor = None
        else:
            from scripts.export import input_names, load_actor

            self.actor, saved = load_actor(checkpoint)
            self.meta = dict(mode=self.actor.mode, hist_len=self.actor.hist_len, in_names=input_names(self.actor),
                             map_shape=[*C.MAP_SHAPE, self.actor.dmap] if self.actor.uses_map else None,
                             env=saved["cfg"].get("env", {}), perception=saved["cfg"].get("perception", {}))
        self.teacher = self.meta["mode"] == "teacher"
        self.in_names = self.meta["in_names"]
        self.needs_neural_map = "neural_map" in self.in_names
        # Per-policy default pose: legacy bundles carry top-level q0, checkpoints carry env overrides, and
        # neither falls back to configs/base.yaml's upright pose: missing -> legacy contract C.Q0 / C.ROOT_Z0.
        # Strictly validated (finite, inside joint limits, base_z0 > 0.2); raises ValueError otherwise.
        self.q0, self.base_z0 = resolve_pose(self.meta)

    @torch.no_grad()
    def act(self, obs, hist, neural_map):
        inputs = {name: obs[name] for name in ("cmd", "prop", "lin_vel", "teacher_map") if name in self.in_names}
        if not self.teacher:
            inputs["prop_hist"] = hist
            if self.needs_neural_map:
                inputs["neural_map"] = neural_map[..., :self.meta["map_shape"][-1]]
        feeds = {name: np.asarray(inputs[name], dtype=np.float32)[None] for name in self.in_names}
        if self.actor is None:
            return self.session.run(self.meta["out_names"], feeds)[0][0]
        ts = {name: torch.from_numpy(value) for name, value in feeds.items()}
        prop = ts["prop"] if self.teacher else ts["prop_hist"]
        terrain = ts.get("teacher_map" if self.teacher else "neural_map")
        return self.actor(prop, ts["cmd"], terrain, ts.get("lin_vel"))[0].numpy()


def frozen_course(probe, terrain, level, seed):
    probe.set_terrain(TERRAINS.index(terrain), level)
    probe.set_seed(seed)
    probe.reset()
    state, velocity = probe.state(), probe.velocity()
    x, y, _, yaw = probe.base_pose()
    # The critic command keeps the full goal displacement, including beyond the actor's 2 m cap.
    dx, dy, sin_yaw, cos_yaw = probe.critic_obs()[C.CRITIC_SLICES["cmd"]]
    c, s = math.cos(yaw), math.sin(yaw)
    goal = np.array([x + c * dx - s * dy, y + s * dx + c * dy, yaw + math.atan2(sin_yaw, cos_yaw)])
    return probe.surfaces(), goal, state, velocity


class RaiSimEpisode:
    def __init__(self, probe, goal, dt, truth_map, surfaces=None):
        self.probe, self.goal, self.dt, self.truth_map, self.surfaces = probe, goal, dt, truth_map, surfaces
        self.log = {name: [] for name in ("base_pos", "base_quat", "q", "lin_vel_b", "gyro_b")}
        self.failure = ""

    @property
    def base_pose(self):
        return self.probe.base_pose()

    def lidar_frame(self):
        return self.probe.scan_lidar()

    def obs(self):
        probe = self.probe
        obs = dict(prop=probe.prop(), lin_vel=probe.lin_vel(), cmd=probe.cmd())
        if self.truth_map:
            obs["teacher_map"] = probe.teacher_map().reshape(*C.MAP_SHAPE, C.TEACHER_MAP_DIM)
        return obs

    def step(self, action):
        probe = self.probe
        probe.step(action)
        obs = self.obs()
        state = probe.state()
        if probe.failed():
            names = probe.metric_names()
            self.failure = "+".join(k[5:] for k, v in zip(names, probe.metrics()) if k.startswith("term_") and v)
            self.failure = self.failure or "terminated"
        if np.isfinite(state).all() and np.isfinite(obs["prop"]).all() and np.isfinite(obs["lin_vel"]).all():
            for key, value in zip(self.log, (state[:3], state[3:7], state[7:], obs["lin_vel"], obs["prop"][:3])):
                self.log[key].append(np.array(value))
        return obs

    def trajectory(self):
        out = {key: np.asarray(values) for key, values in self.log.items()}
        n = len(out["q"])
        # Probe exposes joint and base states. Use placeholders for channels the shared metric function requires;
        # optional channels (foot_vel, wbam, tau, robot_mass) are omitted and their metrics skipped.
        out.update(dt=self.dt, goal=self.goal, failure=self.failure, torso_ang_vel=np.full((n, 3), np.nan),
                   forearm_angle=np.full((n, 2), np.nan), foot_force=np.full((n, 2), np.nan),
                   foot_slip=np.full((n, 2), np.nan), sat=np.full(n, np.nan))
        if self.surfaces is not None:
            out["surfaces"] = self.surfaces
        return out


def step_mujoco(env, action, scale):
    env.last_action = np.clip(action, -env.action_clip, env.action_clip)
    env.q_des = C.joint_target(env.last_action, q0=env.q0, action_scale=scale, lower=env.lower, upper=env.upper)
    sat = sum(env.physics_step(env.q_des) for _ in range(env.decimation)) / env.decimation
    env.control_tick(sat)
    return env.obs()


def oracle_neural_map(base_pose, surfaces):
    """Unclipped terrain height transformed once through the student's [-2, 2] map representation."""
    x, y, z, yaw = base_pose
    local = C.map_grid_xy()
    c, s = math.cos(yaw), math.sin(yaw)
    wx = x + c * local[..., 0] - s * local[..., 1]
    wy = y + s * local[..., 0] + c * local[..., 1]
    if surfaces is not None and len(surfaces):
        inside = ((wx[..., None] >= surfaces[:, 0]) & (wx[..., None] <= surfaces[:, 1])
                  & (wy[..., None] >= surfaces[:, 2]) & (wy[..., None] <= surfaces[:, 3]))
        h = np.maximum(-1.5, np.where(inside, surfaces[:, 4], -1.5).max(axis=-1))
    else:
        h = np.full(C.MAP_SHAPE, -1.5, dtype=np.float64)
    rel = np.clip(h - z + C.MAP_Z_OFFSET, -2.0, 2.0).astype(np.float32)[..., None]
    unc = np.full_like(rel, 0.5 * math.log(0.05) + 0.5)
    return np.concatenate((local, rel, unc), axis=-1)


class RolloutPolicy:
    """Per-episode proprioceptive history and 10 Hz map updates for synchronous rollouts."""

    def __init__(self, policy, obs, dt, mapper, oracle_map=False):
        self.policy, self.mapper, self.oracle_map = policy, mapper, oracle_map
        self.period = max(1, round(0.1 / dt))
        self.hist = np.repeat(obs["prop"][None], policy.meta["hist_len"], axis=0) if not policy.teacher else None
        if mapper is not None:
            mapper.reset()

    def act(self, env, obs, tick):
        neural_map = None
        if self.oracle_map and self.policy.needs_neural_map:
            neural_map = oracle_neural_map(env.base_pose, env.surfaces)
        elif self.mapper is not None:
            if tick % self.period == 0:
                self.mapper.update(*env.lidar_frame())
            if self.policy.needs_neural_map:
                neural_map = self.mapper.query(env.base_pose)
        if self.hist is not None:
            self.hist[:-1] = self.hist[1:]
            self.hist[-1] = obs["prop"]
        return self.policy.act(obs, self.hist, neural_map)


@torch.no_grad()
def run_episode(env, policy, dt, mapper, scale, oracle_map=False):
    obs = env.obs()
    runner = RolloutPolicy(policy, obs, dt, mapper, oracle_map)
    raisim = isinstance(env, RaiSimEpisode)
    for tick in range(math.ceil(EPISODE_SECONDS / dt - 1e-9)):
        action = runner.act(env, obs, tick)
        if not np.isfinite(action).all():
            env.failure = "non_finite_action"
            break
        obs = env.step(action) if raisim else step_mujoco(env, action, scale)
        if env.failure or (raisim and env.probe.timeout()):
            break
    trajectory = env.trajectory()
    trajectory["dt"] = dt
    row = metrics.episode_metrics(trajectory)
    for name in PROBE_UNAVAILABLE if raisim else ():
        row.pop(name, None)
    return {key: value for key, value in row.items() if not isinstance(value, float) or math.isfinite(value)}


def evaluate(terrains, level, seeds, engines, policy, cfg, dt, mapper, robot_xml, oracle_map=False,
             course_fn=frozen_course):
    if "mujoco" in engines:
        from deploy.mujoco_model import LIDAR_DEFAULT_RAYS, MujocoGoalEnv

    probe = load_native().Probe(str(ROOT), dump_mini_yaml(cfg))
    cases, summaries = {}, {}
    for terrain in terrains:
        rows = {engine: [] for engine in engines}
        for seed in seeds:
            surfaces, goal, state, velocity = course_fn(probe, terrain, level, seed)
            for engine in engines:
                if mapper is not None:
                    torch.manual_seed(seed)
                if engine == "raisim":
                    env = RaiSimEpisode(probe, goal, dt, "teacher_map" in policy.in_names, surfaces)
                else:
                    env = MujocoGoalEnv(robot_xml, seed=seed, surfaces=surfaces, goal=goal,
                                        episode_s=EPISODE_SECONDS, action_clip=cfg["action_clip"],
                                        lidar_rays_per_scan=cfg.get("lidar_rays_per_scan", LIDAR_DEFAULT_RAYS),
                                        q0=policy.q0, base_z0=policy.base_z0,
                                        actuator_profile=cfg.get("actuator_profile", "g1_35nm"))
                    env.model.opt.timestep, env.decimation = cfg["sim_dt"], cfg["decimation"]
                    env.set_course_state(state, velocity)
                row = run_episode(env, policy, dt, mapper, cfg["action_scale"], oracle_map)
                rows[engine].append(dict(seed=seed, goal=goal.tolist(), **row))
        for engine, values in rows.items():
            label = f"{engine}/{terrain}"
            cases[label] = values
            summaries[label] = metrics.summarize([{k: v for k, v in row.items() if k not in ("seed", "goal")}
                                                  for row in values])
    return cases, summaries


def evaluation_config(policy, actuator_profile="auto", lidar=False, oracle_map=False):
    lidar = (lidar or policy.needs_neural_map) and not (oracle_map and policy.needs_neural_map)
    cfg = C.load_config(str(ROOT / "configs/base.yaml"))["env"]
    cfg.update(policy.meta.get("env", {}))
    # The policy's own nominal pose, never base.yaml's default pose (legacy bundles have no env q0 / base_z0).
    cfg["q0"], cfg["base_z0"] = policy.q0.tolist(), float(policy.base_z0)
    if actuator_profile != "auto":
        cfg["actuator_profile"] = actuator_profile
    cfg.pop("terrain_probs", None)  # fixed courses set terrain explicitly; keeps old bundles compatible
    cfg.update(action_clip=policy.meta.get("action_clip", cfg["action_clip"]),
               action_scale=policy.meta.get("action_scale", cfg["action_scale"]),
               randomize=False, curriculum=False, episode_seconds=EPISODE_SECONDS, enable_lidar=lidar)
    dt = float(policy.meta.get("control_dt", cfg["sim_dt"] * cfg["decimation"]))
    cfg["sim_dt"] = dt / cfg["decimation"]
    return cfg, dt


def make_mapper(policy, deterministic_map, device="auto"):
    from deploy.perception import NeuralMap

    resolved = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    options = dict(policy.meta.get("perception", {}))
    options.pop("device", None)
    if "model_path" in options:
        options["model_path"] = str(ROOT / options["model_path"])
    if deterministic_map:
        options["deterministic_fuse"] = True
    return NeuralMap(device=resolved, **options)


def robot_model(bundle, cfg, model_dir):
    if bundle is not None:
        return bundle / "robot.xml"
    from deploy.mujoco_model import build_robot_xml
    return build_robot_xml(model_dir, ROOT / "assets/g1" / cfg["robot_file"],
                           actuator_profile=cfg.get("actuator_profile", "g1_35nm"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--bundle", type=Path)
    parser.add_argument("--engine", choices=("raisim", "mujoco", "both"), default="both")
    parser.add_argument("--terrains", default=",".join(TERRAINS))
    parser.add_argument("--level", type=int, choices=range(10), default=5)
    parser.add_argument("--episodes", type=int, default=10, help="episodes per terrain and engine")
    parser.add_argument("--seed", type=int, default=50001)
    parser.add_argument("--lidar", action="store_true", help="run the simulated Mid-360 even for blind policies")
    parser.add_argument("--actuator-profile", choices=("auto", *C.ACTUATOR_PROFILES), default="auto")
    parser.add_argument("--oracle-map", action="store_true")
    parser.add_argument("--deterministic-map", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    terrains = list(dict.fromkeys(k.strip() for k in args.terrains.split(",")))
    if any(kind not in TERRAINS for kind in terrains):
        parser.error(f"--terrains must be a comma-separated list from {', '.join(TERRAINS)}")
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if not 0 <= args.seed <= args.seed + args.episodes - 1 < 2**31:
        parser.error("episode seeds must fit in a nonnegative signed 32-bit integer")

    torch.set_num_threads(1)
    policy = Policy(args.checkpoint, args.bundle)
    cfg, dt = evaluation_config(policy, args.actuator_profile, args.lidar, args.oracle_map)
    lidar = cfg["enable_lidar"]
    mapper = make_mapper(policy, args.deterministic_map, device=args.device) if lidar else None
    engines = ("raisim", "mujoco") if args.engine == "both" else (args.engine,)
    seeds = range(args.seed, args.seed + args.episodes)
    with tempfile.TemporaryDirectory(prefix="delta-eval-") as model_dir:
        robot_xml = robot_model(args.bundle, cfg, model_dir) if "mujoco" in engines else None
        cases, summaries = evaluate(terrains, args.level, seeds, engines, policy, cfg, dt, mapper, robot_xml,
                                    args.oracle_map)
    print(metrics.markdown_table(summaries))
    print(metrics.markdown_table(summaries, metrics.WALK_KEYS))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report = dict(level=args.level, seed=args.seed, lidar=lidar, control_dt=dt, actuator_profile=cfg["actuator_profile"],
                      oracle_map=args.oracle_map, deterministic_map=bool(mapper and mapper.pipeline.fuser.deterministic_fuse),
                      summary=summaries, episodes=cases)
        if "raisim" in engines:
            report["raisim_unavailable_metrics"] = list(PROBE_UNAVAILABLE)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
