#!/usr/bin/env python
"""Benchmark a policy on calibrated terrain tiers, asynchronous UDP deployment, or dynamic control."""
import argparse
import json
import math
import operator
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deploy import metrics
from loco import contract as C
from loco.env import dump_mini_yaml, load_native
from scripts import eval as evaluation

TIERS = {
    "tier1": (("flat", 0), ("rough", 2), ("stairs_up", 2), ("stairs_down", 2), ("gaps", 1),
              ("boxes", 2), ("climb_up", 2), ("climb_down", 2)),
    "tier2": (("stairs_up", 8), ("stairs_down", 8), ("gaps", 4), ("climb_up", 4), ("climb_down", 4),
              ("stones", 5), ("boxes", 5)),
    "tier3": (("stairs_up", 9), ("gaps", 7), ("gaps", 9), ("climb_up", 7), ("climb_up", 9),
              ("climb_down", 8), ("stones", 8)),
}
CONTROL_SECONDS = {"emergency_stop": 5.5, "turn_90": 6.5, "push_recovery": 8.0}


def selected_cases(args):
    if args.suite == "s4_udp" and args.tier is None:
        return [(None, terrain, args.level) for terrain in (args.terrains or ["flat"])]
    tiers = TIERS if args.tier in ("all", None) else [args.tier]
    return [(tier, terrain, level) for tier in tiers for terrain, level in TIERS[tier]
            if args.terrains is None or terrain in args.terrains]


def benchmark_course(probe, terrain, level, seed):
    """Build the seeded RaiSim course, then place a deterministic far-landing goal past all obstacles."""
    surfaces, _, state, velocity = evaluation.frozen_course(probe, terrain, level, seed)
    rng = np.random.default_rng((seed * 1_000_003 + C.TERRAINS.index(terrain) * 97 + level) & 0xFFFFFFFF)
    if terrain in ("flat", "rough"):
        gx = float(rng.uniform(4.2, 5.2))
        gy = float(rng.uniform(-0.5, 0.5))
    elif terrain in ("climb_up", "climb_down"):
        gx = float(surfaces[-1, 0] + rng.uniform(1.8, 2.5))
        gy = float(rng.uniform(-0.4, 0.4))
    else:
        # stairs_up/down, gaps, stones, and boxes all end with a full-width far landing surface.
        gx = float(surfaces[-1, 0] + rng.uniform(0.55, 0.95))
        gy = float(rng.uniform(-0.4, 0.4))
    gyaw = float(rng.uniform(-0.25, 0.25))
    probe.set_goal(gx, gy, gyaw)
    goal = np.array([gx, gy, gyaw], dtype=np.float64)
    return surfaces, goal, state, velocity


def summarize(rows):
    return metrics.summarize([{k: v for k, v in row.items() if k not in ("seed", "goal")} for row in rows])


def gates(summaries, profile):
    cases = {name: s for name, s in summaries.items() if name.startswith("mujoco/")}
    tier1_keys = [f"mujoco/{t}:{lv}" for t, lv in TIERS["tier1"]]
    missing_tier1 = [k for k in tier1_keys if k not in cases]
    flat = summaries.get("mujoco/flat:0")
    ops = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}

    def check(value, op, threshold):
        return dict(value=value, operator=op, threshold=threshold,
                    passed=value is not None and ops[op](value, threshold))

    def result(checks, missing_required):
        if not checks:
            out = dict(status="not_applicable", passed=False, checks={})
            if missing_required:
                out["missing_cases"] = missing_required
            return out
        sub_ok = all(c["passed"] for c in checks.values())
        if missing_required:
            return dict(status="partial" if sub_ok else "failed", passed=False,
                        checks=checks, missing_cases=missing_required)
        return dict(status="passed" if sub_ok else "failed", passed=sub_ok, checks=checks)

    gait, safety = {}, {}
    if flat is not None:
        for key, op, threshold in (("cadence_hz", "<=", 2.70), ("stance_knee_min_deg", "<=", 6.0),
                                   ("arm_leg_corr", ">", .90), ("peak_grf_bw", "<", 1.25)):
            gait[key] = check(flat.get(key), op, threshold)
        gait["stance_knee_min_deg_positive"] = check(flat.get("stance_knee_min_deg"), ">", 0.0)
        if not missing_tier1:
            t1_vals = [cases[k].get("success") for k in tier1_keys]
            t1_succ = None if None in t1_vals else float(np.mean(t1_vals))
            gait["tier1_success"] = check(t1_succ, ">=", .98)
    if cases and profile == "g1_35nm" and flat is not None:
        safety["flat_torque_saturation_rate"] = check(flat.get("torque_saturation_rate"), "<", .0005)
        for key, reduce, op, threshold in (("torque_saturation_rate", np.mean, "<", .005),
                                           ("landing_area_frac", np.mean, ">=", .90),
                                           ("peak_grf_bw", max, "<", 2.2)):
            values = [s.get(key) for s in cases.values()]
            value = None if None in values else float(reduce(values))
            label = ("max_" if reduce is max else "mean_") + key
            safety[label] = check(value, op, threshold)
            if value is None:
                safety[label]["missing_cases"] = [name for name, s in cases.items() if s.get(key) is None]
    gait_missing = ["mujoco/flat:0"] if (cases and flat is None) else (missing_tier1 if flat is not None else [])
    safety_missing = ([] if profile != "g1_35nm" or not cases
                      else (["mujoco/flat:0"] if flat is None else missing_tier1))
    return dict(tier1_gait_gate=result(gait, gait_missing), safety_35nm_gate=result(safety, safety_missing))


def run_courses(args, cases, seeds, policy, cfg, dt, mapper, xml, tmp, device):
    engines = ("raisim", "mujoco") if args.engine == "both" else (args.engine,)
    episodes, summaries, tier_rows = {}, {}, defaultdict(list)
    if args.suite == "s4_udp":
        probe = load_native().Probe(str(ROOT), dump_mini_yaml(dict(cfg, enable_lidar=False)))
    for tier, terrain, level in cases:
        if args.suite == "s4_udp":
            values = []
            for seed in seeds:
                frozen = benchmark_course(probe, terrain, level, seed)
                with tempfile.TemporaryDirectory(dir=tmp) as work:
                    row = udp_episode(args, terrain, level, seed, frozen, Path(work), cfg["actuator_profile"], device)
                values.append(dict(seed=seed, goal=frozen[1].tolist(), **row))
            by_engine = {f"mujoco/{terrain}": values}
        else:
            by_engine, _ = evaluation.evaluate([terrain], level, seeds, engines, policy, cfg, dt, mapper, xml,
                                               args.oracle_map, course_fn=benchmark_course)
        for name, values in by_engine.items():
            label = f"{name}:{level}"
            episodes[label], summaries[label] = values, summarize(values)
            if tier:
                tier_rows[f"{name.split('/')[0]}/{tier}"].extend(values)
    tiers = {key: summarize(rows) for key, rows in tier_rows.items()}
    for table in (summaries, tiers):
        if table:
            print(metrics.markdown_table(table))
            print(metrics.markdown_table(table, metrics.WALK_KEYS))
            if args.suite == "s4_udp":
                print(metrics.markdown_table(table, ("rtt_ms_p50", "rtt_ms_p95", "map_age_ms_p50", "map_age_ms_p95")))
    result = dict(episodes=episodes, summary=summaries, tiers=tiers)
    if args.suite == "tiers":
        result["gates"] = gates(summaries, cfg["actuator_profile"])
        for name, gate in result["gates"].items():
            print(f"{name}: {gate['status']}")
    return result


def udp_episode(args, terrain, level, seed, frozen, work, profile, device):
    course, record = work / "course.npz", work / "trajectory.npz"
    np.savez(course, **dict(zip(("surfaces", "goal", "state", "velocity"), frozen)))
    state, cmd, grid, goal, lidar = map(str, range(args.base_port, args.base_port + 5))
    source = ["--bundle", str(args.bundle.resolve())]
    commands = {
        "perception": [*source, "--device", device, "--map-port", grid, "--lidar-port", lidar]
                      + (["--deterministic-map"] if args.deterministic_map else []),
        "runtime": [*source, "--state-port", state, "--cmd-port", cmd, "--goal-port", goal, "--map-port", grid,
                    "--record-dir", str(work), "--no-bench"],
        "sim2sim": [*source, "--state-port", state, "--cmd-port", cmd, "--goal-port", goal, "--lidar-port", lidar,
                    "--headless", "--lidar", "--stop-on-finish", "--course-npz", str(course), "--record", str(record),
                    "--terrain", terrain, "--level", str(level), "--seed", str(seed), "--actuator-profile", profile],
    }
    children = {}
    with ExitStack() as logs:
        try:
            for name, flags in commands.items():
                log = logs.enter_context((work / f"{name}.log").open("w"))
                children[name] = subprocess.Popen(["bash", "scripts/run.sh", "-u", f"deploy/{name}.py", *flags],
                                                  cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                                  env={**os.environ, "PARKOUR_UDP_LOCAL_ONLY": "1"})
            deadline = time.monotonic() + 80
            while True:
                for name, proc in children.items():
                    code = proc.poll()
                    if code is not None and (code or name == "perception"):
                        raise RuntimeError(f"{name} exited with code {code}")
                if children["runtime"].returncode == children["sim2sim"].returncode == 0:
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError("UDP episode timed out")
                time.sleep(.05)
        except Exception as exc:
            tail = "\n".join(p.name + "\n" + p.read_text()[-2000:] for p in sorted(work.glob("*.log")))
            raise RuntimeError(f"{exc}\n{tail}") from exc
        finally:
            for proc in children.values():
                if proc.poll() is None:
                    proc.terminate()
            for proc in children.values():
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    with np.load(record) as traj:
        if not len(traj["q"]):
            raise RuntimeError("sim2sim did not release from gantry")
        row = metrics.episode_metrics(traj)
    with np.load(next(work.glob("run_*.npz"))) as flight:
        row["runtime_steps"] = len(flight["rtt_ms"])
        for name in ("rtt_ms", "map_age_ms"):
            for percentile in (50, 95, 99):
                row[f"{name}_p{percentile}"] = float(np.percentile(flight[name], percentile))
    return {k: v for k, v in row.items() if not isinstance(v, float) or math.isfinite(v)}


def control_episode(test, seed, policy, cfg, dt, mapper, xml):
    import mujoco
    from deploy.mujoco_model import MujocoGoalEnv

    push = test == "push_recovery"
    stop = test == "emergency_stop"
    goal_x = {"emergency_stop": 4., "turn_90": 3., "push_recovery": 6.}[test]
    env = MujocoGoalEnv(xml, terrain="rough" if push else "flat", level=2 if push else 0, seed=seed,
                        goal=(goal_x, 0, 0), q0=policy.q0, base_z0=policy.base_z0,
                        actuator_profile=cfg["actuator_profile"], action_clip=cfg["action_clip"],
                        lidar_rays_per_scan=cfg["lidar_rays_per_scan"])
    env.model.opt.timestep, env.decimation = cfg["sim_dt"], cfg["decimation"]
    torch.manual_seed(seed)
    obs = env.obs()
    runner = evaluation.RolloutPolicy(policy, obs, dt, mapper)
    switch = round((3.0 if stop else 2.0) / dt)
    hold_ticks = max(1, round(0.5 / dt))
    x0 = env.base_pose[0]
    x_switch = None
    speeds, max_lateral = [], 0.0
    ticks = round(CONTROL_SECONDS[test] / dt)
    for tick in range(ticks):
        if not push and tick == switch:
            x, y, _, yaw = env.base_pose
            x_switch = x
            if stop:
                env.goal = np.array([x, y, yaw])
            else:
                target_yaw = (yaw + np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
                env.goal = np.array([x + 2.5 * np.cos(target_yaw), y + 2.5 * np.sin(target_yaw), target_yaw])
            obs["cmd"] = env.cmd()
        if push and tick in (round(2.5 / dt), round(5.0 / dt)):
            env.data.qvel[1] += .65 if tick == round(2.5 / dt) else -.65
            mujoco.mj_forward(env.model, env.data)
            obs = env.obs()
        action = runner.act(env, obs, tick)
        if not np.isfinite(action).all():
            env.failure = "non_finite_action"
            break
        obs = evaluation.step_mujoco(env, action, cfg["action_scale"])
        speeds.append(float(np.linalg.norm(env.data.qvel[:2])))
        max_lateral = max(max_lateral, abs(env.base_pose[1]))
        if env.failure:
            break

    x, y, _, yaw = env.base_pose
    dist = float(np.linalg.norm(env.goal[:2] - [x, y]))
    yaw_error = abs((env.goal[2] - yaw + np.pi) % (2 * np.pi) - np.pi)
    if push:
        values = dict(max_abs_y_m=max_lateral, forward_progress_m=x - x0)
        passed = max_lateral < 1.2 and x - x0 > 3.5
    elif stop:
        pre = speeds[max(0, switch - hold_ticks):switch]
        pre_speed = float(np.mean(pre)) if pre and x_switch is not None else None
        pre_prog = float(x_switch - x0) if x_switch is not None else None
        moving_ok = pre_speed is not None and pre_speed >= .45 and pre_prog >= 1.0
        stop_time = next(((i - switch + 1) * dt for i in range(switch, len(speeds) - hold_ticks + 1)
                          if max(speeds[i:i + hold_ticks]) < .15), None)
        final_speed = speeds[-1] if len(speeds) > switch else None
        values = dict(pre_stop_speed_mps=pre_speed, pre_stop_progress_m=pre_prog,
                      stop_latency_s=stop_time, final_speed_mps=final_speed,
                      final_drift_m=dist if env.step_count > switch else None)
        passed = (moving_ok and stop_time is not None and stop_time <= 1.0
                  and final_speed is not None and final_speed < .15 and dist < .35)
    else:
        values = dict(final_dist_m=dist, final_yaw_error_rad=yaw_error)
        passed = dist < metrics.SUCCESS_RADIUS and yaw_error < math.radians(metrics.SUCCESS_YAW_DEG)
    values = {key: value if value is not None and np.isfinite(value) else None for key, value in values.items()}
    return dict(seed=seed, duration_s=env.step_count * dt, failure_reason=env.failure,
                passed=bool(passed and not env.failure and env.step_count == ticks), **values)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, choices=("tiers", "s4_udp", "control"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--bundle", type=Path)
    parser.add_argument("--tier", choices=(*TIERS, "all"))
    parser.add_argument("--terrains", help="comma-separated terrain names")
    parser.add_argument("--level", type=int, choices=range(10))
    parser.add_argument("--engine", choices=("raisim", "mujoco", "both"))
    parser.add_argument("--episodes", type=int, default=10, help="episodes per case")
    parser.add_argument("--seed", type=int, default=50001)
    parser.add_argument("--base-port", type=int, default=55100, help="first of five consecutive localhost UDP ports")
    parser.add_argument("--actuator-profile", choices=("auto", *C.ACTUATOR_PROFILES), default="auto")
    parser.add_argument("--oracle-map", action="store_true")
    parser.add_argument("--deterministic-map", action="store_true")
    parser.add_argument("--lidar", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.episodes < 1 or not 0 <= args.seed <= args.seed + args.episodes - 1 < 2**31:
        parser.error("expected positive episodes and non-negative signed 32-bit seeds")
    if args.level is not None and (args.suite != "s4_udp" or args.tier):
        parser.error("--level applies to s4_udp courses specified without --tier")
    if args.suite == "s4_udp" and (args.bundle is None or not 1 <= args.base_port <= 65531):
        parser.error("s4_udp requires a student bundle and five valid UDP ports")
    if args.suite != "tiers" and (args.oracle_map or args.engine not in (None, "mujoco")):
        parser.error("control and s4_udp use MuJoCo with the policy's deployed inputs")
    if args.suite == "control" and (args.tier or args.terrains):
        parser.error("control uses the three fixed controllability tests")
    args.level = args.level or 0
    args.engine = args.engine or ("both" if args.suite == "tiers" else "mujoco")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if args.terrains:
        args.terrains = list(dict.fromkeys(t.strip() for t in args.terrains.split(",")))
        if set(args.terrains) - set(C.TERRAINS):
            parser.error(f"unknown terrain in {args.terrains}")
    cases = selected_cases(args)
    if not cases:
        parser.error("no terrain cases selected")
    seeds = range(args.seed, args.seed + args.episodes)
    torch.set_num_threads(1)
    policy = evaluation.Policy(args.checkpoint, args.bundle)
    if args.suite == "s4_udp" and policy.teacher:
        parser.error("the UDP runtime requires a student policy")
    cfg, dt = evaluation.evaluation_config(policy, args.actuator_profile, args.lidar, args.oracle_map)
    with tempfile.TemporaryDirectory(prefix="parkour-bench-") as tmp:
        xml, mapper = None, None
        if args.suite != "s4_udp":
            if args.engine != "raisim":
                xml = evaluation.robot_model(args.bundle, cfg, tmp)
            if cfg["enable_lidar"]:
                mapper = evaluation.make_mapper(policy, args.deterministic_map, device=device)
        if args.suite == "control":
            episodes = {test: [control_episode(test, seed, policy, cfg, dt, mapper, xml) for seed in seeds]
                        for test in CONTROL_SECONDS}
            summary = {test: dict(episodes=len(rows), success=float(np.mean([r["passed"] for r in rows])))
                       for test, rows in episodes.items()}
            print(metrics.markdown_table(summary, ("success",)))
            report = dict(episodes=episodes, summary=summary)
        else:
            report = run_courses(args, cases, seeds, policy, cfg, dt, mapper, xml, tmp, device)
    if args.out:
        lidar = cfg["enable_lidar"] or args.suite == "s4_udp"
        deterministic = args.deterministic_map or policy.meta.get("perception", {}).get("deterministic_fuse", False)
        report.update(suite=args.suite, policy=str(args.bundle or args.checkpoint), seed=args.seed, control_dt=dt,
                      actuator_profile=cfg["actuator_profile"], oracle_map=args.oracle_map,
                      lidar=lidar, deterministic_map=bool(lidar and deterministic))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    # Unwind the episode cleanup when a batch job running the benchmark is terminated.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    main()
