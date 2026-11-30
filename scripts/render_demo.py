#!/usr/bin/env python
"""Render MuJoCo zero-shot sim2sim multi-terrain grid and Mid-360 Neural Map WebP demos.

Examples:
    bash scripts/run.sh scripts/render_demo.py --bundle deployments/student_parkour \\
        --mode grid --terrains climb_up:4,stairs_up:8,stairs_down:8,gaps:4,stones:5,boxes:5 \\
        --out docs/media/mujoco_sim2sim_grid.webp
    bash scripts/run.sh scripts/render_demo.py --bundle deployments/student_parkour \\
        --mode nmap --terrain stairs_up --level 8 --out docs/media/neural_map_loop.webp
    bash scripts/run.sh scripts/render_demo.py --bundle deployments/baseline \\
        --bundle-b deployments/candidate --mode compare --level 4 --out docs/media/compare.webp
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from deploy.mujoco_model import LIDAR_DEFAULT_RAYS, MujocoGoalEnv, build_robot_xml, heights_at  # noqa: E402
from loco import contract as C  # noqa: E402
from loco.env import dump_mini_yaml, load_native  # noqa: E402
from scripts.eval import EPISODE_SECONDS, Policy, frozen_course, step_mujoco  # noqa: E402

DEFAULT_GRID_TERRAINS = ("climb_up", "stairs_up", "stairs_down", "gaps", "stones", "boxes")
DEFAULT_COMPARE_TERRAINS = ("flat", "stairs_up", "gaps", "climb_up")
TERRAIN_TITLES = {
    "flat": "Flat",
    "rough": "Rough",
    "stairs_up": "Stairs Up",
    "stairs_down": "Stairs Down",
    "gaps": "Gaps",
    "stones": "Stepping Stones",
    "boxes": "Boxes",
    "climb_up": "Climb Up",
    "climb_down": "Climb Down",
}


def add_sphere(scene: mujoco.MjvScene, pos, radius: float, rgba) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        int(mujoco.mjtGeom.mjGEOM_SPHERE),
        np.array([radius, 0.0, 0.0], dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def add_cylinder(scene: mujoco.MjvScene, pos, radius: float, half_h: float, rgba) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        int(mujoco.mjtGeom.mjGEOM_CYLINDER),
        np.array([radius, half_h, 0.0], dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def make_camera(base_pos, azimuth=128.0, elevation=-22.0, distance=3.1) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
    cam.lookat[:] = [float(base_pos[0]) + 0.35, float(base_pos[1]), float(base_pos[2]) - 0.05]
    cam.azimuth = azimuth
    cam.elevation = elevation
    cam.distance = distance
    return cam


def draw_badge(img: np.ndarray, text: str, x=10, y=10, bg=(18, 22, 28), fg=(240, 244, 248), scale=0.52) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), bl = cv2.getTextSize(text, font, scale, 1)
    x2, y2 = min(img.shape[1] - 1, x + tw + 14), min(img.shape[0] - 1, y + th + bl + 10)
    overlay = img[y:y2, x:x2].astype(np.float32)
    img[y:y2, x:x2] = (0.28 * overlay + 0.72 * np.array(bg, dtype=np.float32)).astype(np.uint8)
    cv2.putText(img, text, (x + 7, y + th + 5), font, scale, fg, 1, cv2.LINE_AA)


def render_nmap_panel(nmap: np.ndarray, tmap: np.ndarray, lidar_pts_local: np.ndarray | None, cmd: np.ndarray,
                      step_t: float, speed: float, dist: float, title: str, height=360, width=420) -> np.ndarray:
    """Right-hand live Mid-360 Neural Map vs Ground-Truth Terrain panel (RGB uint8)."""
    panel = np.full((height, width, 3), (18, 22, 28), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(panel, f"Mid-360 Neural Map (10 Hz) | {title}", (14, 24), font, 0.46, (235, 240, 246), 1, cv2.LINE_AA)

    z_lo, z_hi = -0.35, 0.25

    def colorize_height(z_arr: np.ndarray, mask_unseen: bool) -> np.ndarray:
        z_flip = np.flip(z_arr, axis=(0, 1))
        norm = np.clip((z_flip - z_lo) / (z_hi - z_lo), 0.0, 1.0)
        rgb = cv2.cvtColor(cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        if mask_unseen:
            rgb[z_flip <= -1.4] = (30, 36, 46)
        return rgb

    z_rgb = colorize_height(nmap[..., 2], mask_unseen=True)
    gt_rgb = colorize_height(tmap[..., 2], mask_unseen=True)

    map_h, map_w = 240, 170
    z_big = cv2.resize(z_rgb, (map_w, map_h), interpolation=cv2.INTER_NEAREST)
    gt_big = cv2.resize(gt_rgb, (map_w, map_h), interpolation=cv2.INTER_NEAREST)

    grid = C.map_grid_xy()
    x_min, x_max = float(grid[0, 0, 0]), float(grid[-1, 0, 0])
    y_min, y_max = float(grid[0, 0, 1]), float(grid[0, -1, 1])

    def to_px(lx: float, ly: float):
        px = int(round((y_max - ly) / (y_max - y_min) * (map_w - 1)))
        py = int(round((x_max - lx) / (x_max - x_min) * (map_h - 1)))
        return px, py

    if lidar_pts_local is not None and len(lidar_pts_local):
        pts = lidar_pts_local
        m = (pts[:, 0] >= x_min) & (pts[:, 0] <= x_max) & (pts[:, 1] >= y_min) & (pts[:, 1] <= y_max)
        for lx, ly in pts[m][::2, :2]:
            px, py = to_px(float(lx), float(ly))
            if 0 <= px < map_w and 0 <= py < map_h:
                cv2.circle(z_big, (px, py), 1, (255, 65, 65), -1)

    rx, ry = to_px(0.0, 0.0)
    gx, gy = to_px(float(np.clip(cmd[0], x_min, x_max)), float(np.clip(cmd[1], y_min, y_max)))
    for canvas in (z_big, gt_big):
        cv2.arrowedLine(canvas, (rx, ry), (rx, max(4, ry - 22)), (255, 255, 255), 2, tipLength=0.35)
        cv2.circle(canvas, (rx, ry), 4, (255, 255, 255), -1)
        cv2.circle(canvas, (gx, gy), 5, (70, 255, 110), -1)

    x0_z, y0_m = 18, 52
    x0_gt = x0_z + map_w + 26
    panel[y0_m:y0_m + map_h, x0_z:x0_z + map_w] = z_big
    panel[y0_m:y0_m + map_h, x0_gt:x0_gt + map_w] = gt_big
    cv2.rectangle(panel, (x0_z - 1, y0_m - 1), (x0_z + map_w, y0_m + map_h), (80, 92, 108), 1)
    cv2.rectangle(panel, (x0_gt - 1, y0_m - 1), (x0_gt + map_w, y0_m + map_h), (80, 92, 108), 1)

    cv2.putText(panel, "Neural Map + LiDAR", (x0_z, y0_m - 8), font, 0.40, (195, 208, 224), 1, cv2.LINE_AA)
    cv2.putText(panel, "True Terrain (same z)", (x0_gt, y0_m - 8), font, 0.40, (195, 208, 224), 1, cv2.LINE_AA)

    y_hud = y0_m + map_h + 26
    cv2.putText(panel, f"t = {step_t:4.1f}s   v = {speed:4.2f} m/s   goal = {dist:4.2f} m",
                (18, y_hud), font, 0.44, (220, 230, 242), 1, cv2.LINE_AA)
    cv2.putText(panel, "White: heading | Green: goal | Red: Mid-360 hits",
                (18, y_hud + 22), font, 0.36, (150, 165, 182), 1, cv2.LINE_AA)
    return panel


def load_side(checkpoint, bundle, nmap: bool, tmp) -> SimpleNamespace:
    """Policy + its eval env config, control dt, Mid-360 mapper (if needed) and MuJoCo robot model."""
    policy = Policy(checkpoint, bundle)
    lidar = policy.needs_neural_map or nmap
    cfg = C.load_config(str(ROOT / "configs/base.yaml"))["env"]
    cfg.update(policy.meta.get("env", {}))
    # The policy's own nominal pose, never base.yaml's default pose (legacy bundles have no env q0 / base_z0).
    cfg["q0"], cfg["base_z0"] = policy.q0.tolist(), float(policy.base_z0)
    cfg.pop("terrain_probs", None)  # fixed courses set terrain explicitly; keeps old bundles compatible
    cfg.update(action_clip=policy.meta.get("action_clip", cfg["action_clip"]),
               action_scale=policy.meta.get("action_scale", cfg["action_scale"]),
               randomize=False, curriculum=False, episode_seconds=EPISODE_SECONDS, enable_lidar=lidar)
    dt = float(policy.meta.get("control_dt", cfg["sim_dt"] * cfg["decimation"]))
    cfg["sim_dt"] = dt / cfg["decimation"]
    mapper = None
    if lidar:
        from deploy.perception import NeuralMap
        options = dict(policy.meta.get("perception", {}))
        options.pop("device", None)
        if "model_path" in options:
            options["model_path"] = str(ROOT / options["model_path"])
        mapper = NeuralMap(device="cuda" if torch.cuda.is_available() else "cpu", **options)
    profile = cfg.get("actuator_profile", "g1_35nm")
    robot_xml = bundle / "robot.xml" if bundle else build_robot_xml(tempfile.mkdtemp(dir=tmp),
                                                                    ROOT / "assets/g1" / cfg["robot_file"],
                                                                    actuator_profile=profile)
    return SimpleNamespace(policy=policy, cfg=cfg, dt=dt, mapper=mapper, robot_xml=robot_xml)


def make_env(side, course, seed: int, episode_s: float) -> MujocoGoalEnv:
    """MuJoCo env on a frozen course ``(surfaces, goal, state, velocity)`` with the policy's own q0 / base_z0."""
    surfaces, goal, state, velocity = course
    cfg = side.cfg
    env = MujocoGoalEnv(side.robot_xml, seed=seed, surfaces=surfaces, goal=goal, episode_s=episode_s,
                        action_clip=cfg["action_clip"],
                        lidar_rays_per_scan=cfg.get("lidar_rays_per_scan", LIDAR_DEFAULT_RAYS),
                        q0=side.policy.q0, base_z0=side.policy.base_z0,
                        actuator_profile=cfg.get("actuator_profile", "g1_35nm"))
    env.model.opt.timestep, env.decimation = cfg["sim_dt"], cfg["decimation"]
    env.set_pose(state[:3], state[3:7], state[7:])
    env.data.qvel[:3] = velocity[:3]
    env.data.qvel[3:6] = env.rot.T @ velocity[3:6]
    env.data.qvel[env.vadr] = velocity[6:]
    mujoco.mj_forward(env.model, env.data)
    return env


def retarget(course, src: Policy, dst: Policy):
    """Shift a frozen course's initial joint pose / base height from ``src``'s defaults to ``dst``'s."""
    surfaces, goal, state, velocity = course
    state = np.array(state, dtype=np.float64)
    state[2] += dst.base_z0 - src.base_z0
    state[7:] += dst.q0 - src.q0
    return surfaces, goal, state, velocity


@torch.no_grad()
def rollout_and_record(course, terrain: str, level: int, seed: int, side, max_s: float, stride: int,
                       width: int, height: int, render_nmap: bool = False, show_lidar_3d: bool = False,
                       label: str | None = None):
    surfaces, goal, _, _ = course
    policy, cfg, dt, mapper = side.policy, side.cfg, side.dt, side.mapper
    env = make_env(side, course, seed, EPISODE_SECONDS)

    obs = env.obs()
    hist = np.repeat(obs["prop"][None], policy.meta["hist_len"], axis=0) if not policy.teacher else None
    if mapper is not None:
        torch.manual_seed(seed)
        mapper.reset()
    period = max(1, round(0.1 / dt))
    neural_map = None
    last_pts_world = None
    last_pts_local = None

    goal_z = float(heights_at(goal[:2], surfaces))
    renderer = mujoco.Renderer(env.model, height=height, width=width)
    frames = []
    max_ticks = int(round(max_s / dt))
    reached_ticks = 0

    try:
      for tick in range(max_ticks):
        if mapper is not None:
            if tick % period == 0:
                pts_local, lpose, bpose = env.lidar_point_frame()
                from deploy.perception import points_to_em
                em = points_to_em(pts_local)
                mapper.update(em, lpose, bpose)
                last_pts_local = pts_local
                if show_lidar_3d and len(pts_local):
                    c, s = np.cos(lpose[3]), np.sin(lpose[3])
                    wxy = np.stack([c * pts_local[:, 0] - s * pts_local[:, 1] + lpose[0],
                                    s * pts_local[:, 0] + c * pts_local[:, 1] + lpose[1]], -1)
                    last_pts_world = np.column_stack([wxy, pts_local[:, 2] + lpose[2]])
            if policy.needs_neural_map:
                neural_map = mapper.query(env.base_pose)
        if hist is not None:
            hist[:-1] = hist[1:]
            hist[-1] = obs["prop"]
        action = policy.act(obs, hist, neural_map)
        obs = step_mujoco(env, action, cfg["action_scale"])

        bp = env.base_pose
        dist = float(np.linalg.norm(goal[:2] - bp[:2]))
        if tick % stride == 0:
            cam = make_camera(bp[:3], azimuth=128.0 if terrain != "flat" else 135.0, elevation=-22.0, distance=3.0)
            renderer.update_scene(env.data, camera=cam)
            # Goal marker ring / pillar
            add_cylinder(renderer.scene, [goal[0], goal[1], goal_z + 0.02], 0.22, 0.02, [0.15, 0.92, 0.35, 0.85])
            add_sphere(renderer.scene, [goal[0], goal[1], goal_z + 0.35], 0.07, [0.15, 0.95, 0.35, 0.9])
            if show_lidar_3d and last_pts_world is not None:
                near = last_pts_world[np.linalg.norm(last_pts_world[:, :2] - bp[:2], axis=1) < 2.8]
                step_pts = max(1, len(near) // 240)
                for p in near[::step_pts]:
                    add_sphere(renderer.scene, p, 0.017, [1.0, 0.25, 0.2, 0.85])
            rgb = renderer.render().copy()
            speed = float(np.linalg.norm(env.data.qvel[:2]))
            title = TERRAIN_TITLES.get(terrain, terrain)
            if label:
                z = bp[2] - float(heights_at(bp[:2], surfaces))
                draw_badge(rgb, f"{label} | {title} L{level} | v={speed:.2f} m/s | z={z:.2f} m")
            else:
                draw_badge(rgb, f"{title} (L{level}) | d={dist:.2f}m")
            if render_nmap:
                nmap_show = neural_map if neural_map is not None else np.zeros((*C.MAP_SHAPE, 4), np.float32)
                right = render_nmap_panel(nmap_show, obs["teacher_map"], last_pts_local, obs["cmd"], tick * dt, speed,
                                          dist, TERRAIN_TITLES.get(terrain, terrain), height=height, width=420)
                rgb = np.concatenate([rgb, right], axis=1)
            frames.append(rgb)

        if env.failure:
            break
        if dist < 0.45:
            reached_ticks += 1
            if reached_ticks >= int(1.5 / dt):
                break
    finally:
        renderer.close()
    final_dist = float(np.linalg.norm(goal[:2] - env.base_pose[:2]))
    success = (not env.failure) and final_dist < 0.5
    return frames, success, not env.failure, final_dist


@torch.no_grad()
def find_best_seed(probe, terrain: str, level: int, side, seed_start: int, tries: int) -> int:
    policy, cfg, dt, mapper = side.policy, side.cfg, side.dt, side.mapper
    best = (False, False, 1e9, seed_start)
    for seed in range(seed_start, seed_start + tries):
        course = frozen_course(probe, terrain, level, seed)
        goal, state = course[1], course[2]
        # Skip trivial stand-in-place goals for showcase demos
        if np.linalg.norm(goal[:2] - state[:2]) < 1.8:
            continue
        env = make_env(side, course, seed, 10.0)
        obs = env.obs()
        hist = np.repeat(obs["prop"][None], policy.meta["hist_len"], axis=0) if not policy.teacher else None
        if mapper is not None:
            torch.manual_seed(seed)
            mapper.reset()
        period = max(1, round(0.1 / dt))
        neural_map = None
        for tick in range(int(round(10.0 / dt))):
            if mapper is not None:
                if tick % period == 0:
                    mapper.update(*env.lidar_frame())
                if policy.needs_neural_map:
                    neural_map = mapper.query(env.base_pose)
            if hist is not None:
                hist[:-1] = hist[1:]
                hist[-1] = obs["prop"]
            obs = step_mujoco(env, policy.act(obs, hist, neural_map), cfg["action_scale"])
            if env.failure:
                break
        dist = float(np.linalg.norm(goal[:2] - env.base_pose[:2]))
        surv = not env.failure
        succ = surv and dist < 0.5
        cand = (succ, surv, -dist, seed)
        if cand[:3] > (best[0], best[1], -best[2]):
            best = (succ, surv, dist, seed)
        if succ and dist < 0.35:
            break
    print(f"[demo] {terrain} L{level}: selected seed={best[3]} (succ={best[0]}, surv={best[1]}, dist={best[2]:.2f}m)")
    return best[3]


def encode_webp(frames: list[np.ndarray], out_path: Path, fps: float, quality: int = 72) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", f"{fps:.3f}", "-i", "-",
        "-c:v", "libwebp", "-lossless", "0", "-q:v", str(quality),
        "-compression_level", "6", "-loop", "0", "-an", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f).tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {err}")
    kb = out_path.stat().st_size / 1024.0
    print(f"[demo] wrote {out_path} ({len(frames)} frames, {w}x{h}, {kb:.0f} KiB)")


def tile(clips: list[list[np.ndarray]], cols: int) -> list[np.ndarray]:
    """Pad clips to a common length (holding the last frame) and tile them row-major, ``cols`` per row."""
    n = max(len(c) for c in clips)
    clips = [c + [c[-1]] * (n - len(c)) for c in clips]
    rows = -(-len(clips) // cols)
    clips += [[np.full_like(clips[0][0], (18, 22, 28))] * n] * (rows * cols - len(clips))
    return [np.concatenate([np.concatenate([clips[r * cols + c][t] for c in range(cols)], axis=1)
                            for r in range(rows)], axis=0) for t in range(n)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--bundle", type=Path)
    src.add_argument("--checkpoint", type=Path)
    src_b = ap.add_mutually_exclusive_group()
    src_b.add_argument("--bundle-b", type=Path, help="compare: right-hand policy B (A = --bundle/--checkpoint)")
    src_b.add_argument("--checkpoint-b", type=Path)
    ap.add_argument("--label-a", default="baseline")
    ap.add_argument("--label-b", default="candidate")
    ap.add_argument("--mode", choices=("grid", "nmap", "compare"), required=True)
    ap.add_argument("--terrains", default=None, help="grid default: %s; compare default: %s" % (
        ",".join(DEFAULT_GRID_TERRAINS), ",".join(DEFAULT_COMPARE_TERRAINS)))
    ap.add_argument("--terrain", default="stairs_up")
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--seed", type=int, default=50001)
    ap.add_argument("--tries", type=int, default=15)
    ap.add_argument("--max-seconds", type=float, default=7.5)
    ap.add_argument("--stride", type=int, default=4, help="record every N 50Hz control steps (4 -> 12.5 fps)")
    ap.add_argument("--quality", type=int, default=70)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    compare = args.mode == "compare"
    if compare and args.bundle_b is None and args.checkpoint_b is None:
        ap.error("--mode compare needs --bundle-b or --checkpoint-b")
    terrains = [t.strip() for t in (args.terrains or ",".join(
        DEFAULT_COMPARE_TERRAINS if compare else DEFAULT_GRID_TERRAINS)).split(",") if t.strip()]

    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="parkour-demo-") as tmp:
        side = load_side(args.checkpoint, args.bundle, args.mode == "nmap", tmp)
        ref = load_side(args.checkpoint_b, args.bundle_b, False, tmp) if compare else side  # course + seed source
        if compare and not np.isclose(side.dt, ref.dt, rtol=0, atol=1e-6):
            raise ValueError(f"--mode compare needs equal control periods so paired frames share sim time: "
                             f"A dt={side.dt!r} s, B dt={ref.dt!r} s")
        probe = load_native().Probe(str(ROOT), dump_mini_yaml(ref.cfg))
        fps = 1.0 / (ref.dt * args.stride)
        if args.mode == "grid":
            clips = []
            for idx, spec in enumerate(terrains):
                terrain, lv = (spec.split(":", 1)[0], int(spec.split(":", 1)[1])) if ":" in spec else (spec, args.level)
                seed = find_best_seed(probe, terrain, lv, side, args.seed + idx * 100, args.tries)
                frames, succ, surv, dist = rollout_and_record(
                    frozen_course(probe, terrain, lv, seed), terrain, lv, seed, side,
                    args.max_seconds, args.stride, width=360, height=240)
                print(f"[demo] recorded {terrain} L{lv}: {len(frames)} frames, succ={succ}, surv={surv}, dist={dist:.2f}m")
                clips.append(frames)
            encode_webp(tile(clips, 3 if len(clips) > 4 else 2), args.out, fps=fps, quality=args.quality)
        elif compare:  # one frozen course per terrain (seed picked on B), rows of [A | B]
            clips = []
            for idx, spec in enumerate(terrains):
                terrain, lv = (spec.split(":", 1)[0], int(spec.split(":", 1)[1])) if ":" in spec else (spec, args.level)
                seed = find_best_seed(probe, terrain, lv, ref, args.seed + idx * 100, args.tries)
                course = frozen_course(probe, terrain, lv, seed)
                for s, label, c in ((side, args.label_a, retarget(course, ref.policy, side.policy)),
                                    (ref, args.label_b, course)):
                    frames, succ, surv, dist = rollout_and_record(
                        c, terrain, lv, seed, s, args.max_seconds, args.stride, width=360, height=240,
                        label=label)
                    print(f"[demo] {label} {terrain} L{lv} seed={seed}: {len(frames)} frames, succ={succ}, surv={surv}, "
                          f"dist={dist:.2f}m")
                    clips.append(frames)
            encode_webp(tile(clips, 2), args.out, fps=fps, quality=args.quality)
        else:
            seed = find_best_seed(probe, args.terrain, args.level, side, args.seed, args.tries)
            frames, succ, surv, dist = rollout_and_record(
                frozen_course(probe, args.terrain, args.level, seed), args.terrain, args.level, seed, side,
                args.max_seconds, args.stride, width=520, height=360, render_nmap=True, show_lidar_3d=True)
            print(f"[demo] recorded nmap {args.terrain}: {len(frames)} frames, succ={succ}, surv={surv}, dist={dist:.2f}m")
            encode_webp(frames, args.out, fps=fps, quality=args.quality)


if __name__ == "__main__":
    main()
