"""Unified 50 Hz ONNX Runtime controller, identical for MuJoCo sim2sim and the real G1.

    python deploy/runtime.py --bundle deployments/<run> [--cores 4,5,6,7] [--robot-host 127.0.0.1]

State machine (driven by remote / keyboard buttons carried in the 55001 state packets):
    ZeroTorque --start--> MoveToDefault (2 s) --> HoldDefault --A--> ActivePolicy
    Any phase --stop--> Damping (kp=0, kd=8) --> exit
    MoveToDefault / HoldDefault / ActivePolicy --state loss--> Damping
    ActivePolicy --stale map | invalid action--> Damping
The loop is clocked by state arrivals (bridge / sim publish at 50 Hz).
``--auto-test-steps N`` exits cleanly after N policy steps (CI).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deploy import transport as T  # noqa: E402
from loco import contract as C  # noqa: E402

DAMPING_KD = 8.0
MOVE_S = 2.0
STATE_TIMEOUT_NS = 250_000_000
ACTIVATION_BLEND_S = 0.25
MAP_XY = C.map_grid_xy()
MAP_SHAPE = (*C.MAP_SHAPE, C.STUDENT_MAP_DIM)


class Stop(Exception):
    pass


MIN_BASE_Z0 = 0.2


def validate_pose(q0, base_z0):
    """Strict nominal pose check: finite numeric ``q0 (23,)`` inside the URDF hard stops and finite ``base_z0 > 0.2``.

    Raises ``ValueError`` instead of clipping, so a corrupt bundle can never silently shift the default pose.
    Returns ``(q0 float32 (23,), base_z0 float)``."""
    q = np.asarray(q0)
    if q.dtype.kind not in "iuf" or q.shape != (C.NUM_JOINTS,):
        raise ValueError(f"q0 must be a numeric ({C.NUM_JOINTS},) vector, got dtype={q.dtype} shape={q.shape}")
    q = q.astype(np.float64)
    if not np.isfinite(q).all():
        raise ValueError("q0 must be finite")
    bad = np.flatnonzero((q < C.JOINT_LOWER - 1e-6) | (q > C.JOINT_UPPER + 1e-6))  # 1e-6: float32 round-off only
    if bad.size:
        raise ValueError("q0 outside joint limits: " + ", ".join(
            f"{C.JOINT_NAMES[j]}={q[j]:.4g} not in [{C.JOINT_LOWER[j]:.4g}, {C.JOINT_UPPER[j]:.4g}]" for j in bad))
    if isinstance(base_z0, (bool, np.bool_)) or not isinstance(base_z0, (int, float, np.integer, np.floating)):
        raise ValueError(f"base_z0 must be a number, got {base_z0!r}")
    z = float(base_z0)
    if not np.isfinite(z) or z <= MIN_BASE_Z0:
        raise ValueError(f"base_z0 must be finite and > {MIN_BASE_Z0} m, got {z!r}")
    return q.astype(np.float32), z


def resolve_pose(meta: dict):
    """Per-policy ``(q0, base_z0)``: top-level ``policy.json`` keys (legacy bundles), else ``env`` overrides
    (checkpoints / current bundles), else the legacy contract ``C.Q0`` / ``C.ROOT_Z0``; validated by :func:`validate_pose`."""
    env = meta.get("env") or {}
    return validate_pose(meta["q0"] if "q0" in meta else env.get("q0", C.Q0),
                         meta["base_z0"] if "base_z0" in meta else env.get("base_z0", C.ROOT_Z0))


def align_map(grid, map_pose, base_pose):
    """Nearest-cell sample of old map cells at the current yaw-aligned grid centers (matches training/S3)."""
    if base_pose is None or np.array_equal(map_pose, base_pose):
        return grid
    dx, dy, dz, dyaw = base_pose.astype(np.float64) - map_pose
    x, y = MAP_XY[..., 0], MAP_XY[..., 1]
    c0, s0 = np.cos(map_pose[3]), np.sin(map_pose[3])
    c, s = np.cos(dyaw), np.sin(dyaw)
    ix = (c * x - s * y + c0 * dx + s0 * dy - C.MAP_X_RANGE[0]) / C.MAP_RES
    iy = (s * x + c * y - s0 * dx + c0 * dy - C.MAP_Y_RANGE[0]) / C.MAP_RES
    nx, ny = C.MAP_SHAPE
    outside = (ix < -0.5) | (ix > nx - 0.5) | (iy < -0.5) | (iy > ny - 0.5)
    i = np.clip(np.rint(ix).astype(np.intp), 0, nx - 1)
    j = np.clip(np.rint(iy).astype(np.intp), 0, ny - 1)
    aligned = np.empty_like(grid)
    aligned[..., :2] = MAP_XY
    aligned[..., 2] = np.clip(grid[i, j, 2] - dz, -2, 2)
    aligned[..., 3] = grid[i, j, 3]
    aligned[outside, 2:] = (-2, 0.5 * np.log(2.0) + 0.5)
    return aligned


def pin_cores(spec: str | None) -> int:
    """Pin to the requested CPUs that exist in the current mask; returns the thread count to use."""
    if not spec or not hasattr(os, "sched_setaffinity"):
        return 1 if spec is None else len(spec.split(","))
    allowed = os.sched_getaffinity(0)
    cores = sorted({int(c) for c in spec.split(",")} & allowed)
    if not cores:
        print(f"[runtime] cores {spec} unavailable (mask {sorted(allowed)}); not pinning")
        return 1
    os.sched_setaffinity(0, cores)
    print(f"[runtime] pinned to CPUs {cores}")
    return len(cores)


class OnnxPolicy:
    def __init__(self, bundle: Path, threads: int):
        meta_path = bundle / "policy_meta.json"
        if not meta_path.exists():
            meta_path = bundle / "policy.json"
        self.meta = json.loads(meta_path.read_text())
        names = self.meta["joint_names"]
        if names != list(C.JOINT_NAMES) or self.meta.get("num_joints", len(names)) != C.NUM_JOINTS:
            raise SystemExit("[runtime] bundle must use the canonical 23-joint order")
        dt = self.meta.get("control_dt")
        if not isinstance(dt, (float, int)) or not np.isclose(dt, C.POLICY_DT, rtol=0, atol=1e-8):
            raise SystemExit(f"[runtime] control_dt must be {C.POLICY_DT} s (bundle has {dt!r})")
        self.in_names = list(self.meta["in_names"])
        if "lin_vel" in self.in_names or "teacher_map" in self.in_names:
            raise SystemExit("[runtime] teacher bundles need privileged lin_vel/teacher_map: eval-only (scripts/eval.py)")
        self.needs_map = "neural_map" in self.in_names
        if self.meta.get("uses_map", self.needs_map) != self.needs_map:
            raise SystemExit("[runtime] bundle uses_map disagrees with its declared inputs")
        if self.needs_map:
            map_shape = self.meta.get("map_shape") or []
            dmap = self.meta.get("dmap", map_shape[-1] if map_shape else None)
            if dmap != C.STUDENT_MAP_DIM or (map_shape and tuple(map_shape) != MAP_SHAPE):
                raise SystemExit(f"[runtime] bundle neural map must have shape {MAP_SHAPE} (dmap={dmap!r})")
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = max(1, threads), 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(bundle / "policy.onnx"), so, providers=["CPUExecutionProvider"])
        self.hist_len = int(self.meta["hist_len"])
        self.scale, self.clip = float(self.meta["action_scale"]), float(self.meta["action_clip"])
        try:
            self.q0, self.base_z0 = resolve_pose(self.meta)
        except ValueError as e:
            raise SystemExit(f"[runtime] invalid bundle pose: {e}") from e
        self.kp, self.kd = (np.asarray(self.meta[k], np.float32) for k in ("kp", "kd"))
        if any(a.shape != (C.NUM_JOINTS,) or not np.isfinite(a).all() for a in (self.kp, self.kd)):
            raise SystemExit("[runtime] bundle kp and kd must be finite 23-joint vectors")
        shapes = {i.name: [d if isinstance(d, int) else 1 for d in i.shape] for i in self.sess.get_inputs()}
        expected = {"prop_hist": [1, self.hist_len, C.PROP_DIM], "cmd": [1, C.CMD_DIM]}
        if self.needs_map:
            expected["neural_map"] = [1, *MAP_SHAPE]
        output = self.sess.get_outputs()[0].shape
        if (shapes != expected or set(shapes) != set(self.in_names)
                or len(output) != 2 or output[1] != C.NUM_JOINTS):
            raise SystemExit("[runtime] ONNX input or action shapes disagree with the policy contract")
        self.zeros = {k: np.zeros(shapes[k], np.float32) for k in self.in_names}

    def __call__(self, feeds: dict) -> np.ndarray:
        return self.sess.run(None, {k: feeds[k] for k in self.in_names})[0][0]

    def benchmark(self, runs=300, warmup=50) -> dict:
        for _ in range(warmup):
            self(self.zeros)
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            self(self.zeros)
            ts.append((time.perf_counter() - t0) * 1e3)
        p = dict(zip(("p50", "p95", "p99"), np.percentile(ts, [50, 95, 99]).round(3).tolist()))
        print(f"[runtime] ONNX latency ms: p50={p['p50']} p95={p['p95']} p99={p['p99']} (n={runs})")
        return p


class Runtime:
    def __init__(self, args):
        self.args = args
        self.policy = OnnxPolicy(Path(args.bundle), pin_cores(args.cores))
        if not args.no_bench:
            self.policy.benchmark()
        self.io = T.RobotHigh(args.robot_host, args.state_port, args.cmd_port,
                              map_port=args.map_port if self.policy.needs_map else None, goal_port=args.goal_port)
        n = C.NUM_JOINTS
        self.q, self.dq, self.quat, self.gyro = np.zeros(n, np.float32), np.zeros(n, np.float32), \
            np.array([1, 0, 0, 0], np.float32), np.zeros(3, np.float32)
        self.sticks, self.buttons, self.rise = {}, {}, {}
        self.seq, self.state_ns, self.last_valid_ns, self.base_pose = None, None, None, None
        self.hist = np.zeros((self.policy.hist_len, C.PROP_DIM), np.float32)
        self.last_action = np.zeros(n, np.float32)
        self.log: dict[str, list] = {}
        self.steps = 0

    # ------------------------------------------------------------------ io
    def read(self, timeout) -> bool:
        pkt = self.io.state.wait_next(self.seq, timeout)
        if pkt is None:
            return False
        self.seq, m = pkt.seq, pkt.data
        try:
            values = [np.asarray(m[k], np.float32) for k in ("q", "dq", "quat_wxyz", "gyro")]
            shapes = (self.q.shape, self.dq.shape, self.quat.shape, self.gyro.shape)
            if any(a.shape != shape or not np.isfinite(a).all() for a, shape in zip(values, shapes)):
                return False
            if not values[2].any():
                return False
            buttons = m.get("buttons", {})
            now = {k: bool(buttons.get(k, False)) for k in T.BUTTONS}
            sticks = m.get("sticks", {})
            sticks = {k: float(sticks.get(k, 0.0)) for k in T.STICKS}
            if not np.isfinite(list(sticks.values())).all():
                return False
            base_pose = m.get("base_pose")
            pose = self.pose(base_pose) if base_pose is not None else None
            if base_pose is not None and pose is None:
                return False
            state_ns = m.get("state_receive_time_ns")
            state_ns = int(state_ns) if state_ns is not None else None
        except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
            return False
        self.q[:], self.dq[:], self.quat[:], self.gyro[:] = values
        self.sticks, self.base_pose, self.state_ns = sticks, pose, state_ns
        self.last_valid_ns = pkt.recv_time_ns
        self.rise = {k: now[k] and not self.buttons.get(k, True) for k in now}
        self.buttons = now
        return True

    def next_state(self, *, watchdog=False, require_map=False):
        while True:
            if self.io.stop_latched.is_set():
                raise Stop("stop button")
            wait = 0.1
            previous = self.last_valid_ns
            if watchdog:
                remaining = STATE_TIMEOUT_NS - (T.now_ns() - previous)
                if remaining <= 0:
                    raise Stop("state watchdog expired (250 ms without valid state)")
                wait = min(wait, remaining * 1e-9)
            if require_map:
                age = self.map_age_ms(self.io.map.latest())
                if age >= self.args.map_stale_ms:
                    raise Stop(f"neural map stale ({age:.0f} ms)")
                wait = min(wait, (self.args.map_stale_ms - age) * 1e-3)
            valid = self.read(wait)
            if self.io.stop_latched.is_set():
                raise Stop("stop button")
            if valid:
                if watchdog and (self.last_valid_ns - previous >= STATE_TIMEOUT_NS
                                 or T.now_ns() - self.last_valid_ns >= STATE_TIMEOUT_NS):
                    raise Stop("state watchdog expired (250 ms without valid state)")
                return

    def send(self, q_des, kp, kd, enable=T.CMD_IDLE):
        if enable != T.CMD_DAMPING and self.io.stop_latched.is_set():
            raise Stop("stop button")
        self.io.send_cmd(q_des=q_des, kp=kp, kd=kd, enable=enable, state_receive_time_ns=self.state_ns)

    def damping(self):
        z = np.zeros(C.NUM_JOINTS, np.float32)
        for _ in range(10):
            self.send(z, z, np.full_like(z, DAMPING_KD), T.CMD_DAMPING)
            time.sleep(C.POLICY_DT)
        print("[runtime] DampingCmd sent (kp=0, kd=%.1f)" % DAMPING_KD)

    # ------------------------------------------------------------------ states
    def zero_torque(self):
        print("[runtime] ZeroTorque: press start")
        z = np.zeros(C.NUM_JOINTS, np.float32)
        self.next_state()
        while not self.rise.get("start"):
            self.send(z, z, z)
            self.next_state()

    def move_to_default(self):
        print("[runtime] MoveToDefault (%.1f s)" % MOVE_S)
        q_start = np.clip(self.q, C.JOINT_LOWER, C.JOINT_UPPER)
        n = int(MOVE_S / C.POLICY_DT)
        for i in range(n):
            self.next_state(watchdog=True)
            a = (i + 1) / n
            q_des = np.clip((1 - a) * q_start + a * self.policy.q0, C.JOINT_LOWER, C.JOINT_UPPER)
            self.send(q_des, self.policy.kp, self.policy.kd, T.CMD_STAND)

    def hold_default(self):
        print("[runtime] HoldDefault: press A to start the policy")
        while True:
            self.next_state(watchdog=True)
            self.send(self.policy.q0, self.policy.kp, self.policy.kd, T.CMD_STAND)
            if self.rise.get("A"):
                if self.policy.needs_map and self.map_age_ms(self.io.map.latest()) >= self.args.map_stale_ms:
                    print("[runtime] no fresh neural map on :%d; A ignored" % self.args.map_port)
                    continue
                return

    @staticmethod
    def pose(value):
        pose = np.asarray(value, dtype=np.float32)
        return pose if pose.shape == (4,) and np.isfinite(pose).all() else None

    @classmethod
    def map_age_ms(cls, pkt) -> float:
        if pkt is not None:
            try:
                grid = np.asarray(pkt.data["neural_map"], np.float32)
                if ("timestamp_ns" in pkt.data and grid.shape == MAP_SHAPE and np.isfinite(grid).all()
                        and cls.pose(pkt.data["map_pose"]) is not None):
                    return T.acquisition_age_ns(pkt) * 1e-6
            except (KeyError, ValueError, TypeError, OverflowError):
                pass
        return float("inf")

    def command(self, rot) -> np.ndarray:
        pkt = self.io.goal.latest() if self.io.goal else None
        if pkt is not None and pkt.data.get("active") and T.now_ns() - pkt.recv_time_ns < 5e8:
            g = pkt.data
            cmd = np.array([g["dx"], g["dy"], np.sin(g["dyaw"]), np.cos(g["dyaw"])], np.float32)
        else:
            s = self.sticks
            cmd = C.sticks_to_carrot_goal(s.get("lx", 0.0), s.get("ly", 0.0), s.get("rx", 0.0))
        return C.clamp_actor_cmd(cmd)

    def active(self):
        print("[runtime] ActivePolicy")
        p = self.policy
        rot = C.quat_to_rot_wxyz(self.quat)
        self.last_action[:] = 0
        self.hist[:] = C.build_prop(rot, self.gyro, self.q, self.dq, self.last_action, q0=p.q0)
        feeds = dict(p.zeros)
        while self.args.auto_test_steps <= 0 or self.steps < self.args.auto_test_steps:
            self.next_state(watchdog=True, require_map=p.needs_map)
            rot = C.quat_to_rot_wxyz(self.quat)
            prop = C.build_prop(rot, self.gyro, self.q, self.dq, self.last_action, q0=p.q0)
            if not np.isfinite(prop).all():
                raise Stop("non-finite state")
            self.hist = np.roll(self.hist, -1, axis=0)
            self.hist[-1] = prop
            cmd = self.command(rot)
            feeds["prop_hist"], feeds["cmd"] = self.hist[None], cmd[None]
            map_age = 0.0
            if p.needs_map:
                packet = self.io.map.latest()
                map_age = self.map_age_ms(packet)
                if map_age >= self.args.map_stale_ms:
                    raise Stop(f"neural map stale ({map_age:.0f} ms)")
                grid, pose = (np.asarray(packet.data[k], np.float32) for k in ("neural_map", "map_pose"))
                feeds["neural_map"] = align_map(grid, pose, self.base_pose)[None]
            t0 = time.perf_counter()
            action = p(feeds)
            infer_ms = (time.perf_counter() - t0) * 1e3
            if not np.isfinite(action).all():
                raise Stop("non-finite action")
            action = np.clip(action, -p.clip, p.clip)
            blend = min(self.steps * C.POLICY_DT / ACTIVATION_BLEND_S, 1.0)
            target = C.joint_target(action, q0=p.q0, action_scale=p.scale)
            q_des = p.q0 + blend * (target - p.q0)
            self.send(q_des, p.kp, p.kd, T.CMD_ACTIVE)
            self.last_action = (blend * action).astype(np.float32)
            rtt = (T.now_ns() - self.state_ns) * 1e-6 if self.state_ns else np.nan
            self.record(cmd=cmd, action=action, q_des=q_des, rtt_ms=rtt, infer_ms=infer_ms, map_age_ms=map_age,
                        sticks=[self.sticks.get(k, 0.0) for k in T.STICKS])
            self.steps += 1
            if self.steps % 250 == 0:
                r = np.asarray(self.log["rtt_ms"][-250:])
                print(f"[runtime] step {self.steps} rtt_ms p50={np.nanpercentile(r, 50):.2f} "
                      f"p99={np.nanpercentile(r, 99):.2f} cmd={np.round(cmd, 2)}")

    # ------------------------------------------------------------------ recording
    def record(self, **extra):
        row = dict(t=time.monotonic(), q=self.q, dq=self.dq, quat=self.quat, gyro=self.gyro, **extra)
        for k, v in row.items():
            self.log.setdefault(k, []).append(np.array(v, dtype=np.float32))

    def save(self):
        if not self.args.record_dir or not self.log:
            return None
        out = Path(self.args.record_dir) / time.strftime("run_%Y%m%d_%H%M%S.npz")
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **{k: np.stack(v) for k, v in self.log.items()},
                            joint_names=np.array(C.JOINT_NAMES), bundle=str(self.args.bundle))
        print(f"[runtime] flight record -> {out}")
        return out

    def run(self) -> int:
        code = 0
        try:
            self.zero_torque()
            self.move_to_default()
            self.hold_default()
            self.active()
        except Stop as e:
            print(f"[runtime] stop: {e}")
            code = 0 if str(e) == "stop button" else 3
        except KeyboardInterrupt:
            print("[runtime] Ctrl-C")
        finally:
            self.damping()
            self.save()
            if self.log:
                r = np.asarray(self.log["rtt_ms"])
                print(f"[runtime] policy steps={self.steps} rtt_ms p50={np.nanpercentile(r, 50):.2f} "
                      f"p95={np.nanpercentile(r, 95):.2f} infer_ms p50={np.median(self.log['infer_ms']):.2f}")
            self.io.close()
        if self.args.auto_test_steps > 0 and self.steps < self.args.auto_test_steps:
            code = code or 4
        return code


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True, help="export dir with policy.onnx and metadata")
    ap.add_argument("--cores", default=None, help="CPU affinity, e.g. 4,5,6,7 (Orin NX)")
    ap.add_argument("--robot-host", default="127.0.0.1", help="host running sim2sim.py / g1_udp_bridge")
    ap.add_argument("--state-port", type=int, default=T.STATE_PORT)
    ap.add_argument("--cmd-port", type=int, default=T.CMD_PORT)
    ap.add_argument("--map-port", type=int, default=T.MAP_PORT)
    ap.add_argument("--goal-port", type=int, default=T.GOAL_PORT)
    ap.add_argument("--map-stale-ms", type=float, default=300.0)
    ap.add_argument("--record-dir", default=None, help="save a flight-recorder .npz here on exit")
    ap.add_argument("--auto-test-steps", type=int, default=0, help="exit after N policy steps (headless tests)")
    ap.add_argument("--no-bench", action="store_true")
    args = ap.parse_args(argv)
    if not np.isfinite(args.map_stale_ms) or args.map_stale_ms <= 0:
        ap.error("--map-stale-ms must be finite and positive")
    sys.exit(Runtime(args).run())


if __name__ == "__main__":
    main()
