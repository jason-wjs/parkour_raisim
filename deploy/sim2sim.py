"""Real-time MuJoCo low-level process: stands in for the G1 + g1_udp_bridge.

    python deploy/sim2sim.py --bundle deployments/<run> --terrain stairs_up --level 4 [--lidar] [--headless]

200 Hz physics with DC-motor-saturated PD from the 55002 commands, 50 Hz state on 55001,
optional 10 Hz simulated Mid-360 point clouds and poses on 55005 for perception.py.
The robot hangs on a virtual gantry until the runtime sends an active policy command.

Keys (this terminal): s=start  a=A (drop + policy)  x=stop
    i/k forward/back (ly)   j/l left/right (lx)   u/o turn left/right (rx)   space = center sticks
``--headless`` presses start/A automatically and exits when the runtime goes silent.
"""
from __future__ import annotations

import argparse
import json
import select
import sys
import termios
import threading
import time
import tty
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deploy import metrics, transport as T  # noqa: E402
from deploy.mujoco_model import LIDAR_DEFAULT_RAYS, TERRAINS, MujocoGoalEnv, ensure_robot_xml, heights_at  # noqa: E402
from deploy.runtime import resolve_pose  # noqa: E402
from loco import contract as C  # noqa: E402

STICK_KEYS = {"i": ("ly", 0.25), "k": ("ly", -0.25), "l": ("lx", 0.25), "j": ("lx", -0.25),
              "o": ("rx", 0.25), "u": ("rx", -0.25)}
BUTTON_KEYS = {"s": "start", "a": "A", "x": "stop"}
PULSE_S = 0.2


class Pad:
    """Virtual remote: button pulses + sticky analog sticks, fed by keys or a headless script."""

    def __init__(self):
        self.until = {k: 0.0 for k in T.BUTTONS}
        self.sticks = {k: 0.0 for k in T.STICKS}

    def press(self, button):
        self.until[button] = time.monotonic() + PULSE_S

    def buttons(self):
        now = time.monotonic()
        return {k: t > now for k, t in self.until.items()}

    def key(self, ch):
        if ch in BUTTON_KEYS:
            self.press(BUTTON_KEYS[ch])
            print(f"\r[sim2sim] {BUTTON_KEYS[ch]}")
        elif ch in STICK_KEYS:
            axis, step = STICK_KEYS[ch]
            self.sticks[axis] = float(np.clip(self.sticks[axis] + step, -1, 1))
        elif ch == " ":
            self.sticks = {k: 0.0 for k in T.STICKS}
        else:
            return
        print("\r[sim2sim] sticks " + " ".join(f"{k}={v:+.2f}" for k, v in self.sticks.items()))

    def listen(self, alive):
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        try:
            while alive():
                if select.select([sys.stdin], [], [], 0.1)[0]:
                    self.key(sys.stdin.read(1).lower())
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


def bundle_meta(bundle):
    paths = [Path(bundle) / name for name in ("policy_meta.json", "policy.json")] if bundle else []
    return next((json.loads(p.read_text()) for p in paths if p.exists()), {})


def bundle_pose(bundle):
    """Per-policy default joint pose and standing base height from the bundle metadata (contract fallback).

    Raises ``ValueError`` for non-finite / out-of-limit ``q0`` or ``base_z0 <= 0.2`` (see ``runtime.validate_pose``)."""
    return resolve_pose(bundle_meta(bundle))


class Sim2Sim:
    def __init__(self, args):
        self.args = args
        meta = bundle_meta(args.bundle)
        self.q0, self.base_z0 = resolve_pose(meta)
        rays = args.lidar_rays_per_scan
        if rays is None:
            rays = int(meta.get("env", {}).get("lidar_rays_per_scan", LIDAR_DEFAULT_RAYS))
        profile = args.actuator_profile
        if profile == "auto":
            profile = meta.get("env", {}).get("actuator_profile", meta.get("actuator_profile", "g1_35nm"))
        surfaces, goal = None, (6.0, 0.0, 0.0)
        self.spawn_xy, self.spawn_quat = np.zeros(2), np.array([1., 0., 0., 0.])
        self.state, self.velocity = None, None
        if args.course_npz:
            with np.load(args.course_npz, allow_pickle=False) as course:
                surfaces, goal, self.state, self.velocity = (course[k] for k in ("surfaces", "goal", "state", "velocity"))
            self.spawn_xy, self.spawn_quat = self.state[:2], self.state[3:7]
        self.env = MujocoGoalEnv(ensure_robot_xml(args.bundle), args.terrain, args.level, args.seed,
                                 goal=goal, surfaces=surfaces, lidar_rays_per_scan=rays, actuator_profile=profile,
                                 q0=self.q0, base_z0=self.base_z0)
        self.m, self.d = self.env.model, self.env.data
        self.pad = Pad()
        self.lock = threading.Lock()
        n = C.NUM_JOINTS
        self.q_des, self.kp, self.kd = self.q0.astype(np.float64), np.zeros(n), np.zeros(n)
        self.have_cmd, self.last_cmd_t, self.enable = False, 0.0, T.CMD_IDLE
        self.delays: list[float] = []
        self.io = T.RobotLow(args.high_host, args.state_port, args.cmd_port, on_cmd=self.on_cmd)
        self.lidar = T.Sender(args.perception_host, args.lidar_port) if args.lidar else None
        self.alive, self.tick, self.viewer = True, 0, None
        self.goal_sender = T.Sender(args.high_host, args.goal_port) if args.goal_port > 0 else None
        self.ground = float(heights_at(self.spawn_xy, self.env.surfaces))
        self.release_z = self.ground + self.base_z0 if self.state is None else float(self.state[2])

    def on_cmd(self, pkt: T.Packet):
        m = pkt.data
        try:
            q, kp, kd = (np.asarray(m[k], np.float64) for k in ("q_des", "kp", "kd"))
            enable = int(m.get("enable", T.CMD_IDLE))
            stamp = int(m.get("state_receive_time_ns", 0))
        except (KeyError, TypeError, ValueError, OverflowError):
            return
        if enable not in (T.CMD_IDLE, T.CMD_STAND, T.CMD_ACTIVE, T.CMD_DAMPING):
            return
        if any(v.shape != (C.NUM_JOINTS,) or not np.isfinite(v).all() for v in (q, kp, kd)):
            return
        with self.lock:
            if self.enable == T.CMD_DAMPING:
                return
            self.q_des, self.kp, self.kd, self.enable = q, kp, kd, enable
            self.have_cmd, self.last_cmd_t = True, time.monotonic()
        if stamp:
            self.delays.append((T.now_ns() - stamp) * 1e-6)

    def publish(self):
        env = self.env
        if self.goal_sender is not None:
            x, y, _, yaw = env.base_pose
            dx, dy = env.goal[:2] - [x, y]
            c, s = np.cos(yaw), np.sin(yaw)
            dyaw = (env.goal[2] - yaw + np.pi) % (2 * np.pi) - np.pi
            self.goal_sender.send(T.goal_msg(c * dx + s * dy, -s * dx + c * dy, dyaw, active=True))
        self.io.send_state(q=env.q, dq=env.dq, quat_wxyz=self.d.qpos[3:7], gyro=self.d.qvel[3:6],
                           buttons=self.pad.buttons(), sticks=self.pad.sticks, base_pose=env.base_pose)

    def publish_lidar(self):
        frame = self.env.lidar_point_frame()
        self.lidar.send_lidar_points(*frame, timestamp_ns=T.now_ns())

    # ------------------------------------------------------------------ phases
    def loop(self, phase_step, done):
        dt, next_t = self.m.opt.timestep, time.perf_counter()
        while self.alive and not done():
            phase_step()
            self.tick += 1
            if self.lidar and self.tick % (C.DECIMATION * C.LIDAR_PERIOD_STEPS) == 0:
                self.publish_lidar()
            if self.tick % C.DECIMATION == 0:
                self.publish()
            if self.viewer is not None and self.tick % C.DECIMATION == 0:
                if not self.viewer.is_running():
                    self.alive = False
                self.viewer.sync()
            next_t += dt / self.args.speed
            sleep = next_t - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            elif sleep < -0.1:  # fell behind: re-anchor instead of bursting
                next_t = time.perf_counter()

    def gantry_step(self):
        with self.lock:
            q = self.q_des if self.kp.any() else self.env.q
        # Hold at exact release height in headless/course mode so pre-release LiDAR seeds true floor_z.
        z = self.release_z if (self.args.headless or self.state is not None) else self.release_z + 0.10
        self.env.set_pose([*self.spawn_xy, z], self.spawn_quat, q)

    def control_step(self):
        with self.lock:
            q_des, kp, kd = self.q_des, self.kp, self.kd
        self.sat = getattr(self, "sat", 0.0) + self.env.physics_step(q_des, kp, kd) / C.DECIMATION
        if self.tick % C.DECIMATION == C.DECIMATION - 1:
            self.env.q_des = q_des
            self.env.control_tick(self.sat)
            self.sat = 0.0

    def run(self):
        a = self.args
        if not a.headless and sys.stdin.isatty():
            threading.Thread(target=self.pad.listen, args=(lambda: self.alive,), daemon=True).start()
        if not a.headless:
            from mujoco import viewer
            self.viewer = viewer.launch_passive(self.m, self.d, show_left_ui=False, show_right_ui=False)
        print(f"[sim2sim] terrain={a.terrain} level={a.level} lidar={bool(a.lidar)}; waiting for runtime.py ...")
        self.loop(self.gantry_step, lambda: self.have_cmd)
        print("[sim2sim] runtime connected. Press s (start), then a once the pose settles.")
        t_cmd = time.monotonic()
        next_a = t_cmd + 0.5 + a.auto_a_delay
        startup_deadline = t_cmd + max(20.0, 6.0 + a.auto_a_delay)
        if a.headless:
            timer = threading.Timer(0.5, self.pad.press, ("start",))
            timer.daemon = True
            timer.start()

        def gantry_wait_step():
            nonlocal next_a
            self.gantry_step()
            now = time.monotonic()
            # Retry A with >= 200 ms low gap so runtime sees a clean rising edge once the first map arrives.
            if a.headless and self.enable == T.CMD_STAND and now >= next_a:
                self.pad.press("A")
                next_a = now + PULSE_S + 0.20

        self.loop(gantry_wait_step, lambda: self.enable in (T.CMD_ACTIVE, T.CMD_DAMPING)
                  or (a.headless and (time.monotonic() - self.last_cmd_t > 2.0
                                      or time.monotonic() > startup_deadline)))
        if not self.alive or self.enable != T.CMD_ACTIVE:
            self.close()
            return
        print("[sim2sim] released from gantry: control loop running")
        with self.lock:
            q = self.q_des if self.kp.any() else self.env.q
        if self.state is None:
            self.env.set_pose([*self.spawn_xy, self.release_z], self.spawn_quat, q)
        else:
            self.env.set_course_state(self.state, self.velocity)
        if self.lidar is not None:
            self.publish_lidar()
        if a.stop_on_finish:
            self.tick = 0  # count complete post-release control periods
        self.env.log = {k: [] for k in self.env.log}
        self.env.step_count, self.env.failure = 0, ""
        t0, last_log = time.monotonic(), time.monotonic()

        def finished():
            now = time.monotonic()
            silent = now - self.last_cmd_t > 2.0
            if a.stop_on_finish:
                if self.env.failure or self.env.step_count * C.POLICY_DT >= 16.0:
                    return True
                if self.tick % C.DECIMATION == 0 and self.env.step_count:
                    log = self.env.log
                    _, _, reached = metrics.goal_status(log["base_pos"][-1][:2], log["base_quat"][-1],
                                                        self.env.goal, self.env.failure)
                    if metrics.stable_at_goal(reached, log["lin_vel_b"], log["gyro_b"], C.POLICY_DT):
                        return True
            return (a.duration > 0 and now - t0 > a.duration) or (a.headless and silent and now - t_cmd > 5.0)

        def step():
            nonlocal last_log
            self.control_step()
            if time.monotonic() - last_log > 1.0:
                last_log = time.monotonic()
                dl = np.percentile(self.delays[-50:], [50, 99]) if self.delays else (np.nan, np.nan)
                x, y, z, _ = self.env.base_pose
                print(f"[sim2sim] t={self.env.step_count * C.POLICY_DT:6.2f}s pos=({x:+.2f},{y:+.2f},{z:.2f}) "
                      f"enable={self.enable} delay_ms p50={dl[0]:.2f} p99={dl[1]:.2f} {self.env.failure}")

        self.loop(step, finished)
        if a.stop_on_finish:
            self.pad.press("stop")
            for _ in range(3):
                self.publish()
                time.sleep(C.POLICY_DT)
        self.close()

    def close(self):
        self.alive = False
        traj = self.env.trajectory()
        x, y, z, _ = self.env.base_pose
        summary = dict(terrain=self.args.terrain, level=self.args.level, sim_s=round(self.env.step_count * C.POLICY_DT, 2),
                       final_pos=[round(float(v), 3) for v in (x, y, z)], failure=self.env.failure or None,
                       delay_ms_p50=float(np.percentile(self.delays, 50)) if self.delays else None)
        if self.args.record:
            np.savez_compressed(self.args.record, **traj)
            summary["record"] = self.args.record
        print("[sim2sim] summary " + json.dumps(summary))
        self.io.close()
        if self.lidar is not None:
            self.lidar.close()
        if self.goal_sender is not None:
            self.goal_sender.close()
        if self.viewer is not None:
            self.viewer.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", default=None, help="export dir (uses its robot.xml; else builds from URDF)")
    ap.add_argument("--terrain", choices=TERRAINS, default="flat")
    ap.add_argument("--level", type=int, default=0, choices=range(10))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lidar", action="store_true", help="stream 10 Hz Mid-360 frames to perception.py")
    ap.add_argument("--lidar-rays-per-scan", type=int, default=None,
                    help=f"Mid-360 ray budget (1..20000; default: bundle env setting or {LIDAR_DEFAULT_RAYS})")
    ap.add_argument("--goal-port", type=int, default=0, help="send body-frame goals (0 disables)")
    ap.add_argument("--course-npz", type=Path)
    ap.add_argument("--actuator-profile", choices=("auto", *C.ACTUATOR_PROFILES), default="auto")
    ap.add_argument("--stop-on-finish", action="store_true")
    ap.add_argument("--headless", action="store_true", help="no viewer/keyboard; auto start + A")
    ap.add_argument("--auto-a-delay", type=float, default=2.6, help="headless: seconds from start to A")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after N s of control (0 = until quit)")
    ap.add_argument("--speed", type=float, default=1.0, help="real-time factor")
    ap.add_argument("--record", default=None, help="save the 50 Hz trajectory (.npz, deploy/metrics.py keys)")
    ap.add_argument("--high-host", default="127.0.0.1")
    ap.add_argument("--perception-host", default="127.0.0.1")
    ap.add_argument("--state-port", type=int, default=T.STATE_PORT)
    ap.add_argument("--cmd-port", type=int, default=T.CMD_PORT)
    ap.add_argument("--lidar-port", type=int, default=T.LIDAR_PORT)
    sim = Sim2Sim(ap.parse_args(argv))
    try:
        sim.run()
    except KeyboardInterrupt:
        sim.close()


if __name__ == "__main__":
    main()
