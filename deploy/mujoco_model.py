"""MuJoCo model of the 23-DoF G1 + box terrains + a headless goal-reaching env.

* :func:`build_robot_xml` converts ``assets/g1/g1_sparse.urdf`` to a reusable MJCF bundle
  (``robot.xml`` + ``meshes/``) at full 17-digit precision, 200 Hz ``implicitfast``,
  rotor armature, +-effort torque motors (35 Nm ankles / waist roll-pitch), soft contact
  ``solref .005 1``, friction .8, condim 3 and a Mid-360 site on ``torso_link``.
* :func:`terrain_surfaces` / :func:`load_model` add a course of axis-aligned support boxes
  ``surfaces (M, 5) = [xmin, xmax, ymin, ymax, top]`` above a pit floor at -1.5 m.
* :class:`MujocoGoalEnv` mirrors ``GoalEnv`` physics for evaluation: DC-motor saturated PD at
  200 Hz, 50 Hz policy, analytic 26x15x3 height scan, optional simulated 10 Hz Mid-360 +
  neural map, failure detection and per-step naturalness logging (see ``deploy/metrics.py``).
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from loco import contract as C  # noqa: E402
from deploy.runtime import validate_pose  # noqa: E402  (mujoco-free strict q0 / base_z0 check)

URDF = ROOT / "assets/g1/g1_sparse.urdf"
RAYDIRS = ROOT / "assets/neural_map/mid360_raydirs.npy"
PIT_Z = -1.5
CONTACT_FZ = 1.0  # N of vertical GRF: foot in stance / touchdown threshold
SOLE_PTS = np.array([(x, y, -0.033) for x in (-0.05, 0.00, 0.06, 0.12) for y in (-0.025, 0.025)], dtype=np.float64)
TERRAINS = C.TERRAINS
# Mid-360 hangs upside down in the head: torso_link -> sensor = Ry(0.0511) @ Rx(pi) (g1_23dof_rev_1_0.urdf).
MID360_POS = (0.0002835, 0.00003, 0.428434)
MID360_RPY = (np.pi, 0.05112069379091391, 0.0)
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
FATAL_BODIES = ("pelvis", "torso_link", "head_link", "waist_yaw_link", "waist_roll_link")
TERRAIN_GROUP = 2  # geom group of terrain boxes / pit floor (lidar only sees this group)
LIDAR_FRAME_RAYS, LIDAR_DEFAULT_RAYS = 20_000, 4_000
LIDAR_MIN_RANGE, LIDAR_MAX_RANGE = 0.5, 40.0
LIDAR_OCCLUDERS = ("pelvis", "waist_yaw_link", "torso_link", "head_link", *(
    f"{side}_{link}" for side in ("left", "right") for link in (
        "hip_pitch_link", "hip_roll_link", "hip_yaw_link", "knee_link", "ankle_roll_link",
        "shoulder_pitch_link", "shoulder_roll_link", "shoulder_yaw_link", "elbow_link", "rubber_hand")))


def _num(v) -> str:
    return " ".join(format(float(x), ".17g") for x in np.atleast_1d(v))


def _rpy_quat(r, p, y) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.array([r, p, y]), "XYZ")
    return q


# ------------------------------------------------------------------------- robot MJCF
def build_robot_xml(out_dir, urdf: Path = URDF, actuator_profile="g1_35nm") -> Path:
    """Write ``out_dir/robot.xml`` + ``out_dir/meshes/`` and validate it against the contract."""
    out_dir = Path(out_dir)
    (out_dir / "meshes").mkdir(parents=True, exist_ok=True)
    robot = ET.parse(urdf).getroot()
    for mesh in robot.iter("mesh"):
        mesh.set("filename", str((urdf.parent / mesh.attrib["filename"]).resolve()))
    ET.SubElement(robot, "mujoco").append(
        ET.Element("compiler", discardvisual="false", fusestatic="false", strippath="false"))
    imported = mujoco.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
    with tempfile.TemporaryDirectory() as tmp:
        mujoco.mj_saveLastXML(str(Path(tmp) / "robot.xml"), imported)
        mjcf = ET.parse(Path(tmp) / "robot.xml").getroot()

    # mj_saveLastXML rounds numbers: restore exact transforms / inertia from the imported model.
    for body in mjcf.iter("body"):
        i = imported.body(body.attrib["name"]).id
        body.set("pos", _num(imported.body_pos[i]))
        body.set("quat", _num(imported.body_quat[i]))
        inertial = body.find("inertial")
        if inertial is not None:
            inertial.attrib.update(mass=_num(imported.body_mass[i]), pos=_num(imported.body_ipos[i]),
                                   quat=_num(imported.body_iquat[i]), diaginertia=_num(imported.body_inertia[i]))
    for joint in mjcf.iter("joint"):
        if "name" in joint.attrib:
            i = imported.joint(joint.attrib["name"]).id
            joint.attrib.update(pos=_num(imported.jnt_pos[i]), axis=_num(imported.jnt_axis[i]),
                                range=_num(imported.jnt_range[i]))

    pelvis = mjcf.find("worldbody/body")
    assert pelvis.attrib["name"] == "pelvis"
    pelvis.insert(0, ET.Element("freejoint", name="floating_base"))
    for body in mjcf.iter("body"):
        if body.attrib["name"] == "torso_link":
            ET.SubElement(body, "site", name="mid360", pos=_num(MID360_POS), quat=_num(_rpy_quat(*MID360_RPY)),
                          size=".02", rgba=".9 .2 .2 1")
        if body.attrib["name"] == "pelvis":
            ET.SubElement(body, "site", name="imu", pos="0.04525 0 -0.08339", size=".01")

    option = mjcf.find("option")
    if option is None:
        option = ET.SubElement(mjcf, "option")
    option.attrib.update(timestep=repr(C.SIM_DT), gravity="0 0 -9.81", integrator="implicitfast",
                         cone="elliptic", iterations="100", tolerance="1e-10")
    joints = {j.attrib["name"]: j for j in mjcf.iter("joint") if "name" in j.attrib}
    actuator = ET.SubElement(mjcf, "actuator")
    effort, _ = C.resolve_actuator_profile(actuator_profile)
    for name, armature, limit in zip(C.JOINT_NAMES, C.ROTOR_INERTIA, effort):
        if actuator_profile != "g1_35nm":
            joints[name].set("actuatorfrcrange", f"{-limit:g} {limit:g}")
        joints[name].attrib.update(armature=_num(armature), damping="0")
        ET.SubElement(actuator, "motor", name=name, joint=name, gear="1", ctrllimited="true",
                      ctrlrange=f"{-limit:g} {limit:g}")
    default = mjcf.find("default")
    if default is None:
        default = ET.SubElement(mjcf, "default")
    geom_default = default.find("geom")
    if geom_default is None:
        geom_default = ET.SubElement(default, "geom")
    geom_default.set("solref", ".005 1")  # 2 physics steps: stiffest stable soft contact (v1 drop probe)
    for geom in mjcf.iter("geom"):
        if geom.get("contype") != "0":
            geom.attrib.update(friction=".8 0 0", condim="3")
    for mesh in mjcf.findall("asset/mesh"):
        src = Path(mesh.attrib["file"])
        shutil.copyfile(src, out_dir / "meshes" / src.name)
        mesh.set("file", f"meshes/{src.name}")
    ET.indent(mjcf, space="  ")
    path = out_dir / "robot.xml"
    ET.ElementTree(mjcf).write(path, encoding="unicode")

    model = mujoco.MjModel.from_xml_path(str(path))
    names = [model.joint(i).name for i in range(1, model.njnt)]
    assert (model.nq, model.nv, model.nu) == (30, 29, 23), (model.nq, model.nv, model.nu)
    assert names == list(C.JOINT_NAMES), names
    assert abs(model.body_mass.sum() - imported.body_mass.sum()) < 1e-9
    return path


def ensure_robot_xml(bundle=None) -> Path:
    """``bundle/robot.xml`` if present, else a cached build under ``build_v2/mujoco``."""
    if bundle is not None and (Path(bundle) / "robot.xml").exists():
        return Path(bundle) / "robot.xml"
    cache = ROOT / "build_v2/mujoco/robot.xml"
    return cache if cache.exists() else build_robot_xml(cache.parent)


# ------------------------------------------------------------------------- terrain
def terrain_surfaces(kind: str = "flat", level: int = 0, seed: int = 0) -> np.ndarray:
    """Box course along +x: spawn pad x<1, obstacles x in [1, 5], goal pad x>5 (difficulty = level/9)."""
    rng, d = np.random.default_rng(seed), float(np.clip(level, 0, 9)) / 9.0
    s = [[-3.0, 1.0, -2.0, 2.0, 0.0]]
    if kind == "flat":
        return np.array([[-3.0, 10.0, -3.0, 3.0, 0.0]])
    if kind == "rough":
        for x in np.arange(1.0, 5.0, 0.25):
            for y in np.arange(-2.0, 2.0, 0.25):
                s.append([x, x + 0.25, y, y + 0.25, rng.uniform(0, 0.02 + 0.10 * d)])
        top = 0.0
    elif kind in ("stairs_up", "stairs_down"):
        h, depth, n = 0.03 + 0.14 * d, 0.30 - 0.04 * d, 10
        sign = 1.0 if kind == "stairs_up" else -1.0
        if sign < 0:
            s[0][4] = n * h
        for k in range(n):
            s.append([1.0 + k * depth, 1.0 + (k + 1) * depth, -2.0, 2.0, s[0][4] + sign * (k + 1) * h])
        top = s[-1][4]
        s.append([1.0 + n * depth, 5.0, -2.0, 2.0, top])
    elif kind == "gaps":
        gap, mid_len, top = 0.14 + 0.56 * d, rng.uniform(1.4, 1.8), 0.0
        x1 = 1.0 + gap
        s.append([x1, x1 + mid_len, -2.0, 2.0, top])
        x2 = x1 + mid_len + gap
        s.append([x2, 5.0, -2.0, 2.0, top])
    elif kind == "stones":
        size, gap, top = 0.65 - 0.24 * d, 0.06 + 0.08 * d, 0.0
        pitch, var = size + gap, 0.04 * d
        x0, end = 1.0 + gap, 1.0
        while x0 + size <= 5.0:
            for row in (-1, 0, 1):
                x = x0 + rng.uniform(-0.25 * gap, 0.25 * gap)
                y = row * pitch + rng.uniform(-0.25 * gap, 0.25 * gap)
                s.append([x, x + size, y - 0.5 * size, y + 0.5 * size, rng.uniform(-var, var)])
                end = max(end, x + size)
            x0 += pitch
        s.append([end + gap, 10.0, -2.0, 2.0, top])
        return np.asarray(s, dtype=np.float64)
    elif kind == "boxes":
        s.append([1.0, 5.0, -2.0, 2.0, 0.0])
        for _ in range(int(6 + 10 * d)):
            x, y, w = rng.uniform(1.2, 4.6), rng.uniform(-1.5, 1.5), rng.uniform(0.3, 0.6)
            s.append([x, x + w, y, y + rng.uniform(0.3, 0.8), rng.uniform(0.05, 0.05 + 0.20 * d)])
        top = 0.0
    elif kind == "climb_up":
        h = 0.08 + 0.40 * d
        s = [[-3.0, 2.0, -2.0, 2.0, 0.0], [2.0, 5.0, -2.0, 2.0, h]]
        top = h
    elif kind == "climb_down":
        h = 0.10 + 0.45 * d
        s = [[-3.0, 2.0, -2.0, 2.0, h], [2.0, 5.0, -2.0, 2.0, 0.0]]
        top = 0.0
    else:
        raise ValueError(f"unknown terrain {kind!r}; choose from {TERRAINS}")
    s.append([5.0, 10.0, -2.0, 2.0, top])
    return np.asarray(s, dtype=np.float64)


def heights_at(xy: np.ndarray, surfaces: np.ndarray) -> np.ndarray:
    """Exact support height at world ``xy (..., 2)``; gaps return the pit floor."""
    h = np.full(xy.shape[:-1], PIT_Z)
    x, y = xy[..., 0, None], xy[..., 1, None]
    s = np.asarray(surfaces)
    inside = (x >= s[:, 0]) & (x <= s[:, 1]) & (y >= s[:, 2]) & (y <= s[:, 3])
    return np.maximum(h, np.where(inside, s[:, 4], PIT_Z).max(-1)) if len(s) else h


def load_model(robot_xml, surfaces=None) -> mujoco.MjModel:
    """Robot + pit floor at -1.5 m + one box (top..pit) per support surface."""
    robot_xml = Path(robot_xml)
    root = ET.parse(robot_xml).getroot()
    for mesh in root.findall("asset/mesh"):
        mesh.set("file", str((robot_xml.parent / mesh.attrib["file"]).resolve()))
    world = root.find("worldbody")
    ET.SubElement(world, "light", pos="0 0 6", dir="0 0 -1", directional="true")
    common = dict(friction=".8 0 0", condim="3", group=str(TERRAIN_GROUP))
    ET.SubElement(world, "geom", name="pit_floor", type="plane", size="0 0 .1", pos=f"0 0 {PIT_Z}",
                  rgba=".25 .25 .3 1", **common)
    for i, (x0, x1, y0, y1, top) in enumerate(np.asarray(surfaces if surfaces is not None else
                                                          terrain_surfaces("flat"))):
        shade = 0.45 + 0.1 * (i % 2)
        ET.SubElement(world, "geom", name=f"terrain_{i}", type="box",
                      pos=_num([(x0 + x1) / 2, (y0 + y1) / 2, (top + PIT_Z) / 2]),
                      size=_num([(x1 - x0) / 2, (y1 - y0) / 2, (top - PIT_Z) / 2]),
                      rgba=f"{shade} {shade + .05} {shade + .1} 1", **common)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ------------------------------------------------------------------------- environment
class MujocoGoalEnv:
    """Single-robot goal-reaching env with ``GoalEnv`` physics (200 Hz PD, 50 Hz policy)."""

    def __init__(self, robot_xml, terrain="flat", level=0, seed=0, surfaces=None, lidar=False,
                 episode_s=16.0, action_clip=None, goal=None, device="cpu", lidar_rays_per_scan=LIDAR_DEFAULT_RAYS,
                 q0=None, base_z0=None, actuator_profile: str = "g1_35nm"):
        self.effort, self.vel_limit = C.resolve_actuator_profile(actuator_profile)
        # Strict: non-finite / out-of-limit q0 or base_z0 <= 0.2 raise ValueError (never clipped).
        self.q0, self.base_z0 = validate_pose(C.Q0 if q0 is None else q0, C.ROOT_Z0 if base_z0 is None else base_z0)
        self.surfaces = terrain_surfaces(terrain, level, seed) if surfaces is None else np.asarray(surfaces)
        self.model = load_model(robot_xml, self.surfaces)
        self.data = mujoco.MjData(self.model)
        m = self.model
        jid = [m.joint(n).id for n in C.JOINT_NAMES]
        self.qadr, self.vadr = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
        self.lower, self.upper = m.jnt_range[jid].T
        self.act = np.array([m.actuator(n).id for n in C.JOINT_NAMES])
        m.actuator_ctrlrange[self.act, 0] = -self.effort
        m.actuator_ctrlrange[self.act, 1] = self.effort
        # The URDF importer gives each joint a second force clamp independent of motor ctrlrange.
        m.jnt_actfrcrange[jid, 0] = -self.effort
        m.jnt_actfrcrange[jid, 1] = self.effort
        self.feet = [m.body(n).id for n in FEET]
        self._foot_k = {b: k for k, b in enumerate(self.feet)}
        self._f6, self._spatial = np.zeros(6), np.zeros(6)
        self.pelvis, self.robot_mass = m.body("pelvis").id, float(m.body_mass[1:].sum())
        self.fatal = {m.body(n).id for n in FATAL_BODIES}
        self.torso, self.elbows = m.body("torso_link").id, [m.body(f"{s}_elbow_link").id for s in ("left", "right")]
        self.lidar_site = m.site("mid360").id
        self.decimation = int(round(C.POLICY_DT / m.opt.timestep))
        self.episode_s, self.action_clip, self.fixed_goal = episode_s, action_clip, goal
        self.rng = np.random.default_rng(seed)
        self.kp, self.kd = C.KP.astype(np.float64), C.KD.astype(np.float64)
        self.lidar, self._raydirs = lidar, None
        if not isinstance(lidar_rays_per_scan, (int, np.integer)) or not 1 <= lidar_rays_per_scan <= LIDAR_FRAME_RAYS:
            raise ValueError("lidar_rays_per_scan must be 1..20000")
        self.lidar_rays_per_scan = lidar_rays_per_scan
        if lidar:  # simulated Mid-360 + the deployed neural-map pipeline, 10 Hz
            from deploy.perception import NeuralMap
            self.mapper = NeuralMap(device=device)
        self.reset()

    # ---------------------------------------------------------------- state
    @property
    def q(self):
        return self.data.qpos[self.qadr].copy()

    @property
    def dq(self):
        return self.data.qvel[self.vadr].copy()

    @property
    def rot(self):
        return self.data.xmat[1].reshape(3, 3).copy()

    @property
    def base_pose(self):
        """(x, y, z, yaw) of the pelvis."""
        return np.r_[self.data.qpos[:3], C.yaw_from_rot(self.rot)]

    def lidar_pose(self):
        """(x, y, z) of the Mid-360 origin with base yaw (the frame the mapping model expects)."""
        return np.r_[self.data.site_xpos[self.lidar_site], C.yaw_from_rot(self.rot)]

    def set_pose(self, base_xyz, quat_wxyz, q):
        self.data.qpos[:3], self.data.qpos[3:7], self.data.qpos[self.qadr] = base_xyz, quat_wxyz, q
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)
        self.reset_step_stats()  # a teleport invalidates the physics-rate contact history

    def set_course_state(self, state, velocity, *, base_z=None):
        """Restore RaiSim's frozen state, transforming world angular velocity to the MuJoCo base frame."""
        xyz = state[:3].copy()
        if base_z is not None:
            xyz[2] = base_z
        self.set_pose(xyz, state[3:7], state[7:])
        self.data.qvel[:3] = velocity[:3]
        self.data.qvel[3:6] = self.rot.T @ velocity[3:6]
        self.data.qvel[self.vadr] = velocity[6:]
        mujoco.mj_forward(self.model, self.data)

    def reset_step_stats(self):
        """Clear the per-control-tick physics-rate accumulators and the 200 Hz contact history."""
        self._step_pos_work = 0.0
        self._step_impact_vz, self._step_touchdown = np.zeros(2), np.zeros(2, dtype=bool)
        self._prev_sub_contact, self._prev_sub_foot_vz = None, np.zeros(2)
        self._foot_support_z = np.full(2, np.nan, dtype=np.float64)

    # ---------------------------------------------------------------- episode
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        yaw0 = self.rng.uniform(-0.3, 0.3)
        quat = np.array([np.cos(yaw0 / 2), 0, 0, np.sin(yaw0 / 2)])
        self.set_pose([0.0, 0.0, heights_at(np.zeros(2), self.surfaces) + self.base_z0], quat, self.q0)
        if self.fixed_goal is not None:
            self.goal = np.asarray(self.fixed_goal, dtype=np.float64)
        else:  # safe goal on the far pad
            gxy = np.array([self.rng.uniform(5.6, 6.4), self.rng.uniform(-0.6, 0.6)])
            self.goal = np.r_[gxy, self.rng.uniform(-np.pi / 4, np.pi / 4)]
        self.step_count, self.failure, self.last_action = 0, "", np.zeros(C.NUM_JOINTS, np.float32)
        self.q_des, self.tau = self.q0.astype(np.float64), np.zeros(C.NUM_JOINTS)
        self.log = {k: [] for k in ("t", "base_pos", "base_quat", "lin_vel_b", "gyro_b", "torso_ang_vel", "q",
                                    "dq", "q_des", "tau", "sat", "foot_force", "foot_slip", "foot_vel",
                                    "forearm_angle", "wbam", "cmd", "pos_work", "impact_vz", "touchdown",
                                    "foot_support_frac")}
        self.neural_map = None
        self.lidar_frame_index = 0
        if self.lidar:
            self.mapper.reset()
            self._scan()
        return self.obs()

    def physics_step(self, q_des, kp=None, kd=None):
        """One 200 Hz step of DC-motor-saturated PD; returns raw-PD saturation fraction.

        Also accumulates, at the physics rate, positive joint work ``sum(max(tau * dq, 0)) * dt`` (``tau`` and
        ``dq`` matched before ``mj_step``) and per-foot air -> contact touchdowns with their pre-contact
        downward foot speed; both are logged and cleared once per control tick by :meth:`_record`."""
        kp = self.kp if kp is None else kp
        kd = self.kd if kd is None else kd
        q, dq = self.data.qpos[self.qadr], self.data.qvel[self.vadr]
        q_des = np.clip(q_des, self.lower, self.upper)
        raw = kp * (q_des - q) - kd * dq
        self.tau = C.dc_motor_torque(q, dq, q_des, kp=kp, kd=kd, effort=self.effort,
                                     vel=self.vel_limit, lower=self.lower, upper=self.upper)
        self._step_pos_work += float(np.maximum(self.tau * dq, 0.0).sum()) * self.model.opt.timestep
        self.data.ctrl[self.act] = self.tau
        mujoco.mj_step(self.model, self.data)
        self._track_touchdown()
        return float(np.mean(np.abs(raw - self.tau) > 1e-6))

    def _track_touchdown(self):
        """200 Hz touchdown detector. After ``mj_step`` the contacts and ``cvel`` both describe the state the step
        started from, so ``contact`` and ``vz`` are consistent; the impact speed is the previous substep's
        (pre-contact) downward foot COM speed."""
        contact = self._foot_forces_z() > CONTACT_FZ
        vz = np.array([self._foot_velocity(b)[2] for b in self.feet])
        if self._prev_sub_contact is not None:
            new = contact & ~self._prev_sub_contact
            self._step_impact_vz[new] = np.maximum(self._step_impact_vz[new], np.maximum(0.0, -self._prev_sub_foot_vz[new]))
            self._step_touchdown |= new
        self._prev_sub_contact, self._prev_sub_foot_vz = contact, vz

    def _foot_velocity(self, body):
        """World linear velocity of a body COM."""
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body, self._spatial, 0)
        return self._spatial[3:].copy()

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if self.action_clip is not None:
            action = np.clip(action, -self.action_clip, self.action_clip)
        self.q_des = C.joint_target(action, q0=self.q0, lower=self.lower, upper=self.upper)
        sat = sum(self.physics_step(self.q_des) for _ in range(self.decimation)) / self.decimation
        self.last_action = action
        self.control_tick(sat)
        if self.lidar and self.step_count % C.LIDAR_PERIOD_STEPS == 0:
            self._scan()
        timeout = self.step_count * C.POLICY_DT >= self.episode_s - 1e-9
        return self.obs(), bool(self.failure) or timeout, {"failure": self.failure, "timeout": timeout}

    def control_tick(self, sat=0.0) -> str:
        """50 Hz bookkeeping after the physics substeps: contacts, failure check, trajectory log."""
        self.step_count += 1
        forces, slips, fatal = self._contacts()
        self._record(sat, forces, slips)
        self.failure = self.failure or self._failure(fatal)
        return self.failure

    # ---------------------------------------------------------------- observations
    def cmd(self):
        x, y, _, yaw = self.base_pose
        c, s = np.cos(yaw), np.sin(yaw)
        dx, dy = self.goal[0] - x, self.goal[1] - y
        dyaw = wrap(self.goal[2] - yaw)
        cmd = np.array([c * dx + s * dy, -s * dx + c * dy, np.sin(dyaw), np.cos(dyaw)], np.float32)
        return C.clamp_actor_cmd(cmd)

    def teacher_map(self):
        """(26, 15, 3) yaw-frame [x, y, z], z = terrain - (base_z - MAP_Z_OFFSET) clipped to +-1.5."""
        x, y, z, yaw = self.base_pose
        local = C.map_grid_xy()
        c, s = np.cos(yaw), np.sin(yaw)
        world = np.stack([x + c * local[..., 0] - s * local[..., 1], y + s * local[..., 0] + c * local[..., 1]], -1)
        h = np.clip(heights_at(world, self.surfaces) - (z - C.MAP_Z_OFFSET), -1.5, 1.5)
        return np.concatenate([local, h[..., None]], -1).astype(np.float32)

    def obs(self):
        rot = self.rot
        o = {"prop": C.build_prop(rot, self.data.qvel[3:6], self.q, self.dq, self.last_action, q0=self.q0),
             "lin_vel": (rot.T @ self.data.qvel[:3]).astype(np.float32), "cmd": self.cmd(),
             "teacher_map": self.teacher_map()}
        if self.neural_map is not None:
            o["neural_map"] = self.neural_map
        return o

    # ---------------------------------------------------------------- lidar
    @property
    def raydirs(self):
        if self._raydirs is None:
            dirs = np.load(RAYDIRS).astype(np.float64)
            self._raydirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
        return self._raydirs

    def lidar_points(self, n=None):
        """World hits from an evenly subsampled 0.1 s window of the repeating Mid-360 pattern."""
        n = self.lidar_rays_per_scan if n is None else n
        if not 1 <= n <= LIDAR_FRAME_RAYS:
            raise ValueError("LiDAR ray count must be 1..20000")
        start = (self.lidar_frame_index % (len(self.raydirs) // LIDAR_FRAME_RAYS)) * LIDAR_FRAME_RAYS
        self.lidar_frame_index += 1
        stride = LIDAR_FRAME_RAYS // n
        R = self.data.site_xmat[self.lidar_site].reshape(3, 3)
        dirs = self.raydirs[start:start + n * stride:stride] @ R.T
        origin = self.data.site_xpos[self.lidar_site].copy()
        geomid, dist = np.zeros(n, np.int32), np.zeros(n)
        group = np.zeros(6, np.uint8)
        group[TERRAIN_GROUP] = 1
        mujoco.mj_multiRay(self.model, self.data, origin, dirs.ravel(), group, 1, -1, geomid, dist, None,
                           n, LIDAR_MAX_RANGE)
        ok = (geomid >= 0) & (dist >= LIDAR_MIN_RANGE) & (dist <= LIDAR_MAX_RANGE)
        dirs, dist = dirs[ok], dist[ok]
        visible = self._lidar_visible(origin, dirs, dist)
        return origin + dirs[visible] * dist[visible, None]

    def _lidar_visible(self, origin, dirs, dist):
        """Use RaiSim's body COM boxes, including links welded into their parent body."""
        if not hasattr(self, "_lidar_occluders"):
            m = self.model
            self._lidar_occluders = [
                (np.flatnonzero(m.body_weldid == m.body_weldid[m.body(name).id]),
                 0.13 if name in ("pelvis", "torso_link") else 0.06)
                for name in LIDAR_OCCLUDERS
            ]
        visible = np.ones(len(dirs), dtype=bool)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / dirs
            for ids, half in self._lidar_occluders:
                center = np.average(self.data.xipos[ids], axis=0, weights=self.model.body_mass[ids])
                a, b = (center - half - origin) * inv, (center + half - origin) * inv
                enter, leave = np.minimum(a, b).max(axis=1), np.maximum(a, b).min(axis=1)
                visible &= ~((enter > 0) & (leave >= enter) & (enter < dist))
        return visible

    def lidar_point_frame(self):
        """Yaw-local XYZ hits, world LiDAR pose and world base pose."""
        pose = self.lidar_pose()
        points = self.lidar_points() - pose[:3]
        c, s = np.cos(pose[3]), np.sin(pose[3])
        points[:, :2] = points[:, :2] @ ((c, -s), (s, c))
        return points, pose, self.base_pose

    def lidar_frame(self):
        """Rasterize the same yaw-local point frame streamed by sim2sim."""
        from deploy.perception import points_to_em
        points, pose, base_pose = self.lidar_point_frame()
        return points_to_em(points), pose, base_pose

    def _scan(self):
        em, lidar_pose, base_pose = self.lidar_frame()
        self.mapper.update(em, lidar_pose, base_pose)
        self.neural_map = self.mapper.query(base_pose)

    # ---------------------------------------------------------------- contacts / failure / logging
    def _contact_fz(self, i, robot_is_geom2: bool) -> float:
        """Vertical (world +z) component of the force contact ``i`` exerts on the robot.

        ``mj_contactForce`` returns [normal, tangent1, tangent2] in ``con.frame`` (rows = world axes, normal
        from geom1 to geom2) as the force on geom2, so the world force on the robot is
        ``+-frame.T @ f6[:3]`` (+ when the robot is geom2). Verified: a standing robot gives sum = m g."""
        con = self.data.contact[i]
        mujoco.mj_contactForce(self.model, self.data, i, self._f6)
        fz = float(self._f6[:3] @ con.frame.reshape(3, 3)[:, 2])
        return fz if robot_is_geom2 else -fz

    def _foot_forces_z(self) -> np.ndarray:
        """(2,) per-foot vertical ground-reaction force (N, >= 0); stair-riser side pushes do not count."""
        m, d, fz = self.model, self.data, np.zeros(2)
        for i in range(d.ncon):
            con = d.contact[i]
            if con.dist > 0:
                continue
            b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
            if b1 == 0 and b2 in self._foot_k:
                fz[self._foot_k[b2]] += self._contact_fz(i, True)
            elif b2 == 0 and b1 in self._foot_k:
                fz[self._foot_k[b1]] += self._contact_fz(i, False)
        return np.maximum(fz, 0.0)

    def _contacts(self):
        """(per-foot vertical GRF (2,), per-foot mean slip speed (2,), fatal-contact reason)."""
        m, d = self.model, self.data
        forces, slips, fatal = np.zeros(2), [[], []], ""
        support_z_sum, support_fz = np.zeros(2), np.zeros(2)
        jacp = np.zeros((3, m.nv))
        for i in range(d.ncon):
            con = d.contact[i]
            if con.dist > 0:
                continue
            b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
            robot = b2 if b1 == 0 else b1 if b2 == 0 else -1
            if robot < 0:
                continue
            if con.pos[2] < PIT_Z + 0.3:
                fatal = fatal or "pit"
            if robot in self._foot_k:
                k = self._foot_k[robot]
                fz = self._contact_fz(i, robot == b2)
                forces[k] += fz
                nz = float(con.frame[2]) if robot == b2 else -float(con.frame[2])
                if fz > 0.0 and nz > 0.5 and con.pos[2] >= PIT_Z + 0.3:
                    support_z_sum[k] += fz * float(con.pos[2])
                    support_fz[k] += fz
                if fz > CONTACT_FZ:
                    mujoco.mj_jac(m, d, jacp, None, con.pos, robot)
                    tangent = con.frame.reshape(3, 3)[1:] @ (jacp @ d.qvel)
                    slips[k].append(np.linalg.norm(tangent))
            elif robot in self.fatal:
                fatal = fatal or f"contact:{m.body(robot).name}"
        self._foot_support_z = np.where(support_fz > CONTACT_FZ, support_z_sum / np.maximum(support_fz, 1e-9), np.nan)
        return np.maximum(forces, 0.0), np.array([np.mean(v) if v else 0.0 for v in slips]), fatal

    def _failure(self, fatal):
        x, y, z, _ = self.base_pose
        if not np.isfinite(self.data.qpos).all():
            return "nan"
        if fatal:
            return fatal
        if self.rot[2, 2] < 0.5:
            return "tilt"
        if z - float(heights_at(np.array([x, y]), self.surfaces)) < 0.35:
            return "fall"
        return ""

    def _record(self, sat, forces, slips):
        d, rot, spatial = self.data, self.rot, np.zeros(6)
        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_BODY, self.torso, spatial, 0)
        torso_rot = d.xmat[self.torso].reshape(3, 3)
        torso_ang_vel = torso_rot.T @ spatial[:3]
        forearm = [np.arccos(np.clip(-d.xmat[b].reshape(3, 3)[2, 0], -1, 1)) for b in self.elbows]
        foot_vel = [self._foot_velocity(b) for b in self.feet]  # world linear velocity of each foot COM
        foot_support_frac = np.full(2, np.nan, dtype=np.float32)
        for k, b in enumerate(self.feet):
            h_sup = float(self._foot_support_z[k])
            if forces[k] > CONTACT_FZ and np.isfinite(h_sup):
                pts = d.xpos[b] + SOLE_PTS @ d.xmat[b].reshape(3, 3).T
                if np.isfinite(pts).all():
                    hs = heights_at(pts[:, :2], self.surfaces)
                    if np.isfinite(hs).all():
                        foot_support_frac[k] = float(np.mean(hs >= h_sup - 0.06))
        # Whole-body angular momentum about the robot COM (world frame), rotated into the base-yaw frame.
        mujoco.mj_subtreeVel(self.model, d)
        yaw = C.yaw_from_rot(rot)
        wbam = np.array([[np.cos(yaw), np.sin(yaw), 0], [-np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]) \
            @ d.subtree_angmom[self.pelvis]
        # foot_force = vertical GRF; pos_work / impact_vz / touchdown are 200 Hz accumulations over this tick.
        row = dict(t=self.step_count * C.POLICY_DT, base_pos=d.qpos[:3], base_quat=d.qpos[3:7],
                   lin_vel_b=rot.T @ d.qvel[:3], gyro_b=d.qvel[3:6], torso_ang_vel=torso_ang_vel,
                   q=self.q, dq=self.dq, q_des=self.q_des, tau=self.tau, sat=sat, foot_force=forces,
                   foot_slip=slips, foot_vel=foot_vel, foot_support_frac=foot_support_frac,
                   forearm_angle=forearm, wbam=wbam, cmd=self.cmd(),
                   pos_work=self._step_pos_work, impact_vz=self._step_impact_vz, touchdown=self._step_touchdown)
        for k, v in row.items():
            self.log[k].append(np.array(v, dtype=np.float32))
        # Start the next control tick's physics-rate accumulation (contact history carries over).
        self._step_pos_work = 0.0
        self._step_impact_vz, self._step_touchdown = np.zeros(2), np.zeros(2, dtype=bool)

    def trajectory(self) -> dict:
        """Episode log as arrays (input of :func:`deploy.metrics.episode_metrics`)."""
        out = {k: np.stack(v) if v else np.zeros((0,)) for k, v in self.log.items()}
        out.update(goal=self.goal.astype(np.float32), surfaces=self.surfaces.astype(np.float32),
                   failure=np.array(self.failure), dt=np.float32(C.POLICY_DT), episode_s=np.float32(self.episode_s),
                   robot_mass=np.float32(self.robot_mass))
        return out
