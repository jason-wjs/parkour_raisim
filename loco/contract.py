"""Single source of truth shared by training, evaluation and deployment.

Pure numpy (+ yaml for configs). Never import raisim / mujoco / torch here: the
deployment runtime and ``cpp/loco_native`` (RobotSpec.hpp) mirror these numbers.
"""

from __future__ import annotations

import copy
import os

import numpy as np
import yaml

# ----------------------------------------------------------------------------
# Robot: 23-DoF Unitree G1, exact g1_sparse.urdf movable-joint order
# ----------------------------------------------------------------------------
JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
)
NUM_JOINTS = len(JOINT_NAMES)

_f = lambda *v: np.asarray(v, dtype=np.float32)  # noqa: E731
Q0 = _f(-0.30, 0, 0, 0.62, -0.33, 0, -0.30, 0, 0, 0.62, -0.33, 0, 0, 0, 0,
        0.35, 0.16, 0, 0.30, 0.35, -0.16, 0, 0.30)
# Hard limits from g1_sparse.urdf, in JOINT_NAMES order.
JOINT_LOWER = np.array([
    -2.5307, -0.5236, -2.7576, -0.087267, -0.87267, -0.2618,
    -2.5307, -2.9671, -2.7576, -0.087267, -0.87267, -0.2618,
    -2.618, -0.52, -0.52, -3.0892, -1.5882, -2.618, -1.0472,
    -3.0892, -2.2515, -2.618, -1.0472])
JOINT_UPPER = np.array([
    2.8798, 2.9671, 2.7576, 2.8798, 0.5236, 0.2618,
    2.8798, 0.5236, 2.7576, 2.8798, 0.5236, 0.2618,
    2.618, 0.52, 0.52, 2.6704, 2.2515, 2.618, 2.0944,
    2.6704, 1.5882, 2.618, 2.0944])
ROOT_Z0 = 0.78
KP = _f(88, 139, 88, 139, 35, 35, 88, 139, 88, 139, 35, 35, 88, 50, 50,
        35, 40, 40, 40, 35, 40, 40, 40)
KD = _f(2, 3, 2, 3, 0.8, 0.8, 2, 3, 2, 3, 0.8, 0.8, 2, 1, 1,
        0.8, 1, 1, 1, 0.8, 1, 1, 1)
EFFORT_LIMITS = _f(88, 139, 88, 139, 35, 35, 88, 139, 88, 139, 35, 35, 88, 35, 35,
                   25, 25, 25, 25, 25, 25, 25, 25)
VEL_LIMITS = _f(32, 20, 32, 20, 30, 30, 32, 20, 32, 20, 30, 30, 32, 30, 30,
                37, 37, 37, 37, 37, 37, 37, 37)
AME2_EFFORT_LIMITS = _f(88, 88, 88, 139, 50, 50, 88, 88, 88, 139, 50, 50, 88, 50, 50,
                        25, 25, 25, 25, 25, 25, 25, 25)
AME2_VEL_LIMITS = _f(32, 32, 32, 20, 37, 37, 32, 32, 32, 20, 37, 37, 32, 37, 37,
                     37, 37, 37, 37, 37, 37, 37, 37)
ACTUATOR_PROFILES = {"g1_35nm": (EFFORT_LIMITS, VEL_LIMITS), "ame2_50nm": (AME2_EFFORT_LIMITS, AME2_VEL_LIMITS)}


def resolve_actuator_profile(name="g1_35nm"):
    try:
        return ACTUATOR_PROFILES[name]
    except KeyError:
        raise ValueError(f"Unknown actuator_profile: {name!r}") from None


ROTOR_INERTIA = _f(
    0.01017752004, 0.025101925, 0.01017752004, 0.025101925, 0.00721945, 0.00721945,
    0.01017752004, 0.025101925, 0.01017752004, 0.025101925, 0.00721945, 0.00721945,
    0.01017752004, 0.00721945, 0.00721945,
    0.003609725, 0.003609725, 0.003609725, 0.003597,
    0.003609725, 0.003609725, 0.003609725, 0.003597)
ACTION_SCALE = 0.25
DC_SATURATION = 1.25           # DC motor: saturation effort = 1.25 * effort limit
SIM_DT, DECIMATION = 0.005, 4  # 200 Hz physics, 50 Hz policy
POLICY_DT = SIM_DT * DECIMATION

# L/R mirror of the canonical joint vector: out = sign * x[..., perm]
JOINT_MIRROR_PERM = np.array([6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 12, 13, 14,
                              19, 20, 21, 22, 15, 16, 17, 18], dtype=np.int64)
JOINT_MIRROR_SIGN = _f(1, -1, -1, 1, 1, -1, 1, -1, -1, 1, 1, -1, -1, -1, 1,
                       1, -1, -1, 1, 1, -1, -1, 1)

# ----------------------------------------------------------------------------
# Observation / command / reward layout (binary contract with loco_native.Batch)
# ----------------------------------------------------------------------------
PROP_DIM = 75      # [base_ang_vel(3), proj_gravity(3), q-Q0(23), dq(23), last_action(23)]
LIN_VEL_DIM = 3
CMD_DIM = 4        # [dx_b, dy_b, sin(dyaw_b), cos(dyaw_b)]
PROP_SLICES = dict(ang_vel=slice(0, 3), proj_g=slice(3, 6), q=slice(6, 29),
                   dq=slice(29, 52), last_action=slice(52, 75))

CONTACT_NAMES = (
    "pelvis", "l_hip_p", "r_hip_p", "l_hip_r", "r_hip_r", "l_hip_y", "r_hip_y",
    "l_knee", "r_knee", "l_ank_r", "r_ank_r", "waist_y", "torso", "head",
    "l_sh_p", "r_sh_p", "l_sh_r", "r_sh_r", "l_sh_y", "r_sh_y", "l_elb", "r_elb",
    "l_hand", "r_hand")
NUM_CONTACTS = len(CONTACT_NAMES)
CONTACT_MIRROR_PERM = np.arange(NUM_CONTACTS)
for _i in (1, 3, 5, 7, 9, 14, 16, 18, 20, 22):
    CONTACT_MIRROR_PERM[[_i, _i + 1]] = (_i + 1, _i)

MAP_SHAPE = (26, 15)                       # rows = x (forward), cols = y (left)
MAP_X_RANGE, MAP_Y_RANGE, MAP_RES = (-0.5, 1.5), (-0.56, 0.56), 0.08
MAP_Z_OFFSET = 0.74                        # nominal base height over ground
TEACHER_MAP_DIM, STUDENT_MAP_DIM = 3, 4    # [x,y,z] / [x,y,z,log_unc]
LIDAR_SHAPE = (201, 101)
LIDAR_X_RANGE, LIDAR_Y_RANGE, LIDAR_RES = (-3.0, 3.0), (-1.5, 1.5), 0.03
LIDAR_HOLE = -3.0
LIDAR_PERIOD_STEPS = 5                     # 10 Hz at 50 Hz policy

CRITIC_SLICES = dict(lin_vel=slice(0, 3), prop=slice(3, 78), cmd=slice(78, 82),
                     time_left=slice(82, 83), contacts=slice(83, 107),
                     height_scan=slice(107, 497))
CRITIC_DIM = 497   # [lin_vel(3), prop(75), cmd_raw(4), time_left(1), contacts(24), height_scan(26*15)]

TERRAINS = (
    "flat", "rough", "stairs_up", "stairs_down", "gaps", "stones", "boxes", "climb_up", "climb_down")
NUM_TERRAINS = len(TERRAINS)

REWARD_NAMES = (
    "position_tracking", "heading_tracking", "move2goal", "standatgoal", "early_termination",
    "undesired_spinning", "undesired_leaping", "undesired_non_foot_contacts", "undesired_stumbling",
    "undesired_slippage", "undesired_self_col", "base_roll_rate", "joint_regularization",
    "action_smoothness", "link_contact_forces", "body_lin_acc", "joint_pos_limits", "joint_vel_limits",
    "joint_torque_limits", "uppershaping", "foot_yaw", "feet_air_time",
    "wbam", "head_stab", "metabolic_power", "foot_impact")
NUM_REWARDS = len(REWARD_NAMES)

# Batch.step reports the last state of an episode on its terminal step.
METRIC_NAMES = (
    "kind", "level", "dist_to_goal", "heading_error", "elapsed", "success", "success_ema", "timeout",
    "term_gravity", "term_hip_acc", "term_illegal_contact", "term_pit", "term_stagnation", "term_non_finite",
    "speed_xy")
NUM_METRICS = len(METRIC_NAMES)

assert PROP_DIM == 6 + 3 * NUM_JOINTS and NUM_REWARDS == 26 and NUM_CONTACTS == 24 and NUM_TERRAINS == 9
assert CRITIC_DIM == LIN_VEL_DIM + PROP_DIM + CMD_DIM + 1 + NUM_CONTACTS + MAP_SHAPE[0] * MAP_SHAPE[1]


def map_grid_xy() -> np.ndarray:
    """(26, 15, 2) yaw-frame (x, y) cell centers of the terrain grid."""
    xs = MAP_X_RANGE[0] + MAP_RES * np.arange(MAP_SHAPE[0], dtype=np.float32)
    ys = MAP_Y_RANGE[0] + MAP_RES * np.arange(MAP_SHAPE[1], dtype=np.float32)
    return np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1)


# ----------------------------------------------------------------------------
# Joint mapping, actuator model, observation assembly
# ----------------------------------------------------------------------------
class JointMapper:
    """Reorder joint vectors by name: ``mapper(x_from)[..., i] == x_from[..., from.index(to[i])]``."""

    def __init__(self, from_names, to_names):
        from_names, to_names = list(from_names), list(to_names)
        missing = [n for n in to_names if n not in from_names]
        if missing:
            raise KeyError(f"JointMapper: joints missing from source order: {missing}")
        self.from_names, self.to_names = from_names, to_names
        self.index = np.array([from_names.index(n) for n in to_names], dtype=np.int64)

    def __call__(self, x):
        return x[..., self.index]

    def inverse(self, y, fill=0.0):
        """Scatter a ``to``-ordered vector back into ``from`` order (unmapped joints = fill)."""
        out = np.full(y.shape[:-1] + (len(self.from_names),), fill, dtype=np.asarray(y).dtype)
        out[..., self.index] = y
        return out


def joint_target(action, *, q0=Q0, action_scale=ACTION_SCALE, lower=JOINT_LOWER, upper=JOINT_UPPER):
    """Convert policy actions to joint targets within the hard stops."""
    return np.clip(q0 + action_scale * np.asarray(action), lower, upper)


def action_to_q_des(action):
    return joint_target(np.asarray(action, dtype=np.float32))


def dc_motor_torque(q, dq, q_des, kp=KP, kd=KD, effort=EFFORT_LIMITS, vel=VEL_LIMITS,
                    saturation=DC_SATURATION, *, lower=JOINT_LOWER, upper=JOINT_UPPER):
    """PD torque clipped by the DC-motor torque/speed envelope (Isaac Lab DCMotor).

    The available torque decays linearly from ``saturation * effort`` at rest to 0
    at ``vel``, and is additionally capped at +-effort.
    """
    tau = kp * (np.clip(q_des, lower, upper) - q) - kd * dq
    sat = saturation * effort
    tau_max = np.clip(sat * (1.0 - dq / vel), 0.0, effort)
    tau_min = np.clip(sat * (-1.0 - dq / vel), -effort, 0.0)
    return np.clip(tau, tau_min, tau_max)


def quat_to_rot_wxyz(q):
    """(..., 4) quaternion (w, x, y, z), body->world -> (..., 3, 3) rotation matrix."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    r = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1)
    return r.reshape(q.shape[:-1] + (3, 3))


def projected_gravity(rot):
    """Unit gravity in the body frame: R^T @ (0, 0, -1)."""
    return -np.asarray(rot)[..., 2, :]


def yaw_from_rot(rot):
    rot = np.asarray(rot)
    return np.arctan2(rot[..., 1, 0], rot[..., 0, 0])


def build_prop(rot, gyro_b, q, dq, last_action, q0=Q0):
    """75-d proprioception in canonical joint order (see PROP_SLICES)."""
    return np.concatenate([
        np.asarray(gyro_b, np.float32), projected_gravity(rot).astype(np.float32),
        np.asarray(q, np.float32) - np.asarray(q0, np.float32), np.asarray(dq, np.float32),
        np.asarray(last_action, np.float32)], axis=-1)


def clamp_actor_cmd(cmd, max_dist=2.0):
    """Limit the planar goal distance while preserving direction and heading."""
    cmd = np.asarray(cmd)
    dist = np.hypot(cmd[..., 0], cmd[..., 1])
    scale = np.divide(max_dist, dist, out=np.ones_like(dist), where=dist > max_dist)
    return np.concatenate((cmd[..., :2] * scale[..., None], cmd[..., 2:]), axis=-1)


def sticks_to_carrot_goal(lx, ly, rx, max_dist=1.5, max_lat=1.0, max_yaw=0.8, deadzone=0.05):
    """Unitree remote sticks -> base-frame carrot goal ``[dx, dy, sin(dyaw), cos(dyaw)]``.

    ly>0 forward, lx>0 right, rx>0 turn right. Centered sticks give (0, 0, 0, 1),
    i.e. "stand here", which the policy was trained to hold.
    """
    def dz(v):
        v = float(np.clip(v, -1.0, 1.0))
        return 0.0 if abs(v) < deadzone else np.sign(v) * (abs(v) - deadzone) / (1.0 - deadzone)

    dyaw = -dz(rx) * max_yaw
    return np.array([dz(ly) * max_dist, -dz(lx) * max_lat, np.sin(dyaw), np.cos(dyaw)], dtype=np.float32)


# ----------------------------------------------------------------------------
# Configs: YAML with `base:` inheritance + dot-key CLI overrides
# ----------------------------------------------------------------------------
def _deep_merge(dst: dict, src: dict) -> dict:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_merge(dst[k], v)
        else:
            dst[k] = copy.deepcopy(v)
    return dst


def load_config(path, overrides=None) -> dict:
    """Load ``path``; a top-level ``base: other.yaml`` (relative to the file, may be a
    list) is loaded first and deep-merged under it. ``overrides`` are ``"a.b=value"``
    strings whose values are parsed as YAML (``actor.encoder=delta``, ``algo.lr=3e-4``)."""
    path = os.path.abspath(path)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    bases = cfg.pop("base", None) or []
    merged = {}
    for b in [bases] if isinstance(bases, str) else bases:
        _deep_merge(merged, load_config(os.path.join(os.path.dirname(path), b)))
    _deep_merge(merged, cfg)
    for item in overrides or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"override must be key=value, got {item!r}")
        node = merged
        *parents, leaf = key.strip().split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    return merged
