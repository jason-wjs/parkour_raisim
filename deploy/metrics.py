"""Quantitative locomotion + naturalness metrics from recorded trajectories.

Input is the dict produced by ``MujocoGoalEnv.trajectory()`` (or any engine logging the same
keys at the 50 Hz control rate). The first ``skip_s`` seconds are excluded from gait/naturalness
statistics so the stand-up transient does not bias them. Angles are degrees, rates rad/s.
Pure NumPy: importing this module never imports MuJoCo (RaiSim-only evaluation).

Walking metrics (:func:`walking_metrics`) use ticks > 0.75 m from the goal with world-frame XY base
speed > 0.25 m/s (body-frame speed would leak vertical motion into the mask on pitched climbs):

* ``walk_speed``: mean world-frame XY base speed (m/s) over walking ticks.
* ``cadence_hz``: debounced touchdowns (contact after >= 2 swing ticks) per walking second, both feet.
* ``step_length_m``: ``walk_speed / cadence_hz``; NaN if ``cadence_hz <= 0.2``.
* ``stance_knee_min_deg``: mean over L/R of the 10th-percentile knee angle during that foot's walking stance.
* ``peak_grf_bw``: 95th percentile over walking ticks of the larger per-foot vertical GRF, in body weights.
* ``landing_area_frac``: mean fraction of the eight sole points supported per contacting foot on walking ticks.
* ``impact_vz_mps``: mean downward foot speed just before touchdown, from the physics-rate (200 Hz)
  ``impact_vz`` at debounced touchdown ticks when logged, else the 50 Hz ``foot_vel`` of the previous tick.
* ``cot_pos``: positive mechanical cost of transport ``sum(pos_work) / (m g walk_dist)`` with ``pos_work`` the
  200 Hz ``sum(max(tau * dq, 0)) dt`` (fallback: 50 Hz ``tau * dq * dt``) and ``walk_dist`` the measured
  world XY base path length over walking ticks; NaN if ``walk_dist < 0.2`` m.
Stance / touchdown use ``foot_force`` = per-foot *vertical* GRF > 1 N, so stair-riser bumps are not stance.
"""
from __future__ import annotations

from numbers import Real

import numpy as np

from loco import contract as C

J = {n: i for i, n in enumerate(C.JOINT_NAMES)}
SUCCESS_RADIUS, SUCCESS_YAW_DEG = 0.5, 30.0
DEG = 180.0 / np.pi


def _yaw(quat_wxyz):
    return C.yaw_from_rot(C.quat_to_rot_wxyz(quat_wxyz))


def _rms(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0


def _range(x):
    return float(np.quantile(x, 0.95) - np.quantile(x, 0.05)) if len(x) else 0.0


def goal_status(xy, quat, goal, failure):
    distance = float(np.linalg.norm(xy - goal[:2]))
    yaw_error = float(abs((goal[2] - _yaw(quat) + np.pi) % (2 * np.pi) - np.pi) * DEG)
    return distance, yaw_error, not failure and distance < SUCCESS_RADIUS and yaw_error < SUCCESS_YAW_DEG


def stable_at_goal(reached, lin_vel_b, gyro_b, dt):
    """Shared final-second stability predicate for live stopping and recorded trajectories."""
    ticks = max(1, int(round(1.0 / dt)))
    if not reached or len(lin_vel_b) < ticks:
        return False
    speed = np.linalg.norm(np.asarray(lin_vel_b[-ticks:])[:, :2], axis=-1)
    return bool(speed.max() < 0.3 and np.abs(gyro_b[-ticks:]).max() < 1.0)


def episode_metrics(traj: dict, skip_s: float = 0.5, survive_s: float = 16.0) -> dict:
    dt = float(traj.get("dt", C.POLICY_DT))
    pos, quat, q = traj["base_pos"], traj["base_quat"], traj["q"]
    n = len(q)
    failure = str(traj.get("failure", "")) or ""
    goal = np.asarray(traj["goal"], dtype=np.float64)
    if n == 0:
        return dict(reached_goal=False, failure_reason=failure or "empty", duration_s=0.0)
    final_dist, final_yaw_err, reached = goal_status(pos[-1, :2], quat[-1], goal, failure)
    stable = stable_at_goal(reached, traj["lin_vel_b"], traj["gyro_b"], dt)

    s = slice(min(int(round(skip_s / dt)), n - 1), n)
    qs = q[s] * DEG
    lsp, rsp = qs[:, J["left_shoulder_pitch_joint"]], qs[:, J["right_shoulder_pitch_joint"]]
    lhp, rhp = qs[:, J["left_hip_pitch_joint"]], qs[:, J["right_hip_pitch_joint"]]
    forearm = traj["forearm_angle"][s] * DEG
    force = traj["foot_force"][s]
    in_contact = force > 1.0
    slip = traj["foot_slip"][s][in_contact]
    return dict(
        reached_goal=bool(reached), final_dist=final_dist, final_yaw_err=final_yaw_err,
        stood_stable_at_goal=stable, survived_16s=(not failure) and n * dt >= survive_s - 1e-6,
        failure_reason=failure, duration_s=n * dt,
        arm_pitch_mean_deg_left=float(lsp.mean()), arm_pitch_mean_deg_right=float(rsp.mean()),
        arm_swing_std_deg_left=float(lsp.std()), arm_swing_std_deg_right=float(rsp.std()),
        forearm_vertical_angle_deg_left=float(forearm[:, 0].mean()),
        forearm_vertical_angle_deg_right=float(forearm[:, 1].mean()),
        # Mirror symmetry: |mean L - mean R| shoulder pitch (pose bias), |range L - range R| hip pitch (gait).
        lr_shoulder_asymmetry_deg=float(abs(lsp.mean() - rsp.mean())),
        lr_hip_asymmetry_deg=float(abs(_range(lhp) - _range(rhp))),
        # Roll/pitch only: yaw rate is commanded turning, not instability.
        pelvis_ang_vel_rms=_rms(traj["gyro_b"][s][:, :2]),
        torso_ang_vel_rms=_rms(traj["torso_ang_vel"][s][:, :2]),
        foot_contact_force_p95=float(np.quantile(force[in_contact], 0.95)) if in_contact.any() else 0.0,
        foot_slip_rms=_rms(slip),
        torque_saturation_rate=float(np.mean(traj["sat"][s])),
        mean_speed=float(np.linalg.norm(traj["lin_vel_b"][s, :2], axis=-1).mean()),
        **walking_metrics(traj, s, dt),
    )


WALK_KEYS = ("walk_speed", "cadence_hz", "step_length_m", "lr_stance_diff", "stance_knee_min_deg", "walk_base_z_m",
             "arm_swing_walk_deg", "arm_leg_corr", "wbam_rms", "impact_vz_mps", "peak_grf_bw", "cot_pos",
             "landing_area_frac")
NAN, G = float("nan"), 9.81
PIT_Z = -1.5            # pit floor below every course (deploy.mujoco_model.PIT_Z)
MIN_WALK_DIST = 0.2     # m of walking path below which cot_pos is undefined


def _corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-6 and b.std() > 1e-6 else NAN


def _heights_at(xy: np.ndarray, surfaces: np.ndarray) -> np.ndarray:
    """Support height at world ``xy (..., 2)`` over ``surfaces (M, 5) = [xmin, xmax, ymin, ymax, top]``; gaps = pit."""
    s, h = np.asarray(surfaces, np.float64), np.full(xy.shape[:-1], PIT_Z)
    if not len(s):
        return h
    x, y = xy[..., 0, None], xy[..., 1, None]
    inside = (x >= s[:, 0]) & (x <= s[:, 1]) & (y >= s[:, 2]) & (y <= s[:, 3])
    return np.maximum(h, np.where(inside, s[:, 4], PIT_Z).max(-1))


def _world_xy_speed(quat_wxyz, lin_vel_b) -> np.ndarray:
    """|XY| of the world-frame base velocity ``R(quat) @ lin_vel_b``."""
    v = np.einsum("nij,nj->ni", C.quat_to_rot_wxyz(quat_wxyz), np.asarray(lin_vel_b, np.float64))
    return np.linalg.norm(v[:, :2], axis=-1)


def walking_metrics(traj: dict, s: slice, dt: float, min_ticks: int = 10) -> dict:
    """Biomechanics over walking ticks (> 0.75 m from goal, world XY speed > 0.25 m/s); NaN with < ``min_ticks``
    of walking so stand-in-place episodes do not bias the averages. Channels an engine does not log stay NaN.
    Definitions: module docstring."""
    out = dict.fromkeys(WALK_KEYS, NAN)
    pos_all = np.asarray(traj["base_pos"], np.float64)
    pos = pos_all[s]
    speed = _world_xy_speed(traj["base_quat"][s], traj["lin_vel_b"][s])
    walk = (np.linalg.norm(pos[:, :2] - np.asarray(traj["goal"])[:2], axis=-1) > 0.75) & (speed > 0.25)
    if walk.sum() < min_ticks:
        return out
    duration, v, mass = walk.sum() * dt, float(speed[walk].mean()), float(traj.get("robot_mass", 0.0))
    q = traj["q"][s][walk] * DEG
    lsp, rsp, lhp, rhp = (q[:, J[n]] for n in ("left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
                                               "left_hip_pitch_joint", "right_hip_pitch_joint"))
    ground = _heights_at(pos[walk, :2], traj["surfaces"]) if "surfaces" in traj else 0.0
    out.update(walk_speed=v, walk_base_z_m=float(np.mean(pos[walk, 2] - ground)),
               arm_swing_walk_deg=float(0.5 * (lsp.std() + rsp.std())),
               arm_leg_corr=float(np.mean([_corr(lsp, rhp), _corr(rsp, lhp)])))
    if "wbam" in traj:
        out["wbam_rms"] = _rms(np.linalg.norm(traj["wbam"][s][walk], axis=-1))
    if "foot_support_frac" in traj:
        fsf = np.asarray(traj["foot_support_frac"][s], np.float64)[walk]
        valid = fsf[np.isfinite(fsf)]
        if valid.size:
            out["landing_area_frac"] = float(valid.mean())
    work = None
    if "pos_work" in traj:  # 200 Hz matched tau * dq accumulation
        work = np.asarray(traj["pos_work"][s], np.float64)
    elif "tau" in traj and "dq" in traj:
        work = np.maximum(np.asarray(traj["tau"][s], np.float64) * traj["dq"][s], 0.0).sum(-1) * dt
    if mass > 0 and work is not None:
        # Path length of tick t = |xy[t] - xy[t-1]|: the motion produced by tick t's work.
        step = np.r_[0.0, np.linalg.norm(np.diff(pos_all[:, :2], axis=0), axis=-1)][s]
        walk_dist = float(step[walk].sum())
        out["cot_pos"] = float(work[walk].sum() / (mass * G * walk_dist)) if walk_dist >= MIN_WALK_DIST else NAN
    force = traj.get("foot_force")
    if force is None or not np.isfinite(force[s]).all():
        return out
    force = force[s]
    c = force > 1.0
    touchdown = np.zeros_like(c)  # contact after >= 2 swing ticks (40 ms debounce), during walking
    touchdown[2:] = c[2:] & ~c[1:-1] & ~c[:-2] & walk[2:, None]
    cadence = float(touchdown.sum() / duration)
    single = (c & ~c[:, ::-1])[walk]  # [L only, R only]
    knee = traj["q"][s][:, [J["left_knee_joint"], J["right_knee_joint"]]] * DEG
    stance = c & walk[:, None]
    out.update(cadence_hz=cadence, step_length_m=v / cadence if cadence > 0.2 else NAN,
               lr_stance_diff=float(abs(single[:, 0].mean() - single[:, 1].mean())),
               stance_knee_min_deg=float(np.mean([np.quantile(knee[stance[:, k], k], 0.1) for k in range(2)]))
               if stance.any(0).all() else NAN)
    if touchdown.any():
        t, k = np.nonzero(touchdown)
        impact = (np.maximum(0.0, -np.asarray(traj["foot_vel"][s][t - 1, k, 2], np.float64)) if "foot_vel" in traj
                  else np.full(len(t), NAN))
        if "impact_vz" in traj:  # physics-rate pre-contact speed where the 200 Hz detector saw the touchdown
            phys = traj["touchdown"][s][t, k] > 0.5 if "touchdown" in traj else np.ones(len(t), bool)
            impact = np.where(phys, traj["impact_vz"][s][t, k], impact)
        impact = impact[np.isfinite(impact)]
        if impact.size:
            out["impact_vz_mps"] = float(impact.mean())
    if mass > 0:
        out["peak_grf_bw"] = float(np.quantile(force[walk].max(-1), 0.95) / (mass * G))
    return out


BOOL_KEYS = ("reached_goal", "stood_stable_at_goal", "survived_16s")
TABLE_KEYS = ("success", "survival", "stable", "final_dist", "arm_swing_std_deg", "forearm_vertical_angle_deg",
              "lr_shoulder_asymmetry_deg", "lr_hip_asymmetry_deg", "pelvis_ang_vel_rms", "torso_ang_vel_rms",
              "foot_slip_rms", "torque_saturation_rate")


def summarize(rows: list[dict]) -> dict:
    """Mean of every finite numeric metric + success/survival/stable rates and failure histogram.

    NaN entries (e.g. walking metrics of stand-in-place episodes) are skipped; a key with none finite is omitted."""
    if not rows:
        return {"episodes": 0}
    out = {"episodes": len(rows), "success": float(np.mean([r.get("reached_goal", False) for r in rows])),
           "survival": float(np.mean([r.get("survived_16s", False) for r in rows])),
           "stable": float(np.mean([r.get("stood_stable_at_goal", False) for r in rows]))}
    samples = {}
    for row in rows:
        for key, value in row.items():
            if key not in BOOL_KEYS and isinstance(value, Real) and not isinstance(value, bool) and np.isfinite(value):
                samples.setdefault(key, []).append(value)
    out.update({key: float(np.mean(values)) for key, values in samples.items()})
    for side_key in ("arm_swing_std_deg", "forearm_vertical_angle_deg", "arm_pitch_mean_deg"):
        if f"{side_key}_left" in out and f"{side_key}_right" in out:
            out[side_key] = 0.5 * (out[f"{side_key}_left"] + out[f"{side_key}_right"])
    fails = [r["failure_reason"] for r in rows if r.get("failure_reason")]
    out["failures"] = {f: fails.count(f) for f in sorted(set(fails))}
    return out


def markdown_table(summaries: dict[str, dict], keys=TABLE_KEYS) -> str:
    """``{label: summary}`` -> GitHub markdown table over ``keys``."""
    head = "| case | n | " + " | ".join(keys) + " | failures |"
    lines = [head, "|" + "---|" * (len(keys) + 3)]
    for label, s in summaries.items():
        cells = []
        for k in keys:
            v = s.get(k)
            cells.append("-" if v is None else f"{100 * v:.0f}%" if k in ("success", "survival", "stable")
                         else f"{v:.3g}")
        fails = ", ".join(f"{k}:{v}" for k, v in s.get("failures", {}).items()) or "-"
        lines.append(f"| {label} | {s.get('episodes', 0)} | " + " | ".join(cells) + f" | {fails} |")
    return "\n".join(lines)
