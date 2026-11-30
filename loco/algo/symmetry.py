"""Left/right mirror maps for the canonical G1 contract (torch, any leading dims).

Mirror = reflection about the base x-z plane: y -> -y, roll/yaw rates flip, left and
right limbs swap. Every map is an involution: ``mirror(mirror(x)) == x``.
"""

import torch

from loco import contract as C

Tensor = torch.Tensor
_cache: dict = {}


def _const(name: str, array, device, dtype=None) -> Tensor:
    key = (name, device, dtype)
    if key not in _cache:
        _cache[key] = torch.as_tensor(array, device=device, dtype=dtype)
    return _cache[key]


def mirror_joints(x: Tensor) -> Tensor:
    """(..., 23): swap legs/arms, negate hip/ankle roll, hip yaw, waist yaw/roll, shoulder roll/yaw."""
    perm = _const("jperm", C.JOINT_MIRROR_PERM, x.device)
    return x.index_select(-1, perm) * _const("jsign", C.JOINT_MIRROR_SIGN, x.device, x.dtype)


def mirror_joints_abs(x: Tensor) -> Tensor:
    """(..., 23) L/R joint swap without sign flips, for non-negative quantities such as std."""
    return x.index_select(-1, _const("jperm", C.JOINT_MIRROR_PERM, x.device))


def mirror_prop(prop: Tensor) -> Tensor:
    """(..., 75) single frame or (B, T, 75) history."""
    s = C.PROP_SLICES
    w = prop[..., s["ang_vel"]] * _const("angsign", [-1.0, 1.0, -1.0], prop.device, prop.dtype)
    g = prop[..., s["proj_g"]] * _const("vecsign", [1.0, -1.0, 1.0], prop.device, prop.dtype)
    return torch.cat([w, g, mirror_joints(prop[..., s["q"]]), mirror_joints(prop[..., s["dq"]]),
                      mirror_joints(prop[..., s["last_action"]])], dim=-1)


def mirror_lin_vel(v: Tensor) -> Tensor:
    return v * _const("vecsign", [1.0, -1.0, 1.0], v.device, v.dtype)


def mirror_cmd(cmd: Tensor) -> Tensor:
    """[dx, dy, sin(dyaw), cos(dyaw)] -> [dx, -dy, -sin, cos]."""
    return cmd * _const("cmdsign", [1.0, -1.0, -1.0, 1.0], cmd.device, cmd.dtype)


def mirror_map(m: Tensor) -> Tensor:
    """(..., H, W, C) grid with W = y: flip W and negate the y channel (index 1)."""
    m = m.flip(-2)
    sign = torch.ones(m.shape[-1], device=m.device, dtype=m.dtype)
    sign[1] = -1.0
    return m * sign


def mirror_contacts(c: Tensor) -> Tensor:
    return c.index_select(-1, _const("cperm", C.CONTACT_MIRROR_PERM, c.device))


def mirror_critic_obs(c: Tensor) -> Tensor:
    """(..., 497): lin_vel, prop, cmd mirrored; time_left kept; 10 L/R contact pairs swapped;
    26x15 height scan flipped along y."""
    s = C.CRITIC_SLICES
    scan = c[..., s["height_scan"]]
    scan = scan.reshape(*scan.shape[:-1], *C.MAP_SHAPE).flip(-1).reshape(scan.shape)
    return torch.cat([mirror_lin_vel(c[..., s["lin_vel"]]), mirror_prop(c[..., s["prop"]]),
                      mirror_cmd(c[..., s["cmd"]]), c[..., s["time_left"]],
                      mirror_contacts(c[..., s["contacts"]]), scan], dim=-1)


_ACTOR_MIRRORS = {"prop": mirror_prop, "cmd": mirror_cmd, "map": mirror_map, "lin_vel": mirror_lin_vel,
                  "teacher_prop": mirror_prop, "teacher_map": mirror_map, "teacher_lin_vel": mirror_lin_vel,
                  "critic": mirror_critic_obs}


def mirror_obs(obs: dict) -> dict:
    """Mirror every known key of an observation dict (unknown keys are dropped)."""
    return {k: _ACTOR_MIRRORS[k](v) for k, v in obs.items() if k in _ACTOR_MIRRORS}
