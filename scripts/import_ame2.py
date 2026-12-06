#!/usr/bin/env python
"""Convert the official 64k AME-2 gaze teacher and verify it against its upstream model.

Verification imports rsl_rl from --upstream (e.g. assets/ame2_minimal, cloned by scripts/setup_deps.sh) and needs
tensordict: `pip install tensordict`, or `pip install --target vendor/ame2-import tensordict` to keep it out of the env.
"""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from loco import contract as C
from loco.models import LocoActor

BFS = tuple(name + "_joint" for name in (
    "left_hip_pitch", "right_hip_pitch", "waist_yaw", "left_hip_roll", "right_hip_roll", "waist_roll",
    "left_hip_yaw", "right_hip_yaw", "waist_pitch", "left_knee", "right_knee", "left_shoulder_pitch",
    "right_shoulder_pitch", "left_ankle_pitch", "right_ankle_pitch", "left_shoulder_roll", "right_shoulder_roll",
    "left_ankle_roll", "right_ankle_roll", "left_shoulder_yaw", "right_shoulder_yaw", "left_elbow", "right_elbow"))
DFS = [BFS.index(joint) for joint in C.JOINT_NAMES]
GAZE = dict(crop_x=12, crop_y=10, num_heads=32, roi_coef=0.01, roi_margin=0.45)


def convert(raw):
    converted = {}
    for key, weight in raw.items():
        if key.startswith("prop_encoder."):
            key = key.replace("prop_encoder.", "proprio.mlp.", 1)
        elif key.startswith("output_mlp."):
            key = key.replace("output_mlp.", "head.", 1)
        elif key != "log_std":
            key = "encoder." + key
        if key == "proprio.mlp.net.0.weight":
            columns = list(range(weight.shape[1]))
            for start in (9, 32, 55):
                columns[start:start + 23] = [start + i for i in DFS]
            weight = weight[:, columns]
        if key in ("head.net.4.weight", "head.net.4.bias", "log_std"):
            weight = weight[DFS]
        converted[key] = weight
    return converted


@torch.inference_mode()
def verify(actor, raw, upstream):
    sys.dont_write_bytecode = True  # the upstream checkout is read-only
    sys.path.insert(0, str(upstream / "rsl_rl"))
    sys.path.append(str(ROOT / "vendor/ame2-import"))
    from rsl_rl.models.AME2_models import AME2GazeModel

    gen = torch.Generator().manual_seed(42)
    lin, prop, cmd, terrain = [torch.randn(8, *shape, generator=gen) for shape in
                               ((3,), (75,), (4,), (*C.MAP_SHAPE, 3))]
    obs = dict(teacher_prop=torch.cat((lin, prop, cmd), 1), teacher_mapping=terrain)
    reference = AME2GazeModel(obs, {"actor": list(obs)}, "actor", 23, stochastic=True, noise_std_type="log", **GAZE)
    reference.load_state_dict(raw)
    expected = reference.eval()(obs)[:, DFS]
    canonical = torch.cat([prop[:, :6], *(block[:, DFS] for block in prop[:, 6:].split(23, dim=1))], dim=1)
    error = (actor(canonical, cmd, terrain, lin) - expected).abs().max().item()
    if not error < 1e-5:
        raise ValueError(f"Official AME-2 action verification failed: max_abs_err={error:.8g}")
    return error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True,
                        help="Path to a local checkout of leggedrobotics/ame2_minimal")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/ame2_official_64k/model_2400.pt")
    args = parser.parse_args()
    path = args.upstream / "modelzoo/g1_gaze_64000env_10h/model_2400.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cfg = dict(actor=dict(mode="teacher", encoder="ame_gaze", dmap=3, encoder_kwargs=GAZE),
               env=dict(q0=C.Q0.tolist(), base_z0=0.78, action_scale=0.25, action_clip=100.0,
                        actuator_profile="ame2_50nm"))
    torch.set_num_threads(1)
    actor = LocoActor.from_config(cfg["actor"]).eval()
    actor.load_state_dict(convert(saved["actor_state_dict"]))
    error = verify(actor, saved["actor_state_dict"], args.upstream)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(actor=actor.state_dict(), cfg=cfg, iteration=saved["iter"]), args.out)
    print(f"{args.out} (8 official action vectors verified, max_abs_err={error:.8g})")


if __name__ == "__main__":
    main()
