#!/usr/bin/env python
"""Export a training checkpoint as a verified ONNX, TorchScript and MuJoCo deployment bundle."""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from loco import contract as C  # noqa: E402
from loco.models import LocoActor  # noqa: E402


def load_actor(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    actor = LocoActor.from_config(checkpoint["cfg"]["actor"])
    actor.load_state_dict(checkpoint["actor"])
    return actor.eval(), checkpoint


def input_names(actor):
    teacher = actor.mode == "teacher"
    return ["prop" if teacher else "prop_hist", "cmd"] + (
        ["teacher_map" if teacher else "neural_map"] if actor.uses_map else []
    ) + (["lin_vel"] if teacher else [])


def example_inputs(actor, batch, generator):
    prop_shape = (C.PROP_DIM,) if actor.mode == "teacher" else (actor.hist_len, C.PROP_DIM)
    shapes = (prop_shape, (C.CMD_DIM,), (*C.MAP_SHAPE, actor.dmap), (C.LIN_VEL_DIM,))
    prop, cmd, terrain, lin_vel = (torch.randn(batch, *shape, generator=generator) for shape in shapes)
    terrain[..., :2] = torch.from_numpy(C.map_grid_xy())
    return prop, cmd, terrain, lin_vel


@torch.no_grad()
def write_bundle(checkpoint_path, out):
    import onnxruntime as ort

    from deploy.mujoco_model import build_robot_xml

    torch.set_num_threads(1)
    actor, checkpoint = load_actor(checkpoint_path)
    if actor.mode == "student" and actor.uses_map and actor.dmap != C.STUDENT_MAP_DIM:
        raise ValueError(f"student map export requires dmap={C.STUDENT_MAP_DIM}, got {actor.dmap}")
    cfg = checkpoint["cfg"]
    env = cfg.get("env", {})
    module = actor.export_module()
    all_names = ["prop" if actor.mode == "teacher" else "prop_hist", "cmd",
                 "teacher_map" if actor.mode == "teacher" else "neural_map", "lin_vel"]
    in_names, out_names = input_names(actor), ["action"]
    generator = torch.Generator().manual_seed(0)
    example = example_inputs(actor, 1, generator)

    onnx_path = out / "policy.onnx"
    torch.onnx.export(module, example, str(onnx_path), input_names=all_names, output_names=out_names,
                      dynamic_axes={name: {0: "batch"} for name in in_names + out_names},
                      opset_version=17, dynamo=False)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
    actual_names = [value.name for value in session.get_inputs()]
    if actual_names != in_names:
        raise RuntimeError(f"ONNX inputs {actual_names} differ from the expected {in_names}")
    max_err = 0.0
    verification_inputs = example_inputs(actor, 4, generator)
    for example_batch in (example, verification_inputs):
        feeds = {name: tensor.numpy() for name, tensor in zip(all_names, example_batch) if name in in_names}
        actual = session.run(out_names, feeds)[0]
        expected = module(*example_batch).numpy()
        if actual.shape != expected.shape:
            raise RuntimeError(f"ONNX output shape {actual.shape} differs from PyTorch {expected.shape}")
        err = float(np.max(np.abs(actual - expected)))
        if not err < 1e-4:
            raise RuntimeError(f"ONNX verification failed: max_abs_err={err:.6g} (limit 1e-4)")
        max_err = max(max_err, err)

    try:
        scripted = torch.jit.script(module)
    except (RuntimeError, torch.jit.frontend.FrontendError):
        scripted = torch.jit.trace(module, example)
    torch.testing.assert_close(scripted(*verification_inputs), module(*verification_inputs), atol=1e-4, rtol=0)
    scripted.save(str(out / "policy.jit"))

    urdf = ROOT / "assets/g1" / env.get("robot_file", "g1_sparse.urdf")
    profile = env.get("actuator_profile", "g1_35nm")
    build_robot_xml(out, urdf, actuator_profile=profile)
    sim_dt, decimation = float(env.get("sim_dt", C.SIM_DT)), int(env.get("decimation", C.DECIMATION))
    effort, vel_limit = C.resolve_actuator_profile(profile)
    metadata = dict(
        mode=actor.mode, encoder=actor.encoder_name, hist_len=actor.hist_len, num_joints=C.NUM_JOINTS,
        uses_map=actor.uses_map, dmap=actor.dmap,
        control_dt=sim_dt * decimation, action_scale=float(env.get("action_scale", C.ACTION_SCALE)),
        action_clip=float(env.get("action_clip", 10.0)), joint_names=list(C.JOINT_NAMES),
        q0=list(env.get("q0", C.Q0.tolist())), base_z0=float(env.get("base_z0", C.ROOT_Z0)), kp=C.KP.tolist(), kd=C.KD.tolist(), effort_limits=effort.tolist(),
        vel_limits=vel_limit.tolist(), map_shape=[*C.MAP_SHAPE, actor.dmap] if actor.uses_map else None,
        in_names=in_names, out_names=out_names, onnx_max_err=max_err,
        iteration=int(checkpoint["iteration"]), env=env, perception=cfg.get("perception", {}),
    )
    (out / "policy.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return max_err


def export_bundle(checkpoint_path, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".export-", dir=out.parent) as temp_dir:
        staged = Path(temp_dir) / "bundle"
        staged.mkdir()
        err = write_bundle(checkpoint_path, staged)
        if not out.exists():
            staged.rename(out)
        else:
            shutil.copytree(staged / "meshes", out / "meshes", dirs_exist_ok=True)
            for name in ("robot.xml", "policy.jit", "policy.onnx", "policy.json"):
                (staged / name).replace(out / name)
    return err


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    err = export_bundle(args.checkpoint, args.out)
    print(f"Exported {args.out} (ONNX max_abs_err={err:.3g})")


if __name__ == "__main__":
    main()
