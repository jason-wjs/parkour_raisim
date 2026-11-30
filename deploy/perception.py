"""Fuse 10 Hz Mid-360 UDP frames and publish terrain maps for the policy runtime.

Both sources use deploy.transport datagrams on port 55005. Point clouds carry
gravity-aligned, yaw-local XYZ points, LiDAR and base poses (world x, y, z, yaw),
and the monotonic acquisition timestamp. Legacy elevation grids are also accepted.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deploy import transport as T  # noqa: E402
from loco import contract as C  # noqa: E402


def points_to_em(points, yaw=0.0):
    """Rasterize lidar-relative offsets, rotating world-aligned offsets by -yaw when supplied."""
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("expected an (N, 3) point cloud")
    points = points[np.isfinite(points).all(axis=1)]
    points = points[np.einsum("ij,ij->i", points, points, dtype=np.float64) >= 0.5 ** 2]
    x, y, z = points.T
    c, s = np.cos(yaw), np.sin(yaw)
    ix = np.floor((c * x + s * y - C.LIDAR_X_RANGE[0]) / C.LIDAR_RES + 0.5)
    iy = np.floor((-s * x + c * y - C.LIDAR_Y_RANGE[0]) / C.LIDAR_RES + 0.5)
    inside = (ix >= 0) & (ix < C.LIDAR_SHAPE[0]) & (iy >= 0) & (iy < C.LIDAR_SHAPE[1])
    em = np.full(C.LIDAR_SHAPE, C.LIDAR_HOLE, np.float32)
    np.maximum.at(em, (ix[inside].astype(np.intp), iy[inside].astype(np.intp)),
                  np.clip(z[inside], C.LIDAR_HOLE, 2.0))
    return em


class NeuralMap:
    """Single-environment adapter shared with headless MuJoCo."""

    def __init__(self, device="cpu", **kwargs):
        from loco.perception.neural_map import NeuralMapPipeline

        self.pipeline = NeuralMapPipeline(batch_size=1, device=device, **kwargs)

    def reset(self):
        self.pipeline.reset([True])

    def update(self, em, lidar_pose, base_pose=None):
        if base_pose is None:
            base_pose = lidar_pose
        self.pipeline.update_from_em(np.asarray(em, np.float32)[None],
                                     np.array(lidar_pose, np.float32)[None],
                                     np.array(base_pose, np.float32)[None])

    def query(self, base_pose):
        return self.pipeline.query_obs(np.array(base_pose, np.float32)[None])[0].cpu().numpy()


def read_frame(packet):
    data = packet.data
    lidar_pose, base_pose = (np.asarray(data[name], np.float32) for name in ("lidar_pose", "base_pose"))
    if any(pose.shape != (4,) or not np.isfinite(pose).all() for pose in (lidar_pose, base_pose)):
        raise ValueError("expected finite (x, y, z, yaw) poses")
    em = points_to_em(data["points"]) if "points" in data else np.asarray(data["em"], np.float32)
    if em.shape != C.LIDAR_SHAPE or not np.isfinite(em).all():
        raise ValueError(f"expected a finite {C.LIDAR_SHAPE} elevation grid")
    return em, lidar_pose, base_pose, int(data.get("timestamp_ns", packet.send_time_ns))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("sim", "livox_udp"), default="sim")
    parser.add_argument("--bundle", type=Path, help="policy bundle directory with perception settings")
    parser.add_argument("--deterministic-map", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--lidar-port", type=int, default=T.LIDAR_PORT)
    parser.add_argument("--map-host", default="127.0.0.1")
    parser.add_argument("--map-port", type=int, default=T.MAP_PORT)
    args = parser.parse_args(argv)

    if args.device == "cpu":
        import torch

        torch.set_num_threads(1)
    options = {}
    if args.bundle is not None:
        meta_path = next((args.bundle / name for name in ("policy_meta.json", "policy.json")
                          if (args.bundle / name).is_file()), None)
        if meta_path is None:
            parser.error(f"bundle {args.bundle} has no policy_meta.json or policy.json")
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            parser.error(f"failed to read {meta_path}: {exc}")
        if not isinstance(meta, dict):
            parser.error(f"{meta_path} must contain a JSON object")
        raw = meta.get("perception", {})
        if not isinstance(raw, dict):
            parser.error(f"{meta_path} perception entry must be a JSON object")
        options = dict(raw)
        options.pop("device", None)
        if "model_path" in options:
            options["model_path"] = str(ROOT / options["model_path"])
    if args.deterministic_map:
        options["deterministic_fuse"] = True
    mapper = NeuralMap(device=args.device, **options)
    sender = T.Sender(args.map_host, args.map_port)
    receiver = None
    try:
        receiver = T.Receiver("0.0.0.0", args.lidar_port, reassemble_lidar=True)
        print(f"[perception] {args.source} :{args.lidar_port} -> {args.map_host}:{args.map_port} "
              f"({args.device})", flush=True)
        seq, start, latency, invalid = None, time.monotonic(), [], 0
        while True:
            packet = receiver.wait_next(seq, timeout_s=max(0.0, start + 1.0 - time.monotonic()))
            if packet is not None:
                seq = packet.seq
                try:
                    em, lidar_pose, base_pose, stamp = read_frame(packet)
                    age = T.acquisition_age_ns(packet)
                    if not np.isfinite(age):
                        raise ValueError("invalid LiDAR acquisition timestamp")
                except (KeyError, ValueError, TypeError, OverflowError):
                    invalid += 1
                else:
                    mapper.update(em, lidar_pose, base_pose)
                    neural_map = mapper.query(base_pose)
                    sender.send(T.map_msg(neural_map, base_pose, stamp, clock_id=packet.data.get("clock_id"),
                                          acquisition_age_ns=int(T.acquisition_age_ns(packet))))
                    latency.append((T.now_ns() - packet.recv_time_ns) * 1e-6)
            now = time.monotonic()
            if now - start >= 1.0:
                delay = f"{np.mean(latency):.1f} ms" if latency else "-"
                print(f"[perception] {len(latency) / (now - start):.1f} Hz | latency {delay} | "
                      f"invalid packets {invalid + receiver.errors}", flush=True)
                start, latency = now, []
    except KeyboardInterrupt:
        pass
    finally:
        if receiver is not None:
            receiver.close()
        sender.close()


if __name__ == "__main__":
    main()
