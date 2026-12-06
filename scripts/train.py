#!/usr/bin/env python
"""Unified training CLI (PPO / PPO-IL dispatched by ``algo.name``).

    scripts/run.sh scripts/train.py --config configs/blind.yaml --run blind
    scripts/run.sh scripts/train.py --config configs/teacher.yaml --override env.num_envs=512 algo.lr=5e-4
    scripts/run.sh scripts/train.py --config configs/student.yaml --run student --override algo.teacher_path=runs/teacher/model_last.pt

Writes runs/<run>/{cfg.yaml, metrics.jsonl, model_<it>.pt, model_last.pt}.
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from loco import contract as C  # noqa: E402
from loco.algo import PPOIL, MultiHeadPPO, ObservationNoise  # noqa: E402
from loco.env import NativeVecEnv  # noqa: E402
from loco.models import LocoActor, MultiHeadCritic  # noqa: E402


def build(cfg: dict, device: str):
    """-> (env, algo, noise)."""
    noise_cfg = dict(cfg.get("noise", {}))
    noise = ObservationNoise(device=device, **noise_cfg)
    env = NativeVecEnv(cfg, device, noise)
    actor = LocoActor.from_config(cfg["actor"])
    cc = cfg.get("critic", {})
    critic = MultiHeadCritic(C.CRITIC_DIM, C.NUM_REWARDS, cc.get("hidden_dim", 512), cc.get("num_experts", 4))
    algo_cfg = {k: v for k, v in cfg["algo"].items() if k != "name"}
    if cfg["algo"].get("name", "ppo") == "ppo_il":
        path = algo_cfg.get("teacher_path")
        if not path:
            raise ValueError("ppo_il needs algo.teacher_path")
        algo_cfg["teacher_path"] = os.path.join(ROOT, path)
        algo_cfg.setdefault("student_q0", env.q0.tolist())
        algo_cfg.setdefault("student_action_scale", env.action_scale)
        algo = PPOIL(actor, critic, env.num_envs, algo_cfg, device)
    else:
        algo = MultiHeadPPO(actor, critic, env.num_envs, algo_cfg, device)
    return env, algo, noise


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default=None, help="run name under runs/ (default: <config>_<timestamp>)")
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--resume", nargs="?", const="last", default=None,
                    help="resume runs/<run>/model_last.pt, or a given checkpoint path")
    ap.add_argument("--override", nargs="*", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)

    cfg = C.load_config(args.config, args.override)
    if args.iterations is not None:
        cfg["train"]["iterations"] = args.iterations
    device = cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu"
    seed = int(cfg.get("seed", 1))
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    run = args.run or f"{os.path.splitext(os.path.basename(args.config))[0]}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = os.path.join(ROOT, "runs", run)
    os.makedirs(run_dir, exist_ok=True)

    env, algo, noise = build(cfg, device)
    start = 0
    if args.resume:
        path = os.path.join(run_dir, "model_last.pt") if args.resume == "last" else args.resume
        ckpt = torch.load(path, map_location=device, weights_only=False)
        algo.load_state_dict(ckpt)
        start = int(ckpt["iteration"])
        env.global_step = int(ckpt.get("global_step", start * algo.cfg["num_steps"]))
        print(f"[train] resumed {path} at iteration {start} (global_step={env.global_step})")
    with open(os.path.join(run_dir, "cfg.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    n, steps = env.num_envs, algo.cfg["num_steps"]
    iters, save_every = int(cfg["train"]["iterations"]), int(cfg["train"].get("save_interval", 500))
    ramp = float(cfg.get("noise", {}).get("map_z_ramp_iters", 0))
    mi = {k: i for i, k in enumerate(C.METRIC_NAMES)}
    obs = env.reset(seed)
    ep_ret = torch.zeros(n, device=device)
    ep_len = torch.zeros(n, device=device)
    log = open(os.path.join(run_dir, "metrics.jsonl"), "a")

    def save(it, name):
        torch.save({**algo.state_dict(), "iteration": it, "global_step": env.global_step, "cfg": cfg},
                   os.path.join(run_dir, name))

    for it in range(start, start + iters):
        noise.map_level = min(1.0, it / ramp) if ramp > 0 else 1.0
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        rew_sum = torch.zeros(C.NUM_REWARDS, device=device)
        acc = torch.zeros(8, device=device)  # ended, success, fall, ret, len, speed, level, goal_dist
        for _ in range(steps):
            actions = algo.act(obs)
            obs, rew, done, trunc, metrics = env.step(actions)
            algo.process_env_step(rew, done, trunc)
            ended = (done | trunc).float()
            ep_ret += rew.sum(-1)
            ep_len += 1
            rew_sum += rew.sum(0)
            acc += torch.stack([ended.sum(), (metrics[:, mi["success"]] * ended).sum(), (done & ~trunc).float().sum(),
                                (ep_ret * ended).sum(), (ep_len * ended).sum(), metrics[:, mi["speed_xy"]].mean(),
                                metrics[:, mi["level"]].mean(), metrics[:, mi["dist_to_goal"]].mean()])
            ep_ret *= 1.0 - ended
            ep_len *= 1.0 - ended
        algo.compute_returns(obs)
        t1 = time.perf_counter()
        losses = algo.update()
        t2 = time.perf_counter()

        a = acc.tolist()
        k = max(a[0], 1.0)
        row = dict(iteration=it + 1, env_steps=(it + 1) * steps * n, fps=steps * n / (t2 - t0),
                   collect_s=t1 - t0, learn_s=t2 - t1, episodes=int(a[0]),
                   episode_return=a[3] / k, episode_len=a[4] / k, success_rate=a[1] / k, fall_rate=a[2] / k,
                   speed=a[5] / steps, terrain_level=a[6] / steps, goal_dist=a[7] / steps,
                   map_noise_level=noise.map_level,
                   vram_peak_gb=torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0,
                   **{f"loss/{key}": v for key, v in losses.items()},
                   **{f"reward/{name}": v for name, v in zip(C.REWARD_NAMES, (rew_sum / (steps * n)).tolist())})
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(f"[{row['iteration']:5d}] ret {row['episode_return']:8.2f} len {row['episode_len']:6.1f} "
              f"succ {row['success_rate']:.2f} lvl {row['terrain_level']:.2f} v {row['speed']:.2f} | "
              f"V {losses['value']:.3f} std {losses['action_std']:.3f} lr {losses['lr']:.1e} | "
              f"{row['fps']:.0f} sps ({row['collect_s']:.2f}+{row['learn_s']:.2f}s) {row['vram_peak_gb']:.2f} GB",
              flush=True)
        if (it + 1) % save_every == 0:
            save(it + 1, f"model_{it + 1}.pt")
            sgs = env.batch.sgs_summary()
            if sgs.get("enabled"):
                kp = " ".join(f"{name}:{p * 100:.1f}%(F{f})"
                              for name, p, f in zip(C.TERRAINS, sgs["kind_prob"], sgs["frontiers"]))
                print(f"  [sgs] {kp}", flush=True)
                with open(os.path.join(run_dir, f"sgs_{it + 1}.json"), "w") as sf:
                    json.dump(sgs, sf, indent=2)
        save(it + 1, "model_last.pt") if (it + 1) % 10 == 0 or it + 1 == start + iters else None
    log.close()
    print(f"[train] done: {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
