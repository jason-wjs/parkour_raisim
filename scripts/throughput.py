#!/usr/bin/env python
"""Training throughput: native RaiSim batch stepping and 512-env rollout + PPO update per config.

    scripts/run.sh scripts/throughput.py --out docs/results/perf_throughput.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from loco import contract as C  # noqa: E402
from loco.env import NativeVecEnv  # noqa: E402
from scripts.train import build  # noqa: E402

CONFIGS = ("blind", "baselines/teacher_ame_dense", "teacher", "baselines/teacher_delta")


def native_benchmark(num_envs, num_threads, warmup, steps):
    cfg = C.load_config(str(ROOT / "configs/base.yaml"))
    cfg["env"].update(num_envs=num_envs, num_threads=num_threads, enable_lidar=False)
    env = NativeVecEnv(cfg, "cpu")
    env.reset(cfg["seed"])
    buffers = (env.act, env.rew, env.done, env.trunc, env.prop, env.lin_vel,
               env.cmd, env.critic, env.tmap, env.metrics)
    step = env.batch.step
    for i in range(warmup):
        step(*buffers, i)
    start = time.perf_counter()
    for i in range(warmup, warmup + steps):
        step(*buffers, i)
    elapsed = time.perf_counter() - start
    rate = num_envs * steps / elapsed
    return dict(num_envs=num_envs, num_threads=num_threads, transitions_per_s=rate,
                physics_steps_per_s=rate * cfg["env"]["decimation"])


def ppo_benchmark(name, device, iterations):
    cfg = C.load_config(str(ROOT / "configs" / f"{name}.yaml"), ["env.num_envs=512"])
    torch.manual_seed(cfg["seed"])
    env, algo, _ = build(cfg, device)
    obs = env.reset(cfg["seed"])
    steps = algo.cfg["num_steps"]
    cuda = device == "cuda"
    if cuda:
        torch.cuda.synchronize()
    collect_s, learn_s, peak_vram = 0.0, 0.0, 0
    for iteration in range(iterations + 1):
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(steps):
            obs, reward, done, truncated, _ = env.step(algo.act(obs))
            algo.process_env_step(reward, done, truncated)
        algo.compute_returns(obs)
        if cuda:
            torch.cuda.synchronize()
        collected = time.perf_counter()
        algo.update()
        if cuda:
            torch.cuda.synchronize()
        learned = time.perf_counter()
        if iteration:  # the first full update warms up both paths
            collect_s += collected - start
            learn_s += learned - collected
            if cuda:
                peak_vram = max(peak_vram, torch.cuda.max_memory_allocated())

    return dict(config=f"{name}.yaml", num_envs=env.num_envs, num_threads=cfg["env"]["num_threads"],
                num_mini_batches=algo.cfg["num_mini_batches"],
                transitions_per_s=env.num_envs * steps * iterations / (collect_s + learn_s),
                collect_s=collect_s / iterations, learn_s=learn_s / iterations, peak_vram_gb=peak_vram / 2**30)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physics-steps", type=int, default=100)
    parser.add_argument("--physics-warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=3, help="measured PPO updates after one warmup update")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.physics_steps < 1 or args.iterations < 1 or args.physics_warmup < 0:
        parser.error("step and iteration counts must be positive and warmup must be nonnegative")
    torch.set_num_threads(1 if args.device == "cuda" else min(20, torch.get_num_threads()))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print("RaiSim native step (includes rewards and observations)")
    print("| Envs | Threads | Transitions/s | Physics steps/s |\n|---:|---:|---:|---:|")
    physics = []
    for n in (256, 512, 1024):
        for t in (8, 16, 20):
            row = native_benchmark(n, t, args.physics_warmup, args.physics_steps)
            physics.append(row)
            print(f"| {n} | {t} | {row['transitions_per_s']:.0f} | {row['physics_steps_per_s']:.0f} |", flush=True)

    print(f"\nRollout + PPO ({args.device}, 512 envs)")
    print("| Config | Transitions/s | Collect (s) | Learn (s) | Peak VRAM (GiB) |\n|---|---:|---:|---:|---:|")
    ppo = []
    for name in CONFIGS:
        row = ppo_benchmark(name, args.device, args.iterations)
        ppo.append(row)
        print(f"| {row['config']} | {row['transitions_per_s']:.0f} | {row['collect_s']:.3f} | "
              f"{row['learn_s']:.3f} | {row['peak_vram_gb']:.3f} |", flush=True)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report = dict(device=args.device, physics_measurement="native batch step, including rewards and observations",
                      physics=physics, ppo=ppo)
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
