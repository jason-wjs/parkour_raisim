# `parkour_raisim`

**Laptop-trainable Unitree G1 (23-DoF + Livox Mid-360) parkour locomotion in RaiSim, verified zero-shot in MuJoCo, with a decoupled UDP sim2sim / sim2real stack.**

<img src="docs/media/mujoco_sim2sim_grid.webp" width="100%" alt="Deployable ONNX Mid-360 student, zero-shot Tier 2 rollouts across 6 parkour terrains in MuJoCo">

*Zero-shot MuJoCo rollouts of the exported ONNX student (`Climb Up 25.8 cm`, `Stairs Up/Down 16.4 cm`, `Gaps 38.9 cm`, `Stepping Stones`, `Boxes`): 20-step proprioceptive history + 10 Hz Mid-360 neural elevation map, no privileged base velocity, strict 35 Nm ankle/waist limits, no AMP or motion capture. Trained end-to-end on one RTX 4070 Laptop GPU (8 GB).*

## Highlights

- **Single-laptop training**: C++20 RaiSim 2.18 backend (≈70k native transitions/s over 1,024 envs on 20 CPU threads; full recipe ≈14 h) + PyTorch bf16 / Muon / multi-head MoE critic / L-R symmetry. Teacher training peaks at 6.3 GiB VRAM, the 20k-ray Mid-360 student at 3.7 GiB.
- **Natural gait without motion data**: context-switched physics rewards give calm flat walking (2.53 Hz cadence, soft knee, +0.93 arm–leg anti-phase correlation, 1.12 BW peak GRF, 0 % torque saturation) and aggressive obstacle traversal in one policy.
- **Calibrated benchmark**: `S0–S4 × Tier 1–3` suite with automated Gait and 35 Nm Safety gates, dynamic control tests, and an importer for the official ETH RSL AME-2 teacher as an upper-bound reference.
- **Deployable perception loop**: deterministic 20k-ray Mid-360 neural map and an asynchronous 3-process UDP stack (`sim2sim.py` or C++ `g1_udp_bridge` ↔ `perception.py` ↔ `runtime.py`), 0.42 ms CPU ONNX inference, stale-map damping watchdog.

<img src="docs/media/neural_map_loop.webp" width="100%" alt="MuJoCo view with 20k-ray Mid-360 hits next to the live neural map vs ground-truth terrain on 16.4 cm stairs">

## Results

MuJoCo (MJ) / RaiSim (RS) success rates under strict 35 Nm limits. Full breakdowns and raw logs: [docs/benchmarks.md](docs/benchmarks.md), [docs/results/](docs/results/).

| Policy | MJ Tier 1 / 2 / 3 | RS Tier 1 / 2 / 3 | Gait Gate | 35 Nm Gate |
|---|---:|---:|:---:|:---:|
| `S0` official AME-2 64k teacher (reference) | 100 / 100 / 100 % | 100 / 98.6 / 97.1 % | ❌ | ✅ |
| `S1` privileged teacher (this repo) | 100 / 85.7 / 35.7 % | 100 / 88.6 / 42.9 % | ✅ | ✅ |
| `S3` exported ONNX student, 20k-ray Mid-360 | 98.8 / 68.6 / 21.4 % | 97.5 / 85.7 / 15.7 % | ✅ | ✅ |
| `S4` same student over 3-process UDP | 100 % Tier 1 (40/40) | — | RTT p50 1.99 ms | map age p50 72 ms |

Tier 1 = daily mobility (7–20 cm), Tier 2 = 16.4 cm stairs / 39 cm gaps / 26–30 cm ledges, Tier 3 = 18 cm stairs / 58–70 cm gaps / 39–50 cm ledges.

## Installation

Tested on Ubuntu with Python 3.11, CUDA 12.8, CMake ≥ 3.18, GCC with C++20 + OpenMP, and Eigen3.

```bash
# 1. Python environment (scripts/run.sh uses ./env/bin/python; override with PYTHON=...)
python3.11 -m venv env
env/bin/pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
env/bin/pip install -r requirements.txt

# 2. Third-party dependencies: RaiSim 2.18.1, Unitree G1 meshes, Mid-360 neural-map model and scan pattern
bash scripts/setup_deps.sh

# 3. RaiSim license (https://raisim.com): copy your key to ./activation.raisim

# 4. Build the RaiSim extension (writes loco/loco_native*.so)
cmake -S cpp -B build_v2 -DCMAKE_BUILD_TYPE=Release && cmake --build build_v2 -j"$(nproc)"
```

All Python entry points run through `scripts/run.sh`, which sets `LD_LIBRARY_PATH`, `PYTHONPATH` and single-threaded BLAS.

## Training

Teacher → student pipeline. The configs match the recorded configs of the released runs, and the resume points, teacher checkpoint averaging and exported student iteration follow the released recipe:

```bash
R="bash scripts/run.sh"
# Stage 1: privileged teacher (AME-2 gaze encoder, 1024 envs, 9 terrains, 35 Nm), then high-difficulty refinement
$R scripts/train.py --config configs/teacher.yaml --run teacher --iterations 4200
$R scripts/train.py --config configs/teacher_refine.yaml --run teacher_refine --resume runs/teacher/model_4200.pt
$R scripts/average_checkpoints.py --out runs/teacher_soup.pt \
    runs/teacher/model_4200.pt runs/teacher_refine/model_4600.pt --weights 0.85 0.15

# Stage 2: deployable Mid-360 student (PPO + imitation from the teacher, no base velocity), then refinement
$R scripts/train.py --config configs/student.yaml --run student --override algo.teacher_path=runs/teacher_soup.pt
$R scripts/train.py --config configs/student_refine.yaml --run student_refine --resume runs/student/model_600.pt \
    --override algo.teacher_path=runs/teacher_soup.pt   # the released student is runs/student_refine/model_800.pt
```

Each run writes `runs/<run>/{cfg.yaml, metrics.jsonl, model_<it>.pt, model_last.pt}`.

> [!NOTE]
> The released teacher's first 3,000 iterations were trained under earlier development reward settings before switching to `configs/teacher.yaml`, and GPU training is not bit-deterministic. The commands above are the supported recipe; expect results close to, but not identical with, the published numbers.

Options:
- **Baselines**: `configs/blind.yaml` (blind proprioceptive policy), `configs/baselines/teacher_delta.yaml` and `teacher_ame_dense.yaml` (alternative terrain encoders, compared in [docs/benchmarks.md](docs/benchmarks.md#1-laptop-throughput--memory)).
- **Faster teacher exploration**: add `--override env.curriculum_mode=sgs_terrain` to teacher runs (per-terrain Success-Guided Sampling, no extra cost; keep the default `ratchet` curriculum for students — see [the study](docs/benchmarks.md#6-curriculum-study-success-guided-sampling)).
- **Throughput check**: `$R scripts/throughput.py`.

## Export and evaluation

```bash
# ONNX + TorchScript + MuJoCo bundle (verifies ONNX vs PyTorch, max_abs_err < 1e-5)
$R scripts/export.py --checkpoint runs/student_refine/model_800.pt --out deployments/student_parkour

# Calibrated Tier 1-3 suite with Gait and 35 Nm Safety gates (RaiSim + MuJoCo)
$R scripts/benchmark.py --suite tiers --tier all --bundle deployments/student_parkour --device cuda
# 3-process UDP closed loop (S4) and dynamic control tests (turn, push recovery, emergency stop)
$R scripts/benchmark.py --suite s4_udp --tier tier1 --episodes 5 --bundle deployments/student_parkour --device cuda
$R scripts/benchmark.py --suite control --bundle deployments/student_parkour --device cuda
# 9-terrain L0-L3 evaluation in both engines
$R scripts/eval.py --bundle deployments/student_parkour --engine both --level 3 --episodes 10 --lidar --device cuda

# Optional S0 reference: import and verify the official AME-2 64k teacher (needs `pip install tensordict`)
$R scripts/import_ame2.py --upstream assets/ame2_minimal
```

`scripts/benchmark.py` and `scripts/eval.py` also accept `--checkpoint runs/<run>/model_<it>.pt` for teachers and unexported students.

## Sim2sim and robot deployment

```bash
# Interactive MuJoCo sim2sim, one process per terminal
$R deploy/sim2sim.py --bundle deployments/student_parkour --terrain stairs_up --level 8 --lidar
$R deploy/perception.py --bundle deployments/student_parkour --device cuda
$R deploy/runtime.py --bundle deployments/student_parkour

# Render the README demos
$R scripts/render_demo.py --bundle deployments/student_parkour --mode grid \
    --terrains climb_up:4,stairs_up:8,stairs_down:8,gaps:4,stones:5,boxes:5 --out docs/media/mujoco_sim2sim_grid.webp
$R scripts/render_demo.py --bundle deployments/student_parkour --mode nmap \
    --terrain stairs_up --level 8 --out docs/media/neural_map_loop.webp
```

Real G1: the same `runtime.py` talks to `deploy/bridge_g1` (C++ Unitree SDK2 DDS ↔ UDP bridge). Place `unitree_sdk2`, `yaml-cpp` and `zlib` under `deploy/bridge_g1/third_party/` (versions in [CMakeLists.txt](deploy/bridge_g1/CMakeLists.txt)), then:

```bash
bash deploy/sync_g1.sh --dry-run deployments/student_parkour   # onboard Orin NX: sync the ~39 MB payload
bash deploy/sync_g1.sh deployments/student_parkour
bash deploy/bridge_g1/build.sh && G1_NET=enp4s0 bash deploy/bridge_g1/run_bridge.sh   # or drive from a PC over Ethernet
```

> [!WARNING]
> Hardware deployment is not yet validated on a real robot. The bridge, runtime safety FSM and watchdogs are verified in sim2sim and loopback only, and a Livox Mid-360 → UDP point-cloud adapter for `perception.py` is still needed.

## Repository layout

| Path | Contents |
|---|---|
| `cpp/` | RaiSim C++20 / nanobind environment: robot spec, terrains, rewards, curriculum, Mid-360 ray casting |
| `loco/` | Simulator-free contract (`contract.py`), actor / critic / terrain encoders, PPO, PPO-IL, Muon, neural map |
| `configs/` | `base.yaml` defaults plus per-stage overrides and encoder baselines |
| `scripts/` | `train`, `average_checkpoints`, `export`, `benchmark`, `eval`, `throughput`, `render_demo`, `import_ame2`, `setup_deps.sh`, `run.sh` |
| `deploy/` | UDP runtime, perception, MuJoCo sim2sim, metrics, C++ G1 bridge, robot sync script |
| `assets/g1/` | `g1_sparse.urdf` (Unitree G1 23-DoF with inscribed sole boxes) and convex collision meshes; visual meshes come from `unitree_ros` |
| `docs/` | [benchmarks.md](docs/benchmarks.md), raw JSON results, README media |

## Acknowledgements and third-party components

- [leggedrobotics/ame2_minimal](https://github.com/leggedrobotics/ame2_minimal) (ETH Zurich RSL, GPL-3.0): AME-2 reward formulation, multi-head PPO, LSIO, gaze encoder, pretrained Mid-360 neural-map model and scan pattern. `loco/algo/muon.py` is from ETH Zurich / NVIDIA `rsl_rl` (BSD-3-Clause, header retained).
- [raisimTech/raisim2Lib](https://github.com/raisimTech/raisim2Lib): RaiSim physics (license key required).
- [unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros) (BSD-3-Clause): G1 robot description; `assets/g1/` is derived from it.
- [fratopa/Mid360_simulation_plugin](https://github.com/fratopa/Mid360_simulation_plugin): origin of the Mid-360 scan pattern.
- [Axellwppr/motion_tracking](https://github.com/Axellwppr/motion_tracking): inspiration for the decoupled UDP deployment architecture.
