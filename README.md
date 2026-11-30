# `parkour_raisim`

**Laptop-trainable Unitree G1 (23-DoF + Livox Mid-360) parkour locomotion in RaiSim `v2.18.1`, verified zero-shot in MuJoCo, with a decoupled 2/3-process UDP sim2real stack.**

<img src="docs/media/mujoco_sim2sim_grid.webp" width="100%" alt="Deployable ONNX Mid-360 Student zero-shot Tier 2 rollouts across 6 calibrated parkour terrains in MuJoCo">

*Zero-shot MuJoCo **Tier 2** rollouts (`Climb Up L4 [25.8 cm]`, `Stairs Up L8 [16.4 cm]`, `Stairs Down L8 [16.4 cm]`, `Gaps L4 [38.9 cm]`, `Stepping Stones L5`, `Boxes L5`) of the exported ONNX student policy (20-step proprioceptive history + 10 Hz deterministic 20k-ray Mid-360 Neural Map, **no privileged `base_lin_vel`**, strict **35 Nm** ankle/waist hardware limits, **zero AMP / zero human motion capture**), trained end-to-end on a single RTX 4070 Laptop GPU (`8 GB` VRAM).*

---

## Key Capabilities

- **Single-Laptop Training (`3.7–6.3 GiB` VRAM)**: C++20 nanobind RaiSim `v2.18.1` backend (`50,175 trans/s` native across 1,024 envs via shared `ArticulatedSystemResource`) paired with PyTorch `bf16` + Muon + 8-expert Multi-Head MoE Critic + L/R symmetry. Full 20k-ray Mid-360 Student distillation runs at `~2,320 trans/s` in `3.72 GiB` VRAM.
- **Human-Like Gait & High-Obstacle Parkour (Zero AMP / Zero Mocap)**: Context-switched pure-physics rewards keep flat walking calm and biomechanical (**`2.53 Hz`** cadence, **`+3.60°`** soft-knee stance, **`+0.928`** anti-phase arm-leg correlation, **`1.12 BW`** peak GRF, **`0.0000%`** flat torque saturation) while unlocking forward torso lean and dynamic drive on `16.4–18.0 cm` national-standard stairs, `39 cm` gaps, and `26–30 cm` vertical ledges.
- **Calibrated `S0–S4 × Tier 1–3` Benchmark Suite**: Reproducible physical tiers (`scripts/benchmark.py`), automated **Tier 1 Gait Gate** & **`35 Nm` Safety Gate**, dynamic control tests (`turn_90`, `push_recovery`, `emergency_stop`), and lossless ETH RSL `AME-2 64k` reference importer (`scripts/import_ame2.py`).
- **Deterministic Mid-360 Neural Map & Decoupled UDP Sim2Real**: Hardware-accurate 20k-ray Mid-360 perception (`deterministic_fuse=True`, `overwrite_drop_m=0.15`, `floor_square_m=1.5`) running across an asynchronous 3-process UDP stack (`sim2sim.py` / C++ `g1_udp_bridge` ↔ `perception.py` ↔ `runtime.py`) with `0.42 ms` 1-thread CPU ONNX inference, `1.99 ms` median UDP RTT, and verified `300 ms` stale-map damping watchdog.

---

## Architecture & Mid-360 Neural Map Loop

The deployable student relies solely on onboard observations: 20-step proprioceptive history (`75 × 20`, no base linear velocity), goal command, and a 10 Hz deterministic `26 × 15 × 4` neural elevation map inferred from 20,000-ray Livox Mid-360 scans with body self-occlusion and 0.5 m minimum range filtering.

<img src="docs/media/neural_map_loop.webp" width="100%" alt="MuJoCo 3D view with 20k-ray Mid-360 LiDAR hits alongside live deterministic Neural Map vs Ground-Truth Terrain climbing Level-8 (16.4 cm) National-Standard Stairs">

```mermaid
flowchart LR
  subgraph Train ["Single-Laptop Training"]
    R["RaiSim v2.18.1 C++20<br/>512-1024 Envs (Shared Resource)"] --> P["PyTorch GPU (bf16 + Muon)<br/>Blind -> Teacher -> Mid-360 Student"]
  end
  P -->|"scripts/export.py"| O["ONNX Bundle (5.2 MB)<br/>CPU p50 = 0.42 ms"]
  subgraph Deploy ["Decoupled 2/3-Process UDP Stack (Sim2Sim & G1 Sim2Real)"]
    B["sim2sim.py (MuJoCo)<br/>or g1_udp_bridge (C++ DDS)"] <-->|"50 Hz State / Cmd UDP"| RT["deploy/runtime.py<br/>ONNX + Safety FSM"]
    B -->|"10 Hz Mid-360 Scan UDP"| PC["deploy/perception.py<br/>Neural Map (PyTorch)"]
    PC -->|"10 Hz 26x15x4 Map UDP"| RT
  end
  O --> RT
```

---

## Verified Benchmark Summary

Measured on **Intel Core i7-14700HX (20C/28T) + NVIDIA RTX 4070 Laptop GPU (8 GB VRAM)** under strict **35 Nm** ankle/waist hardware limits. Full per-terrain breakdowns, encoder comparisons, and raw JSON logs are in [docs/benchmarks.md](docs/benchmarks.md) and [`docs/results/`](docs/results/).

### Calibrated Physical Tiers (`S0–S4 × Tier 1–3`, Strict 35 Nm)

| Stage & Policy | MJ Tier 1 (`7–20 cm`) | MJ Tier 2 (`16.4 cm` Stairs / `39 cm` Gaps) | MJ Tier 3 (`18 cm` Stairs / `58–70 cm` Gaps) | RS Tier 1 / 2 / 3 | Gait Gate | 35 Nm Safety Gate |
|---|---:|---:|---:|---:|---|---|
| `S0` Official `AME-2 64k` Teacher (upper bound) | 100.0% | 100.0% | 100.0% | 100.0% / 98.6% / 97.1% | ❌ (`knee 19.5°`, `corr 0.07`) | ✅ Passed |
| **`S1` Dual-Mode Teacher (`configs/teacher.yaml`)** | **100.0%** | **85.7%** | **35.7%** | **100.0% / 88.6% / 42.9%** | **✅ Passed** | **✅ Passed** |
| **`S3` Exported ONNX Student (Sync 20k-ray)** | **98.8%** | **68.6%** | **21.4%** | **97.5% / 85.7% / 15.7%** | **✅ Passed** | **✅ Passed** |
| **`S4` Exported ONNX Student (3-Proc UDP)** | **100.0%** (`40/40`) | **55.0%** (4-terrain subset) | — | — | `RTT p50 = 1.99 ms` | `map_age p50 = 72 ms` |

### Additional Verified Metrics (Exported ONNX Student)

- **9-Terrain `L0 / L2 / L3` Dual-Engine (270 ep/engine)**: **94.1% RaiSim** (`98.9% / 92.2% / 91.1%`) · **93.0% MuJoCo** (`97.8% / 91.1% / 90.0%`; `gaps L3 = 80%/80%`, `climb_up L3 = 90%/100%`).
- **Flat Gait Biomechanics (MuJoCo `--lidar`)**: `cadence = 2.53 Hz`, `step_length = 0.348 m`, `stance_knee_min = +3.60°`, `arm_leg_corr = +0.928`, `peak_grf = 1.12 BW`, `torque_sat = 0.0000%`.
- **Dynamic Control & Runtime**: `turn_90 = 100%`, `push_recovery = 80%`, `emergency_stop = 20%` (`0.35 m` mean drift); 1T CPU ONNX **`p50 = 0.416 ms / p95 = 0.458 ms`** (`max_abs_err = 5.96e-07`); `300 ms` stale-map damping watchdog (`DampingCmd kp=0, kd=8.0`).

---

## Setup

### 1. External Dependencies & Assets (not committed to git)

Place the following local dependencies in the repository root:

```text
parkour_raisim/
├── env/                                       # Python 3.11 venv (PyTorch >= 2.10, MuJoCo >= 3.1, onnxruntime, pyyaml)
├── raisim2Lib/                                # raisimTech/raisim2Lib >= v2.18.1 (pinned in raisim-commit.txt)
├── license_probe/activation.raisim            # RaiSim license key
└── assets/
    ├── g1/                                    # 23-DoF G1 URDF (g1_sparse.urdf) + STL meshes
    └── neural_map/
        ├── g1LivoxMapping_perframe.pt         # Pretrained Mid-360 neural map model (from leggedrobotics/ame2_minimal)
        └── mid360_raydirs.npy                 # Livox Mid-360 scan pattern (from fratopa/Mid360_simulation_plugin)
```

### 2. Build the C++20 RaiSim Extension

```bash
# Requires CMake >= 3.18, g++ with C++20 + OpenMP, Eigen3, and raisim2Lib >= 2.18.1
cmake -S cpp -B build_v2 -DCMAKE_BUILD_TYPE=Release
cmake --build build_v2 -j"$(nproc)"
```

CMake automatically selects `./env/bin/python` (if present), enforces `raisim >= 2.18.0`, and links RaiSim's bundled `assimp 6.0` to avoid system Assimp ABI mismatches.

---

## Usage

All Python entry points run via `scripts/run.sh`, which configures `LD_LIBRARY_PATH` and single-thread BLAS/OpenMP defaults.

### 1. Throughput Benchmark

```bash
bash scripts/run.sh scripts/bench.py
```

### 2. Training Pipeline (Blind → Teacher → Mid-360 Student)

```bash
# Optional Stage 1: Blind LSIO natural gait (flat + mild rough)
bash scripts/run.sh scripts/train.py --config configs/blind.yaml --run blind

# Stage 2: Dual-Mode Context-Switched Parkour Teacher (1024 envs, 9 terrains, 35 Nm)
bash scripts/run.sh scripts/train.py --config configs/teacher.yaml --run teacher
# Stage 2b (optional): High-difficulty L4..L9 Teacher refinement
bash scripts/run.sh scripts/train.py --config configs/teacher_refine.yaml --run teacher_refine \
  --resume runs/teacher/model_last.pt

# Stage 3: Deployable 20k-ray Mid-360 Student (512 envs, deterministic fusion, no base_lin_vel)
bash scripts/run.sh scripts/train.py --config configs/student.yaml --run student \
  --override algo.teacher_path=runs/teacher_refine/model_last.pt
# Stage 3b (optional): High-difficulty L3..L8 Student IL + RL refinement
bash scripts/run.sh scripts/train.py --config configs/student_refine.yaml --run student_refine \
  --resume runs/student/model_last.pt \
  --override algo.teacher_path=runs/teacher_refine/model_last.pt
```

Alternative encoder baselines live in `configs/baselines/` (`teacher_delta.yaml`, `teacher_ame_dense.yaml`).

### 3. ONNX Export & Evaluation

```bash
# Export verified ONNX deployment bundle (checks PyTorch vs ONNX max_abs_err < 1e-5)
bash scripts/run.sh scripts/export.py --checkpoint runs/student_refine/model_last.pt --out deployments/student_parkour

# Calibrated Tier 1-3 benchmark + Gait & 35 Nm Safety Gates
bash scripts/run.sh scripts/benchmark.py --suite tiers --tier all --bundle deployments/student_parkour --device cuda

# Asynchronous 3-process UDP benchmark (S4) & Dynamic Control suite
bash scripts/run.sh scripts/benchmark.py --suite s4_udp --tier tier1 --episodes 5 --bundle deployments/student_parkour --device cuda
bash scripts/run.sh scripts/benchmark.py --suite control --bundle deployments/student_parkour --device cuda

# Legacy 9-terrain L0/L2/L3 paired RaiSim + MuJoCo evaluation
bash scripts/run.sh scripts/eval.py --bundle deployments/student_parkour --engine both --level 3 --episodes 10 --lidar --device cuda

# Optional: Import official ETH RSL AME-2 64k teacher as S0 reference upper bound
bash scripts/run.sh scripts/import_ame2.py --upstream /path/to/ame2_minimal
```

### 4. Interactive 3-Process Sim2Sim & Real Unitree G1 Deployment

```bash
# --- MuJoCo 3-process interactive sim2sim (run in 3 terminals) ---
bash scripts/run.sh deploy/sim2sim.py --bundle deployments/student_parkour --terrain stairs_up --level 8 --lidar
bash scripts/run.sh deploy/perception.py --bundle deployments/student_parkour --device cuda
bash scripts/run.sh deploy/runtime.py --bundle deployments/student_parkour

# --- Render MuJoCo WebP demos ---
bash scripts/run.sh scripts/render_demo.py --bundle deployments/student_parkour --mode grid \
  --terrains climb_up:4,stairs_up:8,stairs_down:8,gaps:4,stones:5,boxes:5 --out docs/media/mujoco_sim2sim_grid.webp
bash scripts/run.sh scripts/render_demo.py --bundle deployments/student_parkour --mode nmap \
  --terrain stairs_up --level 8 --out docs/media/neural_map_loop.webp

# --- Real Unitree G1 (onboard Orin NX sync, ~39 MB) ---
bash deploy/sync_g1.sh --dry-run deployments/student_parkour
bash deploy/sync_g1.sh deployments/student_parkour
# Or direct PC Ethernet control via C++ Unitree SDK2 bridge:
G1_NET=enp4s0 bash deploy/bridge_g1/run_bridge.sh
```

---

## Repository Layout

| Path | Description |
|---|---|
| `cpp/` | C++20 nanobind RaiSim `v2.18.1` backend (`RobotSpec.hpp`, `Terrain.hpp`, `Env.hpp`, `Bindings.cpp`) |
| `loco/` | Simulator-free contract (`contract.py`), proprio hubs, pluggable terrain encoders (`none`, `ame_dense`, `ame_gaze`, `delta`), `MultiHeadPPO` / `PPOIL`, Muon, and Mid-360 `neural_map.py` |
| `deploy/` | Decoupled UDP deployment stack (`bridge_g1` C++ Unitree SDK2 bridge, `sim2sim.py`, `perception.py`, `runtime.py`, `metrics.py`, `sync_g1.sh`) |
| `configs/` | Inherited YAML configs (`base.yaml`, `blind.yaml`, `teacher.yaml`, `teacher_refine.yaml`, `student.yaml`, `student_refine.yaml`, `baselines/`) |
| `scripts/` | `train.py`, `eval.py`, `benchmark.py`, `export.py`, `bench.py`, `import_ame2.py`, `render_demo.py`, `run.sh` |
| `docs/` | Technical benchmark reference ([`benchmarks.md`](docs/benchmarks.md)), canonical JSON logs (`results/`), and MuJoCo WebP demos (`media/`) |

---

## Acknowledgements

- [leggedrobotics/ame2_minimal](https://github.com/leggedrobotics/ame2_minimal) (ETH Zurich RSL) — AME-2 reward formulation, multi-headed PPO + Muon + LSIO, TAGA active gaze, and pretrained Livox Mid-360 neural mapping model.
- [raisimTech/raisim2Lib](https://github.com/raisimTech/raisim2Lib) — High-speed CPU rigid-body simulation and `v2.18.1` cross-world shared `ArticulatedSystemResource`.
- [fratopa/Mid360_simulation_plugin](https://github.com/fratopa/Mid360_simulation_plugin) — Livox Mid-360 scan pattern (`mid360_raydirs.npy`).
- [Axellwppr/motion_tracking](https://github.com/Axellwppr/motion_tracking) — Inspiration for the clean, decoupled UDP sim2sim / sim2real deployment architecture.
