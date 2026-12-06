# Benchmarks & Evaluation Reference

**Reference Hardware**: Intel Core i7-14700HX (20C / 28T), 31 GiB RAM, NVIDIA RTX 4070 Laptop GPU (8 GB VRAM).  
**Software Stack**: RaiSim `v2.18.1` (cross-world shared `ArticulatedSystemResource`, 200 Hz physics / 50 Hz policy), PyTorch 2.10+cu128 (`bf16` + Muon + 8-expert Multi-Head MoE Critic), MuJoCo 3.5.0 zero-shot sim2sim, ONNX Runtime CPU (`intra_op_num_threads=1`).  
**Robot & Sensor**: Unitree G1 23-DoF (`assets/g1/g1_sparse.urdf`, strict **35 Nm** ankle & waist roll/pitch hardware envelope with DC motor torque-speed limits) + Livox Mid-360 (`20,000` rays/scan @ 10 Hz, `assets/neural_map/g1LivoxMapping_perframe.pt`).

All raw evaluation logs backing the tables below live in [`docs/results/`](results/). They record the artifact paths used at measurement time: `deployments/student_parkour_v05` is the released student bundle (`S2–S4`, exported from `student_refine` iteration 800) and `runs/v05_teacher_soup/model_a15.pt` is the released teacher (`S1`); see the [README](../README.md#training) for the recipe that produces both.

---

## 1. Laptop Throughput & Memory

### Native RaiSim Stepping (`scripts/throughput.py`, includes rewards & observations)

From [`perf_throughput.json`](results/perf_throughput.json) (`base.yaml` terrain mix):

| Parallel Envs | 8 threads | 16 threads | 20 threads | Physics Steps/s (20 threads, 200 Hz) |
|---:|---:|---:|---:|---:|
| 256 | 39,914 | 48,549 | 52,616 | 210,465 |
| 512 | 44,955 | 53,775 | 63,799 | 255,197 |
| 1024 | 45,997 | 58,135 | **69,794** | 279,176 |

### End-to-End Training Throughput (`bf16` + Muon on RTX 4070 Laptop GPU)

| Config | Architecture | Envs | Throughput | Peak VRAM | Source |
|---|---|---:|---:|---:|---|
| `configs/blind.yaml` | blind 20-step proprioception (no map) | 512 | 9,822 trans/s | 0.90 GiB | `throughput.py` |
| `configs/baselines/teacher_delta.yaml` | 3-layer deformable terrain attention | 512 | 5,792 trans/s | 1.66 GiB | `throughput.py` |
| `configs/baselines/teacher_ame_dense.yaml` | full 26×15 32-head MHA (`mb=8`) | 512 | 2,814 trans/s | 2.55 GiB | `throughput.py` |
| `configs/teacher.yaml` | `AME2Gaze` (12×10 crop, 8-expert MoE + mirror) | 512 | 5,297 trans/s | 1.76 GiB | `throughput.py` |
| `configs/teacher.yaml` | same, full-scale training | 1024 | **~4,040 trans/s** (8.1 s/iter) | **6.26 GiB** | released run `metrics.jsonl` |
| `configs/student.yaml` | 20k-ray 10 Hz Mid-360 PPO-IL (`dmap=4`, no `lin_vel`) | 512 | **~2,280 trans/s** (7.2 s/iter) | **3.72 GiB** | released run `metrics.jsonl` |

The full released recipe (4,800 teacher + 1,650 student iterations) takes roughly 14 h of wall-clock time on this laptop.

### Why `AME2Gaze` Is the Default Terrain Encoder

Matched 2,500-iteration (30.72M steps, 512 envs, `seed=1`) encoder ablation across 7 terrains in zero-shot MuJoCo (measured during development with the reward settings of that time):

| Encoder | Throughput | Wall-Clock | Peak VRAM | MuJoCo 7-Terrain Survival | Foot Slip RMS | L/R Hip Asym |
|---|---:|---:|---:|---:|---:|---:|
| **`AME2Gaze` (12×10 STE crop)** | **~5,500 sps** | 87 min | 1.27 GiB | **84.3%** | 0.020 m/s | **1.44°** |
| `DeltaEncoder` (3L Deformable) | **~6,100 sps** | 77 min | **1.03 GiB** | 47.1% | 0.038 m/s | 2.98° |
| `AME2Dense` (Full 26×15 MHA) | 2,630 sps | 198 min | 1.92 GiB | 31.4% | **0.015 m/s** | 8.05° |

`AME2Gaze` pairs global dilated-CNN context (`64-d`) with a straight-through `12×10` attention crop (`3.25×` fewer tokens than full `26×15`), giving `2.1×` higher throughput and `34%` lower VRAM than `AME2Dense` while outperforming `DeltaEncoder` by `+37.2 pp` on discrete step edges.

---

## 2. Calibrated Physical Tiers & Acceptance Gates

`scripts/benchmark.py` evaluates policies across three physically calibrated difficulty tiers with deterministic far-landing goals beyond every obstacle zone, alongside two automated physical gates:

| Tier | Physical Scope | Cases (`terrain:level` — Physical Geometry) |
|---|---|---|
| **Tier 1** | Daily / Campus Mobility (8 cases) | `flat:0`, `rough:2` (±1.9 cm), `stairs_up:2` (7.1 cm), `stairs_down:2` (7.1 cm), `gaps:1` (20.2 cm), `boxes:2` (8.9 cm), `climb_up:2` (16.9 cm), `climb_down:2` (20.0 cm) |
| **Tier 2** | National-Standard Stairs & Parkour Core (7 cases) | `stairs_up:8` (**16.4 cm**), `stairs_down:8` (**16.4 cm**), `gaps:4` (**38.9 cm**), `climb_up:4` (**25.8 cm**), `climb_down:4` (**30.0 cm**), `stones:5` (51.7 cm pad / 10.4 cm gap), `boxes:5` (16.2 cm) |
| **Tier 3** | Extreme Hardware-Envelope Parkour (7 cases) | `stairs_up:9` (**18.0 cm**), `gaps:7` (57.6 cm), `gaps:9` (**70.0 cm**), `climb_up:7` (39.1 cm), `climb_up:9` (**48.0 cm**), `climb_down:8` (**50.0 cm**), `stones:8` (43.7 cm pad / 13.1 cm gap) |

### Automated Physical Gates (Evaluated on MuJoCo Tier 1)

| Gate | Thresholds (All Must Pass) | Deployable ONNX Student (`S3`) |
|---|---|---|
| **Tier 1 Gait Gate** | `tier1_success >= 98%`, `flat cadence <= 2.70 Hz`, `0° < stance_knee_min_deg <= 6.0°`, `arm_leg_corr > 0.90`, `flat peak_grf_bw < 1.25 BW` | **PASSED** (`98.8%`, `2.53 Hz`, `+3.60°`, `+0.928`, `1.12 BW`) |
| **35 Nm Safety Gate** | `flat torque_sat == 0.0%`, `tier1 mean torque_sat < 0.5%`, `tier1 landing_area_frac >= 0.90`, `tier1 max peak_grf_bw < 2.20 BW` | **PASSED** (`0.0000%`, `0.085%`, `0.947`, `1.68 BW`) |

---

## 3. Full `S0–S4 × Tier 1–3` Attribution Waterfall

The 5-stage waterfall isolates capability loss across training, perception, and asynchronous deployment:
- **`S0`**: Official ETH RSL `AME-2 64k` privileged teacher imported via `scripts/import_ame2.py` (`max_abs_err = 1.91e-6`), evaluated under both upstream `50 Nm` (`ame2_50nm`) and hardware-safe `35 Nm` (`g1_35nm`).
- **`S1`**: Single-laptop dual-mode privileged teacher (`configs/teacher.yaml` → `configs/teacher_refine.yaml`, `35 Nm`, zero AMP).
- **`S2`**: Distilled student (`configs/student.yaml` → `configs/student_refine.yaml`, no `base_lin_vel`) with ground-truth oracle elevation map (`--oracle-map`).
- **`S3`**: Exported ONNX student with synchronous 10 Hz deterministic 20k-ray Mid-360 Neural Map (`--lidar`).
- **`S4`**: Asynchronous 3-process UDP closed-loop (`sim2sim.py` ↔ `perception.py` ↔ `runtime.py`, 5 ep/case).

Sources: [`waterfall_s0_ame2_50nm.json`](results/waterfall_s0_ame2_50nm.json), [`waterfall_s0_ame2_35nm.json`](results/waterfall_s0_ame2_35nm.json), [`waterfall_s1_teacher.json`](results/waterfall_s1_teacher.json), [`waterfall_s2_student_oracle.json`](results/waterfall_s2_student_oracle.json), [`waterfall_s3_student_sync.json`](results/waterfall_s3_student_sync.json), [`waterfall_s4_udp_tier1.json`](results/waterfall_s4_udp_tier1.json), [`waterfall_s4_udp_tier2.json`](results/waterfall_s4_udp_tier2.json).

| Stage & Policy | Envelope | MJ Tier 1 | MJ Tier 2 | MJ Tier 3 | RS Tier 1 | RS Tier 2 | RS Tier 3 | Gait Gate | 35 Nm Gate | Flat Cadence / Knee / Corr / GRF |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `S0` Official `AME-2 64k` Teacher | `50 Nm` | 100.0% | 100.0% | 100.0% | 100.0% | 98.6% | 98.6% | ❌ Failed | N/A | `2.48 Hz` / `+19.53°` / `0.073` / `1.22 BW` |
| `S0` Official `AME-2 64k` Teacher | `35 Nm` | 100.0% | 100.0% | 100.0% | 100.0% | 98.6% | 97.1% | ❌ Failed | ✅ Passed | `2.48 Hz` / `+19.53°` / `0.073` / `1.22 BW` |
| **`S1` Dual-Mode Teacher** | **`35 Nm`** | **100.0%** | **85.7%** | **35.7%** | **100.0%** | **88.6%** | **42.9%** | **✅ Passed** | **✅ Passed** | **`2.53 Hz` / `+3.68°` / `0.921` / `1.06 BW`** |
| `S2` Student (Oracle Map) | `35 Nm` | 97.5% | 65.7% | 27.1% | 100.0% | 78.6% | 24.3% | ❌ (97.5% T1) | ✅ Passed | `2.53 Hz` / `+3.62°` / `0.928` / `1.13 BW` |
| **`S3` ONNX Student (20k-ray Sync)** | **`35 Nm`** | **98.8%** | **68.6%** | **21.4%** | **97.5%** | **85.7%** | **15.7%** | **✅ Passed** | **✅ Passed** | **`2.53 Hz` / `+3.60°` / `0.928` / `1.12 BW`** |
| **`S4` ONNX Student (3-Proc UDP)** | **`35 Nm`** | **100.0%** | **55.0%*** | — | — | — | — | `RTT p50 = 1.99 ms` | `map_age p50 = 72 ms` | `Δ4 (S4 - S3) = +1.2 pp` on Tier 1 |

*\*`S4` Tier 2 evaluates the 4-terrain hard subset (`stairs_up:8 = 60%`, `gaps:4 = 40%`, `climb_up:4 = 20%`, `stones:5 = 100%`, 5 ep/case).*

### Per-Case Tier 2 & Key Tier 3 Breakdown (`MuJoCo / RaiSim`, Strict 35 Nm)

| Case | Physical Geometry | `S0` `AME-2` (`35 Nm`) | `S1` Dual-Mode Teacher | `S2` Student (Oracle) | **`S3` ONNX Student (Mid-360)** |
|---|---|---:|---:|---:|---:|
| `stairs_up:8` (Tier 2) | **16.4 cm** stairs up | 100% / 100% | 100% / 100% | 80% / 100% | **70% / 80%** |
| `stairs_down:8` (Tier 2) | **16.4 cm** stairs down | 100% / 100% | 80% / 70% | 40% / 80% | **60% / 60%** |
| `gaps:4` (Tier 2) | **38.9 cm** double gap | 100% / 100% | 100% / 100% | 90% / 100% | **90% / 100%** |
| `climb_up:4` (Tier 2) | **25.8 cm** vertical step-up | 100% / 90% | 80% / 80% | 60% / 100% | **30% / 100%** |
| `climb_down:4` (Tier 2) | **30.0 cm** vertical drop | 100% / 100% | 100% / 100% | 100% / 100% | **100% / 100%** |
| `stones:5` (Tier 2) | 51.7 cm pads / 10.4 cm gaps | 100% / 100% | 40% / 70% | 20% / 30% | **50% / 80%** |
| `boxes:5` (Tier 2) | 16.2 cm random boxes | 100% / 100% | 100% / 100% | 70% / 40% | **80% / 80%** |
| `stairs_up:9` (Tier 3) | **18.0 cm** steep stairs | 100% / 90% | 80% / 80% | 40% / 60% | **40% / 40%** |
| `climb_down:8` (Tier 3) | **50.0 cm** deep drop | 100% / 100% | 90% / 100% | 100% / 80% | **90% / 30%** |
| `stones:8` (Tier 3) | 43.7 cm small stones | 100% / 100% | 20% / 40% | 20% / 0% | **20% / 30%** |

**Key Observations**:
1. **`35 Nm` hardware limits are not the capability ceiling**: `S0` official `AME-2 64k` retains `100% / 100% / 100%` MuJoCo (`100% / 98.6% / 97.1%` RaiSim) under `35 Nm` ankle/waist caps and passes the `35 Nm` Safety Gate, though it fails the Gait Gate (`+19.53°` deep crouch, `0.073` arm-leg correlation).
2. **Zero-AMP human gait + high-obstacle parkour in one policy**: Context-switched rewards (`obsFrac` ramping above `obs_scan_low = 0.13 m`) decouple calm flat walking (`2.53 Hz`, `+3.60°` soft knee, `+0.928` arm-leg correlation, `1.12 BW` GRF, `0.0000%` flat torque saturation) from obstacle traversal (`obs_waist_pitch_relax`, `obs_m2g_gain`, `obs_biomech_floor = 0.15`).
3. **Zero async UDP degradation on Tier 1 (`S4 = 100.0%`)**: Deterministic neural-map fusion (`deterministic_fuse=True`), nearest-cell inter-scan alignment (`deploy/runtime.py:align_map`), and pre-state LiDAR publishing keep `map_age p50 = 72.0 ms` (`p95 = 110.3 ms`) and `RTT p50 = 1.99 ms`.

---

## 4. 9-Terrain Standard Evaluation (`L0 / L2 / L3`)

270-episode dual-engine evaluation of the exported ONNX student (`--lidar`, 10 episodes/terrain, strict `35 Nm`), recorded in [`eval_student_l0.json`](results/eval_student_l0.json), [`eval_student_l2.json`](results/eval_student_l2.json), and [`eval_student_l3.json`](results/eval_student_l3.json).

| Terrain | L0 (`RS / MJ`) | L2 (`RS / MJ`) | L3 (`RS / MJ`) | L0 MJ Final Dist / Torque Sat |
|---|---:|---:|---:|---:|
| `flat` | 100% / 100% | 100% / 100% | 100% / 100% | 0.088 m / 0.0000% |
| `rough` | 100% / 100% | 100% / 100% | 100% / 100% | 0.114 m / 0.0000% |
| `stairs_up` | 100% / 100% | 90% / 90% | 100% / 100% | 0.175 m / 0.0012% |
| `stairs_down` | 100% / 100% | 100% / 90% | 90% / 80% | 0.138 m / 0.0000% |
| `gaps` | 100% / 90% | 90% / 80% | **80% / 80%** | 0.145 m / 0.0041% |
| `stones` | 90% / 90% | 70% / 70% | 70% / 60% | 0.258 m / 0.0110% |
| `boxes` | 100% / 100% | 90% / 100% | 90% / 90% | 0.112 m / 0.0000% |
| `climb_up` | 100% / 100% | 90% / 90% | **90% / 100%** | 0.131 m / 0.0094% |
| `climb_down` | 100% / 100% | 100% / 100% | 100% / 100% | 0.119 m / 0.0000% |
| **9-Terrain Mean** | **98.9% / 97.8%** | **92.2% / 91.1%** | **91.1% / 90.0%** | **0.142 m / 0.0029%** |

- **270-Episode Aggregate Mean (`L0–L3`)**: **94.1% RaiSim** / **93.0% MuJoCo**.
- **Flat L0 Gait Biomechanics (MuJoCo `--lidar`)**: `walk_speed = 0.88 m/s`, `cadence = 2.53 Hz`, `step_length = 0.348 m`, `stance_knee_min_deg = +3.60°`, `walk_base_z = 0.783 m`, `arm_swing = 22.6°`, `arm_leg_corr = +0.928`, `lr_stance_diff = 2.45%`, `wbam_rms = 1.21`, `impact_vz = 0.806 m/s`, `peak_grf = 1.12 BW`, `cot_pos = 0.346`, `torque_sat = 0.0000%`.

---

## 5. Dynamic Control & Deployment Safety

Measured on the exported ONNX student (`docs/results/control_student.json`):

| Check | Result |
|---|---|
| `turn_90` (90° in-motion heading reversal, 10 ep) | **100%** |
| `push_recovery` (±0.65 m/s double lateral impulse on `rough:2`, 10 ep) | **80%** |
| `emergency_stop` (mid-stride goal snap, 10 ep) | **20%** (`mean drift = 0.35 m`, stop latency `≤ 0.72 s`) |
| ONNX numerical parity vs PyTorch (`scripts/export.py`) | **`max_abs_err = 5.96e-07`** |
| CPU ONNX Runtime latency (1 thread) | **`p50 = 0.416 ms` / `p95 = 0.458 ms` / `p99 = 0.462 ms`** |
| 3-Process UDP RTT (`sim2sim ↔ perception ↔ runtime`) | **`p50 = 1.99 ms`**, `map_age p50 = 72.0 ms / p95 = 110.3 ms` |
| Stale-map watchdog (kill `perception.py` mid-walk) | Triggers at **`300 ms`** → `DampingCmd (kp=0, kd=8.0)`, `rc=3` |
| Orin NX bundle sync (`deploy/sync_g1.sh --dry-run`) | **`39 MB`** (preserves onboard `deploy/bridge_g1/build/`) |

---

## 6. Curriculum Study: Success-Guided Sampling

`cpp/Bindings.cpp` implements an optional cross-environment Success-Guided Sampling scheduler (`env.curriculum_mode: ratchet | sgs_terrain`, default `ratchet`) with a Beta-shaped frontier kernel $w(p) = (p + \epsilon)^{\kappa t}(1 - p + \epsilon)^{\kappa(1 - t)}$ (`sgs_target=0.40`, `sgs_kappa=4.0`, `sgs_eps=0.02`, `sgs_frontier_thresh=0.30`).

### Phase 1 — Controlled Teacher Ablation (1,200 Iters from Identical `model_3000.pt`, 1,024 Envs, `seed=1`)

| Curriculum Mode | Best Iter | MJ T1 / T2 / T3 | RS T1 / T2 / T3 | Gait / 35 Nm Gates | Key Finding |
|---|---:|---:|---:|---|---|
| **Baseline `ratchet` (default)** | `4200` | `100.0% / 85.7% / 25.7%` | `100.0% / 97.1% / 35.7%` | ✅ / ✅ | Highest Tier 2 (`stairs_up:8 = 100%/80%`, `climb_up:4 = 100%/100%`), `gaps:9 = 0%/0%` |
| Global `sgs` (`t=0.66`, development ablation; mode removed) | `3400` (`3600` regressed) | `98.8% / 67.1% / 18.6%` (`41.4%` @ 3600) | `100.0% / 55.7% / 20.0%` | ❌ / ❌ | Early breakout (`+11.4/+17.2 pp` @ 3400), then easy terrains siphoned `73.3%` of samples |
| Per-Terrain `sgs_terrain` (`t=0.66`) | `3400` | `100.0% / 78.6% / 27.1%` | `97.5% / 78.6% / 17.1%` | ❌ (`knee -1.2°`) / ✅ | **2.5× faster** to ~80% T2 / 27% T3 (400 vs 1,000 iters); `t=0.66` capped `lvl ≈ 2.7` |
| **Calibrated `sgs_terrain` (`t=0.40, F=0.30`)** | **`4000`** | **`100.0% / 77.1% / 42.9%`** | **`100.0% / 74.3% / 44.3%`** | **✅ / ✅** | **Tier 3 breakthrough (`+17.2 pp` MJ)**: **`gaps:9 (70 cm) = 80%/90%`**, **`gaps:7 = 100%/100%`** (@ 4200) |

### Phase 2 — Single-Stage 20k-Ray Mid-360 Student (`sgs_terrain`, 1,050 Iters, Same Teacher)

| Student Pipeline | MJ T1 / T2 / T3 | RS T1 / T2 / T3 | Gates | Control (`stop / turn / push`) | `S4` UDP Tier 1 |
|---|---:|---:|---|---|---|
| Two-stage `ratchet` (`student.yaml` + `student_refine.yaml`) | **98.8% / 68.6% / 21.4%** | **97.5% / 85.7% / 15.7%** | ✅ / ✅ | `20% / 100% / 80%` | `100.0%` (`40/40`) |
| Single-stage `sgs_terrain` (`model_1050.pt`, ONNX `5.22e-7`) | `98.8% / 58.6% / 4.3%` (`20.0%` T3 @ 600) | `100.0% / 61.4% / 14.3%` | **✅ / ✅** | **`30% / 100% / 80%`** | **`100.0%`** (`16/16`, `RTT 1.58 ms`) |

**Engineering Takeaway**: Use `curriculum_mode=sgs_terrain` (zero extra VRAM/TPS overhead) for **RL Teacher exploration** (2.5× faster Tier 2/3 ramp and extreme Tier 3 `gaps:7–9` mastery). Keep `curriculum_mode=ratchet` + `student_refine.yaml` for **DAgger/IL Student distillation**, where Teacher supervision remains dense even on failed high-level obstacles so frontier masking (`Frontier+1`) under-exposes `stairs_up:8` and `stones:5–8`.
