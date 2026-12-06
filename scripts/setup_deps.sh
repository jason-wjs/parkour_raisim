#!/usr/bin/env bash
# Fetch the third-party dependencies that are not stored in git:
#   raisim2Lib/                 RaiSim v2.18.1 (raisimTech/raisim2Lib, prebuilt binaries via raisim_upgrade.sh)
#   assets/unitree_ros/         Unitree G1 meshes (unitreerobotics/unitree_ros, BSD-3-Clause) -> assets/g1/meshes
#   assets/ame2_minimal/        leggedrobotics/ame2_minimal (GPL-3.0): Mid-360 neural-map model, scan pattern,
#                               and the official AME-2 teacher used by scripts/import_ame2.py
#   assets/neural_map/          g1LivoxMapping_perframe.pt + mid360_raydirs.npy copied from ame2_minimal
# Usage: bash scripts/setup_deps.sh            (idempotent; existing checkouts are reused)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
RAISIM_VERSION=2.18.1

if [ ! -d raisim2Lib ]; then
  git clone --depth 1 --branch "v$RAISIM_VERSION" https://github.com/raisimTech/raisim2Lib.git raisim2Lib
fi
if [ ! -f raisim2Lib/raisim/lib/libraisim.so ]; then
  (cd raisim2Lib && ./raisim_upgrade.sh -y "$RAISIM_VERSION")  # downloads the prebuilt RaiSim binaries
fi

if [ ! -d assets/unitree_ros ]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/unitreerobotics/unitree_ros.git assets/unitree_ros
  git -C assets/unitree_ros sparse-checkout set robots/g1_description
fi
ln -sfn ../unitree_ros/robots/g1_description/meshes assets/g1/meshes

if [ ! -d assets/ame2_minimal ]; then
  git clone --depth 1 https://github.com/leggedrobotics/ame2_minimal.git assets/ame2_minimal
fi
mkdir -p assets/neural_map
cp assets/ame2_minimal/ame2/ame2/NN_models/g1LivoxMapping_perframe.pt \
   assets/ame2_minimal/ame2/ame2/sensors/mid360_raydirs.npy assets/neural_map/

[ -f activation.raisim ] || echo "NOTE: place your RaiSim license at $ROOT/activation.raisim (see raisim.com)."
echo "Dependencies ready."
