#!/usr/bin/env bash
# Sync the minimal deployment payload to the G1 onboard Orin NX.
#
#   deploy/sync_g1.sh [--dry-run] <exported_policy_dir>
#
# Syncs ONLY: deploy/ (preserving onboard builds and bridge third_party/), loco/contract.py, loco/perception/neural_map.py,
# assets/neural_map/ and the chosen policy bundle, preserving repo-relative paths so
# `python deploy/runtime.py --bundle <bundle>` works unchanged on the robot.
# The 23-DoF URDF has waist yaw, roll and pitch and fixed wrists.
# PyTorch is optional and is needed only by perception.py for neural-map policies.
# Env: G1_HOST (default unitree@192.168.123.164), G1_DIR (default ~/parkour_g1_deploy).
# --dry-run lists the exact transfer locally (no network) and prints the remote command.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
G1_HOST="${G1_HOST:-unitree@192.168.123.164}"
G1_DIR="${G1_DIR:-parkour_g1_deploy}"

DRY=0
BUNDLE=""
for arg in "$@"; do
  case "$arg" in
    --dry-run|-n) DRY=1 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) BUNDLE="$arg" ;;
  esac
done
[[ -n "$BUNDLE" ]] || { echo "usage: $0 [--dry-run] <exported_policy_dir>" >&2; exit 2; }

cd "$ROOT"
BUNDLE="$(realpath --relative-to="$ROOT" "$BUNDLE")"
[[ "$BUNDLE" != ..* ]] || { echo "policy bundle must live inside $ROOT" >&2; exit 2; }
[[ -f "$BUNDLE/policy.onnx" && -f "$BUNDLE/policy.json" ]] || { echo "$BUNDLE lacks policy.onnx/policy.json (run scripts/export.py)" >&2; exit 2; }

PATHS=(./deploy ./loco/contract.py ./loco/perception/neural_map.py ./assets/neural_map "./$BUNDLE")
for p in "${PATHS[@]}"; do
  [[ -e "$p" ]] || { echo "missing: $p" >&2; exit 2; }
done
OPTS=(-azR --delete --exclude='deploy/bridge_g1/build/' --exclude='deploy/bridge_g1/third_party' --exclude build/ --exclude __pycache__/ --exclude '*.pyc' --exclude '*.npz')

if (( DRY )); then
  TMP="$(mktemp -d)"
  trap 'rm -rf "$TMP"' EXIT
  echo "[sync_g1] dry run: files that would be sent to ${G1_HOST}:${G1_DIR}/"
  rsync "${OPTS[@]}" -n --out-format='  %n' "${PATHS[@]}" "$TMP/" | grep -v '/$'
  echo "[sync_g1] total size: $(du -shc "${PATHS[@]}" --exclude build --exclude __pycache__ | tail -1 | cut -f1)"
  echo "[sync_g1] remote command: rsync ${OPTS[*]} ${PATHS[*]} ${G1_HOST}:${G1_DIR}/"
  exit 0
fi

ssh "$G1_HOST" "mkdir -p '$G1_DIR'"
rsync "${OPTS[@]}" --info=stats1 "${PATHS[@]}" "${G1_HOST}:${G1_DIR}/"
echo "[sync_g1] done. On the robot:"
echo "  cd ~/${G1_DIR} && pip install -e deploy   # once: numpy pyyaml onnxruntime"
echo "  pip install -e 'deploy[perception]'                     # optional: PyTorch for neural-map policies"
echo "  G1_NET=eth0 bash deploy/bridge_g1/run_bridge.sh          # terminal 1 (after deploy/bridge_g1/build.sh)"
echo "  python3 deploy/runtime.py --bundle ${BUNDLE} --cores 4,5,6,7  # terminal 2"
