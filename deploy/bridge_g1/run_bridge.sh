#!/usr/bin/env bash
# Run the DDS<->UDP bridge on the G1.
#   onboard Orin NX:         G1_NET=eth0  bash deploy/bridge_g1/run_bridge.sh
#   PC over Ethernet cable:  G1_NET=enp3s0 bash deploy/bridge_g1/run_bridge.sh   (NIC on 192.168.123.x)
# Keys in this terminal: s=start, a=A (policy), x=stop. The physical remote works too.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="${G1_BRIDGE_BUILD_DIR:-${HERE}/build}/g1_udp_bridge"
CONFIG="${G1_BRIDGE_CONFIG:-${HERE}/../config/g1_bridge.yaml}"
NET="${G1_NET:-eth0}"
if [[ ! -x "${BIN}" ]]; then
  echo "Bridge binary not found: ${BIN}  ->  run: bash ${HERE}/build.sh" >&2
  exit 1
fi
if ! ip link show "${NET}" >/dev/null 2>&1; then
  echo "Network interface '${NET}' not found; set G1_NET=<nic> (see 'ip -br addr')" >&2
  exit 1
fi
exec "${BIN}" --net "${NET}" --config "${CONFIG}" "$@"
