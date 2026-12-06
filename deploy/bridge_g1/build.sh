#!/usr/bin/env bash
# Build g1_udp_bridge. THIRD_PARTY_DIR=<dir with unitree_sdk2,yaml-cpp,zlib> overrides ./third_party.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${G1_BRIDGE_BUILD_DIR:-${HERE}/build}"
EXTRA=()
[[ -n "${THIRD_PARTY_DIR:-}" ]] && EXTRA+=("-DTHIRD_PARTY_DIR=${THIRD_PARTY_DIR}")
cmake -S "${HERE}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}" "${EXTRA[@]}" "$@"
cmake --build "${BUILD_DIR}" --target g1_udp_bridge -j"$(nproc)"
