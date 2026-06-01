#!/usr/bin/env bash
# build.sh — Install ns-3 dependencies and build sar_lte_daemon on this node.
#
# Safe to run multiple times (idempotent).
# Must be run as root (for apt) or with sudo rights.
#
# Usage:
#   sudo bash /home/odero/PPO_3_LTE/ns3/build.sh
#   # or from the ns3/ directory:
#   sudo bash build.sh
#
# After success, the binary is at:
#   /usr/local/bin/sar_lte_daemon          (system-wide)
#   /home/odero/PPO_3_LTE/ns3/build/sar_lte_daemon  (local copy)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_PREFIX="[ns3-build]"

echo "$LOG_PREFIX Starting on $(hostname) at $(date)"

# ── 1. Install build dependencies ────────────────────────────────────────────
echo "$LOG_PREFIX Installing apt packages …"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq \
    libns3-dev \
    nlohmann-json3-dev \
    libgsl-dev \
    libxml2-dev \
    libsqlite3-dev \
    g++ \
    make \
    2>&1 | grep -v "^Ign\|^Hit\|^Get\|^Reading\|^Building\|^Processing" || true

echo "$LOG_PREFIX Dependencies installed."

# ── 2. Build ──────────────────────────────────────────────────────────────────
cd "$SCRIPT_DIR"
echo "$LOG_PREFIX Building in $SCRIPT_DIR …"
make clean
make -j"$(nproc)"

# ── 3. Install system-wide ────────────────────────────────────────────────────
make install
echo "$LOG_PREFIX Build and install complete."

# ── 4. Quick sanity check ─────────────────────────────────────────────────────
echo "$LOG_PREFIX Smoke test …"
timeout 3 /usr/local/bin/sar_lte_daemon --PrintHelp 2>&1 | head -5 || true
echo "$LOG_PREFIX Done on $(hostname)"
