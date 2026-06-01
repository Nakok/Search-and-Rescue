#!/usr/bin/env bash
# Launch the PPO-SAR trainer on a beefy worker node (10-core) instead of the
# 1-core head. Under the old RLlib API stack the PPO learner runs inline in
# the driver process, and is the #1 bottleneck when the driver is on a small
# host (spark0 = 1 physical CPU).
#
# Usage:
#   scripts/launch_on_worker.sh [WORKER_HOST] [-- extra train args]
# Example:
#   scripts/launch_on_worker.sh 192.168.1.37 -- --timesteps 3000000 --num-workers 48
#
# Requires: password-less SSH from head -> worker, shared NFS workspace.
set -euo pipefail

WORKER="${1:-192.168.1.37}"
shift || true
if [[ "${1:-}" == "--" ]]; then
  shift
fi

REPO="$(cd "$(dirname "$0")/.." && pwd)"
RAY_HEAD_IP="$(hostname -I | awk '{print $1}')"

echo "[launch] worker=${WORKER} repo=${REPO} ray_head=${RAY_HEAD_IP}"
echo "[launch] extra args: $*"

# Use ssh -t so signals propagate; pipe via `tee` on the worker side.
ssh -tt -o StrictHostKeyChecking=no "odero@${WORKER}" bash -lc "'
  set -e
  cd ${REPO}
  source .venv/bin/activate
  export OMP_NUM_THREADS=1
  export MKL_ENABLE_INSTRUCTIONS=SSE4_2
  export MKL_CBWR=COMPATIBLE
  # Driver joins the existing Ray cluster as a client-side driver.
  # ray.init(address=\"auto\") inside the trainer will detect this machine is
  # already in the cluster and attach to the existing GCS.
  python3 -m PPO.sar.train_sar $* 2>&1 | tee /tmp/proxy_run.log
'"
