#!/usr/bin/env bash
# ray_head_ensure.sh — verify or bring up the Ray head on spark0.
#
# Behaviour
# ---------
#   1. TCP-probe 192.168.1.20:6379 — if alive, return 0.
#   2. If dead: stop any half-running ray on spark0, then ray start --head.
#   3. Wait up to 20 s for the head to begin accepting connections.
#   4. Exit non-zero if the head is still unreachable after bootstrap.
#
# Safe to call from play.sh on every invocation.
set -euo pipefail

HEAD_IP="192.168.1.20"
HEAD_PORT="6379"
VENV="/home/odero/PPO_3_LTE/.venv"

probe_head() {
    timeout 2 bash -c "cat < /dev/null > /dev/tcp/${HEAD_IP}/${HEAD_PORT}" 2>/dev/null
}

if probe_head; then
    echo "[head] Ray head is up at ${HEAD_IP}:${HEAD_PORT}"
    exit 0
fi

echo "[head] WARNING: Ray head unreachable at ${HEAD_IP}:${HEAD_PORT} — bootstrapping..."

# Activate venv for ray binary access.
# shellcheck disable=SC1091
source "${VENV}/bin/activate"

# Stop any partial ray on this node, prune broken sessions, then start head.
ray stop --force >/dev/null 2>&1 || true
sleep 1
# Don't wipe ALL sessions — only those older than 1 hour with no live processes.
find /tmp/ray -mindepth 1 -maxdepth 1 -type d -name 'session_*' \
     -mmin +60 -exec rm -rf {} + 2>/dev/null || true

# Start head with enough resources for the local 8-core driver and dashboard.
nohup ray start --head \
    --node-ip-address="${HEAD_IP}" \
    --port="${HEAD_PORT}" \
    --num-cpus=8 \
    --disable-usage-stats \
    > /tmp/ray_head_start.log 2>&1 &
disown

# Wait up to 20 s for the head to accept TCP connections.
for i in $(seq 1 20); do
    sleep 1
    if probe_head; then
        echo "[head] Ray head started successfully after ${i}s"
        exit 0
    fi
done

echo "[head] ERROR: Ray head did NOT come up within 20s. See /tmp/ray_head_start.log"
tail -40 /tmp/ray_head_start.log 2>/dev/null || true
exit 1
