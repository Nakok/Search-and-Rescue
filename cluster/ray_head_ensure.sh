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
VENV="/home/odero/PPO_DEPLOY/.venv"

probe_head() {
    timeout 2 bash -c "cat < /dev/null > /dev/tcp/${HEAD_IP}/${HEAD_PORT}" 2>/dev/null
}

# TCP accepting connections is NOT the same as the GCS being ready to serve
# a real client ray.init() -- confirmed 2026-07-04: a caller chaining this
# script straight into its own ray.init()/another script's (e.g.
# join_cluster_nodes.sh's) within the same preflight run hit "Could not
# find any running Ray instance" immediately after this script printed
# "started successfully", because the TCP port was already accepting
# connections a moment before the GCS had finished initializing. Only used
# in the post-bootstrap wait loop below (not the fast "already up" check
# above it) -- that's the one path where a caller's very next action is
# guaranteed to be its own ray.init(), so it's the one place the extra
# python-startup cost of a real client-connect check is worth paying.
probe_gcs_ready() {
    "${VENV}/bin/python3" -c "
import ray
try:
    ray.init(address='auto', logging_level='ERROR', ignore_reinit_error=True)
    ray.shutdown()
except Exception:
    raise SystemExit(1)
" >/dev/null 2>&1
}

# systemd-tmpfiles (/usr/lib/tmpfiles.d/tmp.conf: "D /tmp ... 30d") deletes
# /tmp files untouched for 30 days -- including the long-running head's
# session_*/node_ip_address.json and ports_by_node.json, written once at
# `ray start`. The head keeps serving workers, but every new driver on this
# node then dies in ray.init(address="auto") ("Can't find a
# node_ip_address.json file ... for 60 seconds") and train_sar silently
# falls back to a local single-node pool. Found 2026-10-28 on a head up
# since 2026-07-04. Restore both from the running raylet's own command line
# (the values the head was started with) and touch them so the sweep keeps
# its hands off for another 30 days.
heal_head_session() {
    local cmd session ip
    cmd="$(pgrep -a -f 'raylet/raylet .*--head' | head -n 1 || true)"
    [[ -z "$cmd" ]] && return 0
    session="$(grep -oP -- '--session_dir=\K\S+' <<<"$cmd" || true)"
    ip="$(grep -oP -- '--node_ip_address=\K\S+' <<<"$cmd" || true)"
    [[ -z "$session" || ! -d "$session" ]] && return 0
    if [[ ! -f "$session/node_ip_address.json" ]]; then
        printf '{"node_ip_address": "%s"}\n' "$ip" > "$session/node_ip_address.json"
        echo "[head] restored $session/node_ip_address.json (swept by tmpfiles)"
    fi
    if [[ ! -f "$session/ports_by_node.json" ]]; then
        local agent gcs
        agent="$(pgrep -a -f 'dashboard/agent.py' | head -n 1 || true)"
        gcs="$(grep -oP -- '--gcs-address=[^:]+:\K[0-9]+' <<<"$cmd" | head -n 1 || true)"
        printf '{"%s:%s/sockets/plasma_store": {"dashboard_agent_listen_port": %s, "metrics_agent_port": %s, "metrics_export_port": %s, "runtime_env_agent_port": %s, "gcs_server_port": %s}}\n' \
            "$ip" "$session" \
            "$(grep -oP -- '--listen-port=\K[0-9]+' <<<"$agent" || echo 0)" \
            "$(grep -oP -- '--metrics-agent-port=\K[0-9]+' <<<"$cmd" | head -n 1 || echo 0)" \
            "$(grep -oP -- '--metrics_export_port=\K[0-9]+' <<<"$cmd" | head -n 1 || echo 0)" \
            "$(grep -oP -- '--runtime_env_agent_port=\K[0-9]+' <<<"$cmd" | head -n 1 || echo 0)" \
            "${gcs:-$HEAD_PORT}" > "$session/ports_by_node.json"
        echo "[head] restored $session/ports_by_node.json (swept by tmpfiles)"
    fi
    touch "$session/node_ip_address.json" "$session/ports_by_node.json"
}

if probe_head; then
    heal_head_session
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

# Wait up to 20 s for the head to accept TCP connections AND actually serve
# a real ray.init() client -- see probe_gcs_ready()'s comment above for why
# both checks are needed, not just the TCP one.
for i in $(seq 1 20); do
    sleep 1
    if probe_head && probe_gcs_ready; then
        echo "[head] Ray head started successfully after ${i}s"
        exit 0
    fi
done

echo "[head] ERROR: Ray head did NOT come up within 20s. See /tmp/ray_head_start.log"
tail -40 /tmp/ray_head_start.log 2>/dev/null || true
exit 1
