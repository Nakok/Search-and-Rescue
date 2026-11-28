#!/usr/bin/env bash
# bootstrap_node.sh — provision a fresh cluster node with the PPO_DEPLOY
# source tree + a matching Python venv, at /home/odero/PPO_DEPLOY.
#
# Existing cluster nodes only know about the legacy /home/odero/PPO_3_LTE
# checkout; PPO_DEPLOY (this repo, post Godot-removal / PX4-Gazebo migration)
# needs to be provisioned fresh on every node before install_full_sim_stack.sh
# or join_cluster_nodes.sh can do anything useful there.
#
# Usage:
#   bash cluster/bootstrap_node.sh                # provision all 29 nodes
#
# Env vars: NODES, SSH_USER, SSH_PASS (same defaults as the other cluster
# scripts).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/nodes.sh"
NODES="${NODES:-$ALL_NODES}"
SSH_USER="${SSH_USER:-odero}"
SSH_PASS="${SSH_PASS:-stephen}"
LOCAL_IP="192.168.1.20"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LOG_PREFIX="[bootstrap-node]"

echo "$LOG_PREFIX Provisioning PPO_DEPLOY on $(echo $NODES | wc -w) nodes..."

bootstrap_one() {
    local node="$1"
    local log="/tmp/bootstrap_${node}.log"
    {
        if [[ "$node" == "$LOCAL_IP" ]]; then
            echo "=== $node: local, already provisioned ==="
        else
            echo "=== $node: rsync source tree ==="
            # NOTE: do NOT add a bare --exclude='models' here -- that pattern
            # matches ANY directory named "models" anywhere in the tree,
            # which would silently exclude gazebo/models/ (the real vehicle
            # model asset, not a build artifact) exactly the way a stale
            # .gitignore entry did for months undetected (see the
            # 2026-07-03 forensic finding in cluster/sync_repo.sh's header).
            rsync -az --delete \
                -e "sshpass -p '$SSH_PASS' ssh -o StrictHostKeyChecking=no -o ConnectTimeout=15" \
                --exclude='.venv' --exclude='.git' --exclude='__pycache__' \
                --exclude='logs' --exclude='ray_results' \
                --exclude='ns3/build' \
                --exclude='detector/dataset/hituav' --exclude='detector/dataset/yolo' \
                --exclude='detector/dataset/visdrone' --exclude='detector/dataset/markers' \
                --exclude='detector/dataset/field' --exclude='detector/runs' --exclude='deploy/bundles' \
                "$REPO_ROOT/" "${SSH_USER}@${node}:/home/odero/PPO_DEPLOY/" 2>&1

            echo "=== $node: create venv + install requirements ==="
            sshpass -p "$SSH_PASS" ssh \
                -o StrictHostKeyChecking=no -o ConnectTimeout=15 -o ServerAliveInterval=30 \
                "${SSH_USER}@${node}" \
                "cd /home/odero/PPO_DEPLOY && \
                 python3 -m venv .venv 2>/tmp/venv_err.log || \
                   (echo '$SSH_PASS' | sudo -S apt-get install -y -qq python3-venv python3.12-venv \
                     >/dev/null 2>&1; python3 -m venv .venv) && \
                 .venv/bin/pip install --quiet --upgrade pip && \
                 .venv/bin/pip install --quiet -r requirements.txt \
                     --extra-index-url https://download.pytorch.org/whl/cpu && \
                 SITE_DIR=\$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])') && \
                 echo /usr/lib/python3/dist-packages > \"\$SITE_DIR/_gz_system_bridge.pth\" && \
                 sha256sum requirements.txt | awk '{print \$1}' > .venv/.requirements_sha256 && \
                 echo VENV_OK" 2>&1
        fi
    } > "$log" 2>&1
    local rc=$?
    if [[ $rc -eq 0 ]]; then
        echo "$LOG_PREFIX OK: $node"
    else
        echo "$LOG_PREFIX FAILED: $node (see $log)"
        tail -10 "$log" >&2
    fi
    return $rc
}

declare -A pids
for node in $NODES; do
    bootstrap_one "$node" &
    pids["$node"]=$!
done

failed=0
for node in $NODES; do
    if ! wait "${pids[$node]}"; then
        failed=$((failed + 1))
    fi
done

echo "$LOG_PREFIX Done: $((${#pids[@]} - failed))/${#pids[@]} nodes provisioned OK."
[[ $failed -eq 0 ]]
