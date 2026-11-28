#!/usr/bin/env bash
# sync_repo.sh -- push this working tree to every cluster node (each node has its OWN copy of PPO_DEPLOY; nothing is NFS-shared).
#
# What paper 3 needs on a worker besides the code: data/ns3/ (the ns-3 link banks and calibration), simulation/ns3/build/p2_lte (the ns-3
# program, linked against the apt ns-3.41 every node has) and simulation/godot/.godot/ (the built Godot assembly). Run it after ANY change to
# code or data; ppo/ray_env_pool.py's code fingerprint makes a worker that missed a sync refuse to start.
#
# Excludes: .venv (per node), .git, __pycache__, logs. NOT excluded: simulation/ns3/build (the ns-3 program: a pattern "ns3/build" here once matched
# it at any depth, so workers never got the binary and the study silently ran on the head alone).
#
# Usage:
#   ./cluster/sync_repo.sh                              # every node in cluster/lib/nodes.sh
#   ./cluster/sync_repo.sh 192.168.1.40 192.168.1.41    # specific nodes

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/nodes.sh"

REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SSH_USER="${SSH_USER:-odero}"
SSH_PASS="${SSH_PASS:-stephen}"

if [[ $# -gt 0 ]]; then
    TARGETS=("$@")
else
    TARGETS=("${NODE_IPS[@]}")
fi

if ! command -v sshpass >/dev/null 2>&1; then
    echo "FATAL: sshpass is required (apt install sshpass)" >&2
    exit 1
fi

FAILED=()
OK=0
for ip in "${TARGETS[@]}"; do
    [[ "$ip" == "192.168.1.20" ]] && continue  # spark0 is the source, skip self
    if sshpass -p "$SSH_PASS" rsync -az \
        --exclude ".venv" --exclude ".git" --exclude "__pycache__" --exclude "logs" --exclude "data/v7/runs" \
        --exclude "detector/dataset/hituav" --exclude "detector/dataset/yolo" \
        --exclude "detector/dataset/visdrone" --exclude "detector/dataset/markers" \
        --exclude "detector/dataset/field" --exclude "detector/runs" --exclude "deploy/bundles" \
        --exclude "/dataset/markers" --exclude "/dataset/field" --exclude "/dataset/camera/frames" \
        -e "ssh -o StrictHostKeyChecking=no -o ConnectTimeout=8" \
        "$REPO_ROOT/" "$SSH_USER@$ip:$REPO_ROOT/" \
        > "/tmp/sync_repo_${ip}.log" 2>&1; then
        OK=$((OK + 1))
    else
        FAILED+=("$ip")
    fi
done

echo "sync_repo: ${OK} node(s) synced OK, ${#FAILED[@]} failed"
if [[ ${#FAILED[@]} -gt 0 ]]; then
    printf 'FAILED: %s\n' "${FAILED[@]}"
    printf 'See /tmp/sync_repo_<ip>.log for details.\n'
    exit 1
fi
