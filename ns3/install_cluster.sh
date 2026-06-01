#!/usr/bin/env bash
# install_cluster.sh — Install and build sar_lte_daemon on all cluster nodes.
#
# Covers all 29 discus-spark nodes (192.168.1.20–192.168.1.48).
# spark0 (local) is included so it stays in sync.
# SSH key auth is set up automatically using sshpass + the cluster password.
#
# Usage:
#   bash /home/odero/PPO_3_LTE/ns3/install_cluster.sh
#
# Env vars:
#   NODES       — space-separated IPs (default: all 29 spark nodes)
#   SSH_USER    — login user (default: odero)
#   SSH_PASS    — SSH password (default: stephen)
#   PROJECT_DIR — path to PPO_3_LTE on remote (default: /home/odero/PPO_3_LTE)

set -euo pipefail

# All 29 spark nodes by IP (avoids hostname-resolution issues for .40-.48)
ALL_NODES="192.168.1.20 192.168.1.21 192.168.1.22 192.168.1.23 192.168.1.24 \
           192.168.1.25 192.168.1.26 192.168.1.27 192.168.1.28 192.168.1.29 \
           192.168.1.30 192.168.1.31 192.168.1.32 192.168.1.33 192.168.1.34 \
           192.168.1.35 192.168.1.36 192.168.1.37 192.168.1.38 192.168.1.39 \
           192.168.1.40 192.168.1.41 192.168.1.42 192.168.1.43 192.168.1.44 \
           192.168.1.45 192.168.1.46 192.168.1.47 192.168.1.48"
NODES="${NODES:-$ALL_NODES}"
SSH_USER="${SSH_USER:-odero}"
SSH_PASS="${SSH_PASS:-stephen}"
PROJECT_DIR="${PROJECT_DIR:-/home/odero/PPO_3_LTE}"
NS3_DIR="$PROJECT_DIR/ns3"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_PREFIX="[install-cluster]"
LOCAL_IP="192.168.1.20"   # spark0 head node

echo "$LOG_PREFIX Cluster install starting at $(date)"
echo "$LOG_PREFIX Nodes: $(echo $NODES | wc -w) nodes"
echo ""

# ── 0. Ensure sshpass is installed ────────────────────────────────────────────
if ! command -v sshpass &>/dev/null; then
    echo "$LOG_PREFIX Installing sshpass …"
    sudo apt-get install -y -qq sshpass 2>/dev/null
fi

# ── 1. Generate SSH key if missing ────────────────────────────────────────────
if [[ ! -f ~/.ssh/id_ed25519 ]]; then
    echo "$LOG_PREFIX Generating SSH key pair …"
    ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519 -q
fi
PUB_KEY=$(cat ~/.ssh/id_ed25519.pub)

# ── 2. Distribute key to all nodes ────────────────────────────────────────────
echo "$LOG_PREFIX Distributing SSH public key …"
for node in $NODES; do
    if [[ "$node" == "$LOCAL_IP" ]]; then
        # Self: just ensure key is in authorized_keys
        mkdir -p ~/.ssh && chmod 700 ~/.ssh
        touch ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys
        grep -qxF "$PUB_KEY" ~/.ssh/authorized_keys || echo "$PUB_KEY" >> ~/.ssh/authorized_keys
        printf "  %-15s (local) key OK\n" "$node"
        continue
    fi

    result=$(sshpass -p "$SSH_PASS" ssh \
        -o StrictHostKeyChecking=no \
        -o ConnectTimeout=10 \
        -o LogLevel=ERROR \
        "${SSH_USER}@${node}" \
        "mkdir -p ~/.ssh && chmod 700 ~/.ssh && touch ~/.ssh/authorized_keys && \
         chmod 600 ~/.ssh/authorized_keys && \
         grep -qxF '$PUB_KEY' ~/.ssh/authorized_keys || echo '$PUB_KEY' >> ~/.ssh/authorized_keys && \
         echo OK" 2>&1 || echo "FAILED")
    printf "  %-15s %s\n" "$node" "$result"
done
echo ""

# ── 3. Helper: install one node in background ─────────────────────────────────
install_node() {
    local node="$1"
    local log="/tmp/ns3_install_${node}.log"

    {
        echo "=== $node: syncing ns3/ source ==="
        rsync -az --delete \
            -e "ssh -o StrictHostKeyChecking=no -o ConnectTimeout=15" \
            "$SCRIPT_DIR/" \
            "${SSH_USER}@${node}:${NS3_DIR}/" \
            2>&1

        echo "=== $node: running build.sh (apt + compile + install) ==="
        # sudo without password requires NOPASSWD in sudoers; fall back to sshpass-sudo
        if sshpass -p "$SSH_PASS" ssh \
            -o StrictHostKeyChecking=no \
            -o ConnectTimeout=10 \
            -o ServerAliveInterval=30 \
            "${SSH_USER}@${node}" \
            "echo '$SSH_PASS' | sudo -S bash ${NS3_DIR}/build.sh" \
            2>&1; then
            echo "=== $node: DONE ==="
        else
            echo "=== $node: FAILED ==="
            return 1
        fi
    } > "$log" 2>&1
    local rc=$?
    if [[ $rc -eq 0 ]]; then
        echo "$LOG_PREFIX ✓ $node — OK"
    else
        echo "$LOG_PREFIX ✗ $node — FAILED (see $log)"
        tail -15 "$log" >&2
    fi
    return $rc
}

# ── 4. Launch installs in parallel ────────────────────────────────────────────
echo "$LOG_PREFIX Starting parallel install on all nodes …"
declare -A pids
for node in $NODES; do
    install_node "$node" &
    pids["$node"]=$!
done

# ── 5. Wait and collect results ───────────────────────────────────────────────
failed=0
for node in $NODES; do
    if ! wait "${pids[$node]}"; then
        failed=$((failed + 1))
    fi
done

echo ""
if [[ $failed -eq 0 ]]; then
    echo "$LOG_PREFIX All nodes installed successfully at $(date)"
else
    echo "$LOG_PREFIX $failed node(s) FAILED — check /tmp/ns3_install_<IP>.log"
fi

# ── 6. Verify binary on all nodes ─────────────────────────────────────────────
echo ""
echo "$LOG_PREFIX Verifying /usr/local/bin/sar_lte_daemon on all nodes …"
ok=0; missing=0; unreachable=0
for node in $NODES; do
    result=$(ssh -o StrictHostKeyChecking=no -o ConnectTimeout=5 \
        "${SSH_USER}@${node}" \
        "test -x /usr/local/bin/sar_lte_daemon && \
         /usr/local/bin/sar_lte_daemon --PrintVersion 2>&1 | grep -o 'ns3-[0-9.]*' || echo OK" \
        2>/dev/null || echo "UNREACHABLE")
    printf "  %-15s %s\n" "$node" "$result"
    case "$result" in
        UNREACHABLE) unreachable=$((unreachable+1)) ;;
        FAILED)      missing=$((missing+1)) ;;
        *)           ok=$((ok+1)) ;;
    esac
done
echo ""
echo "$LOG_PREFIX Summary: $ok OK / $missing MISSING / $unreachable UNREACHABLE"
echo "$LOG_PREFIX Done."
[[ $failed -eq 0 ]]
