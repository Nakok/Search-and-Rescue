#!/usr/bin/env bash
# join_cluster_nodes.sh — ensure every reachable node in the cluster is
# connected to the active Ray head (192.168.1.20:6379).
#
# Behaviour
# ---------
#   1. Query the live Ray cluster for currently active node hostnames.
#   2. Probe every node in the expected IP range (192.168.1.20–.48, skip .29).
#   3. For each reachable node whose hostname is NOT in the live list:
#        ray stop --force  (kills any stale/wrong-session Ray daemon)
#        ray start --address=HEAD  --num-cpus=$(nproc)
#   4. Prints a summary: how many nodes were already connected, how many were
#      re-joined, how many were unreachable.
#
# Requirements: venv must already be activated before calling this script,
# OR the venv path below must be correct.

set -euo pipefail

HEAD_ADDR="192.168.1.20:6379"
HEAD_IP="192.168.1.20"
HEAD_PORT="6379"
VENV="/home/odero/PPO_3_LTE/.venv"

# All node IPs in the cluster (skip .29 — unreachable)
NODE_IPS=()
for i in $(seq 20 48); do
    [[ $i -eq 29 ]] && continue
    NODE_IPS+=("192.168.1.$i")
done

# ---------------------------------------------------------------------------
# 0. Verify Ray HEAD is up — if not, abort.  Workers cannot rejoin a dead head;
#    silently attempting to do so leaves Python's ray.init(address='auto')
#    hanging forever on the next training run.  Caller (play.sh) is expected
#    to invoke ray_head_ensure.sh before this script.
# ---------------------------------------------------------------------------
if ! timeout 3 bash -c "cat < /dev/null > /dev/tcp/${HEAD_IP}/${HEAD_PORT}" 2>/dev/null; then
    echo "[join] ERROR: Ray HEAD unreachable at ${HEAD_ADDR} — aborting." >&2
    echo "[join] Run scripts/ray_head_ensure.sh first to bootstrap the head." >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# 1. Get live Ray cluster node hostnames
# ---------------------------------------------------------------------------
ACTIVE_HOSTS=$(python3 - <<'PYEOF'
import sys
try:
    import ray
    ray.init(address="auto", logging_level="ERROR", ignore_reinit_error=True)
    hosts = set()
    for n in ray.nodes():
        if n.get("Alive"):
            hosts.add(n["NodeManagerHostname"])
    print("\n".join(hosts))
    ray.shutdown()
except Exception as e:
    print(f"QUERY_FAILED: {e}", file=sys.stderr)
    sys.exit(1)
PYEOF
)

echo "[join] Live cluster nodes:"
while IFS= read -r h; do echo "  $h"; done <<< "$ACTIVE_HOSTS"

# ---------------------------------------------------------------------------
# 2. Probe each IP and rejoin if missing
# ---------------------------------------------------------------------------
rejoined=0
already=0
unreachable=0

for ip in "${NODE_IPS[@]}"; do
    # Quick SSH reachability check
    if ! ssh -o ConnectTimeout=3 -o BatchMode=yes odero@"$ip" true 2>/dev/null; then
        echo "[join] $ip — unreachable, skipping"
        (( unreachable++ )) || true
        continue
    fi

    # Get hostname of that IP
    hostname=$(ssh -o ConnectTimeout=3 -o BatchMode=yes odero@"$ip" hostname 2>/dev/null || true)
    if [[ -z "$hostname" ]]; then
        echo "[join] $ip — hostname query failed, skipping"
        (( unreachable++ )) || true
        continue
    fi

    if echo "$ACTIVE_HOSTS" | grep -qF "$hostname"; then
        (( already++ )) || true
        continue
    fi

    echo "[join] $ip ($hostname) — NOT in cluster, rejoining..."
    # Sync current PPO code before restarting (nodes have local copies, not NFS)
    rsync -az --exclude='__pycache__' /home/odero/PPO_3_LTE/PPO/ \
          odero@"$ip":/home/odero/PPO_3_LTE/PPO/ > /dev/null 2>&1 || true
    # Use nproc --all to get hardware CPU count (nproc alone can be cgroup-limited to 1)
    ssh -o ConnectTimeout=5 -o BatchMode=yes odero@"$ip" \
        "source ${VENV}/bin/activate && \
         ray stop --force 2>/dev/null || true && sleep 2 && \
         nohup ray start \
               --address=${HEAD_ADDR} \
               --num-cpus=\$(nproc --all) \
               --disable-usage-stats \
               > /tmp/ray_worker_start.log 2>&1 &
         sleep 3
         echo \"[join] $ip join exit: \$?\"" || true
    (( rejoined++ )) || true
done

echo "[join] Summary: already_in_cluster=$already  rejoined=$rejoined  unreachable=$unreachable"

# ---------------------------------------------------------------------------
# 3. If we rejoined any nodes, wait for them to appear in the cluster
# ---------------------------------------------------------------------------
if [[ $rejoined -gt 0 ]]; then
    echo "[join] Waiting up to 20s for rejoined nodes to register..."
    for i in $(seq 1 4); do
        sleep 5
        n=$(python3 -c "
import ray, sys
try:
    ray.init(address='auto', logging_level='ERROR', ignore_reinit_error=True)
    alive=[n for n in ray.nodes() if n.get('Alive')]
    cpus=sum(n['Resources'].get('CPU',0) for n in alive)
    print(f'{len(alive)} nodes  {cpus:.0f} CPUs')
    ray.shutdown()
except Exception as e:
    print(f'err: {e}', file=sys.stderr)
" 2>/dev/null)
        echo "[join] ($((i*5))s) $n"
    done
fi
