#!/usr/bin/env bash
# join_cluster_nodes.sh — ensure every reachable node in the cluster is
# connected to the active Ray head (192.168.1.20:6379), and (for
# PX4_PROFILE=1 runs) that each node's advertised `px4_slot` Ray custom
# resource accurately reflects whether it can ACTUALLY run a PX4/Gazebo
# worker right now.
#
# Behaviour
# ---------
#   1. Query the live Ray cluster for currently active node hostnames + each
#      one's currently-advertised px4_slot value.
#   2. Probe every node in the expected IP range (192.168.1.20–.48).
#   3. PX4_PROFILE=0 (default): unchanged from historical behaviour -- only
#      nodes NOT already in the live cluster are (re)joined, no per-run
#      resource re-evaluation.
#      PX4_PROFILE=1: re-evaluates EVERY reachable node's PX4-readiness on
#      EVERY run, not just newly-joining ones -- a node that joined healthy
#      last run can go bad (confirmed 2026-07-04: 192.168.1.29's shared disk
#      filled up, breaking its venv, well after it had already joined), and
#      a previously-broken node can recover. Ray never re-probes an
#      already-joined node's resources on its own, so without this a stale
#      advertisement (healthy OR broken) persists until someone notices.
#      The node's health/capacity is delegated to
#      cluster/compute_px4_slots.py, which now does a real functional check
#      (imports, binaries), not just a CPU-count heuristic -- see its
#      docstring. Nodes that come back unhealthy get px4_slot=0 advertised,
#      which is enough for Ray's scheduler to simply never place a
#      PX4-requiring worker there; no separate exclude list is needed
#      anywhere else in the pipeline (ppo/train_sar.py's finetune_workers
#      auto-sizing already reads the live px4_slot total from Ray).
#   4. Prints a summary: how many nodes were already connected/correct, how
#      many were (re)joined, how many were unreachable, and (PX4_PROFILE=1)
#      how many ended up px4-capable vs excluded and why.
#
# Requirements: venv must already be activated before calling this script,
# OR the venv path below must be correct.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/nodes.sh"

HEAD_ADDR="192.168.1.20:6379"
HEAD_IP="192.168.1.20"
HEAD_PORT="6379"
VENV="/home/odero/PPO_DEPLOY/.venv"
# PX4_PROFILE=1 additionally advertises a "px4_slot" Ray custom resource per
# node (see cluster/compute_px4_slots.py), sized for PX4 SITL + Gazebo
# Harmonic's much heavier per-env footprint vs the analytical env's plain
# CPU-slot scheduling.  Off by default so existing analytical-backend runs
# are unaffected -- opt in once the node has been provisioned via
# cluster/install_full_sim_stack.sh.
PX4_PROFILE="${PX4_PROFILE:-0}"

# All 29 node IPs in the cluster (single source of truth: lib/nodes.sh).
# NODE_IPS is populated by the sourced lib/nodes.sh above.

# Disk-health gate for the ANALYTICAL backend (applies regardless of
# PX4_PROFILE) -- confirmed necessary 2026-07-04: node 192.168.1.29's
# recurring shared-disk-full issue (see cluster/lib/nodes.sh's comment on
# it, and the earlier same-day mavsdk/venv-drift incidents) corrupted
# Python bytecode compilation mid-import on that node ("EOFError: marshal
# data too short"), causing 43 of 234 stage-1 Ray workers to hit
# ActorDiedError and burn through their 3 init retries. All 43 eventually
# recovered that time (Ray's scheduler happened to retry successfully), but
# nothing guaranteed that -- unlike the PX4/Gazebo backend (health-gated by
# compute_px4_slots.py via the px4_slot resource), the plain analytical
# _RayWorker has never had ANY functional health check, only Ray's own
# generic CPU-resource scheduling, which has no concept of "this node's
# filesystem is unreliable." DISK_CRITICAL_PCT is the /home usage percent
# (checked on /home/odero specifically, not the node's system disk) above
# which a node advertises num-cpus=0 instead of its real core count --
# enough for Ray's scheduler to simply never place a plain analytical
# worker there either, mirroring px4_slot's exclusion mechanism.
DISK_CRITICAL_PCT="${DISK_CRITICAL_PCT:-97}"

check_disk_ok() {
    local ip="$1"
    local pct
    pct=$(ssh -o ConnectTimeout=5 -o BatchMode=yes odero@"$ip" \
        "df --output=pcent /home/odero 2>/dev/null | tail -1 | tr -dc '0-9'" 2>/dev/null || true)
    # Fail OPEN (treat as healthy) if the check itself couldn't run -- an
    # ssh/df hiccup must not be indistinguishable from a genuinely full
    # disk; check_disk_health only ever DEMOTES capacity, never GRANTS it,
    # so failing open here is the conservative direction (worst case: a
    # node that's actually unhealthy but whose check failed keeps its
    # previous advertised capacity for one more run, same as before this
    # gate existed at all).
    [[ -z "$pct" ]] && return 0
    [[ "$pct" -lt "$DISK_CRITICAL_PCT" ]]
}

# ---------------------------------------------------------------------------
# 0. Verify Ray HEAD is up — if not, abort.  Workers cannot rejoin a dead head;
#    silently attempting to do so leaves Python's ray.init(address='auto')
#    hanging forever on the next training run.  Caller (play.sh) is expected
#    to invoke ray_head_ensure.sh before this script.
# ---------------------------------------------------------------------------
if ! timeout 3 bash -c "cat < /dev/null > /dev/tcp/${HEAD_IP}/${HEAD_PORT}" 2>/dev/null; then
    echo "[join] ERROR: Ray HEAD unreachable at ${HEAD_ADDR} — aborting." >&2
    echo "[join] Run cluster/ray_head_ensure.sh first to bootstrap the head." >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# 1. Get live Ray cluster node hostnames + each one's current px4_slot value
# ---------------------------------------------------------------------------
# Retry ray.init(address="auto"): confirmed 2026-07-04 that stage 0's raw TCP
# probe (and ray_head_ensure.sh's own "started successfully" message, which
# uses the same probe) can succeed while the GCS server is still finishing
# startup -- a `ray start --head` immediately followed by this script's
# ray.init() call in the same preflight run hit "Could not find any running
# Ray instance" even though the head came up correctly a few seconds later.
# The TCP port accepting connections is not the same as the GCS being ready
# to serve a client ray.init().
ACTIVE_RAW=$(python3 - <<'PYEOF'
import sys
import time

last_exc = None
for attempt in range(5):
    try:
        import ray
        ray.init(address="auto", logging_level="ERROR", ignore_reinit_error=True)
        for n in ray.nodes():
            if n.get("Alive"):
                host = n["NodeManagerHostname"]
                slots = int(n.get("Resources", {}).get("px4_slot", 0))
                cpus = int(n.get("Resources", {}).get("CPU", 0))
                print(f"{host}\t{slots}\t{cpus}")
        ray.shutdown()
        break
    except Exception as e:
        last_exc = e
        print(f"QUERY_RETRY {attempt + 1}/5: {e}", file=sys.stderr)
        time.sleep(2)
else:
    print(f"QUERY_FAILED: {last_exc}", file=sys.stderr)
    sys.exit(1)
PYEOF
)

declare -A CURRENT_SLOTS
declare -A CURRENT_CPUS
echo "[join] Live cluster nodes:"
while IFS=$'\t' read -r h s c; do
    [[ -z "$h" ]] && continue
    echo "  $h (px4_slot=$s, cpus=$c)"
    CURRENT_SLOTS["$h"]="$s"
    CURRENT_CPUS["$h"]="$c"
done <<< "$ACTIVE_RAW"

# ---------------------------------------------------------------------------
# 1b. PX4_PROFILE=1: sync the repo to every node up front so the health
#     check below (compute_px4_slots.py) sees each node's ACTUAL current
#     code, and so a node whose sync fails outright (e.g. disk full) is
#     known-unhealthy without needing a separate probe.
# ---------------------------------------------------------------------------
SYNC_FAILED_IPS=()
if [[ "$PX4_PROFILE" == "1" ]]; then
    echo
    echo "[join] syncing repo to all nodes before health-gating px4_slot..."
    sync_output="$(bash "$SCRIPT_DIR/sync_repo.sh" 2>&1)" || true
    echo "$sync_output"
    while IFS= read -r failed_ip; do
        [[ -n "$failed_ip" ]] && SYNC_FAILED_IPS+=("$failed_ip")
    done < <(echo "$sync_output" | grep -oP '^FAILED: \K.*' || true)
fi

_is_sync_failed() {
    local ip="$1"
    local f
    for f in "${SYNC_FAILED_IPS[@]-}"; do
        [[ "$f" == "$ip" ]] && return 0
    done
    return 1
}

# ---------------------------------------------------------------------------
# 2. Probe each IP; (re)join as needed
# ---------------------------------------------------------------------------
rejoined=0
already=0
unreachable=0
px4_capable=0
px4_excluded=()

for ip in "${NODE_IPS[@]}"; do
    # The head is managed exclusively by ray_head_ensure.sh (ray start
    # --head), never by this script. Confirmed the hard way (2026-07-04):
    # health-gating/resource-restarting the head like an ordinary worker
    # here ran `ray stop --force` against the GCS server the other 28
    # nodes depend on, then restarted it in WORKER mode pointed at itself
    # (`ray start --address=<own IP>`, not `--head`) -- this silently
    # dropped every other node out of the cluster (their connection to the
    # GCS just died) even though their own Ray processes kept running
    # untouched. The head is always "fine" from this script's perspective.
    if [[ "$ip" == "$HEAD_IP" ]]; then
        (( already++ )) || true
        continue
    fi
    if ! ssh -o ConnectTimeout=3 -o BatchMode=yes odero@"$ip" true 2>/dev/null; then
        echo "[join] $ip — unreachable, skipping"
        (( unreachable++ )) || true
        [[ "$PX4_PROFILE" == "1" ]] && px4_excluded+=("$ip (unreachable)")
        continue
    fi

    hostname=$(ssh -o ConnectTimeout=3 -o BatchMode=yes odero@"$ip" hostname 2>/dev/null || true)
    if [[ -z "$hostname" ]]; then
        echo "[join] $ip — hostname query failed, skipping"
        (( unreachable++ )) || true
        [[ "$PX4_PROFILE" == "1" ]] && px4_excluded+=("$ip (hostname query failed)")
        continue
    fi

    if [[ "$PX4_PROFILE" != "1" ]]; then
        # Disk health is re-checked for EVERY reachable node on EVERY run
        # (new or already-joined) -- see check_disk_ok()'s docstring above.
        # CPUS_ARG is either the remote expression `$(nproc --all)` (single-
        # quoted so it stays literal here and is evaluated on the REMOTE host
        # once ssh delivers the string) or the literal "0". No backslash: a
        # `\$` held in a variable survives expansion into the ssh argument,
        # and the remote shell then dies with "syntax error near unexpected
        # token `('" -- every rejoin silently failed that way.
        if check_disk_ok "$ip"; then
            CPUS_ARG='$(nproc --all)'
            disk_status="ok"
        else
            CPUS_ARG='0'
            disk_status="CRITICAL (disk >= ${DISK_CRITICAL_PCT}%)"
        fi

        if [[ -v CURRENT_SLOTS["$hostname"] ]]; then
            current_cpus="${CURRENT_CPUS[$hostname]:-}"
            # Already joined: only restart if disk health has flipped the
            # desired CPU count away from what's currently advertised --
            # avoids a needless ray-stop/restart (and the brief
            # unavailability that causes) on every single preflight run for
            # the common case where nothing changed.
            if [[ "$disk_status" == "ok" && "$current_cpus" == "0" ]]; then
                echo "[join] $ip ($hostname) — disk recovered, restoring full num-cpus (was: 0)"
            elif [[ "$disk_status" != "ok" && "$current_cpus" != "0" ]]; then
                echo "[join] $ip ($hostname) — disk $disk_status, demoting to num-cpus=0 (was: ${current_cpus:-?})"
            else
                (( already++ )) || true
                continue
            fi
        else
            echo "[join] $ip ($hostname) — NOT in cluster, rejoining (disk: $disk_status)..."
            bash "$SCRIPT_DIR/sync_repo.sh" "$ip" > /dev/null 2>&1 || true
        fi
        ssh -o ConnectTimeout=5 -o BatchMode=yes odero@"$ip" \
            "source ${VENV}/bin/activate && \
             ray stop --force 2>/dev/null || true && sleep 2 && \
             nohup ray start \
                   --address=${HEAD_ADDR} \
                   --num-cpus=${CPUS_ARG} \
                   --disable-usage-stats \
                   > /tmp/ray_worker_start.log 2>&1 &
             sleep 3
             echo \"[join] $ip join exit: \$?\"" || true
        (( rejoined++ )) || true
        continue
    fi

    # PX4_PROFILE=1: recompute this node's real capacity every run.
    # Disk gate applies here too (not just num-cpus in the PX4_PROFILE!=1
    # branch above): a px4_slot=0 node is already excluded from PX4/Gazebo
    # scheduling by the health check below, but its advertised num-cpus
    # still matters if this same node later serves a plain analytical
    # worker in a different run mode -- see check_disk_ok()'s docstring.
    if check_disk_ok "$ip"; then
        CPUS_ARG='$(nproc --all)'
    else
        CPUS_ARG='0'
    fi
    if _is_sync_failed "$ip"; then
        desired_slots=0
        reason="repo sync failed"
    else
        # Cheap idempotent fixup before the health check: (re)write the
        # _gz_system_bridge.pth that exposes the apt-installed
        # gz.transport13/gz.msgs10 bindings to the venv (see
        # detector/realtime.py). bootstrap_node.sh also writes it, but
        # venvs recreated/repaired outside bootstrap silently lose it --
        # observed as cluster-wide "No module named 'gz'" on 2026-07-04.
        ssh -o ConnectTimeout=10 -o BatchMode=yes odero@"$ip" \
            "SITE_DIR=\$(${VENV}/bin/python -c 'import site; print(site.getsitepackages()[0])' 2>/dev/null) && \
             [ -n \"\$SITE_DIR\" ] && echo /usr/lib/python3/dist-packages > \"\$SITE_DIR/_gz_system_bridge.pth\"" \
            >/dev/null 2>&1 || true
        HEALTH_JSON=$(ssh -o ConnectTimeout=10 -o BatchMode=yes odero@"$ip" \
            "source ${VENV}/bin/activate && python3 /home/odero/PPO_DEPLOY/cluster/compute_px4_slots.py --json" \
            2>/dev/null || echo '{}')
        # Self-healing venv: when the health gate reports a python-level gap
        # (missing module import or requirements.txt drift), run one pip
        # install pass against the freshly-synced requirements.txt, restamp,
        # and re-check -- so a dep added on the head propagates to workers
        # on the next preflight instead of requiring a manual bootstrap.
        # Sequential and potentially slow when MANY nodes drifted at once;
        # for a planned cluster-wide dep bump, cluster/bootstrap_node.sh
        # (parallel) is still the faster tool.
        if echo "$HEALTH_JSON" | grep -qE 'import [a-z0-9_.]+ failed|requirements\.txt changed'; then
            echo "[join] $ip — stale/broken venv detected, running pip remediation..."
            ssh -o ConnectTimeout=10 -o ServerAliveInterval=30 -o BatchMode=yes odero@"$ip" \
                "cd /home/odero/PPO_DEPLOY && timeout 900 ${VENV}/bin/pip install --quiet -r requirements.txt \
                     --extra-index-url https://download.pytorch.org/whl/cpu && \
                 sha256sum requirements.txt | awk '{print \$1}' > ${VENV}/.requirements_sha256 && \
                 SITE_DIR=\$(${VENV}/bin/python -c 'import site; print(site.getsitepackages()[0])') && \
                 echo /usr/lib/python3/dist-packages > \"\$SITE_DIR/_gz_system_bridge.pth\"" \
                2>&1 | tail -3 || true
            HEALTH_JSON=$(ssh -o ConnectTimeout=10 -o BatchMode=yes odero@"$ip" \
                "source ${VENV}/bin/activate && python3 /home/odero/PPO_DEPLOY/cluster/compute_px4_slots.py --json" \
                2>/dev/null || echo '{}')
        fi
        IFS=$'\t' read -r RAW_SLOTS _HEALTHY reason <<< "$(echo "$HEALTH_JSON" | python3 -c '
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    d = {}
print(d.get("px4_slots", 0), d.get("healthy", False), "; ".join(d.get("reasons", [])), sep="\t")
' 2>/dev/null || printf "0\tFalse\tquery failed")"
        RAW_SLOTS="${RAW_SLOTS:-0}"
        # Cap to 1 slot/node regardless of compute_px4_slots.py's per-core
        # heuristic: multi-instance-per-node PX4/Gazebo is unsupported
        # (GZ_PARTITION namespacing broke intra-node sensor topic bridging
        # when tried -- see px4/launcher.py's comments).
        CAP="${PX4_SLOTS_PER_NODE_CAP:-1}"
        desired_slots=$(( RAW_SLOTS < CAP ? RAW_SLOTS : CAP ))
    fi

    current_slots="${CURRENT_SLOTS[$hostname]:-}"
    current_cpus="${CURRENT_CPUS[$hostname]:-}"
    # Compare coarse cpu state ("0" vs "full"), not exact core counts -- we
    # don't know the node's real core count without an extra ssh round trip
    # when CPUS_ARG is the deferred `$(nproc --all)` expression; "full" vs
    # "0" is all that matters for detecting a disk-health flip.
    desired_cpu_state="full"; [[ "$CPUS_ARG" == "0" ]] && desired_cpu_state="0"
    current_cpu_state="full"; [[ "${current_cpus:-1}" == "0" ]] && current_cpu_state="0"

    if [[ -v CURRENT_SLOTS["$hostname"] ]] && [[ "$current_slots" == "$desired_slots" ]] \
       && [[ "$current_cpu_state" == "$desired_cpu_state" ]]; then
        (( already++ )) || true
    else
        if [[ "$desired_cpu_state" == "0" ]]; then
            echo "[join] $ip ($hostname) — disk CRITICAL (>= ${DISK_CRITICAL_PCT}%), demoting to num-cpus=0, px4_slots=0"
            desired_slots=0
            reason="disk >= ${DISK_CRITICAL_PCT}% full"
        elif [[ "$desired_slots" -gt 0 ]]; then
            echo "[join] $ip ($hostname) — px4_slots=$desired_slots (was: ${current_slots:-unjoined}), (re)joining..."
        else
            echo "[join] $ip ($hostname) — UNHEALTHY, px4_slots=0 (was: ${current_slots:-unjoined}): ${reason:-unknown reason}"
        fi
        RESOURCES_ARG="--resources='{\"px4_slot\":${desired_slots}}'"
        ssh -o ConnectTimeout=5 -o BatchMode=yes odero@"$ip" \
            "source ${VENV}/bin/activate && \
             ray stop --force 2>/dev/null || true && sleep 2 && \
             nohup ray start \
                   --address=${HEAD_ADDR} \
                   --num-cpus=${CPUS_ARG} \
                   --disable-usage-stats \
                   ${RESOURCES_ARG} \
                   > /tmp/ray_worker_start.log 2>&1 &
             sleep 3
             echo \"[join] $ip join exit: \$?\"" || true
        (( rejoined++ )) || true
    fi

    if [[ "$desired_slots" -gt 0 ]]; then
        (( px4_capable++ )) || true
    else
        px4_excluded+=("$ip${reason:+ ($reason)}")
    fi
done

echo "[join] Summary: already_in_cluster=$already  rejoined=$rejoined  unreachable=$unreachable"
if [[ "$PX4_PROFILE" == "1" ]]; then
    echo "[join] px4-capable: $px4_capable/${#NODE_IPS[@]}"
    if [[ ${#px4_excluded[@]} -gt 0 ]]; then
        echo "[join] excluded:"
        for e in "${px4_excluded[@]}"; do
            echo "  $e"
        done
    fi
fi

# ---------------------------------------------------------------------------
# 3. If we (re)joined any nodes, wait for them to appear in the cluster
# ---------------------------------------------------------------------------
if [[ $rejoined -gt 0 ]]; then
    echo "[join] Waiting up to 20s for (re)joined nodes to register..."
    for i in $(seq 1 4); do
        sleep 5
        n=$(python3 -c "
import ray, sys
try:
    ray.init(address='auto', logging_level='ERROR', ignore_reinit_error=True)
    alive=[n for n in ray.nodes() if n.get('Alive')]
    cpus=sum(n['Resources'].get('CPU',0) for n in alive)
    slots=sum(n['Resources'].get('px4_slot',0) for n in alive)
    print(f'{len(alive)} nodes  {cpus:.0f} CPUs  {slots:.0f} px4_slots')
    ray.shutdown()
except Exception as e:
    print(f'err: {e}', file=sys.stderr)
" 2>/dev/null)
        echo "[join] ($((i*5))s) $n"
    done
fi
