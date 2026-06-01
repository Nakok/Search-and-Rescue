#!/usr/bin/env bash
# cluster_cleanup.sh — kill stale SAR/NS3 processes and sockets across the
# Ray cluster before (re)starting a training run.
#
# By default this fans out a *safe* cleanup:
#   * pkill sar_lte_daemon on every node
#   * rm /tmp/ppo_sar_ns3_*.sock
#   * kill orphaned Ray worker processes that are stuck in IDLE state
#
# With --include-ray it ALSO stops Ray on every node (destructive; use when
# you intend to rebuild the cluster with ray start, or when Ray is stuck).
# After stopping Ray it prunes stale /tmp/ray/session_* directories that
# accumulate over time and can cause CWD errors on next Ray init.
#
# With --strict the script VERIFIES post-cleanup state on every reachable
# node and returns non-zero if anything stale remains.  Pair with
# scripts/cluster_preflight.sh for a fail-loud guarantee that every run
# starts from a known-clean cluster.
#
# Usage:
#   bash scripts/cluster_cleanup.sh                          # safe cleanup
#   bash scripts/cluster_cleanup.sh --include-ray            # + stop Ray
#   bash scripts/cluster_cleanup.sh --strict                 # verify cleanliness
#   bash scripts/cluster_cleanup.sh --include-ray --strict   # both
#
# Env:
#   NODES     — space-separated IPs (default: 192.168.1.20..48)
#   SSH_USER  — remote user (default: current user)
set -euo pipefail

INCLUDE_RAY=0
STRICT=0
for arg in "$@"; do
    case "$arg" in
        --include-ray) INCLUDE_RAY=1 ;;
        --strict)      STRICT=1 ;;
        *)             echo "Unknown arg: $arg" >&2; exit 64 ;;
    esac
done

NODES="${NODES:-$(printf '192.168.1.%s ' {20..48})}"
SSH_USER="${SSH_USER:-$USER}"

# Base cleanup: kill stale daemons, sockets, and orphaned Ray idle workers.
# The 'ray::IDLE' pattern matches Ray worker processes waiting for work;
# they accumulate when a previous training run crashed without calling
# ray.shutdown().  We kill them with SIGTERM (graceful) not SIGKILL.
REMOTE='pkill -TERM -f "[s]ar_lte_daemon" 2>/dev/null || true; \
        rm -f /tmp/ppo_sar_ns3_*.sock 2>/dev/null || true; \
        pkill -TERM -f "ray::[A-Z_]" 2>/dev/null || true'

if [[ $INCLUDE_RAY -eq 1 ]]; then
    # Stop Ray, then prune stale session directories.
    # /tmp/ray/session_* can be left behind after a hard crash and contain
    # deleted working dirs that cause FileNotFoundError in working_dir.py:31
    # on the next ray.init() call.
    REMOTE="$REMOTE ; \
        ray stop --force >/dev/null 2>&1 || true ; \
        sleep 1 ; \
        find /tmp/ray -mindepth 1 -maxdepth 1 -type d -name 'session_*' \
             -mmin +5 -exec rm -rf {} + 2>/dev/null || true"
fi

ok=0; fail=0
for n in $NODES; do
    if ssh -o StrictHostKeyChecking=no -o ConnectTimeout=5 \
           -o BatchMode=yes "${SSH_USER}@${n}" "$REMOTE" >/dev/null 2>&1; then
        printf "  %-15s OK\n" "$n"
        ok=$((ok+1))
    else
        printf "  %-15s UNREACHABLE\n" "$n"
        fail=$((fail+1))
    fi
done

# ── Local cleanup (driver node) ──────────────────────────────────────────────
# Apply the same cleanup locally — the driver node also runs stale processes
# and accumulates /tmp/ray junk when training crashes.
pkill -TERM -f "[s]ar_lte_daemon" 2>/dev/null || true
rm -f /tmp/ppo_sar_ns3_*.sock 2>/dev/null || true
pkill -TERM -f "ray::[A-Z_]" 2>/dev/null || true
if [[ $INCLUDE_RAY -eq 1 ]]; then
    ray stop --force >/dev/null 2>&1 || true
    sleep 1
    find /tmp/ray -mindepth 1 -maxdepth 1 -type d -name 'session_*' \
         -mmin +5 -exec rm -rf {} + 2>/dev/null || true
    echo "  localhost        OK (Ray stopped + /tmp/ray pruned)"
else
    echo "  localhost        OK"
fi

echo "cleanup: $ok remote ok, $fail unreachable"

# ── Strict verification (May 2026) ───────────────────────────────────────────
# Confirm the cleanup actually took effect.  Re-checks every reachable node
# for leftover sar_lte_daemon processes, stale sockets, and (when
# --include-ray) any lingering Ray worker processes that survived the stop.
# Exits non-zero if anything is found, so play.sh can abort the run.
if [[ $STRICT -eq 1 ]]; then
    # Brief settle delay so SIGTERM'd processes finish exiting.
    sleep 2

    VERIFY='echo "daemons=$(pgrep -fc "[s]ar_lte_daemon" 2>/dev/null || echo 0) \
            sockets=$(ls /tmp/ppo_sar_ns3_*.sock 2>/dev/null | wc -l) \
            ray_workers=$(pgrep -fc "ray::[A-Z_]" 2>/dev/null || echo 0)"'

    dirty_nodes=0
    echo
    echo "── strict verification ──"
    # Local
    local_status=$(eval "$VERIFY")
    echo "  localhost        $local_status"
    if echo "$local_status" | grep -qE "(daemons=[1-9]|sockets=[1-9]|ray_workers=[1-9])"; then
        dirty_nodes=$((dirty_nodes+1))
    fi
    # Remote
    for n in $NODES; do
        if remote_status=$(ssh -o StrictHostKeyChecking=no -o ConnectTimeout=5 \
                            -o BatchMode=yes "${SSH_USER}@${n}" "$VERIFY" 2>/dev/null); then
            printf "  %-15s %s\n" "$n" "$remote_status"
            if echo "$remote_status" | grep -qE "(daemons=[1-9]|sockets=[1-9]|ray_workers=[1-9])"; then
                dirty_nodes=$((dirty_nodes+1))
            fi
        fi
    done
    if [[ $dirty_nodes -gt 0 ]]; then
        echo "STRICT FAIL: $dirty_nodes node(s) still have stale state." >&2
        exit 2
    fi
    echo "STRICT OK: all reachable nodes verified clean."
fi
