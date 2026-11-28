#!/usr/bin/env bash
# preflight.sh — single entrypoint that guarantees the Ray cluster
# is healthy BEFORE training starts.  Replaces the ad-hoc sequence of
# cluster_cleanup → ray_head_ensure → join_cluster_nodes calls in play.sh
# with a fail-loud, idempotent preflight.
#
# Stages (each must succeed; non-zero exit aborts the run):
#   1. cleanup.sh --strict [--include-ray]    # verified clean
#   2. ray_head_ensure.sh                             # head reachable
#   3. join_cluster_nodes.sh                          # workers attached; for
#      PX4_PROFILE=1, ALSO re-syncs the repo and health-gates every
#      reachable node's advertised px4_slot resource on EVERY run (not just
#      newly-joining nodes) via compute_px4_slots.py's functional import/
#      binary checks -- a node that's unreachable or fails that check
#      automatically advertises px4_slot=0 and is simply never scheduled a
#      PX4/Gazebo worker, no manual exclude list needed.
#   4. Python ray health check: ≥ MIN_CPUS CPUs, ≥ MIN_NODES alive nodes
#   5. px4_slot capacity report (only when PX4_PROFILE=1) -- reads back what
#      stage 3 already decided (no new SSH calls); fails only if zero nodes
#      ended up px4-capable.
#
# Env:
#   MIN_CPUS      — minimum total cluster CPUs (default: 32; PROD: 200)
#   MIN_NODES     — minimum alive Ray nodes   (default: 4;  PROD: 20)
#   INCLUDE_RAY   — set to 1 to stop+restart Ray as part of cleanup
#   SKIP_HEAD     — set to 1 to skip head bootstrap (already running)
#   SKIP_JOIN     — set to 1 to skip worker re-join sweep
#   PX4_PROFILE   — set to 1 to enable px4_slot health-gating in stage 3 and
#                   the capacity report in stage 5 -- off by default so
#                   plain analytical-backend runs are unaffected by a stack
#                   they don't need.
#
# Exit codes:
#   0  — cluster is clean AND meets minimum size; training may start.
#   2  — cleanup failed strict verification.
#   3  — Ray head unreachable.
#   4  — node-join sweep failed.
#   5  — cluster size below MIN_CPUS / MIN_NODES.
#   6  — Python health check failed for other reasons.
#   7  — zero nodes advertise a usable px4_slot (stage 5 only).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/nodes.sh"
MIN_CPUS="${MIN_CPUS:-32}"
MIN_NODES="${MIN_NODES:-4}"
INCLUDE_RAY="${INCLUDE_RAY:-0}"
SKIP_HEAD="${SKIP_HEAD:-0}"
SKIP_JOIN="${SKIP_JOIN:-0}"
PX4_PROFILE="${PX4_PROFILE:-0}"

echo "════════════════════════════════════════════════════════════════"
echo " cluster preflight — MIN_CPUS=$MIN_CPUS MIN_NODES=$MIN_NODES"
echo "════════════════════════════════════════════════════════════════"

# ── Stage 1: strict cleanup ──────────────────────────────────────────────
echo
echo "[preflight] stage 1/5 — cleanup.sh --strict"
cleanup_args=(--strict)
if [[ "$INCLUDE_RAY" == "1" ]]; then
    cleanup_args+=(--include-ray)
fi
if ! bash "$SCRIPT_DIR/cleanup.sh" "${cleanup_args[@]}"; then
    echo "[preflight] FAIL: cluster cleanup did not verify clean." >&2
    exit 2
fi

# ── Stage 2: ray head ────────────────────────────────────────────────────
if [[ "$SKIP_HEAD" != "1" ]]; then
    echo
    echo "[preflight] stage 2/5 — ray_head_ensure.sh"
    if ! bash "$SCRIPT_DIR/ray_head_ensure.sh"; then
        echo "[preflight] FAIL: Ray head is unreachable." >&2
        exit 3
    fi
else
    echo "[preflight] stage 2/5 — SKIPPED (SKIP_HEAD=1)"
fi

# ── Stage 3: join workers ────────────────────────────────────────────────
if [[ "$SKIP_JOIN" != "1" ]]; then
    echo
    echo "[preflight] stage 3/5 — join_cluster_nodes.sh"
    if ! bash "$SCRIPT_DIR/join_cluster_nodes.sh"; then
        echo "[preflight] FAIL: worker re-join sweep returned non-zero." >&2
        exit 4
    fi
else
    echo "[preflight] stage 3/5 — SKIPPED (SKIP_JOIN=1)"
fi

# ── Stage 4: size & health validation ────────────────────────────────────
echo
echo "[preflight] stage 4/5 — ray cluster health check"
python3 - <<PYEOF
import sys
try:
    import ray
    ray.init(address="auto", ignore_reinit_error=True, logging_level="WARNING")
    total = int(ray.cluster_resources().get("CPU", 0))
    avail = int(ray.available_resources().get("CPU", 0))
    nodes = ray.nodes()
    alive = sum(1 for n in nodes if n.get("Alive", False))
    print(f"[preflight] ray cluster: total_cpus={total} available_cpus={avail} alive_nodes={alive}")
    min_cpus = $MIN_CPUS
    min_nodes = $MIN_NODES
    if total < min_cpus:
        print(f"[preflight] FAIL: only {total} total CPUs (need ≥ {min_cpus})", file=sys.stderr)
        sys.exit(5)
    if alive < min_nodes:
        print(f"[preflight] FAIL: only {alive} alive nodes (need ≥ {min_nodes})", file=sys.stderr)
        sys.exit(5)
    print("[preflight] OK: cluster meets minimum-size threshold.")
    ray.shutdown()
except SystemExit:
    raise
except Exception as exc:
    print(f"[preflight] FAIL: ray health check raised: {exc}", file=sys.stderr)
    sys.exit(6)
PYEOF
rc=$?
if [[ $rc -ne 0 ]]; then
    exit $rc
fi

# ── Stage 5: px4_slot capacity report (opt-in) ───────────────────────────
if [[ "$PX4_PROFILE" == "1" ]]; then
    echo
    echo "[preflight] stage 5/5 — px4_slot capacity report"
    # The actual health-gating -- repo sync + compute_px4_slots.py's
    # functional import/binary checks -- already happened in stage 3
    # (join_cluster_nodes.sh), which sets each node's advertised px4_slot
    # resource to 0 if it can't actually run a PX4/Gazebo worker right now
    # (stale venv, missing PX4/gz/ns-3 binaries, failed sync, unreachable).
    # This stage just reads back Ray's live view of that decision -- no new
    # SSH round-trips -- and fails loud only if NO node ended up usable.
    # A single excluded node (e.g. 192.168.1.29's periodically-full shared
    # multi-tenant disk -- see cluster/lib/nodes.sh) is expected and handled
    # automatically here, not a failure condition: ppo/train_sar.py's
    # finetune_workers auto-sizing reads this same live px4_slot total, so
    # excluded nodes are simply never scheduled a worker in the first place.
    python3 - <<PYEOF
import sys
try:
    import ray
    ray.init(address="auto", ignore_reinit_error=True, logging_level="WARNING")
    nodes = [n for n in ray.nodes() if n.get("Alive")]
    total_slots = int(sum(n.get("Resources", {}).get("px4_slot", 0) for n in nodes))
    capable = sum(1 for n in nodes if n.get("Resources", {}).get("px4_slot", 0) > 0)
    print(f"[preflight] px4_slot capacity: {total_slots} slot(s) across {capable}/{len(nodes)} alive node(s).")
    ray.shutdown()
    if total_slots <= 0:
        print("[preflight] FAIL: zero nodes advertise a usable px4_slot -- nothing can run PX4/Gazebo workers.", file=sys.stderr)
        print("[preflight] Check join_cluster_nodes.sh output above for per-node exclusion reasons.", file=sys.stderr)
        sys.exit(7)
except SystemExit:
    raise
except Exception as exc:
    print(f"[preflight] FAIL: px4_slot capacity check raised: {exc}", file=sys.stderr)
    sys.exit(7)
PYEOF
    rc=$?
    if [[ $rc -ne 0 ]]; then
        exit $rc
    fi
    echo "[preflight] OK: at least one node is px4-capable."
else
    echo
    echo "[preflight] stage 5/5 — SKIPPED (PX4_PROFILE=0, analytical backend only)"
fi

echo
echo "════════════════════════════════════════════════════════════════"
echo " PREFLIGHT PASSED — cluster is clean and healthy"
echo "════════════════════════════════════════════════════════════════"
