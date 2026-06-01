#!/usr/bin/env bash
# cluster_preflight.sh — single entrypoint that guarantees the Ray cluster
# is healthy BEFORE training starts.  Replaces the ad-hoc sequence of
# cluster_cleanup → ray_head_ensure → join_cluster_nodes calls in play.sh
# with a fail-loud, idempotent preflight.
#
# Stages (each must succeed; non-zero exit aborts the run):
#   1. cluster_cleanup.sh --strict [--include-ray]    # verified clean
#   2. ray_head_ensure.sh                             # head reachable
#   3. join_cluster_nodes.sh                          # workers attached
#   4. Python ray health check: ≥ MIN_CPUS CPUs, ≥ MIN_NODES alive nodes
#
# Env:
#   MIN_CPUS      — minimum total cluster CPUs (default: 32; PROD: 200)
#   MIN_NODES     — minimum alive Ray nodes   (default: 4;  PROD: 20)
#   INCLUDE_RAY   — set to 1 to stop+restart Ray as part of cleanup
#   SKIP_HEAD     — set to 1 to skip head bootstrap (already running)
#   SKIP_JOIN     — set to 1 to skip worker re-join sweep
#
# Exit codes:
#   0  — cluster is clean AND meets minimum size; training may start.
#   2  — cleanup failed strict verification.
#   3  — Ray head unreachable.
#   4  — node-join sweep failed.
#   5  — cluster size below MIN_CPUS / MIN_NODES.
#   6  — Python health check failed for other reasons.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MIN_CPUS="${MIN_CPUS:-32}"
MIN_NODES="${MIN_NODES:-4}"
INCLUDE_RAY="${INCLUDE_RAY:-0}"
SKIP_HEAD="${SKIP_HEAD:-0}"
SKIP_JOIN="${SKIP_JOIN:-0}"

echo "════════════════════════════════════════════════════════════════"
echo " cluster preflight — MIN_CPUS=$MIN_CPUS MIN_NODES=$MIN_NODES"
echo "════════════════════════════════════════════════════════════════"

# ── Stage 1: strict cleanup ──────────────────────────────────────────────
echo
echo "[preflight] stage 1/4 — cluster_cleanup.sh --strict"
cleanup_args=(--strict)
if [[ "$INCLUDE_RAY" == "1" ]]; then
    cleanup_args+=(--include-ray)
fi
if ! bash "$SCRIPT_DIR/cluster_cleanup.sh" "${cleanup_args[@]}"; then
    echo "[preflight] FAIL: cluster cleanup did not verify clean." >&2
    exit 2
fi

# ── Stage 2: ray head ────────────────────────────────────────────────────
if [[ "$SKIP_HEAD" != "1" ]]; then
    echo
    echo "[preflight] stage 2/4 — ray_head_ensure.sh"
    if ! bash "$SCRIPT_DIR/ray_head_ensure.sh"; then
        echo "[preflight] FAIL: Ray head is unreachable." >&2
        exit 3
    fi
else
    echo "[preflight] stage 2/4 — SKIPPED (SKIP_HEAD=1)"
fi

# ── Stage 3: join workers ────────────────────────────────────────────────
if [[ "$SKIP_JOIN" != "1" ]]; then
    echo
    echo "[preflight] stage 3/4 — join_cluster_nodes.sh"
    if ! bash "$SCRIPT_DIR/join_cluster_nodes.sh"; then
        echo "[preflight] FAIL: worker re-join sweep returned non-zero." >&2
        exit 4
    fi
else
    echo "[preflight] stage 3/4 — SKIPPED (SKIP_JOIN=1)"
fi

# ── Stage 4: size & health validation ────────────────────────────────────
echo
echo "[preflight] stage 4/4 — ray cluster health check"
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

echo
echo "════════════════════════════════════════════════════════════════"
echo " PREFLIGHT PASSED — cluster is clean and healthy"
echo "════════════════════════════════════════════════════════════════"
