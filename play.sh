#!/usr/bin/env bash
# play.sh — single-repo sequential runner for the dual-drone (d3 + d6)
# detection-only PPO matrix.  All experiments run from this directory only;
# the legacy two-project (PPO_3_LTE + PPO_6_LTE) split has been retired.
#
# Usage:
#   ./play.sh                                # full matrix (66 experiments: 2 ideal + 4 severities × 6 behaviours × {d3,d6} + 16 TOD × sensor × {d3,d6})
#   ./play.sh --experiment ideal_d3          # one experiment
#   ./play.sh --drone-count 3                # only d3 presets
#   ./play.sh --drone-count 6                # only d6 presets
#   ./play.sh --timesteps 1000000            # training budget per experiment-seed
#   ./play.sh --two-seeds                    # add a second seed (default: single seed)
#   ./play.sh --eval                         # run evaluator instead of trainer
#   ./play.sh --list                         # list experiment names
#   ./play.sh --resume                       # skip already-completed experiments (reads per-exp JSON)
#   ./play.sh --seed 43                      # use seed 43 → logs under logs/seed_43/run_*/
#
# Log directory layout:
#   logs/seed_42/run_20260506_101530/   ← default for one execution
#   logs/seed_43/run_20260506_111012/   ← next execution gets a new run dir
#   logs/custom/    ← explicit override via --log-dir custom
#
# Multi-seed workflow:
#   ./play.sh --timesteps 2000000 --seed 42 && ./play.sh --timesteps 2000000 --seed 43
#   Results land in logs/seed_42/ and logs/seed_43/ for later averaging.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

MODE="train"
EXPERIMENT=""
SEED="42"
# Default training budget: 2M steps per experiment × 66 experiments ≈ 37 h on
# the 28-node/256-env cluster.  Override with --timesteps for smokes or longer
# convergence runs.  Matrix = 2 ideal + 48 LTE×drone×behaviour + 16 TOD×sensor×drone.
TIMESTEPS="2000000"
TWO_SEEDS="0"
LOG_DIR=""           # empty = auto-compute as logs/seed_${SEED}/run_<timestamp>
LOG_DIR_EXPLICIT="0" # set to 1 when --log-dir is given explicitly
LIST_ONLY="0"
DRONE_COUNT="both"
EXTRA_ARGS=()
RESUME="0"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --eval) MODE="eval"; shift ;;
        --experiment) EXPERIMENT="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --timesteps) TIMESTEPS="$2"; shift 2 ;;
        --two-seeds) TWO_SEEDS="1"; shift ;;
        --log-dir) LOG_DIR="$2"; LOG_DIR_EXPLICIT="1"; shift 2 ;;
        --drone-count) DRONE_COUNT="$2"; shift 2 ;;
        --list) LIST_ONLY="1"; shift ;;
        --resume) RESUME="1"; shift ;;
        # Legacy flags retained for backward compatibility (silently ignored).
        --all-experiments|--lte-impact-only|--this-project|--all-projects|--fresh-start|--reuse-artifacts|--no-bootstrap-cluster|--wait-cluster|--no-wait-cluster|--ns3-validate-after|--no-ns3-validate-after) shift ;;
        --num-workers|--min-nodes|--ns3-validation-timesteps|--ns3-validation-workers|--ns3-validation-experiment|--bad-node-ips|--ns3-pin-node-ip|--ray-head-ip|--ray-head-port) shift 2 ;;
        --help|-h)
            sed -n '2,15p' "$0"
            exit 0
            ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done

# ── Auto-compute log directory from seed (unless --log-dir was given) ────────
if [[ "$LOG_DIR_EXPLICIT" == "0" ]]; then
    SEED_ROOT="logs/seed_${SEED}"
    if [[ "$RESUME" == "1" ]]; then
        LAST_RUN="$(find "$SEED_ROOT" -mindepth 1 -maxdepth 1 -type d -name 'run_*' 2>/dev/null | sort | tail -n 1 || true)"
        if [[ -n "$LAST_RUN" ]]; then
            LOG_DIR="$LAST_RUN"
        else
            RUN_ID="run_$(date +%Y%m%d_%H%M%S)"
            LOG_DIR="${SEED_ROOT}/${RUN_ID}"
        fi
    else
        RUN_ID="run_$(date +%Y%m%d_%H%M%S)"
        LOG_DIR="${SEED_ROOT}/${RUN_ID}"
    fi
fi

if [[ -d .venv ]]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
fi

# ── Pre-run cluster preflight (May 2026 — fail-loud) ─────────────────────────
# Single entry point that GUARANTEES the cluster is healthy before training:
#   1. cluster_cleanup.sh --strict   (kills stale daemons/sockets, verifies)
#   2. ray_head_ensure.sh            (bootstrap / verify head on 192.168.1.20)
#   3. join_cluster_nodes.sh         (re-join missing workers)
#   4. ray health check              (≥ MIN_CPUS CPUs, ≥ MIN_NODES alive)
#
# CLEAN_RAY=1 → also stop+restart Ray as part of cleanup.
# MIN_CPUS / MIN_NODES → override default minimum thresholds (32 / 4).
# FORCE_RUN=1 → bypass preflight failure (NOT recommended for production).
PREFLIGHT_INCLUDE_RAY="${CLEAN_RAY:-0}"
echo "[play] running cluster preflight (strict)…"
if INCLUDE_RAY="$PREFLIGHT_INCLUDE_RAY" \
   MIN_CPUS="${MIN_CPUS:-32}" \
   MIN_NODES="${MIN_NODES:-4}" \
   bash scripts/cluster_preflight.sh; then
    echo "[play] cluster preflight OK."
else
    rc=$?
    if [[ "${FORCE_RUN:-0}" == "1" ]]; then
        echo "[play] WARN: preflight failed (rc=$rc) but FORCE_RUN=1 set — proceeding anyway." >&2
    else
        echo "[play] FATAL: cluster preflight failed (rc=$rc).  Set FORCE_RUN=1 to override." >&2
        exit $rc
    fi
fi


if [[ "$LIST_ONLY" == "1" ]]; then
    python3 - <<'PY'
from PPO.sar.experiments import (
    IDEAL_EXPERIMENTS,
    LTE_IMPACT_EXPERIMENTS_D3,
    LTE_IMPACT_EXPERIMENTS_D6,
    TOD_EXPERIMENTS,
)
print("# ideal baselines:")
for e in IDEAL_EXPERIMENTS:
    print(f"  {e}")
print("# d3 LTE experiments:")
for e in LTE_IMPACT_EXPERIMENTS_D3:
    print(f"  {e}")
print("# d6 LTE experiments:")
for e in LTE_IMPACT_EXPERIMENTS_D6:
    print(f"  {e}")
print("# TOD × sensor × drone experiments:")
for e in TOD_EXPERIMENTS:
    print(f"  {e}")
PY
    exit 0
fi

mkdir -p "$LOG_DIR"

if [[ "$MODE" == "eval" ]]; then
    if [[ -n "$EXPERIMENT" ]]; then
        python3 -m PPO.sar.eval_sar --experiments "$EXPERIMENT" --seed "$SEED" --log-dir "$LOG_DIR" "${EXTRA_ARGS[@]}"
    else
        python3 -m PPO.sar.eval_sar --seed "$SEED" --log-dir "$LOG_DIR" "${EXTRA_ARGS[@]}"
    fi
    exit 0
fi

CMD=(python3 -m PPO.sar.train_sar --seed "$SEED" --timesteps "$TIMESTEPS" --log-dir "$LOG_DIR" --drone-count "$DRONE_COUNT")
if [[ "$TWO_SEEDS" == "1" ]]; then
    CMD+=(--two-seeds)
fi
if [[ -n "$EXPERIMENT" ]]; then
    CMD+=(--experiment "$EXPERIMENT")
fi
if [[ "$RESUME" == "1" ]]; then
    CMD+=(--resume)
fi
CMD+=("${EXTRA_ARGS[@]}")

echo "[play] running: ${CMD[*]}"
echo "[play] log dir: ${LOG_DIR}"
# Driver runs on spark0 (Sandy Bridge with AVX).  Use AVX BLAS/VML for the
# driver — ~2-4x faster PPO updates than SSE4_2.  MKL_CBWR=COMPATIBLE
# prevents unsafe VML kernel dispatch on heterogeneous nodes.  Ray workers
# get their own MKL_ENABLE_INSTRUCTIONS=SSE4_2 + MKL_CBWR=COMPATIBLE via
# runtime_env.env_vars in ray_env_pool.py, protecting Sandy Bridge workers.
# OMP_NUM_THREADS is NOT set here: torch.set_num_threads(8) in train_one_seed
# controls the driver's MKL thread count for the PPO update.
export MKL_ENABLE_INSTRUCTIONS=SSE4_2
export MKL_CBWR=COMPATIBLE
"${CMD[@]}"

# Post-run summary: count ok/failed and SPS distribution.
SUMMARY_PATH="$LOG_DIR/sar_detection_matrix_summary.json"
if [[ -f "$SUMMARY_PATH" ]]; then
    python3 - "$SUMMARY_PATH" <<'PY' || true
import json, sys
d = json.load(open(sys.argv[1]))
exps = d.get("experiments", [])
ok = sum(1 for e in exps if e.get("status") == "ok")
fail = sum(1 for e in exps if e.get("status") == "failed")
print(f"[play] matrix complete: {ok} ok, {fail} failed (wall={d.get('wall_time_s',0):.1f}s)")
if fail:
    for e in exps:
        if e.get("status") == "failed":
            print(f"  FAIL {e.get('experiment')} seed={e.get('seed')}: {e.get('error')}")
sps = [e.get("mean_sps", 0) for e in exps if e.get("status") == "ok"]
if sps:
    print(f"[play] mean_sps: min={min(sps):.0f} max={max(sps):.0f} mean={sum(sps)/len(sps):.0f}")
    below = [e["experiment"] for e in exps if e.get("mean_sps", 0) < 1000 and e.get("status") == "ok"]
    if below:
        print(f"[play] below 1000 sps target: {below}")
PY
fi

echo "[play] completed"
