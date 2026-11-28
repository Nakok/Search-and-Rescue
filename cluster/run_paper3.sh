#!/usr/bin/env bash
# run_paper3.sh -- paper 3 end to end on the cluster, unattended (docs/paper3.md). Re-running it continues where it stopped.
#
#   1. checks     tests, the configuration, the ns-3 program and the Godot project build
#   2. ns-3       calibrate paper 2's tiers in ns-3 LENA and build the packet banks (skipped when data/ns3/ holds them)
#   3. sync       push code + banks + builds to every worker (cluster/sync_repo.sh), then check every worker runs the same code
#   4. train      the ten cells (5 tiers x N = 3, 6) x seeds, no protocol: a finished run is skipped, an interrupted one resumed
#   5. study      CPPO and the lawnmower, every tier x protocol arm (none / observation / action / both, each +/- FEC), flown in Godot 4
#   6. validate   the bank against ns-3 in lockstep on a subset (N = 6 medium and harsh, N = 3 harsh; none and both)
#
#   SEEDS="42" STEPS=2000000 EPISODES=30 cluster/run_paper3.sh       overrides (defaults: config/paper3.toml, 30 episodes)
#   STAGES="study validate" cluster/run_paper3.sh                    only some stages
#
# Logs: logs/paper3/pipeline_<ts>.log; runs under logs/paper3/<cell>/seed_<s>/run_<ts>/; results in logs/paper3/study/results.md and
# logs/paper3/study_live/results.md.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export SAR_CONFIG="${SAR_CONFIG:-config/paper3.toml}"
export PATH="$PWD/.venv/bin:$PATH"
# The head is AVX-only: an inherited MKL_ENABLE_INSTRUCTIONS=AVX2 / MKL_DEBUG_CPU_TYPE kills the first policy forward ("Illegal instruction").
unset MKL_DEBUG_CPU_TYPE OMP_NUM_THREADS MKL_NUM_THREADS
export MKL_ENABLE_INSTRUCTIONS=SSE4_2 MKL_CBWR=COMPATIBLE
export SAR_STRICT_RESUME=1
PY=".venv/bin/python"
LOGROOT="$($PY -m ops get run.log_root | tr -d '"')"
mkdir -p "$LOGROOT"
LOG="$LOGROOT/pipeline_$(date +%Y%m%d_%H%M%S).log"
log() { echo "[paper3 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
step() { local name="$1"; shift; log "START $name"; "$@" 2>&1 | tee -a "$LOG"; local rc=${PIPESTATUS[0]}; log "END   $name rc=$rc"; return $rc; }
want() { [[ " ${STAGES:-checks ns3 sync train study validate} " == *" $1 "* ]]; }

CELLS="$($PY -c 'from ppo.config import CELLS; print(" ".join(CELLS))')"
SEEDS="${SEEDS:-$($PY -m ops get run.seeds | tr -d '[],')}"
STEPS="${STEPS:-$($PY -m ops get run.timesteps)}"
EPISODES="${EPISODES:-30}"
log "cells: $CELLS | seeds: $SEEDS | $STEPS steps each | study: $EPISODES episodes per setting | log root $LOGROOT"

if want checks; then
    step "tests" $PY -m pytest -q -p no:cacheprovider || { log "tests failed: stopping"; exit 1; }
    step "configuration" $PY -m ops validate || exit 1
    step "ns-3 program" make -C simulation/ns3 || exit 1
    step "Godot project" dotnet build simulation/godot/P3Flight.csproj -c Debug -nologo -v q || exit 1
fi

if want ns3; then
    if [[ ! -f data/ns3/calibration.json ]]; then
        step "ns-3 calibration (paper 2's tier table)" $PY -m simulation.ns3.bank calibrate --ray || exit 1
    fi
    if [[ ! -f data/ns3/n3/meta.json || ! -f data/ns3/n6/meta.json ]]; then
        step "ns-3 banks" $PY -m simulation.ns3.bank build --ray || exit 1
    fi
    step "ns-3 calibration and banks consistent" $PY -m simulation.ns3.bank verify || { log "the banks do not match the calibration or this code: rebuild them (docs/paper3.md)"; exit 1; }
    $PY -m simulation.ns3.bank stats | tee -a "$LOG"
fi

if want sync; then
    # a node that cannot be synced (a full disk: 192.168.1.29 is shared with other users) must not stop the run: the check below lists every node that
    # is not ready and fails only when more than MAX_STALE_NODES (default 3) run other code, more than MAX_STUDY_GAP_NODES (default 4) cannot fly the study, or too few remain; training drops a node on other code, the study skips it
    step "sync workers" bash cluster/sync_repo.sh || log "WARNING: some nodes did not sync (listed above); the worker check decides whether enough are ready"
    step "worker check (code, ns-3, banks, Godot)" $PY cluster/check_study.py || { log "too many workers out of date or broken: nothing started"; exit 1; }
fi

complete() {
    local dir="$1" cell="$2" seed="$3"
    [[ -f "$dir/sar_detection_matrix_summary.json" && -f "$dir/best_model_seed${seed}.pt" ]] &&
        $PY -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(not any(x.get("status") == "ok" and x.get("experiment") == sys.argv[2] and x.get("seed") == int(sys.argv[3]) and x.get("timesteps", 0) >= int(sys.argv[4]) for x in d.get("experiments", [])))' "$dir/sar_detection_matrix_summary.json" "$cell" "$seed" "$STEPS"
}

if want train; then
    FAILED=0
    for CELL in $CELLS; do
        for S in $SEEDS; do
            RUN_DIR="$(ls -d "$LOGROOT/$CELL"/seed_"$S"/run_* 2>/dev/null | sort | tail -n 1 || true)"
            MODE="fresh"
            CONFIG_ARGS=(--set "run.seeds=[$S]" --set "run.experiment=\"$CELL\"" --set "run.timesteps=$STEPS")
            if [[ -n "$RUN_DIR" ]]; then
                if complete "$RUN_DIR" "$CELL" "$S"; then
                    log "$CELL seed $S already trained: $RUN_DIR"
                    continue
                fi
                if [[ -f "$RUN_DIR/trainer_state_seed${S}.pt" ]]; then
                    MODE="resume"
                else
                    RUN_DIR="$LOGROOT/$CELL/seed_$S/run_$(date +%Y%m%d_%H%M%S)"
                fi
            else
                RUN_DIR="$LOGROOT/$CELL/seed_$S/run_$(date +%Y%m%d_%H%M%S)"
            fi
            mkdir -p "$RUN_DIR"
            $PY -m ops "${CONFIG_ARGS[@]}" snapshot "$RUN_DIR" >/dev/null || { log "could not record configuration in $RUN_DIR"; exit 1; }
            for ATTEMPT in 1 2 3; do
                CMD=($PY -m ppo.train_sar --experiment "$CELL" --seed "$S" --timesteps "$STEPS" --log-dir "$RUN_DIR")
                [[ "$MODE" == "resume" || "$ATTEMPT" -gt 1 ]] && CMD+=(--resume-from-crash)
                if step "train $CELL seed $S (attempt $ATTEMPT)" "${CMD[@]}" && complete "$RUN_DIR" "$CELL" "$S"; then
                    break
                fi
                if [[ "$ATTEMPT" -lt 3 ]]; then log "$CELL seed $S stopped early: resuming in 60 s"; sleep 60
                else log "$CELL seed $S failed 3 times"; FAILED=$((FAILED + 1)); fi
            done
        done
    done
    [[ "$FAILED" -eq 0 ]] || { log "$FAILED training run(s) failed: the study needs every cell x seed; fix and re-run"; exit 1; }
fi

if want study; then
    step "study (Godot 4 + ns-3 bank)" $PY -m ppo.study --root "$LOGROOT" --seeds $SEEDS --episodes "$EPISODES" --physics godot --ray || exit 1
fi
if want validate; then
    step "bank vs ns-3 in lockstep" $PY -m ppo.study --root "$LOGROOT" --seeds $SEEDS --episodes 4 --physics godot --validate-live --ray || exit 1
fi
log "done. Results: $LOGROOT/study/results.md, $LOGROOT/study_live/results.md"
