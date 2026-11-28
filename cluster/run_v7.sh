#!/usr/bin/env bash
# run_v7.sh -- paper 3 v7 (the realistic network, docs/paper3_v7_plan.md) end to end on the cluster, unattended. Re-running continues where it stopped.
#
#   1. checks    tests, the configuration, the ns-3 programs and the Godot project build
#   2. curve     the detection curve from the FINISHED person detector (node $DETECTOR_HOST, ~/v7_detector): data/v7/detection_curve.json.
#                Training must not start on the placeholder curve: this stage stops the run until the detector has finished.
#   3. network   the v7 calibration and banks must exist and agree with this ns-3 program; banks whose mission uploads are not the block
#                sweep's size are REBUILT here (~5 h, resumable)
#   4. sync      push code + banks + builds to every worker, then check how many run this code with the banks (and Godot for the study)
#   5. train     the ten v7 cells (5 tiers x N = 3, 6) x seeds, 80-minute missions in the 3 km search area, trained on the adaptive transport:
#                two runs at a time (TRAIN_SLOTS), 100 Ray workers each (WORKERS_PER_RUN); each run's log is <run dir>/train.log; a finished
#                run is skipped, an interrupted one resumed
#   6. study     CPPO, the lawnmower and the untrained network, every tier x arm (adaptive + paper 1's none / observation / action / both, each
#                +/- FEC), 30 held-out 80-minute missions per setting, flown in Godot 4 over the held-out bank runs
#   7. validate  the banks against ns-3 in lockstep for the TRAINED policies (N = 6 medium / harsh, N = 3 harsh / extreme; adaptive and none)
#
#   SEEDS="42" STEPS=2000000 EPISODES=30 cluster/run_v7.sh        overrides (defaults: config/paper3.toml seeds, 3 M steps, 30 episodes)
#   TRAIN_SLOTS=2 WORKERS_PER_RUN=100                              training runs at once x Ray workers per run (the validated 400 envs per run)
#   STAGES="study validate" cluster/run_v7.sh                     only some stages
#   EXCLUDE_NODES="192.168.1.29 192.168.1.36"                      nodes the sync skips (shared, full /home)
#
# Logs: logs/v7/pipeline_<ts>.log; runs under logs/v7/<cell>/seed_<s>/run_<ts>/; results in logs/v7/study/results.md, logs/v7/study_live/results.md.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export SAR_CONFIG="${SAR_CONFIG:-config/paper3.toml}"
export PATH="$PWD/.venv/bin:$PATH"
unset MKL_DEBUG_CPU_TYPE OMP_NUM_THREADS MKL_NUM_THREADS       # the head is AVX-only (an inherited AVX2 MKL setting kills the first policy forward)
export MKL_ENABLE_INSTRUCTIONS=SSE4_2 MKL_CBWR=COMPATIBLE
export SAR_STRICT_RESUME=1
PY=".venv/bin/python"
LOGROOT="${LOGROOT:-logs/v7}"
mkdir -p "$LOGROOT"
LOG="$LOGROOT/pipeline_$(date +%Y%m%d_%H%M%S).log"
log() { echo "[v7 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
step() { local name="$1"; shift; log "START $name"; "$@" 2>&1 | tee -a "$LOG"; local rc=${PIPESTATUS[0]}; log "END   $name rc=$rc"; return $rc; }
want() { [[ " ${STAGES:-checks curve network sync train study validate} " == *" $1 "* ]]; }

CELLS="$($PY -c 'from ppo.config import V7_CELLS; print(" ".join(V7_CELLS))')"
SEEDS="${SEEDS:-$($PY -m ops get run.seeds | tr -d '[],')}"
STEPS="${STEPS:-$($PY -m ops get run.timesteps)}"
EPISODES="${EPISODES:-30}"
DETECTOR_HOST="${DETECTOR_HOST:-192.168.1.40}"
log "cells: $CELLS | seeds: $SEEDS | $STEPS steps each | 80-minute missions | study: $EPISODES episodes per setting | log root $LOGROOT"

if want checks; then
    step "tests" $PY -m pytest -q -p no:cacheprovider || { log "tests failed: stopping"; exit 1; }
    step "configuration" $PY -m ops validate || exit 1
    step "ns-3 programs" make -C simulation/ns3 all || exit 1
    step "Godot project" dotnet build simulation/godot/P3Flight.csproj -c Debug -nologo -v q || exit 1
fi

if want curve; then
    if ! ssh -o BatchMode=yes "odero@$DETECTOR_HOST" 'grep -q DONE ~/v7_detector/train.log'; then
        log "the person detector on $DETECTOR_HOST has not finished (~/v7_detector/train.log has no DONE): training must not start on the placeholder curve. Re-run when it has."
        exit 1
    fi
    if ! $PY -c 'import json,sys; d=json.load(open("data/v7/detection_curve.json")); sys.exit("final" not in d.get("source",""))' 2>/dev/null; then
        step "detection curve (final detector)" ssh -o BatchMode=yes "odero@$DETECTOR_HOST" \
            'cd ~/v7_detector && OMP_NUM_THREADS=12 MKL_ENABLE_INSTRUCTIONS=SSE4_2 ~/PPO_DEPLOY/.venv/bin/python detection_curve.py --weights runs/person_yolov9t/weights/best.pt --visdrone visdrone --out curve_final.json --label "final"' || exit 1
        scp -q "odero@$DETECTOR_HOST:~/v7_detector/curve_final.json" data/v7/detection_curve.json || exit 1
    fi
    $PY -c 'import json; d=json.load(open("data/v7/detection_curve.json")); print("detection curve:", d["source"], "| recall at 11 px:", round(__import__("numpy").interp(11.1, d["px"], d["recall"]), 3), "| precision", round(d["precision"], 3))' | tee -a "$LOG"
fi

if want network; then
    [[ -f data/v7/calibration.json && -f data/v7/bank/MANIFEST.json ]] || { log "no v7 calibration / banks: python -m simulation.ns3.v7_bank calibrate && python -m simulation.ns3.v7_bank build (docs/paper3_v7_plan.md)"; exit 1; }
    # The banks must measure mission uploads of the size the block sweep sends (ppo.config.V7_MISSION_ITEMS). If not, rebuild them: all
    # 560 ns-3 runs (30 min each, ~5 h on the cluster); finished runs are cached in data/v7/runs, so an interrupted rebuild resumes.
    if ! $PY -c 'import json,sys; from ppo.config import V7_MISSION_ITEMS as K; m=json.load(open("data/v7/bank/MANIFEST.json")); sys.exit(m.get("mission_items") != K)'; then
        log "the banks measured another mission-upload size than the block sweep sends: rebuilding them with ns-3 (~5 h)"
        step "rebuild banks (ns-3, mission uploads of the block sweep's size)" $PY -m simulation.ns3.v7_bank build || { log "bank rebuild failed: re-run (finished runs are cached)"; exit 1; }
    fi
    $PY - <<'EOF' 2>&1 | tee -a "$LOG" || exit 1
import hashlib, json, sys
from pathlib import Path
cal = json.loads(Path("data/v7/calibration.json").read_text())
man = json.loads(Path("data/v7/bank/MANIFEST.json").read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
bad = []
from ppo.config import V7_MISSION_ITEMS
if man.get("mission_items") != V7_MISSION_ITEMS:
    bad.append(f"the banks measured {man.get('mission_items')}-waypoint uploads, the block sweep sends {V7_MISSION_ITEMS}")
if cal["binary_sha256"] != sha("simulation/ns3/build/v7_lte"):
    bad.append("the ns-3 program changed since the calibration")
if man["calibration_sha256"] != sha("data/v7/calibration.json"):
    bad.append("the banks were built from another calibration")
bad += [f"bank {f} changed" for f, h in man["files"].items() if sha(Path("data/v7/bank") / f) != h]
if bad:
    print("v7 network NOT consistent:", *bad, sep="\n  "); sys.exit(1)
print(f"v7 network consistent: calibration + {len(man['files'])} bank files match this ns-3 program")
EOF
    $PY -m simulation.ns3.v7_bank stats | tee -a "$LOG"
fi

if want sync; then
    step "sync workers" bash cluster/sync_repo.sh || log "WARNING: some nodes did not sync (listed above); the worker check decides whether enough are ready"
    step "worker check (code, v7 banks, Godot)" $PY - <<'EOF' || { log "too few workers ready: nothing started"; exit 1; }
import sys
import ray
from ppo.study_v7 import capable_capacity
ray.init(address="auto", logging_level="ERROR")
cap = capable_capacity("godot", live=True)
print(f"{len(cap)} nodes ready for training, the study and the live validation ({sum(cap.values())} free cores)")
sys.exit(0 if len(cap) >= 12 else 1)
EOF
fi

complete() {
    local dir="$1" cell="$2" seed="$3"
    [[ -f "$dir/sar_detection_matrix_summary.json" && -f "$dir/best_model_seed${seed}.pt" ]] &&
        $PY -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(not any(x.get("status") == "ok" and x.get("experiment") == sys.argv[2] and x.get("seed") == int(sys.argv[3]) and x.get("timesteps", 0) >= int(sys.argv[4]) for x in d.get("experiments", [])))' "$dir/sar_detection_matrix_summary.json" "$cell" "$seed" "$STEPS"
}

# One training run (cell, seed): fresh, resumed, or skipped when finished; 3 attempts. Writes "<cell> <seed>" to $FAILED_LIST on failure.
train_one() {
    local CELL="$1" S="$2" RUN_DIR MODE="fresh" ATTEMPT
    RUN_DIR="$(ls -d "$LOGROOT/$CELL"/seed_"$S"/run_* 2>/dev/null | sort | tail -n 1 || true)"
    local CONFIG_ARGS=(--set "run.seeds=[$S]" --set "run.experiment=\"$CELL\"" --set "run.timesteps=$STEPS" --set "run.log_root=\"$LOGROOT\"")
    if [[ -n "$RUN_DIR" ]]; then
        if complete "$RUN_DIR" "$CELL" "$S"; then
            log "$CELL seed $S already trained: $RUN_DIR"
            return 0
        fi
        if [[ -f "$RUN_DIR/trainer_state_seed${S}.pt" ]]; then MODE="resume"; else RUN_DIR="$LOGROOT/$CELL/seed_$S/run_$(date +%Y%m%d_%H%M%S)_$$"; fi
    else
        RUN_DIR="$LOGROOT/$CELL/seed_$S/run_$(date +%Y%m%d_%H%M%S)_$$"
    fi
    mkdir -p "$RUN_DIR"
    $PY -m ops "${CONFIG_ARGS[@]}" snapshot "$RUN_DIR" >/dev/null || { log "could not record configuration in $RUN_DIR"; echo "$CELL $S" >> "$FAILED_LIST"; return 1; }
    for ATTEMPT in 1 2 3; do
        local CMD=($PY -m ppo.train_sar --experiment "$CELL" --seed "$S" --timesteps "$STEPS" --log-dir "$RUN_DIR")
        [[ "$MODE" == "resume" || "$ATTEMPT" -gt 1 ]] && CMD+=(--resume-from-crash)
        # each run's own log (two runs share the pipeline log; their [iter] lines would interleave)
        log "START train $CELL seed $S (attempt $ATTEMPT) -> $RUN_DIR/train.log"
        "${CMD[@]}" >> "$RUN_DIR/train.log" 2>&1
        local rc=$?
        log "END   train $CELL seed $S (attempt $ATTEMPT) rc=$rc"
        if [[ $rc -eq 0 ]] && complete "$RUN_DIR" "$CELL" "$S"; then return 0; fi
        if [[ "$ATTEMPT" -lt 3 ]]; then log "$CELL seed $S stopped early: resuming in 60 s"; sleep 60; fi
    done
    log "$CELL seed $S failed 3 times"
    echo "$CELL $S" >> "$FAILED_LIST"
    return 1
}

if want train; then
    # TRAIN_SLOTS runs at once, each on WORKERS_PER_RUN Ray workers (x 4 envs): the configuration the 2026-11-27 probes validated (400 envs,
    # ~117 updates in 3 M steps), two at a time to fill the cluster (~1.8 h per run, ~27 h for 30 runs).
    TRAIN_SLOTS="${TRAIN_SLOTS:-2}"
    WORKERS_PER_RUN="${WORKERS_PER_RUN:-100}"
    export SAR_CONFIG_SET="${SAR_CONFIG_SET:+$SAR_CONFIG_SET;}cluster.ray_workers=$WORKERS_PER_RUN;cluster.torch_threads=$(( 8 / TRAIN_SLOTS > 0 ? 8 / TRAIN_SLOTS : 1 ))"
    FAILED_LIST="$LOGROOT/failed_runs_$(date +%Y%m%d_%H%M%S).txt"
    : > "$FAILED_LIST"
    log "training: $TRAIN_SLOTS runs at a time, $WORKERS_PER_RUN workers each ($SAR_CONFIG_SET)"
    JOBS=()
    for CELL in $CELLS; do for S in $SEEDS; do JOBS+=("$CELL $S"); done; done
    for J in "${JOBS[@]}"; do
        while [[ "$(jobs -rp | wc -l)" -ge "$TRAIN_SLOTS" ]]; do wait -n; done
        train_one $J &
        sleep 30                                 # stagger the drivers' Ray start-up
    done
    wait
    FAILED=$(grep -c . "$FAILED_LIST" || true)
    [[ "$FAILED" -eq 0 ]] || { log "$FAILED training run(s) failed ($FAILED_LIST): the study needs every cell x seed; fix and re-run"; exit 1; }
    unset SAR_CONFIG_SET
fi

if want study; then
    step "study (Godot 4 + v7 banks)" $PY -m ppo.study_v7 --root "$LOGROOT" --seeds $SEEDS --episodes "$EPISODES" --physics godot --ray || exit 1
fi
if want validate; then
    step "banks vs ns-3 in lockstep (trained policies)" $PY -m ppo.study_v7 --root "$LOGROOT" --seeds $SEEDS --validate-live --episodes 6 --physics analytic --ray || exit 1
fi
log "done. Results: $LOGROOT/study/results.md, $LOGROOT/study_live/results.md"
