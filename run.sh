#!/usr/bin/env bash
# run.sh — single-project SAR runner (thin wrapper around play.sh).
#
# Usage:
#   ./run.sh                                          # all SAR experiments, this project
#   ./run.sh --experiment sar_realistic_lte           # single experiment
#   ./run.sh --experiment sar_no_lte --smoke          # quick smoke test
#   ./run.sh --eval --experiment sar_realistic_lte    # evaluate instead of train
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/play.sh" --this-project "$@"
