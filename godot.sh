#!/usr/bin/env bash
set -euo pipefail

# godot.sh — launch one Godot process per agent (true per-agent star topology)
# Usage (run from project root or from the `godot` tmux pane):
#   ./godot.sh            # start default agents (godot, ue3, ue4)
#   ./godot.sh stop       # stop those godot instances
#   ./godot.sh status     # show running status / PIDs
# Environment overrides:
#   GODOT_BIN     - path to godot executable (default: godot-mono or godot)
#   NAMESPACES    - comma-separated list of netns to use (default: godot,ue3,ue4)
#   PPO_NO_NS3    - set to 1 to run in localhost mode (no network namespaces)
#   PPO_NUM_ENVS  - number of parallel environments (SubprocVecEnv instances)
#   PPO_BASE_PORT - base trainer port (default: 9876); each env uses base+i
#   PPO_NUM_AGENTS - number of agents (drones) per environment

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$PROJECT_ROOT/logs"
PID_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"

# Default namespaces (one per agent) — matches lte_topo.py stations
: ${NAMESPACES:="godot,ue3,ue4"}
IFS=',' read -r -a NS_ARR <<< "$NAMESPACES"

# Localhost mode (no ns-3): set PPO_NO_NS3=1 to skip network namespace checks
PPO_NO_NS3="${PPO_NO_NS3:-0}"
PPO_NUM_ENVS="${PPO_NUM_ENVS:-1}"
PPO_BASE_PORT="${PPO_BASE_PORT:-9876}"
PPO_NUM_AGENTS="${PPO_NUM_AGENTS:-${#NS_ARR[@]}}"

GODOT_BIN="${GODOT_BIN:-$(command -v godot-mono || command -v godot || true)}"
if [ -z "$GODOT_BIN" ]; then
  echo "ERROR: godot binary not found. Set GODOT_BIN or install godot/godot-mono." >&2
  exit 1
fi

# Helper to run ip netns exec with/without sudo depending on privileges
if [ "$(id -u)" -eq 0 ]; then
  SUDO=""
else
  SUDO="sudo"
fi

function ns_exists() {
  local ns="$1"
  $SUDO ip netns list 2>/dev/null | awk '{print $1}' | grep -qw "^${ns}$"
}

function ns_ip() {
  local ns="$1"
  local ip
  # LTE interface (lte-<ns>) or any non-lo interface
  for ifname in "lte-${ns}" "${ns}-eth0"; do
    ip=$($SUDO ip netns exec "$ns" ip -4 addr show "$ifname" 2>/dev/null | awk '/inet /{print $2}' | cut -d/ -f1 || true)
    if [ -n "$ip" ]; then
      echo "$ip"
      return
    fi
  done
  # Fallback: first non-loopback interface
  ip=$($SUDO ip netns exec "$ns" ip -4 addr show 2>/dev/null | awk '/inet / && !/127\.0\.0/' | head -1 | awk '{print $2}' | cut -d/ -f1 || true)
  echo "$ip"
}

function start_all_localhost() {
  # ── LOCALHOST MODE (no ns-3) ──────────────────────────────────────────────
  # Launch PPO_NUM_ENVS × PPO_NUM_AGENTS Godot instances on localhost.
  # Each environment group uses a different PPO_TRAINER_PORT.
  local num_envs="${PPO_NUM_ENVS}"
  local base_port="${PPO_BASE_PORT}"
  local num_agents="${PPO_NUM_AGENTS}"
  local total=$((num_envs * num_agents))

  echo "Starting ${total} Godot instances in LOCALHOST mode (${num_envs} envs × ${num_agents} agents, ports ${base_port}..${base_port}+$((num_envs - 1)))"

  # Best-effort: clear stale CLR debug pipes
  rm -f /tmp/clr-debug-pipe-* 2>/dev/null || true

  for env_idx in $(seq 0 $((num_envs - 1))); do
    local port=$((base_port + env_idx))
    for agent_idx in $(seq 0 $((num_agents - 1))); do
      local tag="env${env_idx}_a${agent_idx}"
      local log_file="$LOG_DIR/godot_${tag}.log"
      local pid_file="$PID_DIR/godot_${tag}.pid"

      # Kill previous instance if tracked
      if [ -f "$pid_file" ]; then
        local old_pid
        old_pid=$(cat "$pid_file" 2>/dev/null || true)
        if [ -n "$old_pid" ] && [ -d "/proc/$old_pid" ]; then
          kill "$old_pid" 2>/dev/null || true
          sleep 0.2
          [ -d "/proc/$old_pid" ] && kill -9 "$old_pid" 2>/dev/null || true
        fi
        rm -f "$pid_file" 2>/dev/null || true
      fi
      # Remove stale PID file
      if [ -f "$pid_file" ]; then
        local pid_val
        pid_val=$(cat "$pid_file" 2>/dev/null || true)
        if [ -n "$pid_val" ] && [ ! -d "/proc/$pid_val" ]; then
          rm -f "$pid_file" 2>/dev/null || true
        fi
      fi

      echo "[${tag}] launching Godot (env=${env_idx}, agent=${agent_idx}, port=${port}) -> ${log_file}"

      cd "$PROJECT_ROOT" && \
        PPO_NUM_DRONES=1 \
        PPO_AGENT_OFFSET="${agent_idx}" \
        PPO_TRAINER_HOST="127.0.0.1" \
        PPO_TRAINER_PORT="${port}" \
        DOTNET_EnableDiagnostics=0 \
        "${GODOT_BIN}" --headless --path "$PROJECT_ROOT" > "$log_file" 2>&1 &
      echo $! > "$pid_file"

      # Verify the process started
      sleep 0.4
      local pid_val
      pid_val=$(cat "$pid_file" 2>/dev/null || true)
      if [ -z "$pid_val" ] || [ ! -d "/proc/$pid_val" ]; then
        echo "[${tag}] godot process died immediately; retrying once"
        rm -f "$pid_file" 2>/dev/null || true
        sleep 0.3
        cd "$PROJECT_ROOT" && \
          PPO_NUM_DRONES=1 \
          PPO_AGENT_OFFSET="${agent_idx}" \
          PPO_TRAINER_HOST="127.0.0.1" \
          PPO_TRAINER_PORT="${port}" \
          DOTNET_EnableDiagnostics=0 \
          "${GODOT_BIN}" --headless --path "$PROJECT_ROOT" > "$log_file" 2>&1 &
        echo $! > "$pid_file"
      fi

      # Small delay between launches
      sleep 0.3
    done
  done

  echo "Started ${total} Godot instances (localhost mode). Monitor logs in $LOG_DIR (godot_env*_a*.log)."
}

function start_all_ns() {
  # ── NAMESPACE MODE (legacy ns-3) ──────────────────────────────────────────
  echo "Starting ${#NS_ARR[@]} Godot instances (one agent per process, namespace mode)"

  # Best-effort: clear stale CLR debug pipes left by previous godot-mono runs.
  rm -f /tmp/clr-debug-pipe-* 2>/dev/null || true

  for idx in "${!NS_ARR[@]}"; do
    ns="${NS_ARR[$idx]}"
    offset=$((idx))

    if ! ns_exists "$ns"; then
      echo "ERROR: namespace '$ns' not found. Run the LTE topology first (sudo python3 lte_topo.py)." >&2
      exit 1
    fi

    ipaddr="$(ns_ip "$ns")"
    if [ -z "$ipaddr" ]; then
      echo "ERROR: could not determine IP for namespace $ns (tried lte-${ns}, ${ns}-eth0)" >&2
      exit 1
    fi

    log_file="$LOG_DIR/godot_${ns}.log"
    pid_file="$PID_DIR/godot_${ns}.pid"

    # Kill any existing godot instance for THIS namespace only.
    echo "[${ns}] cleaning existing Godot process (pid file only)..."
    if [ -f "$pid_file" ]; then
      old_pid=$(cat "$pid_file" 2>/dev/null || true)
      if [ -n "$old_pid" ] && [ -d "/proc/$old_pid" ]; then
        echo "[${ns}] killing previous Godot PID $old_pid"
        $SUDO kill "$old_pid" 2>/dev/null || true
        sleep 0.3
        # Force-kill if still alive
        if [ -d "/proc/$old_pid" ]; then
          $SUDO kill -9 "$old_pid" 2>/dev/null || true
        fi
      fi
      $SUDO rm -f "$pid_file" 2>/dev/null || rm -f "$pid_file" || true
    fi

    # Remove stale PID file if it exists and the PID is not running (prevents '(stale)' status)
    # NOTE: Use /proc check instead of `sudo kill -0` because 'kill' is not in NOPASSWD
    # sudoers and would block in a tmux pane.
    if [ -f "$pid_file" ]; then
      pid_val=$(cat "$pid_file" 2>/dev/null || true)
      if [ -n "$pid_val" ] && [ ! -d "/proc/$pid_val" ]; then
        $SUDO rm -f "$pid_file" 2>/dev/null || rm -f "$pid_file" || true
      fi
    fi

    # Environment for process: single-agent Godot instance
    env_vars=(
      "PPO_NUM_DRONES=1"
      "PPO_AGENT_OFFSET=${offset}"
      "PPO_LOCAL_BIND_ADDR=${ipaddr}"
      "PPO_TRAINER_HOST=10.0.0.2"
      "PPO_TRAINER_PORT=9876"
    )

    env_cmd=""
    for e in "${env_vars[@]}"; do env_cmd+="$e "; done

    echo "[${ns}] launching Godot (agent_offset=${offset}, bind=${ipaddr}) -> ${log_file}"

    # Start Godot inside the target namespace and persist PID to pid_file
    # Disable .NET diagnostics for godot-mono processes to avoid CLR debug-pipe collisions
    env_cmd+=" DOTNET_EnableDiagnostics=0"
    $SUDO ip netns exec "$ns" bash -c \
      "cd '$PROJECT_ROOT' && ${env_cmd} '${GODOT_BIN}' --headless --path '$PROJECT_ROOT' > '$log_file' 2>&1 & echo \$! > '$pid_file'" \
      || { echo "[${ns}] failed to start" >&2; continue; }

    # verify the process started; retry once if it died immediately
    sleep 0.6
    pid_val=$(cat "$pid_file" 2>/dev/null || true)
    if [ -z "$pid_val" ] || [ ! -d "/proc/$pid_val" ]; then
      echo "[${ns}] godot process died immediately; retrying once"
      $SUDO rm -f "$pid_file" 2>/dev/null || rm -f "$pid_file" || true
      sleep 0.5
      $SUDO ip netns exec "$ns" bash -c \
        "cd '$PROJECT_ROOT' && ${env_cmd} '${GODOT_BIN}' --headless --path '$PROJECT_ROOT' > '$log_file' 2>&1 & echo \$! > '$pid_file'" \
        || { echo "[${ns}] retry failed to start" >&2; }
    fi

    # small delay between per-namespace launches to avoid resource contention
    sleep 1
  done

  echo "Started ${#NS_ARR[@]} Godot instances (namespace mode). Monitor logs in $LOG_DIR (godot_*.log)."
}

# ── Dispatcher: choose mode ──────────────────────────────────────────────────
function start_all() {
  if [ "$PPO_NO_NS3" = "1" ]; then
    start_all_localhost
  else
    start_all_ns
  fi
}

function stop_all() {
  echo "Stopping all Godot instances..."
  # Kill by PID files (both localhost and namespace modes)
  for f in "$PID_DIR"/godot_*.pid; do
    [ -f "$f" ] || continue
    pid=$(cat "$f" 2>/dev/null || true)
    if [ -n "$pid" ] && [ -d "/proc/$pid" ]; then
      echo "  killing PID $pid ($(basename "$f" .pid))"
      kill "$pid" 2>/dev/null || kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$f" 2>/dev/null || true
  done
  # Blanket pkill as safety net
  $SUDO kill $(pgrep -x godot-mono 2>/dev/null) 2>/dev/null || true
  $SUDO kill $(pgrep -x godot 2>/dev/null) 2>/dev/null || true
  echo "Stopped Godot instances."
}

function status_all() {
  if [ "$PPO_NO_NS3" = "1" ]; then
    printf "%-16s %-8s %-8s %s\n" "INSTANCE" "PORT" "PID" "LOG"
    for f in "$PID_DIR"/godot_env*.pid; do
      [ -f "$f" ] || continue
      local tag
      tag="$(basename "$f" .pid | sed 's/^godot_//')"
      local pid
      pid=$(cat "$f" 2>/dev/null || true)
      if [ -z "$pid" ] || [ ! -d "/proc/$pid" ]; then pid="(stale)"; fi
      printf "%-16s %-8s %-8s %s\n" "$tag" "-" "$pid" "logs/godot_${tag}.log"
    done
  else
    printf "%-8s %-12s %-8s %s\n" "NAMESPACE" "LOCAL_IP" "PID" "LOG"
    for ns in "${NS_ARR[@]}"; do
      ipaddr="$(ns_ip "$ns")"
      pid_file="$PID_DIR/godot_${ns}.pid"
      pid="-"
      if [ -f "$pid_file" ]; then
        pid=$(cat "$pid_file" 2>/dev/null || true)
        if [ -z "$pid" ] || [ ! -d "/proc/$pid" ]; then pid="(stale)"; fi
      else
        running="$($SUDO ip netns exec "$ns" pgrep -ax godot-mono 2>/dev/null || $SUDO ip netns exec "$ns" pgrep -ax godot 2>/dev/null || true)"
        if [ -n "$running" ]; then pid="running"; fi
      fi
      printf "%-8s %-12s %-8s %s\n" "$ns" "${ipaddr:-(none)}" "$pid" "logs/godot_${ns}.log"
    done
  fi
}

case "${1:-start}" in
  start)
    start_all
    ;;
  stop)
    stop_all
    ;;
  status)
    status_all
    ;;
  restart)
    stop_all
    sleep 0.3
    start_all
    ;;
  --help|-h)
    sed -n '1,180p' "${BASH_SOURCE[0]}"
    ;;
  *)
    echo "Unknown command: ${1:-start}" >&2
    echo "Usage: $0 [start|stop|status|restart]"
    exit 2
    ;;
esac
