#!/usr/bin/env bash
# nodes.sh — single source of truth for the cluster's node IP list.
#
# Every cluster script sources this instead of hardcoding/brace-expanding its
# own copy. Historically 192.168.1.29 was excluded in one script
# (join_cluster_nodes.sh) under the assumption it was unreachable; this was
# verified false during the 2026-07-02 forensic audit (.29 is alive, SSH
# reachable, and already fully provisioned with the PX4/Gazebo/MAVSDK stack)
# — it was just never being joined to Ray. All 29 nodes are included here.
#
# Usage: source "$(dirname "${BASH_SOURCE[0]}")/lib/nodes.sh"
# Provides: ALL_NODES (space-separated string), NODE_IPS (bash array)

ALL_NODES="192.168.1.20 192.168.1.21 192.168.1.22 192.168.1.23 192.168.1.24 \
           192.168.1.25 192.168.1.26 192.168.1.27 192.168.1.28 192.168.1.29 \
           192.168.1.30 192.168.1.31 192.168.1.32 192.168.1.33 192.168.1.34 \
           192.168.1.35 192.168.1.36 192.168.1.37 192.168.1.38 192.168.1.39 \
           192.168.1.40 192.168.1.41 192.168.1.42 192.168.1.43 192.168.1.44 \
           192.168.1.45 192.168.1.46 192.168.1.47 192.168.1.48"

# Optional, explicit, temporary exclusion -- NOT the same as the historical
# join_cluster_nodes.sh bug above (that was a silent, unexamined assumption
# baked into one script that a node was unreachable when it wasn't). This is
# the opposite: a node that IS reachable and provisioned but should be
# skipped for a known, external, transient reason -- e.g. 192.168.1.29's
# shared multi-tenant /home volume periodically filling up from other users'
# data (confirmed 2026-07-04), which breaks its venv/repo sync but isn't
# something this repo can fix. Every script sourcing this file picks up the
# filtered list uniformly instead of each one needing its own NODES override
# (cleanup.sh/preflight.sh read a NODES string env var, but
# join_cluster_nodes.sh/sync_repo.sh iterate NODE_IPS directly and don't).
#
# Usage: EXCLUDE_NODES="192.168.1.29" ./play.sh ...
if [[ -n "${EXCLUDE_NODES:-}" ]]; then
    for _excluded in $EXCLUDE_NODES; do
        ALL_NODES="$(echo "$ALL_NODES" | tr -s ' ' '\n' | grep -vx "$_excluded" | tr '\n' ' ')"
    done
    unset _excluded
fi

# Array form for scripts that iterate with `for ip in "${NODE_IPS[@]}"`.
read -r -a NODE_IPS <<< "$ALL_NODES"
