# Paper 3: retransmission and FEC for a CPPO drone swarm over rural LTE

Paper 2's experiment (3 or 6 drones, a 5 x 5 km search, five LTE tiers, CPPO against a lawnmower) re-run on an ns-3 LENA network built to paper 2's specification and flown in Godot 4, plus paper 1's four retransmission protocols with and without FEC. **[docs/paper3.md](docs/paper3.md)** has the design, the calibration, the numbers and the limits.

## Layout

| path | what |
|---|---|
| `env/` | `analytical_env.py` (paper 2's world: belief, sensor, battery and swaps, reward), `lte_link.py` (the ns-3 packet link and the four protocols + FEC), `ns3_live.py` (ns-3 in lockstep), `godot_flight.py` (Godot 4 as flight physics), `lanes.py` (the lawnmower), `victim_mobility.py`, `terrain.py`, `deconflict.py` |
| `simulation/ns3/` | `p2_lte.cc` (paper 2's LTE network in ns-3.41, trace and lockstep modes; `make -C simulation/ns3`), `bank.py` (calibrate the tiers, build the banks), the LENA fading trace |
| `simulation/godot/` | the Godot 4.3 (mono) flight project: `Quadrotor.cs` (the airframe), `FlightBridge.cs` (lockstep); `dotnet build simulation/godot/P3Flight.csproj` |
| `data/ns3/` | `calibration.json` and the per-tier packet banks (`n3/`, `n6/`) |
| `ppo/` | `config.py` (the ten cells, `paper3_experiment`), `train_sar.py` (CPPO), `eval_sar.py` (evaluation, the lawnmower), `study.py` (the study), `ray_env_pool.py` |
| `settings/`, `config/paper3.toml` | the validated run configuration (cell, seeds, budget, optimiser, cluster) |
| `ops/` | `python -m ops show / validate / get / plan / snapshot / status / progress` |
| `cluster/` | `run_paper3.sh` (everything, unattended), `sync_repo.sh`, `check_study.py`, node bootstrap / join / cleanup |
| `tests/` | `pytest -q -p no:cacheprovider` |

Removed on 2026-11-23 (PX4, SITL, Gazebo, the kit-era frame link and trace bank, paper 2's analytic retransmission, the old runners and plan) is in `/home/odero/PPO_DEPLOY_archive/removed_20261123`; earlier removals are in `removed_20261122`.

## Run

```bash
tmux new -s paper3
cd ~/PPO_DEPLOY && EXCLUDE_NODES="192.168.1.29 192.168.1.36" bash cluster/run_paper3.sh     # those two have a full, shared /home
```

Stage 3 of the script syncs the code, the ns-3 banks and program and the Godot build to every worker (`cluster/sync_repo.sh`: it overwrites files in each worker's copy of the repository, which held the previous projects' code until then) and then tests each node (`cluster/check_study.py`). Detach `Ctrl-b d`, reattach `tmux attach -t paper3`. Start the training from `cluster/run_paper3.sh` (or export what it exports). This shell sets `MKL_ENABLE_INSTRUCTIONS=AVX2`, but the head is AVX-only, so a driver started from it dies with `Illegal instruction`.
