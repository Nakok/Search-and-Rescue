# Drone swarm search and rescue: learned fleet control over a simulated LTE network

A reinforcement-learning controller that decides **where each drone in a search team should look next**. It is trained and tested in a
simulator that models what makes real searches hard: 15-minute batteries and crew battery swaps, staggered launches,
return-to-launch reserves, a camera that only images a 58 m strip, and a rural **LTE network that loses camera frames and commands**.

![3D replay of a three-drone search mission: staggered launch, search, return-to-launch and battery swaps, the find](docs/media/viewer_tour.gif)

**[Open the interactive 3D replay](https://nakok.github.io/Search-and-Rescue/)**. Fly around the scene, scrub the timeline, follow a
drone, switch between the learned policy and the baseline. It runs in the browser with no install.

---

## At a glance

| | |
|---|---|
| **Problem** | A person is missing in open country. A team at the last known position has a few drones, spare batteries and one ground computer. Which 500 m block should each drone search next? |
| **Approach** | **CPPO**: one centralised PPO policy for the whole fleet, reading a Bayesian probability map, what has been imaged, every drone's state and the link quality. A spatial head scores every block. |
| **Baseline** | The **lawnmower**: fixed parallel sweeps, one band per drone. This is what search teams fly today, and it ignores the probability map. |
| **Simulation** | Python/Gymnasium environment for fleet, batteries, camera and detection. **ns-3** (C++) for a packet-level LTE network with 12 cells. **Godot 4** (C#) for flight physics in evaluation. |
| **Scale** | Training runs of 3 M steps each with 400 parallel environments on a 29-node **Ray** cluster. The full study covers 10 settings (2 fleet sizes x 5 network tiers) x 3 seeds. |
| **Stack** | Python 3.12, PyTorch, Gymnasium, Ray, NumPy/SciPy, ns-3 LENA, Godot 4 (.NET), three.js, matplotlib, pytest (200+ tests) |

## How a mission works

![The 5 km LTE network with the search area placed in it; the 3 km search area with its 36 blocks, the probability map, the base and one block's sweep](docs/media/environment.png)

1. **The incident.** The person walked 400-900 m from their last known position (LKP). The planner's **probability map** is a
   Gaussian (sigma 750 m) around where they most likely are, and the true position is drawn from that same map. The drones never see it.
2. **The search area.** It is 3 x 3 km, centred on the LKP where the team sets up, and split into **6 x 6 blocks of 500 m**. Each
   mission places it at random inside a 5 x 5 km radio world, so the drones meet different parts of the LTE network.
3. **The fleet.** The drones are Holybro X500-class quadcopters. They fly at 120 m and 12 m/s on 15-minute packs, with a global-shutter
   camera and an 8 mm lens: a **57.6 m swath**, one 180 kB frame a second. Frames go to the ground station over LTE, where a person
   detector (YOLOv9-tiny fine-tuned on VisDrone) updates the probability map.
4. **One assignment** is a block. The ground station uploads a 22-waypoint sweep to the drone using the MAVLink mission protocol over
   the same LTE link, and the drone flies it onboard (about 9 minutes).
5. **The sortie cycle.** Take-off and landing times follow PX4's default climb and descent rates to and from 120 m. The 75 s crew
   battery swap is an assumption:

```mermaid
stateDiagram-v2
    direction LR
    [*] --> OnPad
    OnPad --> TakeOff: launch slot (drones go 10 s apart)
    TakeOff --> Search: at 120 m after 60 s
    Search --> Search: next block uploaded over LTE
    Search --> ReturnToLaunch: battery reserve reached, or datalink lost (PX4 failsafe)
    ReturnToLaunch --> Landing: over its own pad
    Landing --> BatterySwap: landed after 90 s
    Landing --> Queued: swap station busy
    Queued --> BatterySwap
    BatterySwap --> TakeOff: fresh pack after 75 s
```

A drone heads home when its remaining flight time reaches **1.3 x its time home + landing**, the same rule as PX4's
remaining-flight-time failsafe. Here is one real mission from the simulator, with every sortie, return and swap:

![Gantt chart of each drone's flight phases over an 80-minute mission, with battery levels below](docs/media/mission_timeline.png)

## The system

```mermaid
flowchart LR
    subgraph Air["Drones (simulated)"]
        D["camera + LTE relay<br/>flies its uploaded sweep"]
    end
    subgraph Net["LTE network (ns-3 LENA)"]
        E["12 eNodeBs: handover,<br/>radio-link failure, background load,<br/>300 kB modem buffers"]
    end
    subgraph Ground["Ground station at the base"]
        DET["person detector"] --> MAP["Bayesian<br/>probability map"] --> POL["CPPO policy<br/>(whole fleet)"]
    end
    D -- "camera frames, telemetry" --> E
    E --> DET
    POL -- "next block: 22-waypoint mission" --> E
    E --> D
```

The network is the point of the project. Over a weak or congested link, frames arrive late or not at all (the ground then believes an
area is unsearched), uploads fail, and a drone that hears nothing for long enough triggers PX4's return-to-launch failsafe. The study
also tests four retransmission protocols (none, observation, action, both), each with and without forward error correction, plus
an adaptive transport.

## Learning approach

- **Centralised policy, decentralised execution.** A single network chooses a block for every drone that needs one, and a decision
  mask trains only on those choices. The waypoint head is **spatial**: one small network shared by all blocks scores each block from
  its probability, how much of it has been imaged, its neighbourhood, its distance from the drone, and how many other drones are already
  heading there.
- **A dense reward that matches the mission**: 500 x the area newly imaged, plus 200 x the probability mass searched out (search
  theory's probability of success), plus a bonus for the find. **Potential-based shaping** (Ng, Harada and Russell, 1999) credits a
  block when it is chosen rather than 10 minutes later, without changing the optimal policy.
- **PPO details that made it learn**: the loss and the advantage normalisation use only the samples where a drone actually decides;
  a per-decision KL guard stops an update early; environment resets are desynchronised so 400 missions do not ask for blocks in the
  same second; and the block network trains at 3x the base learning rate.

The full design log, with the evidence for each choice and the bugs found on the way, is in [JUSTIFY.md](JUSTIFY.md) and
[docs/paper3_v7.md](docs/paper3_v7.md).

## Results

**Training** (3 drones, 80-minute missions). Each point averages 3 seeds, each evaluated on 30 missions:

![Learning curves: person found and area imaged against training steps for four network tiers; policy entropy and explained variance](docs/media/training_curves.png)

| Network | Person found: untrained -> trained | Area imaged: untrained -> trained |
|---|---|---|
| ideal link | 37 % -> **77 %** | 16 % -> **48 %** |
| LTE mild | 38 % -> **74 %** | 16 % -> **42 %** |
| LTE medium | 36 % -> **72 %** | 16 % -> **41 %** |
| LTE harsh | 34 % -> **67 %** | 16 % -> **36 %** |

"Trained" is the mean of the last three evaluations. Performance falls as the network degrades, because frames that never arrive
image nothing.

**Against the lawnmower.** The learning probe for this setup ran 96 paired one-hour missions on an ideal link
([docs/paper3_v7.md](docs/paper3_v7.md)). CPPO **found the person more often and 10-11 minutes sooner**, while imaging slightly less
area:

| Fleet | Controller | Area imaged | Person found | Time to find |
|---|---|---|---|---|
| 6 drones | CPPO | 0.73 | **0.89** | **24 min** |
| | lawnmower | 0.77 | 0.77 | 35 min |
| 3 drones | CPPO | 0.38 | **0.62** | **37 min** |
| | lawnmower | 0.40 | 0.41 | 47 min |

Time to find is the mean over all missions, with a miss counted as 60 min. One seed was probed at about 1 M training steps.

The full held-out study is running on the cluster now and will replace these probe numbers. It covers both fleet sizes, all five
network tiers and every retransmission protocol, with 30 missions per setting flown in Godot. The replays below include one incident
where each controller wins.

![Top-down view of two incidents, CPPO and the lawnmower side by side: imaged area grows over the probability map until the person is found](docs/media/cppo_vs_lawnmower.gif)

## Explore the replays

| Replay | What to look for |
|---|---|
| [Staggered launch](https://nakok.github.io/Search-and-Rescue/?m=ep09_cppo_ideal&t=0&cam=base) | Three drones lift off 10 s apart, climb to 120 m and receive their first blocks |
| [First returns and battery swaps](https://nakok.github.io/Search-and-Rescue/?m=ep09_cppo_ideal&t=780&cam=base) | Return-to-launch, a 90 s descent onto each pad, a 75 s swap, relaunch |
| [The find (CPPO)](https://nakok.github.io/Search-and-Rescue/?m=ep09_cppo_ideal&t=1250&cam=overview) | CPPO works the high-probability blocks first and finds the person at 22:00 |
| [Same incident, lawnmower](https://nakok.github.io/Search-and-Rescue/?m=ep09_lawnmower_ideal&t=1250&cam=top) | Fixed bands: still searching at 80 minutes |
| [Harsh LTE](https://nakok.github.io/Search-and-Rescue/?m=ep09_cppo_harsh&t=2000&cam=overview) | Link lines turn red (lost) and amber (held back): only 59 % of frames arrive |

Each replay is recorded from the simulator by [`viz/record_mission.py`](viz/record_mission.py), using the same environment, trained
policy and held-out seeds as the evaluation. The recorder only observes. The viewer is a static three.js page in [`docs/`](docs/).

## Engineering highlights

- **Every number has a source.** The detection curve comes from a trained person detector, and the camera frame sizes from real
  imagery resampled to the camera's ground resolution. The flight rules follow PX4: climb and descent rates, the remaining-flight-time
  return, and the datalink-loss failsafe. Turn dynamics were measured on 401 retargets in six-drone PX4/Gazebo simulation. Every number
  in the design document is marked as measured, standard (with its citation) or assumed (with the reason).
- **Packet-level network at training speed.** Full ns-3 simulations are pre-computed into "banks" that training replays. A lockstep
  check against live ns-3 confirms that the banks match the simulator.
- **A distributed training rig that fails safe.** The Ray environment pool respawns dead workers and reconnects after a head-node
  loss. Every worker hashes its environment code and refuses to train if it differs from the driver's. Every run writes a
  provenance manifest (sha256 of the code, configuration, banks and checkpoint).
- **Honest evaluation.** The study uses held-out seeds and network realisations, compares against an untrained network, gives
  bootstrap confidence intervals on paired differences, and checks that a re-run reproduces itself.
- **Tested.** Over 200 pytest tests, including architecture tests that enforce module boundaries and golden-file tests for configurations.

## Known limitations

- Everything here is simulated. The flight stack was exercised in PX4/Gazebo software-in-the-loop in earlier phases of the project,
  not in field flights.
- With a harsh link the policy sometimes sends two drones to the same block, because it has no explicit deconfliction. The replay
  flags each case in its mission log.
- The search model flies a constant 120 m above ground. Terrain relief in the 3D replay is illustrative.
- Six-drone training is still in progress.

## Repository layout

| Path | What |
|---|---|
| [`env/`](env/) | The environment: fleet, batteries and swaps, sensing, probability map, reward (`analytical_env.py`, `v7_sensing.py`), the LTE link and transports (`v7_link.py`), the lawnmower planner (`lanes.py`), Godot and live ns-3 clients |
| [`ppo/`](ppo/) | CPPO training (`train_sar.py`), the experiment definitions (`config.py`), the Ray environment pool, evaluation and the study (`study_v7.py`) |
| [`simulation/ns3/`](simulation/ns3/) | The LTE network in ns-3.41 (`v7_lte.cc`) and the bank builder (`v7_bank.py`) |
| [`simulation/godot/`](simulation/godot/) | The Godot 4 flight model used in evaluation (`Quadrotor.cs`, `FlightBridge.cs`) |
| [`simulation/measure/`](simulation/measure/) | Measuring the camera frame sizes and the person detector's recall |
| [`viz/`](viz/) | Mission recorder, figure and GIF renderer, viewer capture |
| [`docs/`](docs/) | The 3D viewer (`index.html`, `viewer/`, `missions/`), media, design documents |
| [`settings/`](settings/), [`config/`](config/), [`ops/`](ops/) | Validated run configuration and an operations CLI (`python -m ops status`) |
| [`cluster/`](cluster/) | Cluster bootstrap, code sync, health checks, the end-to-end pipeline (`run_v7.sh`) |
| [`tests/`](tests/) | `pytest -q` |

## Running it

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pytest -q -p no:cacheprovider                      # the test suite (ns-3 and Godot tests skip when those are not built)

# Fly and record a mission with the lawnmower (ideal link, runs from a fresh clone)
python -m viz.record_mission --cell v7_ideal_d3 --controller lawnmower --episode 9 --out /tmp/mission.json

# With a trained policy (checkpoints come from a training run; they are not in the repository)
python -m viz.record_mission --cell v7_ideal_d3 --controller cppo --model path/to/best_model.pt --episode 9 --out docs/missions/mine.json

# Figures and GIFs for this README
python -m viz.render_media all

# The 3D viewer, locally
python -m http.server -d docs 8000                 # then open http://localhost:8000
```

Network tiers other than `ideal` need the ns-3 banks, which are built on the cluster (`cluster/run_v7.sh` builds them, trains and
runs the study end to end).
