# JUSTIFY: the paper-3 v7 search mission, design decisions and evidence

This file explains five design decisions in the paper-3 v7 experiment, with the evidence for each. It covers why the search area is 3 x 3 km, whether CPPO and the lawnmower are compared under the same conditions, the person's survival assumption, the size of the search cells, and what actually crosses the network.

Each number is marked as one of three kinds:

- **measured**: in this project, with the file or command that produced it;
- **standard**: from a specification, a manufacturer's rating or a published study (cited);
- **assumed**: a choice, with the reason for it.

The design reference with every table is `docs/paper3_v7.md`; the day-by-day log is `docs/paper3_v7_plan.md`.

**Mission length: 80 minutes** (changed by the user on 2026-11-27, after the one-hour measurements below). Most evidence in this file was measured with one-hour missions and is labelled so; the 80-minute check is at the end.

**What was and was not run (2026-11-27).**

- **Run:**
  - the ns-3 LENA network model and its banks;
  - the analytic (training) flight physics;
  - learning probes (one seed);
  - head-to-head missions against the lawnmower.
- **Not run:**
  - Gazebo / PX4 SITL;
  - the final training, study and live validation (`cluster/run_v7.sh`).

---

## 1. Why the 5 x 5 km map became a 3 x 3 km search area

**The camera sets how much ground a drone can image (standard and measured).**

- The camera is an OV9281 (1280 x 720 pixels) behind an 8 mm lens, flown at 120 m. It sees **57.6 m across the track** at 4.5 cm per pixel.
- Tracks are flown 46 m apart, which leaves 20 % overlap between neighbouring swaths.
- At the 12 m/s survey speed, one drone images **553 m² per second while searching**, about 2.0 km² per hour.

**A real drone spends only about two-thirds of the hour searching (measured).**

- It launches, climbs, searches, flies home, lands, has its battery swapped and launches again (Section 2).
- In one-hour missions the drones were searching **68 %** of the time.
- The lawnmower then imaged **0.77 of the 9 km² area with six drones in an hour**: about 6.9 km², or 1.2 km² per drone-hour.
- Over the old 25 km² map that is about 28 % coverage. Reaching 90 % of 25 km² would need about 20 drones, or about 3.3 hours.

The 5 x 5 km map could not meet a 90 % coverage target with any controller.

**Sizing the search area to the resources is standard practice.**

- Search planners draw an area around the last known position (LKP) and size it to what the team can search in one operational period.
- 3 km is ±2σ of paper 2's 750 m prior: the square holds about 91 % of the prior's probability.
- The team launches from the LKP, at the centre of the area.

**The network did not shrink (measured).**

- The ns-3 world is unchanged: 5 x 5 km, paper 2's two serving cells plus 10 neighbour sites, and the same calibrated signal-quality tiers.
- Each mission places the 3 km search area uniformly at random inside that world. Over many missions the drones meet the whole calibrated radio map.

Lawnmower frames decoded per captured frame, on the held-out runs:

| tier | N = 3, search area | N = 3, old 5 km map | N = 6, search area | N = 6, old 5 km map |
|---|---|---|---|---|
| mild | 0.94 | 0.95 | 0.86 | 0.85 |
| medium | 0.90 | 0.91 | 0.86 | 0.80 |
| harsh | 0.56 | 0.58 | 0.39 | 0.49 |
| extreme | 0.03 | 0.01 | 0.02 | 0.03 |

The N = 6 harsh difference comes from the held-out runs, which happen to be harsher than the bank average; that was already measured before the change.

**Limit to state in the paper.** The 3 km size is a decision, kept by the user on 2026-11-27. With a realistic airframe (Section 2), six drones do **not** reach 90 % coverage of 3 km in an hour:

- lawnmower: 0.77;
- belief-greedy controller with 500 m blocks: 0.69 (Section 4).

Reaching 90 % with these drones would take one of:

- an area of about 2.4 km per side;
- about 1.2 hours;
- 15 m/s survey speed. That needs PX4's speed limit raised and is not validated on the kit.

**The user chose the longer mission: 80 minutes.** It keeps the realistic airframe, the realistic speed and the 3 km area. Measured result: see the 80-minute check at the end.

---

## 2. Do CPPO and the lawnmower face the same conditions?

**Yes for everything physical. Every comparison is paired: both controllers fly the same mission seeds.**

| condition | CPPO | lawnmower |
|---|---|---|
| where the person is; the prior; the area's place in the radio world; the ns-3 world (run) | same, from the mission seed | same |
| airframe, battery, launch, return to launch, landing, swap (table below) | same | same |
| camera, frame rate, detector (recall 0.64 at 11 pixels) | same | same |
| frames sent over the same LTE model; coverage and detection from DELIVERED frames only | yes | yes |
| network runs in the study | held out (never trained on) | same held-out runs |
| flight physics | Godot 4 in the study; analytic in training and probes | same |
| mission length | 3,600 s | 3,600 s |

**Differences by design (both as fielded systems do it):**

1. **How the plan reaches the drone.**
   - The lawnmower's whole plan is uploaded as one PX4 mission on the pad, over the dock's link, and flown onboard. It sends no commands in flight.
   - CPPO uploads each new block over LTE in flight, using the MAVLink mission protocol (22 waypoints).
   - Only CPPO suffers command loss and delay, so on bad links the comparison is tilted against CPPO.
2. **Use of the probability map.**
   - The lawnmower is a uniform parallel-track survey: equal bands, starting at the base and working outward. It does not use the prior.
   - CPPO reads the belief map.
   - A planner who starts the lawnmower in the most probable segment would be a stronger baseline. It is not in the study, by the user's scope decision (lawnmower only).
3. **After a battery swap.**
   - The lawnmower resumes its lane at the waypoint it was flying to, as PX4 mission resume does.
   - CPPO is given a new block. A partly searched block is re-planned without the tracks already imaged.

**The sortie cycle (realistic since 2026-11-27).** The fleet is a Holybro X500 V2 with an OV9281 camera, a Pi Zero 2 W and an LTE modem.

| item | value | source |
|---|---|---|
| battery at launch | **full for every drone** | assumed: no crew launches on a part-charged pack. Paper 2 started drones 2..N on 84 % .. 18 % charge |
| launch | 10 s apart, one drone after another from its own pad | assumed: crew practice |
| launch to survey height | **60 s** | PX4 takeoff + climb to 120 m at about 2-3 m/s. The project's PX4 SITL measurement at lower height was 17 s |
| survey speed | **12 m/s** | standard: PX4's default horizontal limit (MPC_XY_VEL_MAX). Paper 2 used 15 m/s |
| battery endurance | **15 min to empty at 12 m/s**, 16.7 min in hover | standard: the X500 V2 is rated about 18 min of hover with no payload on a 4S 5000 mAh pack ([Elektor listing](https://www.elektor.com/products/holybro-x500-v2-arf-drone-kit)). The camera, Pi, modem and mount (about 300 g) bring it to about 15 min. Paper 2: 20.8 min, with hover 40 % cheaper than cruise |
| return to launch | when remaining flight time is at most 1.3 x the time home + 5 s + the landing time | the same logic as PX4's remaining-flight-time failsafe |
| landing | **90 s** | RTL descent at about 1.5 m/s, then about 0.7 m/s near the ground |
| battery swap | **75 s** | assumed: land, disarm, swap the pack, arm |
| spare packs | unlimited | assumed: a field charging station; about 4 packs per drone per hour |
| wind | none | a limit of the model |

**Measured cycle** (one-hour missions, N = 6 and N = 3 alike):

| phase | time |
|---|---|
| launch at t = 0 | climbing for 60 s |
| searching | about 10.2 min |
| return and landing | about 3.5 min |
| swap and relaunch | about 2.3 min |

That is **4 sorties per drone per hour**, with drones **searching 68 % of the time**. Before this change (paper 2's fleet) the figure was 89-91 %.

---

## 3. "Alive all hour": what time, and is it realistic?

**What the model does.**

- The mission lasts **4,800 s (80 min) from the first launch**. It was 3,600 s until 2026-11-27.
- The person stays findable for the whole hour. Paper 2's death at 30-50 min was removed on 2026-11-27.
- Urgency is kept in two ways:
  - the reward for a find is weighted by exp(-t / τ), with τ drawn per mission from 30-50 min (paper 2's window, now a time constant);
  - the study reports **time to find**, with a miss counted as the mission length (4,800 s).
- "Discovery" therefore means *found within the mission*. The study also reports coverage at 15, 30 and 60 min, comparable with the one-hour evidence.

**Realistic for a person lost on land** (a hiker, a dementia patient, a child). In seven years of Oregon search-and-rescue data, survival was high for people found within 17 hours of being reported missing, and 99 % of the people found alive were found within 51 hours ([Adams et al. 2007](https://news.ohsu.edu/2007/07/17/ohsu-researchers-find-time-is-best-predictor-of-survival-in-search-and-rescue-missions?print=1)).

**Not realistic for time-critical cases**, which is what paper 2's 30-50 min window models.

- Avalanche burial: survival is 92 % after 15 minutes of burial and falls steeply after that ([Falk et al. 1994](https://www.nature.com/articles/371482a0)).
- Cold-water immersion and severe trauma are similar.

In those scenarios no controller could reach 90 % discovery: even a lawnmower imaging 98 % of a 3 km area found only 77 % of people alive. The paper must state the scenario: **a person lost on land**.

**Why paper 2's window was dropped.** It was set for 20-minute missions. Inside a one-hour mission it made the second half-hour useless for finding anyone. It also added a random penalty to every mission, which was one of the reasons the first v7 training did not learn.

---

## 4. Why 600 m (now 500 m) blocks instead of 200 m cells, and is that practical?

**What the policy chooses.** The policy assigns each drone a square block of the area to survey. The ground controller uploads the block's sweep as a PX4 mission (MAVLink mission protocol) and PX4 flies it onboard.

A 58 m swath cannot image a block by flying to its centre, so a block is always a sweep:

- tracks 45.5 m apart (21 % overlap);
- a boustrophedon starting from the corner nearest the drone;
- tracks already imaged are skipped.

**Why the block grew (measured).**

- **200 m cells:** 5 tracks and 10 turns, about 120 s per cell for 77 s of straight flight. That is half the lawnmower's area rate.
- **600 m blocks**, with the old fleet: a belief-greedy controller reached 0.99 / 0.96 (coverage / discovery) at N = 6, against 0.87 / 0.77 with 200 m cells. That was the first change.
- **500 m blocks**, after the realistic fleet (Section 2): a 600 m block takes about 14 minutes, longer than one search leg of about 10.2 minutes, so most were cut short by a battery return.

Measured with the realistic fleet (belief-greedy controller, 32 one-hour missions each, ideal link):

| block | N = 6 coverage / discovery / time to find | N = 3 coverage / discovery / time to find |
|---|---|---|
| 375 m | 0.63 / 0.72 / 1808 s | 0.35 / 0.63 / 2274 s |
| **500 m** | **0.69 / 0.88 / 1417 s** | **0.37 / 0.72 / 2149 s** |
| 600 m | 0.70 / 0.66 / 1982 s | 0.39 / 0.47 / 2577 s |
| lawnmower | 0.77 / 0.69 / 2471 s | 0.40 / 0.44 / 2910 s |

**Is a 500 m block practical? Yes.** It is a standard survey block of 0.25 km², the kind an operator draws in QGroundControl.

- It is **11 tracks of 500 m: 22 waypoints and a 5,955 m path**.
- It is flown in **542 s (9.0 min)**: 9 % more than straight lines at 12 m/s, for the turns. This is measured, and the block ends up fully imaged.
- That is about one search leg.
- The policy chooses among 36 blocks, with the belief map at 500 m resolution. That is coarser than 200 m, but each choice is a sensible unit of work for one drone.

**The upload is now the real size (a consistency fix, 2026-11-27).** The ns-3 banks had measured 10-waypoint uploads (the old 200 m sweep). The waypoint count now comes from one constant, `ppo.config.V7_MISSION_ITEMS = 22`, used by:

- the sweep;
- the bank build (`--mission-items`);
- the bank manifest;
- the live ns-3 link;
- the pipeline's consistency check, which refuses to train on banks with another upload size.

`cluster/run_v7.sh` rebuilds the banks with 22-waypoint uploads before training: 560 ns-3 runs, about 5 h, resumable. The measured upload is in Section 5.

---

## 5. What actually crosses the network: packet-level properties, sizes and volume

**Camera frames (uplink, the bulk).**

| item | value | source |
|---|---|---|
| frame | 1280 x 720 mono JPEG (MJPG from the OV9281), 1 frame/s | the kit's camera; 1 frame/s assumed |
| frame size | lognormal, **median 180 kB** (p10 131 kB, p90 235 kB) | measured: 150 aerial images resampled to 4.5 cm/px, JPEG q85 (`data/v7/frame_sizes.json`). Urban imagery, so conservative for rural ground |
| overlap at 12 m/s | 12 m between frames along a 32.4 m footprint: 63 % overlap, each ground point in about 2.7 frames | geometry |
| tunnel | WireGuard over the carrier's IP, MTU 1,420 B | standard default |
| chunk | 1,368 B payload + 24 B frame header; **1,480 B on the radio** (+20 IPv4 + 8 UDP + 32 WireGuard) | no IP fragmentation |
| chunks per frame | about 133 at the median size, + forward-error-correction parity when used | |
| transport | one frame in flight; delay-based pacing (250 ms feedback); selective repair of missing chunks (NACK, 2 rounds); adaptive parity clamp(2 x loss + 0.05, 0.10, 0.50) in blocks of 24; 5 s frame timeout | the relay on the Pi (`simulation/ns3/v7_lte.cc`) |
| detection | on the ground computer: 0.13 s per frame (86 ms inference + queueing); recall 0.64 for a 0.5 m person (11 pixels); precision 0.72 | measured: YOLOv9-tiny fine-tuned on VisDrone, tested in grayscale |

**MAVLink (both directions; MAVLink 2 = 10 B header + payload + 2 B CRC, plus 88 B of tunnel per packet).**

| stream | messages and rate | volume per drone |
|---|---|---|
| telemetry (uplink) | HEARTBEAT 1 Hz (21 B), GLOBAL_POSITION_INT 5 Hz (40 B), ATTITUDE 5 Hz (40 B), SYS_STATUS 1 Hz (43 B), BATTERY_STATUS 1 Hz (54 B), GPS_RAW_INT 1 Hz (42 B): 14 packets/s | **14 kb/s** |
| ground heartbeat (downlink) | 1 Hz | <1 kb/s |
| downlink total | ground heartbeat, frame receiver reports, pacing feedback at 4 Hz, repair requests, mission uploads | **about 10 kb/s** |
| **mission upload, one 500 m block** | MISSION_COUNT (20 B) -> MISSION_REQUEST_INT (17 B); 22 x MISSION_ITEM_INT (51 B) -> next request / MISSION_ACK (16 B); COMMAND_LONG MISSION_START (45 B) -> COMMAND_ACK (22 B): **24 request/answer exchanges, 48 packets** | downlink 24 packets, **3.3 kB**; uplink 24 packets, **2.5 kB**; about once per 9-10 min per drone |
| retries ("action" arm) | QGroundControl's 250 ms per-message timeout, 5 retries. Without retries ("none"): each message once, 1.5 s wait | standard (QGC defaults) |
| PX4 data-link-loss failsafe | no ground heartbeat for 10 s (COM_DL_LOSS_T) -> return to launch | standard (PX4 default) |

**Offered load before parity.**

| | one drone | N = 3 | N = 6 |
|---|---|---|---|
| uplink | **1.56 Mb/s** frames + 14 kb/s telemetry | **4.7 Mb/s** | **9.4 Mb/s** |
| downlink | about 10 kb/s | about 30 kb/s | about 60 kb/s |

Going from 3 to 6 drones is not just "twice the drones". Paper 2's network has two serving cells, so six drones means three per cell. Each cell's uplink then carries about 4.7 Mb/s of frames on top of its ground users: a large share of a 10 MHz LTE uplink at the drones' signal quality.

**What the network delivers** (measured: ns-3 LENA 3.41, 12 sites, aerial channel from 3GPP TR 36.777, 300 kB modem buffer, adaptive transport; calibration check, 3 x 10-minute runs per row; `data/v7/calibration.json`):

| fleet | tier | uplink SINR dB (paper 2's target) | goodput kb/s per drone | frames decoded/s | frame latency median / p90 s | frames lost / skipped | telemetry delay median / p90 ms | handovers per drone-min | radio-link failures per drone-h |
|---|---|---|---|---|---|---|---|---|---|
| 6 | mild | 23.1 (23.0) | 1535 | 0.79 | 0.29 / 1.08 | 0.04 / 0.17 | 28 / 74 | 1.96 | 6.1 |
| 6 | medium | 15.7 (14.7) | 1377 | 0.70 | 0.54 / 1.43 | 0.03 / 0.27 | 28 / 105 | 1.88 | 5.8 |
| 6 | harsh | 7.4 (7.1) | 822 | 0.40 | 0.93 / 2.78 | 0.07 / 0.54 | 30 / 171 | 1.95 | 4.8 |
| 6 | extreme | -7.4 (-6.6) | 26 | 0.00 | 1.79 / 4.17 | 0.20 / 0.80 | 832 / 23524 | 2.20 | 6.1 |
| 3 | mild | 24.1 (23.0) | 1670 | 0.89 | 0.16 / 0.67 | 0.02 / 0.09 | 27 / 50 | 1.39 | 2.7 |
| 3 | medium | 16.3 (14.7) | 1485 | 0.76 | 0.35 / 1.32 | 0.03 / 0.21 | 28 / 81 | 1.50 | 2.0 |
| 3 | harsh | 5.9 (7.1) | 781 | 0.35 | 0.84 / 2.74 | 0.08 / 0.56 | 30 / 174 | 2.26 | 4.1 |
| 3 | extreme | -8.4 (-6.6) | 18 | 0.00 | 3.29 / 4.29 | 0.20 / 0.80 | 1039 / 32176 | 2.55 | 8.1 |

**Reading it.**

- **Frames are the bottleneck, not packets.**
  - At harsh a drone gets 0.35-0.40 frames/s through.
  - The missing frames are mostly SKIPPED by the relay, which waits while its previous frame is still in flight (54-56 %). Few are lost (7-8 %).
  - At 12 m/s, 0.40 frames/s puts decoded frames 30 m apart along a 32.4 m footprint, so the track is still imaged once, just. At 0.35 frames/s about 6 % of the track is missed.
- **Telemetry stays at about 30 ms median** in every usable tier, because pacing keeps the modem queue short.
- **At extreme the uplink is gone** (about 20 kb/s): no frame decodes and telemetry takes seconds. This is paper 2's radio hard limit.
- **Paper 1's transports** (measured over 560 bank runs):
  - selective repair delivers the most frames;
  - forward-error-correction parity never adds frames, because the link is short of capacity rather than randomly losing packets;
  - upload retries raise upload completion from 86-91 % to 98-99.8 %. These figures are for the old 10-waypoint uploads; see the measurement below.

**Mission uploads, 22 waypoints against the old 10** (measured, ns-3, adaptive transport, one 10-minute run per row):

| fleet | tier | UL SINR dB (this run) | 22 waypoints (500 m block): ok with retries / without | median / p90 time s | 10 waypoints (old model): ok with retries / without | median / p90 time s |
|---|---|---|---|---|---|---|
| 6 | mild | 23.6 | 0.998 / 0.746 | 1.36 / 2.14 | 0.996 / 0.864 | 0.66 / 1.15 |
| 6 | medium | 12.7 | 0.983 / 0.818 | 1.32 / 2.49 | 0.992 / 0.885 | 0.65 / 1.38 |
| 6 | harsh | 6.0 | 0.986 / 0.861 | 1.52 / 2.77 | 0.993 / 0.929 | 0.71 / 1.54 |
| 6 | extreme | -7.2 | 0.175 / 0.174 | 1.76 / 3.92 | 0.191 / 0.191 | 0.93 / 2.55 |
| 3 | mild | 23.3 | 0.993 / 0.856 | 1.25 / 1.79 | 0.997 / 0.897 | 0.64 / 0.92 |
| 3 | medium | 15.5 | 0.993 / 0.792 | 1.37 / 2.41 | 0.995 / 0.850 | 0.68 / 1.37 |
| 3 | harsh | 10.6 | 0.998 / 0.960 | 1.24 / 1.84 | 1.000 / 0.982 | 0.63 / 1.02 |
| 3 | extreme | -5.5 | 0.172 / 0.170 | 1.80 / 4.00 | 0.188 / 0.185 | 0.82 / 2.33 |

- **A 22-waypoint upload takes about twice as long** as the old 10-waypoint one: a median of 1.2-1.5 s against 0.6-0.7 s on a usable link.
- **Without retries it fails more often**: N = 6 mild 0.75 against 0.86, medium 0.82 against 0.89, harsh 0.86 against 0.93. The old banks therefore
  understated how much paper 1's retries ("action" arm) matter for commands.
- **With retries, completion stays 0.98-0.998.**
- **At extreme, uploads fail about 83 % of the time** whatever their size.
- These are single 10-minute runs per row. Runs differ a lot (this N = 3 harsh run happened to have 10.6 dB), so read the 22 against 10 contrast
  within a row, not across rows.
- One block upload every ~9-10 minutes per drone is about 6 kB: negligible volume beside the frames. What matters is its latency and whether it
  arrives, because a drone without its block loiters until the next attempt.
- The banks the study replays are rebuilt with 22-waypoint uploads by `cluster/run_v7.sh` before training.

---

## Check: does CPPO learn, and beat the lawnmower, under all of the above?

Learning probe on the final configuration (realistic fleet, 3 km area, 500 m blocks; seed 42, 400 environments, best model at about 1 M steps). Each controller flew 96 one-hour missions on identical seeds, ideal link, training physics (measured 2026-11-27):

| ideal | controller | coverage | discovery (found within the hour) | time to find (miss = 3,600 s) |
|---|---|---|---|---|
| N = 6 | CPPO | 0.729 | **0.885** | **1,436 s** |
| | lawnmower | 0.772 | 0.771 | 2,117 s |
| | CPPO - lawnmower | -0.043 [-0.048, -0.038] | **+0.115 [+0.010, +0.219]** | **-681 s [-999, -367]** |
| N = 3 | CPPO | 0.379 | **0.615** | **2,215 s** |
| | lawnmower | 0.403 | 0.406 | 2,833 s |
| | CPPO - lawnmower | -0.024 [-0.028, -0.020] | **+0.208 [+0.083, +0.333]** | **-619 s [-930, -303]** |
| both | untrained network | 0.06 | 0.02 | 3,538 s |

Brackets are 95 % paired bootstrap intervals.

**At both fleet sizes, CPPO finds the person significantly more often and 10-11 minutes sooner.** It covers 2-4 points less area. That is the cost of putting the probable ground first, block by block, against the lawnmower's long uniform passes.

**The 90 % targets are not met at N = 6 in the 3 km area with this airframe.** Coverage is 0.73 and discovery 0.89. Section 1 explains why: the drones are searching only 68 % of the hour, at 12 m/s.

These come from one seed and a probe-length run. The study (three seeds x 3 M steps, Godot flight physics, the held-out network runs, every link tier and protocol arm) decides.

**The 80-minute check** (measured 2026-11-27): the same six-drone model, trained on one-hour missions, flown in 80-minute missions. 48 paired missions, ideal link, training physics:

| ideal, N = 6, 80 min | coverage | coverage at 60 min | discovery | time to find (miss = 4,800 s) |
|---|---|---|---|---|
| CPPO | **0.886** | 0.730 | **0.938** | **1,709 s** |
| lawnmower | 0.919 | 0.772 | 0.896 | 2,456 s |
| CPPO - lawnmower | -0.034 [-0.040, -0.028] | | +0.042 [-0.06, +0.15] | **-747 s [-1316, -189]** |

- **Discovery passes 90 %.**
- **CPPO's coverage is just under 90 %** (0.886), from a model trained for one-hour missions. The final runs train on 80-minute missions.
- CPPO finds the person significantly sooner (12 minutes).
