# Paper 3 v7: a realistic network, packet and control-loop model for the CPPO search swarm

This replaces paper 3's link (a 200-byte "report" per second, replayed from 50 Hz ns-3 probes). With detection on the ground computer and a relay-only
Pi on each drone (the field design), what crosses LTE is **camera frames** up and **MAVLink** both ways. Every number below says where it comes
from: **measured** (in this project, with the command or file), **standard** (a specification or a widely used default, cited), or **assumed**
(a choice, with the reason). Plan and day-by-day log: `docs/paper3_v7_plan.md`. Decisions D1-D6 and the 1 h mission are the user's (2026-11-26).

**Status (2026-11-27 night)**: built, calibrated, checked, REWORKED after the first training did not learn, and made physically realistic
(Section 0, `JUSTIFY.md`); the banks are rebuilt with 22-waypoint uploads by the pipeline's network stage; the final run is NOT started
(the user runs `cluster/run_v7.sh`). Gazebo / PX4 are not part of this pipeline: flight is Godot 4 (kinematic, PX4-like limits),
the network ns-3 LENA.

**Learning probe of the final configuration** (realistic X500 fleet, 3 km area, 500 m blocks; seed 42, 400 envs, best model at ~1 M steps; 96
paired one-hour missions against the lawnmower, ideal link, training physics; `JUSTIFY.md`):

| ideal | controller | coverage | discovery | time to find (miss = 3600 s) |
|---|---|---|---|---|
| N = 6 | CPPO | 0.729 | **0.885** | **1436 s** |
| | lawnmower | 0.772 | 0.771 | 2117 s |
| | CPPO - lawnmower | -0.043 [-0.048, -0.038] | **+0.115 [+0.010, +0.219]** | **-681 s [-999, -367]** |
| N = 3 | CPPO | 0.379 | **0.615** | **2215 s** |
| | lawnmower | 0.403 | 0.406 | 2833 s |
| | CPPO - lawnmower | -0.024 [-0.028, -0.020] | **+0.208 [+0.083, +0.333]** | **-619 s [-930, -303]** |
| | untrained (both N) | 0.06 | 0.02 | 3538 s |

CPPO finds the person significantly more often and 10-11 min sooner at both N, covering 2-4 points less. The user's 90 % targets for N = 6 are
not met in a 3 km area with a realistic airframe (drones search 68 % of the hour at 12 m/s); the user kept 3 km (2026-11-27). One seed, one
probe: the study's three seeds x 3 M steps decide.

- **Accurate**: every number is measured, standard or a stated assumption (tables below). Nine defects found in my own v7 code while building
  it were fixed, each with a test (the worst: discoveries earned no reward; the adaptive FEC ratcheted to 50 % parity on a clean link; the
  pacer held 2 Mb/s and skipped every other frame; the live path dropped frames decoded within their own second).
- **Consistent**: one ns-3 program for calibration, banks and the live check (sha-checked); one transport implementation in both; the replay
  reproduces its own runs exactly (0.179 / 0.180, 0.827 / 0.831, 0.390 / 0.394); the banks' world generator matches ns-3 in lockstep within
  ~0.01 frames per captured frame at mild / medium / extreme and coverage within ~5 % -- with one systematic gap: ~0.05 optimistic at harsh.
- **Realistic**: real camera frames (180 kB, measured), real MAVLink sizes and rates, a WireGuard tunnel, one bearer per SIM, a 300 kB modem
  buffer, the relay's delay-based pacing, the MAVLink mission protocol, PX4's data-link-loss failsafe, 3GPP's aerial channel, 12 cells with
  background load, RLF and handover. What is not modelled is listed in Section 13.



## 0. The 2026-11-27 rework: the search area, the reward, learning

The first v7 training (launched 2026-11-27 12:13, stopped by the user at seed 43 of the first cell) did not learn, and the world could not meet
the paper's targets (user, 2026-11-27: ideal N = 6 coverage and discovery > 90 %; ideal N = 3 CPPO must beat the lawnmower). What was found,
what changed, and the evidence (48 one-hour missions per setting unless stated; training physics; ideal link):

**Why the first run failed (measured on its logs).** The cell-choice entropy stayed at ln 625 (uniform) for 3 M steps and the KL between
updates at ~1e-6; explained variance ~0 until 2.5 M steps. Three causes, all fixed:
1. *Diluted policy gradient.* With the decision mask, a drone chooses once per sweep (~2-3 % of samples); the loss and the advantage
   normalisation averaged over ALL samples, so the gradient was ~40x too small and sat at Adam's epsilon. Now both use the deciding samples only
   (`ppo/train_sar.py`), and so does the KL that stops an update early.
2. *A reward built for 20-minute missions with a 300 m sensor.* A 500 x coverage lump at the end of the hour (beyond the 333 s horizon), a -200
   whenever the person's survival window closed (most hours, at a random time), 3 per 200 m cell half imaged, paper 2's dispersion bonus (larger
   than the search terms). Now (`env/analytical_env.py`, `env/v7_sensing.py`): **500 x the area newly imaged** (the same total as the old terminal
   bonus, paid as it is earned) + **200 x the prior probability searched out** (the belief mass the Koopman update removes over the mass at the
   start: search theory's probability of success) + **the find** (200 x the survival weight, unchanged).
3. *Credit for temporally extended choices.* A cell's sweep pays over the next ~10 minutes; the advantage (GAE lambda 0.95) sees ~20 s of
   transit, which looks the same for every cell. With fixes 1-2 alone the second probe's policy was still ~uniform (entropy 3.21 vs 3.22) and its
   argmax readout read 0.96 coverage one evaluation and 0.05 the next (every drone re-sweeping the centre cell): the "result" was the argmax of
   noise. Fix: **potential-based shaping** (Ng, Harada & Russell 1999), phi = the search reward still to come from the cells the drones are
   committed to (each cell once), reward += 0.997 phi' - phi: a choice is credited when it is made, the transit is charged through the discount,
   a cell already imaged or already taken earns nothing, and the optimal policy is provably unchanged.
4. *Too large a step once the gradient was right.* Paper 3 gave the cell network 10x the learning rate (`cell_lr_mult`) to make up for the
   diluted gradient; with fix 1 it took full Adam steps of 1e-2 and ONE update made the policy deterministic (third probe: printed entropy
   0.000, KL 0, identical evaluations -- it stopped exploring). The KL guard had not fired: its estimate (old - new log-probability) went
   negative, was divided by the number of drones although usually one decides per sample, and was checked only at the end of an epoch. Now:
   the k3 estimator (ratio - 1 - log ratio) per decision, an update stops as soon as it exceeds 1.5 x target_kl, the cell network at the base
   rate x 3 (`cell_lr_mult` 3; at 1 the fifth probe learned slowly) and an entropy bonus of 0.01 (paper 3: 0.003).
5. *Lockstep missions.* The training pool resets every environment at once, so all 400-856 missions ran in step: with ~12-minute sweeps
   their drones asked for cells in bursts at the same moments, and most 64-step rollouts held NO decision (fourth probe: zero policy gradient
   in 9 updates of 12, the policy still uniform at 180k steps). Paper 3's decisions every ~14 s never showed it. Now each env's first mission
   ends at a random step (`training.desync_first_episode`, `ppo/ray_env_pool.py`), so missions are spread over the hour; later ones run in full.
6. *The policy could not see which cells were taken.* Its input "where each drone is headed" was the drone's current waypoint -- in v7 the
   next corner of its sweep, which lies between cells -- and the spatial head's claim map (a 180 m Gaussian) then did not mark the taken
   cell: the fifth probe sent four of six drones to the same cell at launch (coverage at 15 min half the lawnmower's). Now a committed drone
   reports the centre of the cell it searches.

**Why the targets were out of reach (physics).** With the real camera (a 57.6 m swath) six drones image ~12 km2 in an hour: the lawnmower
covered 0.48 of the 25 km2 map, so 90 % coverage was impossible. And discovery > 90 % was impossible with paper 2's 30-50 minute survival
window in a one-hour mission: a lawnmower imaging 98 % of a 3 km area found only 77 % of people alive (the second half-hour cannot save anyone).

**What changed in the world** (`ppo/config.py` v7_experiment):
- **The search area.** A real mission searches an area the planner draws around the last known position (LKP), sized to the resources, and
  launches from there. The environment's world is now a **3 x 3 km search area** (the prior's +-2 sigma: 91 % of its probability), the base at
  its centre (the LKP), placed uniformly at random in the 5 km ns-3 radio world each episode (`V7Sensing.offset`), so over many missions the
  drones meet the whole calibrated radio map. The network model, calibration and banks are unchanged; the link is asked at the drones'
  radio-world places. Lawnmower frames decoded per captured frame (held-out banks): N = 3 0.94 / 0.90 / 0.56 / 0.03 at mild / medium / harsh /
  extreme against 0.95 / 0.91 / 0.58 / 0.01 in the old geometry (the gate); N = 6 0.86 / 0.86 / 0.39 / 0.02 against 0.85 / 0.80 / 0.49 / 0.03
  (harsh: the held-out runs are harsher than the bank, as before).
- **The incident's probability map.** The person walked 400-900 m from the LKP in a direction drawn per incident (a trail, a drainage, a phone
  ping); the planner's prior is a Gaussian (sigma 750 m per axis) centred there, and the person is drawn from that same Gaussian, truncated to
  the area (the prior's flat 0.02 floor removed: half its mass was uniform). The search area stays centred on the LKP, where the team is.
  Before: anywhere in the 5 km map, the prior's centre exactly 750 m away. An intermediate version (prior centred ON the LKP every mission) was
  tried and dropped: every mission had the same map, so CPPO learned one fixed plan and the lawnmower's centre-out bands already were a good one
  (N = 3, 96 paired missions: CPPO - lawnmower discovery -0.06 [-0.18, +0.06], time to find -67 s [-412, +275]) -- an ideal link then gives a
  belief-guided search nothing to use. With incident-specific maps (48 missions): belief-greedy N = 3 discovery 0.75 vs lawnmower 0.67, time to
  find (found) 1188 vs 1698 s; N = 6 0.98 / 0.92 for both, found 1006 vs 1233 s. The lawnmower sweeps the area uniformly (as a survey does): it
  does not use the map.
- **The person stays findable all mission.** A person lost on land survives a one-hour search (ISRID: survival over the first day is the
  rule); paper 2's 30-50 minute window was set for 20-minute missions. The window remains the time constant of the find reward's urgency weight,
  and time to find is reported.
- **The action cell is 600 m** (a 5 x 5 grid; 14 tracks of 600 m, 42.9 m apart). 200 m cells cost ~120 s each against 77 s of track (10 turns):
  half the lawnmower's area rate. Belief-greedy controller (expected detection gain per second), 3 km area, 48 missions:

  | cell | N = 6 coverage / discovery | N = 3 coverage / discovery / time to find |
  |---|---|---|
  | 200 m | 0.87 / 0.77 | 0.55 / 0.67 / 1152 s |
  | 300 m | 0.91 / 0.77 | 0.56 / 0.67 / 1187 s |
  | **600 m** | **0.99 / 0.96** | 0.58 / 0.65 / 901 s |
  | lawnmower | 0.98 / 0.94 | 0.67 / 0.63 / 1498 s |

- **A cell's sweep skips tracks already imaged** (>= 90 % of the strip), as a survey planner replans the remaining area; a cell imaged everywhere
  is swept again in full (a second look).
- **Drones launch 10 s apart**, as a crew launches a fleet (simultaneous launches asked for every first cell in the same second).
- **A realistic X500 V2 sortie cycle (2026-11-27 evening, `JUSTIFY.md` Section 2)**: full packs at launch (paper 2 started drones 2..N on
  84..18 % charge), 60 s to survey height, 90 s landing, 75 s swaps, 15 min packs at 12 m/s (PX4's default speed limit; paper 2: 20.8 min at
  15 m/s), return by PX4-style remaining-flight-time reserve. Drones search 68 % of the hour (paper 2's fleet: 89-91 %).
- **500 m blocks** (replacing 600 m): a 600 m block (~14 min) outlasted a realistic search leg (~10 min); a 500 m block is 22 waypoints flown
  in 9.0 min. The banks measured 10-waypoint uploads (the 200 m sweep): `ppo.config.V7_MISSION_ITEMS` (22) now drives the sweep, the bank
  build, the live ns-3 link and the pipeline's consistency check; `cluster/run_v7.sh` rebuilds the banks (~5 h) before training.
- **Consequence, kept by the user**: in the 3 km area six realistic drones image ~0.7-0.77 of it in an hour (lawnmower 0.77), not 0.9.
- **80-minute missions (user, 2026-11-27)** instead of 1 h (`V7_MISSION_S = 4800`): the six-drone probe model (trained on 1 h) reached 0.886
  coverage / 0.938 discovery in 80 minutes (lawnmower 0.919 / 0.896; 48 paired missions) and found the person 747 s sooner. The study also reports
  coverage at 60 min.
- Two bugs of my own in this rework, caught before any training: a duplicated `"link"` and `"detection"` key in the config literal (the second
  silently replaced the first: the lawnmower briefly flew 500 m track spacing); a 2.5 km area that is not a whole number of cells.

## 1. The camera: what a frame is

| item | value | source | why |
|---|---|---|---|
| sensor | OV9281, 1280 x 720 MJPG, mono, global shutter, 3 um pixels | the field kit (Waveshare OV9281) | the kit's camera; MJPG so the Pi forwards without re-encoding |
| lens | 8 mm M12 -> f = 2,667 px | assumed (D1) | the stock 1.65 mm lens gives 22 cm/px at 120 m: a person is 2 px, not detectable |
| altitude | 120 m | paper 3 (legal maximum in most places) | |
| ground resolution | 4.5 cm/px | geometry | |
| footprint | 57.6 m across x 32.4 m along track | geometry (long side across the track) | |
| person | 0.5 m (shoulder width) = 11.1 px | geometry; 0.5 m assumed | a nadir camera sees shoulders / a lying person's width |
| frame rate | 1 frame/s captured | assumed | at 15 m/s the drone moves 15 m between frames: 54 % forward overlap, each ground point in ~2.2 frames. 2 fps would double the uplink for no new ground |
| frame size | lognormal, median 180 kB (p10 131, p90 235) | **measured**: `simulation/measure/frame_sizes.py`, `data/v7/frame_sizes.json` | 150 VisDrone images resampled to 4.5 cm/px, 1280 x 720 mono, JPEG q85 + 2 DN sensor noise (q75: 131 kB, q95: 345 kB). VisDrone is urban: rural frames are likely smaller, so this is conservative |
| detection | pd(pixels) from a YOLOv9-tiny fine-tuned on VisDrone (15 epochs), tested on grayscale: recall 0.21 / 0.45 / 0.53 / 0.60 / **0.64** at 3 / 5 / 7 / 9 / **11 px** (a person at 120 m), ~0.64 above; precision 0.72 at confidence 0.25 | **measured**: `simulation/measure/detection_curve.py`, `data/v7/detection_curve.json` | grayscale because the sensor is mono; recall vs box width at the frame's own 1280 px (IoU >= 0.3) |
| detection time | 0.13 s per frame | assumed from a measurement | ~86 ms per frame (the field kit's detector on the ground computer, 2026-11-01) + the M/D/1 wait at 6 frames/s (52 % busy) |

## 2. Packets

| item | value | source |
|---|---|---|
| tunnel | WireGuard over the carrier's IP, MTU 1,420 | standard (WireGuard's default MTU) |
| frame chunk | 1,368 B payload + 24 B frame header = 1,392 B | 1,420 - 20 (inner IPv4) - 8 (UDP) - 24 |
| on the radio | 1,480 B per chunk (+ 20 outer IPv4 + 8 UDP + 32 WireGuard) | <= 1,500 B Ethernet MTU: no fragmentation |
| frame header (24 B) | frame id, chunk index, chunk count, capture time, layout (bytes, blocks, data/parity per block) | assumed: any one chunk lets the receiver set up the frame |
| chunks per frame | ~133 at the median size (+ parity) | |
| MAVLink 2 | 10 B header + payload + 2 B CRC; HEARTBEAT 21 B, GLOBAL_POSITION_INT 40, ATTITUDE 40, SYS_STATUS 43, BATTERY_STATUS 54, GPS_RAW_INT 42, MISSION_COUNT 20, MISSION_ITEM_INT 51, MISSION_REQUEST_INT 17, MISSION_ACK 16, COMMAND_LONG 45, COMMAND_ACK 22 | standard (MAVLink 2 message definitions) |
| tunnel overhead per MAVLink packet | 88 B | WireGuard 32 + inner 28 + outer 28 |

## 3. Traffic per drone, and what 3 -> 6 drones does

| stream | rate | volume per drone |
|---|---|---|
| camera frames (median 180 kB, 1 fps) | 133 chunks/s | **1.56 Mb/s** with headers (offered; what is carried depends on the link, Section 6) |
| FEC parity (adaptive, 10-50 %) | | +0.16-0.78 Mb/s |
| MAVLink telemetry: HEARTBEAT 1 Hz, GLOBAL_POSITION_INT 5 Hz, ATTITUDE 5 Hz, SYS_STATUS 1 Hz, BATTERY_STATUS 1 Hz, GPS_RAW_INT 1 Hz | 14 packets/s | 14 kb/s (560 B/s payload + 88 B tunnel per packet) |
| downlink: GCS heartbeat 1 Hz, frame reports, pacing feedback 4 Hz, NACKs, mission uploads | | ~10 kb/s |

Offered uplink: **N = 3: ~4.7 Mb/s, N = 6: ~9.4 Mb/s** before parity. Paper 2's network (two serving cells, 10 MHz) has the six drones three to a cell:
4.7 Mb/s per cell from the swarm plus the cell's ground users -- a large share of a 10 MHz LTE uplink at the drones' SINR. So 3 -> 6 is not
"twice the drones": each drone gets a smaller share of its cell, frames take longer, more are skipped. Measured below (Section 8).

## 4. The control loop

```
camera (1 fps) -> Pi relay (paced) -> LTE uplink -> PGW -> backhaul (15 ms) -> ground computer:
    frame decoded (FEC / repair) -> detector (0.13 s) -> belief update -> CPPO (when a drone is idle) -> MAVLink mission upload (12 exchanges)
    -> PX4 flies the cell's sweep onboard (~10-12 min for a 600 m cell) -> idle -> the next cell
```

- **What the policy decides**: a 600 m cell of the 3 x 3 km search area to SEARCH (Section 0). The controller uploads its sweep -- 14 tracks
  42.9 m apart (>= 20 % sidelap with the 57.6 m swath), boustrophedon from the corner nearest the drone, skipping tracks already imaged -- by the
  MAVLink mission protocol, then MAV_CMD_MISSION_START. PX4 flies it onboard. (A point to visit would be meaningless: a 58 m swath cannot image a
  cell from its centre.)
- **When**: the controller tasks a drone only when it knows the drone is idle -- its sweep done and a position report received within the last
  second -- and no upload to it is in flight. The policy is queried every second (the information rate: frames and telemetry), and a decision
  takes effect every ~10-12 min per drone (sooner after a battery swap). The decision mask trains on exactly those decisions.
- **The upload** (https://mavlink.io/en/services/mission.html): MISSION_COUNT -> MISSION_REQUEST_INT(0); MISSION_ITEM_INT(j) -> MISSION_REQUEST_INT(j+1)
  (the last -> MISSION_ACK); COMMAND_LONG(MISSION_START) -> COMMAND_ACK: 12 request/answer exchanges, ~0.52 s on a good link (measured). Retries
  (paper 1's "action" arm): QGroundControl's 250 ms per-message timeout, 5 retries; without ("none"): each message once, 1.5 s wait.
- **The lawnmower**: its whole plan is a PX4 mission uploaded on the pad (the dock's link) and flown onboard -- as a real survey is. It sends
  nothing in flight; the command arms do not touch it.
- **The controller's view** of a drone is its newest delivered GLOBAL_POSITION_INT (5 Hz).
- **Failsafe**: PX4's data-link-loss failsafe: no GCS heartbeat for COM_DL_LOSS_T = 10 s (PX4's default) -> return to launch (NAV_DLL_ACT = RTL).
- **Evidence**: a decoded frame is applied when it is delivered + the detection time, from the pose it was captured at (the Pi tags every frame
  with the flight controller's pose). A frame that is lost or skipped is no look at all: no coverage, no negative evidence.

## 5. The network (ns-3 LENA 3.41, `simulation/ns3/v7_lte.cc`)

| item | value | source / why |
|---|---|---|
| geometry | 5 x 5 km; paper 2's two serving eNBs (1250, 2500), (3750, 2500), 35 m masts; + 10 neighbour sites on the same 2.5 km grid (rows 5 km above / below) | paper 2; neighbours: an aerial UE at 120 m has line of sight to many cells and their uplink interference is THE aerial-LTE effect (3GPP TR 36.777). The square's edges become real cell edges |
| carrier | Band 20, EARFCN 6300 / 24300 (806 / 847 MHz), 10 MHz (50 RB) | paper 2 |
| power | eNB 46 dBm, UE 23 dBm; noise figure 5 / 9 dB | 3GPP typical (TR 36.814) |
| path loss, drones | TR 36.777 RMa-AV (LOS above 40 m); shadowing 4.2 exp(-0.0046 h) dB, spatially correlated (50 m), shared UL/DL | standard (3GPP TR 36.777 Annex B) |
| path loss, ground users | TR 38.901 RMa (LOS probability, breakpoint distance; 4 / 8 dB shadowing) | standard |
| fast fading | Rician, K = 7 dB, RMS delay spread 32 ns, 42 Hz Doppler (15 m/s at 847 MHz) | TR 38.901 RMa LOS parameters (`fading/make_rician_trace.py`); replaces paper 3's EVA 60 km/h Rayleigh, which is for ground UEs in NLOS |
| scheduler | proportional fair | paper 2 |
| uplink power control | closed loop, P0 -85 dBm, alpha 1 | **measured choice**: with fractional control (alpha 0.8, P0 -90) an aerial UE in LOS never exceeded ~8 dB uplink SINR, so paper 2's 23 / 14.7 dB tiers were unreachable |
| handover | A3-RSRP, 3 dB hysteresis, 320 ms time to trigger, X2 | standard operator values (TS 36.331 ranges) |
| radio-link failure | Qout -5 dB / Qin -3.9 dB, T310 1 s, N310 6 (LENA defaults) | standard (TS 36.133 / 36.331); verified to trigger (the old two-cell network never had one) |
| control channel | LENA's PDCCH error model OFF | it has no aggregation-level adaptation and every cell's control region interferes at full power every TTI: it lost ~7 % of small downlink packets at 7-25 dB mean DL SINR with 12 masts in view. Real eNBs raise the aggregation level (up to 8 CCEs). `--ctrl-error true` = the pessimistic sensitivity case |
| bearer | ONE default bearer (QCI 9) per drone: frames and MAVLink share the modem queue | a commercial SIM has no priority bearer (a dedicated QCI 7 bearer also did not change uplink routing in this LENA build) |
| RLC | UM, transmit buffer 300 kB, discard timer 1.5 s | LENA's default buffer is 10 kB (never changed in paper 3). 300 kB: a UE modem's order of magnitude (published measurements put UE buffers near 300 kB; the paper-3 v2 forensics showed 1 MB makes frames "late, not lost") |
| background load | serving cells: 3 ground users each, Poisson UDP 0.5 Mb/s up / 2 Mb/s down; neighbour cells: 3 power-controlled uplink transmitters + the mast's downlink, active 40 % of the time (spectrum waveforms) | D4. Waveforms instead of real users in the 10 neighbour cells: identical interference, 4.5x faster (real users are computed at every cell every TTI) |
| backhaul | PGW -> ground controller 15 ms one way, 1 Gb/s, no injected loss | assumed: carrier core + internet + VPN to a ground station. Paper 2's tier loss (3-25 % iid) and 3-15 Mb/s caps are only a comparison mode (`--paper2-loss`, `--paper2-bw`) |

**Tiers** (D3) keep paper 2's per-tier mean uplink SINR (23 / 14.7 / 7.1 / -6.6 dB); the only fitted number is the drones' **excess path loss**
(terrain, foliage, airframe), chosen so six drones' mean uplink SINR meets the target. Everything else -- delay, loss, throughput, frames -- is what
ns-3 then does, reported, not fitted.

## 6. The transport (frames) and paper 1's arms

- **Relay pacing** (always on: it is the sender's rate control, not a protocol arm): a delay-based controller of the kind real-time video uses
  (GCC / NADA, simplified). Every 250 ms the ground reports the bytes received, over what active span, and the queueing delay (one-way delay above
  its running minimum). Queue < 50 ms while sending: +8 %; > 150 ms: 0.85 x the received rate; nothing received: x 0.7; no feedback for 1 s:
  x 0.5; 64 kb/s - 20 Mb/s. Without pacing, a relay that writes a whole frame into the modem delays MAVLink by 1.5-3 s (measured).
- **One frame in flight**: the relay skips a new frame while the last has no receiver report (and is younger than 2 x the smoothed transfer time +
  0.2 s). Old frames are never queued behind new ones: the freshest view wins.
- **FEC**: MDS block code over blocks of 24 data chunks + parity (Reed-Solomon-like: a block decodes from any 24 of its packets). Fixed 25 %
  (the fec_ arms) or adaptive: parity = clamp(2 x loss + 0.05, 10 %, 50 %) from the receiver reports' chunk loss.
- **NACK repair**: when a frame's stream stalls (no packet for max(30 ms, 4 x the mean gap)) the receiver asks for every missing packet of each
  undecodable block, at most 2 rounds, before the frame's 5 s timeout. Repairs go first in the relay's queue.
- **Paper 1's arms**: `none` (frames once, uploads without retries), `observation` (frames repaired), `action` (uploads with the protocol's
  retries), `both`, each with and without fixed 25 % FEC (`fec_*`). `adaptive` = adaptive FEC + repair + upload retries: what a fielded system
  ships, what the policy trains with (D5).

## 7. The bank, the replay and the checks

- **Bank** (`python -m simulation.ns3.v7_bank build`): per fleet size x tier x frame transport, 30-minute ns-3 runs (16 of three drones, 12 of six:
  86,400 / 129,600 drone-seconds) with the drones flying survey-like paths at 120 m (45 % full-width tracks, 40 % random waypoints, 15 % hovers), the
  full traffic of Sections 3 and 6, and every second a mission-upload probe of each kind. Per drone-second it stores the frame captured (decoded /
  lost / skipped, latency, size), the five position reports' delays, both kinds of upload outcome, the heartbeat, SINR and cell. Every fourth run is
  held out ("test": 4 runs of three drones, 3 of six): training never sees them, the study uses only them. Runs differ a lot -- each is its own
  radio world (shadowing map, ground users' and interferers' places, flights): at harsh N = 6 one run decodes 0.18 frames/s and another 0.56 (UL
  SINR 4.5-8.3 dB). The first banks (12 / 6 runs) held out ONE N = 6 run, the worst harsh one; the gate caught it (Section 12).
- **Replay** (`env/v7_link.py`): a drone follows one ns-3 drone's series while it stays in the same 250 m place-bin (folded over the layout's mirror
  axes) and continues from a random second ns-3 spent in the new bin when it moves.
- **Gate before training** (`python -m ppo.study_v7 --gate`): the banks against ns-3 itself in lockstep, on lawnmower and random-cell flights, every
  degraded tier, both fleet sizes, the trained transport and `none`. Tolerances: frames decoded and position reports +-0.03, uploads +-0.05, frame
  latency and coverage at 15 min +-10 % of the bank's.
- **Validation after training** (`--validate-live`): the same for the trained policies (their cells may cluster drones in one cell, which the gate's
  flights do not).
- **Provenance**: the calibration records the ns-3 binary's sha256; the bank build refuses another binary; `data/v7/bank/MANIFEST.json` (every bank
  file's sha256) and the calibration and detection curve are in the workers' code fingerprint.

## 8. Sensing, belief and reward (`env/v7_sensing.py`)

- **Coverage** is the imaged fraction of the 3 x 3 km search area on a 5 m raster (each delivered frame's 57.6 x 32.4 m footprint at its capture
  pose and heading). The policy's coverage map shows each 600 m cell's imaged fraction.
- **Belief** (Section 0: a Gaussian of sigma 750 m around the LKP at the area's centre; the person is drawn from it): each frame applies the
  search-theory negative update to every cell it imaged, weighted by the fraction imaged, with the measured pd: p' = p (1 - pd a) / (1 - p pd a).
  No smoothing (a stationary person).
- **Detection**: a person inside a delivered frame's footprint is found with probability pd(11 px) (one independent draw per frame). A found person
  counts as confirmed (an operator checks the detection; the detector's false alarms cost operator time, not discovery -- precision is reported).
- **Reward** (Section 0): 500 x the area newly imaged + 200 x the prior probability searched out + 200 x the survival weight for the find, minus
  paper 2's step cost, plus potential-based shaping (gamma phi' - phi, phi = the search reward still to come from committed cells). (A defect
  fixed 2026-11-26: v7 discoveries were counted but not rewarded.)
- **Observation**: paper 3's layout on the 5 x 5 grid: belief, the imaged fraction per cell, each drone's last DELIVERED state, and per drone the
  frames-decoded share (30 s EWMA) as its link slot.
- **Airframe**: paper 3's (kinematic, X500 limits on PX4 defaults: 15 m/s, 3 m/s^2, 3 / 1.5 m/s climb / descent), flown in Godot 4 for the study
  (parity with the training physics tested, including drones sharing a waypoint). Battery and swaps: paper 3's (a sortie ~20 min, 25 s swaps);
  drones launch 10 s apart.

## 9. Training and the study

- 10 cells (ideal, mild, medium, harsh, extreme x N = 3, 6) x seeds 42, 43, 44 x 3 M steps, 1 h missions (3,600 policy queries per mission,
  ~830 missions per run), trained on the adaptive transport over the banks' training runs; paper 3's recipe otherwise (spatial cell head, decision
  mask -- now with the loss, advantage and KL over the deciding samples --, argmax readout).
- Study: 30 held-out 1 h missions per setting, Godot physics, the banks' held-out runs; CPPO per seed, the lawnmower once, the untrained network per
  seed. Settings: ideal (adaptive only) and every degraded tier x 9 arms. 6,660 CPPO + 2,220 lawnmower + 900 untrained missions.
- Tables: A (CPPO vs lawnmower vs untrained on the adaptive transport), B (paper 1's arms minus none), C (fec_ minus the same arm), D (adaptive minus
  none and minus fec_both). Metrics: discovery, time to find (a miss = 3,600 s), coverage at 15 / 30 / 60 min; frames decoded, frame latency,
  upload delivery, data-link-loss RTLs.

## 10. Measured: the tiers (`data/v7/calibration.json`, 2026-11-26)

Check pass with the final ns-3 program, 3 runs x 600 s per row, survey-like flights at 120 m, adaptive transport. Excess loss fitted at N = 6 (paper 2's
geometry: three drones per serving cell) and used unchanged for N = 3, as in paper 3. Medium was re-fitted with the final program (its first fit, made
on an earlier program's grid, missed by 2.2 dB: the pacer fix doubled the drones' real uplink load, which raises the interference between the two
serving cells).

| fleet | tier | excess dB | UL SINR dB (paper 2) | DL SINR dB | goodput kb/s per drone | frames/s decoded | frame latency med / p90 s | frames lost / skipped | telemetry delay med / p90 ms | mission upload ok (retries / none) | handovers / drone-min | RLF / drone-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | lte_mild | 2.2 | 23.1 (23.0) | 19.0 | 1535 | 0.79 | 0.29 / 1.08 | 0.04 / 0.17 | 28 / 74 | 0.996 / 0.880 | 1.96 | 6.10 |
| 6 | lte_medium | 11.4 | 15.7 (14.7) | 19.0 | 1377 | 0.70 | 0.54 / 1.43 | 0.03 / 0.27 | 28 / 105 | 0.998 / 0.913 | 1.88 | 5.76 |
| 6 | lte_harsh | 21.0 | 7.4 (7.1) | 12.7 | 822 | 0.40 | 0.93 / 2.78 | 0.07 / 0.54 | 30 / 171 | 0.993 / 0.916 | 1.95 | 4.75 |
| 6 | lte_extreme | 35.1 | -7.4 (-6.6) | 8.1 | 26 | 0.00 | 1.79 / 4.17 | 0.20 / 0.80 | 832 / 23524 | 0.178 / 0.176 | 2.20 | 6.10 |
| 3 | lte_mild | 2.2 | 24.1 (23.0) | 25.4 | 1670 | 0.89 | 0.16 / 0.67 | 0.02 / 0.09 | 27 / 50 | 1.000 / 0.937 | 1.39 | 2.71 |
| 3 | lte_medium | 11.4 | 16.3 (14.7) | 23.7 | 1485 | 0.76 | 0.35 / 1.32 | 0.03 / 0.21 | 28 / 81 | 0.999 / 0.951 | 1.50 | 2.03 |
| 3 | lte_harsh | 21.0 | 5.9 (7.1) | 12.2 | 781 | 0.35 | 0.84 / 2.74 | 0.08 / 0.56 | 30 / 174 | 0.994 / 0.915 | 2.26 | 4.07 |
| 3 | lte_extreme | 35.1 | -8.4 (-6.6) | 6.2 | 18 | 0.00 | 3.29 / 4.29 | 0.20 / 0.80 | 1039 / 32176 | 0.147 / 0.146 | 2.55 | 8.14 |

Reading it:
- **SINR**: every N = 6 tier within 1 dB of paper 2's (mild +0.1, medium +1.0, harsh +0.3, extreme -0.8). N = 3 differs by up to 1.8 dB with the
  same excess (fewer drones, other flights, other interference): reported, not re-fitted -- the tier is the radio condition, not a fleet-specific number.
- **Frames are the bottleneck, not packets.** The camera offers 1.56 Mb/s. At mild a drone carries almost all of it (0.8-0.9 frames/s decoded,
  0.16-0.29 s median latency); at harsh 0.35-0.40 frames/s with ~0.9 s latency, and most of the missing frames are SKIPPED by the relay (its last
  frame still in flight: 54-56 %), not lost (7-8 %). At extreme the uplink is gone (18-26 kb/s, no frame decodes): paper 2's "radio hard limit".
- **What a skipped frame means on the ground**: at 15 m/s with a 32.4 m along-track footprint, 0.4 frames/s leaves ~37.5 m between frame centres:
  ~14 % of each track unimaged (0.35/s: ~24 %). This is how the network shapes the search.
- **3 -> 6 drones** costs each drone ~10 % of its frame rate at mild (0.89 -> 0.79) and doubles the median frame latency (0.16 -> 0.29 s): six drones
  share two cells. (At medium and harsh the two fleets' rows differ by less than the runs' noise: 3 x 10 min.)
- **Telemetry** (5 Hz position) stays at ~28-30 ms median in every usable tier (pacing keeps the modem queue short); its p90 rises from 50 to 170 ms.
  At extreme it is ~1 s median and tens of seconds at p90: the controller is blind.
- **Mission uploads**: with the protocol's retries 99.2-100 % complete at mild-harsh; without, 76-95 %. At extreme ~15-18 % either way.
- **Mobility**: 1.4-2.6 handovers per drone-minute (an aerial UE at 120 m sees many cells of similar strength: high, within the range reported for
  aerial UEs; no height-specific mobility settings are applied, so it is on the pessimistic side) and 2-11 radio-link failures per drone-hour.

## 11. Measured: the banks (`data/v7/bank`, 2026-11-26)

All runs of a (fleet, tier) fly the same paths and channel realisations for every transport (same run numbers): the transports' rows differ by the
traffic alone. Final banks: 560 runs (N = 3: 16 runs, N = 6: 12 runs per row; `python -m simulation.ns3.v7_bank stats`).

| fleet | tier | transport | UL SINR dB | goodput kb/s | frames/s decoded | decoded / lost / skipped | latency med / p90 s | telemetry med / p90 ms | mission upload ok (retries / none) |
|---|---|---|---|---|---|---|---|---|---|
| 3 | lte_mild | none | 23.0 | 1477 | 0.90 | 0.90 / 0.06 / 0.04 | 0.17 / 0.43 | 27 / 45 | 0.997 / 0.907 |
| 3 | lte_mild | fec | 23.1 | 1818 | 0.89 | 0.89 / 0.05 / 0.06 | 0.21 / 0.55 | 28 / 51 | 0.997 / 0.903 |
| 3 | lte_mild | repair | 22.9 | 1491 | 0.91 | 0.91 / 0.03 / 0.06 | 0.18 / 0.52 | 27 / 47 | 0.996 / 0.906 |
| 3 | lte_mild | fecrepair | 23.0 | 1812 | 0.88 | 0.88 / 0.03 / 0.09 | 0.22 / 0.66 | 28 / 53 | 0.996 / 0.902 |
| 3 | lte_mild | adaptive | 23.1 | 1671 | 0.90 | 0.90 / 0.03 / 0.07 | 0.20 / 0.56 | 27 / 49 | 0.996 / 0.904 |
| 3 | lte_medium | none | 14.8 | 1317 | 0.78 | 0.78 / 0.08 / 0.14 | 0.28 / 0.76 | 27 / 73 | 0.996 / 0.906 |
| 3 | lte_medium | fec | 14.8 | 1582 | 0.77 | 0.77 / 0.06 / 0.17 | 0.36 / 0.98 | 28 / 86 | 0.995 / 0.904 |
| 3 | lte_medium | repair | 15.0 | 1355 | 0.81 | 0.81 / 0.04 / 0.15 | 0.29 / 0.88 | 27 / 76 | 0.996 / 0.905 |
| 3 | lte_medium | fecrepair | 15.1 | 1596 | 0.76 | 0.76 / 0.04 / 0.19 | 0.35 / 1.05 | 28 / 86 | 0.996 / 0.903 |
| 3 | lte_medium | adaptive | 15.0 | 1468 | 0.77 | 0.77 / 0.05 / 0.18 | 0.32 / 0.96 | 28 / 82 | 0.996 / 0.905 |
| 3 | lte_harsh | none | 6.8 | 846 | 0.49 | 0.49 / 0.08 / 0.43 | 0.68 / 1.86 | 28 / 145 | 0.984 / 0.904 |
| 3 | lte_harsh | fec | 6.8 | 956 | 0.45 | 0.45 / 0.07 / 0.48 | 0.82 / 2.26 | 29 / 158 | 0.984 / 0.902 |
| 3 | lte_harsh | repair | 6.8 | 881 | 0.49 | 0.49 / 0.06 / 0.45 | 0.72 / 2.17 | 28 / 153 | 0.985 / 0.903 |
| 3 | lte_harsh | fecrepair | 6.8 | 964 | 0.43 | 0.43 / 0.06 / 0.51 | 0.84 / 2.48 | 29 / 161 | 0.985 / 0.904 |
| 3 | lte_harsh | adaptive | 6.8 | 924 | 0.44 | 0.44 / 0.07 / 0.49 | 0.76 / 2.26 | 29 / 156 | 0.985 / 0.904 |
| 3 | lte_extreme | none | -7.3 | 70 | 0.03 | 0.03 / 0.22 / 0.74 | 0.97 / 2.85 | 1599 / 31577 | 0.169 / 0.168 |
| 3 | lte_extreme | fec | -7.3 | 76 | 0.03 | 0.03 / 0.22 / 0.76 | 1.13 / 3.12 | 1545 / 30449 | 0.171 / 0.170 |
| 3 | lte_extreme | repair | -7.3 | 59 | 0.02 | 0.02 / 0.21 / 0.76 | 1.01 / 3.18 | 816 / 28290 | 0.197 / 0.195 |
| 3 | lte_extreme | fecrepair | -7.3 | 53 | 0.02 | 0.02 / 0.21 / 0.78 | 1.20 / 3.48 | 781 / 27871 | 0.201 / 0.199 |
| 3 | lte_extreme | adaptive | -7.3 | 51 | 0.02 | 0.02 / 0.21 / 0.78 | 1.14 / 3.36 | 618 / 26376 | 0.207 / 0.205 |
| 6 | lte_mild | none | 23.8 | 1403 | 0.78 | 0.78 / 0.14 / 0.08 | 0.19 / 0.51 | 28 / 49 | 0.998 / 0.881 |
| 6 | lte_mild | fec | 23.5 | 1650 | 0.79 | 0.79 / 0.08 / 0.14 | 0.30 / 0.84 | 28 / 68 | 0.998 / 0.866 |
| 6 | lte_mild | repair | 23.7 | 1465 | 0.85 | 0.85 / 0.04 / 0.11 | 0.23 / 0.80 | 28 / 58 | 0.998 / 0.873 |
| 6 | lte_mild | fecrepair | 23.5 | 1690 | 0.78 | 0.78 / 0.03 / 0.19 | 0.35 / 1.18 | 28 / 83 | 0.997 / 0.860 |
| 6 | lte_mild | adaptive | 23.7 | 1593 | 0.82 | 0.82 / 0.03 / 0.15 | 0.29 / 1.02 | 28 / 70 | 0.998 / 0.866 |
| 6 | lte_medium | none | 15.5 | 1222 | 0.69 | 0.69 / 0.11 / 0.20 | 0.39 / 0.93 | 28 / 85 | 0.994 / 0.896 |
| 6 | lte_medium | fec | 15.8 | 1446 | 0.70 | 0.70 / 0.05 / 0.25 | 0.54 / 1.28 | 28 / 102 | 0.995 / 0.893 |
| 6 | lte_medium | repair | 15.7 | 1298 | 0.76 | 0.76 / 0.03 / 0.21 | 0.44 / 1.22 | 28 / 96 | 0.994 / 0.894 |
| 6 | lte_medium | fecrepair | 15.6 | 1448 | 0.68 | 0.68 / 0.03 / 0.28 | 0.57 / 1.52 | 28 / 112 | 0.994 / 0.891 |
| 6 | lte_medium | adaptive | 15.7 | 1388 | 0.72 | 0.72 / 0.03 / 0.25 | 0.50 / 1.37 | 28 / 103 | 0.995 / 0.892 |
| 6 | lte_harsh | none | 6.7 | 740 | 0.42 | 0.42 / 0.08 / 0.50 | 0.79 / 2.20 | 30 / 159 | 0.989 / 0.895 |
| 6 | lte_harsh | fec | 6.8 | 818 | 0.38 | 0.38 / 0.07 / 0.55 | 0.97 / 2.69 | 31 / 170 | 0.991 / 0.896 |
| 6 | lte_harsh | repair | 6.6 | 755 | 0.41 | 0.41 / 0.07 / 0.52 | 0.84 / 2.55 | 30 / 166 | 0.990 / 0.896 |
| 6 | lte_harsh | fecrepair | 6.7 | 818 | 0.36 | 0.36 / 0.07 / 0.57 | 0.99 / 2.86 | 31 / 172 | 0.991 / 0.896 |
| 6 | lte_harsh | adaptive | 6.8 | 800 | 0.38 | 0.38 / 0.08 / 0.55 | 0.87 / 2.62 | 30 / 165 | 0.991 / 0.896 |
| 6 | lte_extreme | none | -6.9 | 49 | 0.02 | 0.02 / 0.21 / 0.77 | 1.44 / 3.76 | 2742 / 35078 | 0.158 / 0.157 |
| 6 | lte_extreme | fec | -6.9 | 51 | 0.02 | 0.02 / 0.20 / 0.78 | 1.61 / 3.92 | 2813 / 34830 | 0.158 / 0.157 |
| 6 | lte_extreme | repair | -6.9 | 43 | 0.01 | 0.01 / 0.20 / 0.78 | 1.37 / 3.64 | 1459 / 31592 | 0.188 / 0.186 |
| 6 | lte_extreme | fecrepair | -6.9 | 41 | 0.01 | 0.01 / 0.20 / 0.79 | 1.56 / 3.86 | 1241 / 31749 | 0.197 / 0.195 |
| 6 | lte_extreme | adaptive | -6.9 | 38 | 0.01 | 0.01 / 0.20 / 0.79 | 1.49 / 3.79 | 1004 / 29224 | 0.204 / 0.202 |

Reading it:
- **Tiers hold on the larger sample**: N = 6 mild 23.5-23.8 (23.0), medium 15.5-15.8 (14.7: +0.8-1.1 dB, the largest miss), harsh 6.6-6.8 (7.1),
  extreme -6.9 (-6.6); N = 3 mild 22.9-23.1, medium 14.8-15.1, harsh 6.8, extreme -7.3.
- **Selective repair is the best frame transport everywhere it matters** (N = 6: mild 0.85 vs 0.78 frames/s without, medium 0.76 vs 0.69; at harsh
  it ties); FEC never adds frames and at harsh costs 0.05 frames/s and 0.15-0.2 s of latency: its parity makes each frame longer, so more of the next
  frames are skipped (the link is capacity-bound; losses are not random erasures). The adaptive transport (10 % parity floor + repair) sits just
  under repair alone. This is paper 1's recommendation -- selective retransmission, FEC only where loss is random and capacity is spare -- seen on
  a realistic link.
- **Mission uploads**: the protocol's retries take completion from 86-91 % to 98.6-99.8 % at mild-harsh; at extreme ~16-20 % either way.
- **Extreme**: 36-71 kb/s, ~0.01-0.03 frames/s, telemetry 0.7-2.7 s median and ~30 s at p90: the controller is blind (paper 2's hard limit).

## 13. Known limits (what is NOT modelled, or only approximately)

| limit | effect | direction |
|---|---|---|
| no real Pi, modem, carrier or Jetson measured | every network number is ns-3's | unknown |
| LENA's uplink link adaptation targets BER 5e-5 (conservative) | throughput per drone is on the low side | pessimistic |
| no height-specific mobility settings for aerial UEs (3GPP Rel-15) | 1.4-2.6 handovers per drone-minute, 2-11 RLF per drone-hour | pessimistic |
| neighbour cells' users are spectrum waveforms (40 % activity), not traffic | same interference level, not its burst dynamics | small |
| serving cells carry 3 ground users each (~15-20 % of the uplink) besides the swarm | a busier town cell would leave less for the drones | optimistic |
| PDCCH errors off | no control-channel loss at all (real eNBs adapt the aggregation level; LENA does not) | optimistic; `--ctrl-error true` bounds it |
| the bank replays per 250 m place-bin and second, not the exact path; held-out = 3-4 worlds | per-run variation is large (harsh: 0.18-0.56 frames/s): the study's tier is the mean of those worlds | checked by the gate |
| the bank's drones fly survey-like paths spread over both cells; CPPO may cluster drones in one cell | a clustered cell gives each drone less | checked after training (`--validate-live`) |
| detector: VisDrone (urban) person boxes, RGB converted to gray; recall vs width only | rural scenes / real mono frames may differ; consecutive detections are drawn independently (real ones correlate) | unknown / optimistic |
| no false alarms in the mission model (an operator confirms) | precision 0.83 costs operator time, not discovery | -- |
| kinematic airframe, no wind; battery / swaps from paper 3 (sorties ~20 min, 25 s swaps) | flight times and paths idealised | optimistic |
| one stationary person drawn from the planner's own prior (sigma 750 m), inside the 3 km search area; findable all hour | the planner's prior is right on average; a person outside the area, or a wrong prior, is not modelled | optimistic |
| search area placed uniformly in the 5 km radio world | every mission meets a different part of the calibrated network | -- |

## 14. Running it

```bash
# 0. the person detector (node 192.168.1.40, ~/v7_detector) must have finished: the pipeline's "curve" stage stops otherwise
ssh odero@192.168.1.40 'tail -c 300 ~/v7_detector/train.log | tr "\r" "\n" | tail -2'

# 1. the final run (training 30 runs ~25-30 h, study ~2.5 h, live validation ~5 h), unattended in tmux
tmux new -s v7
cd ~/PPO_DEPLOY && EXCLUDE_NODES="192.168.1.29 192.168.1.36" bash cluster/run_v7.sh
#   detach: Ctrl-b d     reattach: tmux attach -t v7     progress: tail -f logs/v7/pipeline_*.log
#   re-running continues where it stopped; STAGES="study validate" runs only those stages
```

Stages: checks (tests, configuration, ns-3 + Godot builds) -> curve (the final detector's detection curve) -> network (calibration, banks and
ns-3 program consistent) -> sync (code + banks to the workers, worker check) -> train -> study -> validate. Results:
`logs/v7/study/results.md`, `logs/v7/study_live/results.md`.

Rebuilding the network (only if `simulation/ns3/v7_lte.cc` changes): `python -m simulation.ns3.v7_bank calibrate` (or `refit <tier> --grid ...`),
then `python -m simulation.ns3.v7_bank build` (runs are cached in `data/v7/runs/`), then the gate: `python -m ppo.study_v7 --gate --ray`.

## 12. Measured: the gate -- the banks against ns-3 in lockstep (`logs/v7/gate/results.md`, 2026-11-27)

576 missions of 900 s: every degraded tier x N = 3, 6 x {adaptive, none} x {lawnmower, random cells} x 6 episodes, each flown three ways on
the same episode seeds: the bank's held-out runs (what the study flies), all the bank's runs (its world generator), and ns-3 itself in lockstep
with the application's own traffic (a fresh world per episode).

Frames decoded per captured frame, live - bank (mean over the 8 cells of a tier; cells within +-0.03 at the point estimate):

| tier | vs the bank's world generator | vs the held-out runs the study flies |
|---|---|---|
| mild | -0.013 (5 / 8) | -0.030 (4 / 8) |
| medium | -0.008 (6 / 8) | -0.038 (3 / 8) |
| harsh | **-0.047 (3 / 8)** | +0.028 (4 / 8) |
| extreme | -0.005 (8 / 8) | -0.005 (8 / 8) |

- **Coverage at 15 min** (the mission-level quantity): live - bank within -0.011 .. +0.002 in every usable cell (<= 5 % relative in most).
- **Position reports**: median |difference| 0.005.
- **Frame latency**: within ~0.05 s at mild / medium; at harsh ns-3 is 0.1-0.2 s (10-20 %) slower than the bank.
- **Harsh is the one systematic gap**: the bank's world generator is optimistic by ~0.05 frames per captured frame (~13 % relative at N = 6)
  and 0.1-0.2 s fast. A likely cause (not tested): the bank's drones fly spread-out survey paths, while missions bring all drones together at
  the base (between the two serving cells) at the start and at every battery swap, which a capacity-bound harsh cell feels. The study's harsh
  rows are therefore mildly optimistic for BOTH controllers (paired comparisons keep their sign; magnitudes are slightly off); the post-training
  validation (`--validate-live`: N = 6 medium / harsh, N = 3 harsh / extreme) measures it for the trained policies.
- **Held-out worlds**: the 3-4 held-out runs differ from the whole bank by world sampling (harsh: they are harsher than average), which moves
  the study's absolute numbers by up to ~0.04 at mild / medium; both controllers fly the same worlds.
- **Strict verdicts** (95 % interval inside the tolerance): 51 PASS / 43 MARGINAL / 50 FAIL against the generator. Most MARGINAL / FAIL rows are
  intervals wider than +-0.03 from 6 episodes (world-to-world variation), not offsets; the offsets that matter are summarised above.
- **Upload delivery** read 0.1-0.3 lower live: an ACCOUNTING bug in the live path (an upload completing after its second was applied but not
  counted as delivered), fixed after the gate with a test; the drones' behaviour was right. Without retries at mild / medium, where uploads
  finish within the second, live and bank agree within 0.02-0.05.
- **Before this gate**, the first one failed (live frames 0.2-0.3 below the bank at mild): a live-path bug in the capture-pose lookup, and a
  held-out split of ONE N = 6 run. Both fixed (Section 7; plan log).
