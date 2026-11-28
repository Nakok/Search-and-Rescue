# Paper 3 v7: a realistic network, packet and control-loop model

Approved 2026-11-26 ("go with your recommendations"). Supersedes the 200 B report / 50 Hz probe link of the 2026-11-25 run (see the audit in `docs/paper3.md`).

## Decisions

| | decision | why |
|---|---|---|
| D1 | OV9281 with an **8 mm M12 lens** at 120 m: f ~2,667 px, 4.5 cm/px, footprint 58 x 32 m, a person ~10 px, **1 frame/s** | the stock 1.65 mm lens gives 22 cm/px (a person is 2 px: not detectable) |
| D2 | keep the **5 x 5 km** square, **multi-sortie mission** of 2-3 h (battery swaps) | one sweep takes ~80 min with six drones, ~160 min with three |
| D3 | **radio-defined tiers** keeping paper 2's SINR targets; paper 2's injected iid loss and controller-link caps only as a comparison mode | a wired backhaul does not drop 3-25 % of packets at random |
| D4 | **neighbour cells + 30-50 % background load** | an aerial UE at 120 m sees many cells; uplink interference is the aerial-LTE effect (3GPP TR 36.777) |
| D5 | **train once** with the transport a real system ships (adaptive FEC + NACK repair), evaluate every arm | 4x cheaper than per-arm training |
| D6 | commands = **MAV_CMD_DO_REPOSITION** (MAVLink command protocol, ACK + retry = the `action` arm) | what MAVSDK does on a ground controller |

## Traffic (per drone)

- **Uplink frames:** 1280 x 720 mono MJPG from the camera, forwarded unchanged (the Pi is relay-only); newest frame only (no queue of old frames). Size distribution measured, not assumed (P1). First measurement, VisDrone (urban, busy): q75 median 120 kB, q85 159 kB, q95 281 kB.
- **Chunking:** WireGuard MTU 1,420 B -> ~1,368 B payload per chunk after inner IP/UDP and a 24 B frame header; ~117 chunks for 159 kB.
- **Uplink telemetry:** MAVLink (heartbeat, position, attitude, battery), ~2-4 kB/s, its own bearer.
- **Downlink:** REPOSITION commands (ACK + retry), 1 Hz heartbeat, NACK/ACK; ~10-15 kb/s.
- **Load:** ~1.35 Mb/s per drone (q85, 1 fps), ~1.7 Mb/s with 25 % FEC; N = 3: 4-5 Mb/s, N = 6: 8-10 Mb/s.

## Phases and progress log

- [ ] **P1** frame sizes at the chosen ground resolution; detection probability vs pixels on target (YOLOv9-tiny fine-tuned on VisDrone)
- [ ] **P2** ns-3: real traffic in ns-3 (N1), two bearers (N2), RLC buffer sweep + discard timers (N3), RLF that triggers (N4), closed-loop UL power control (N5), handover TTT 320 ms (N6), neighbour cells + background load (N7), Rician LoS fading (N8), radio-defined tiers (N9), calibration vs published aerial-LTE data (N10)
- [ ] **P3** frame transport inside ns-3 (chunks, FEC, NACK repair, newest-frame sender, REPOSITION ACK/retry) + a Python reference with unit tests
- [ ] **P4** frame-level bank, load-matched per arm; bank vs live gate (delivery +-0.03, median delay +-10 %, every tier, edges and centre, both controllers, >= 20 episodes) before any training
- [ ] **P5** environment: frames -> belief at capture pose and arrival time, camera footprint + detection curve, AoI and link stats in the observation, PX4 failsafes (COM_DL_LOSS_T), Jetson compute queue, lawnmower from the real swath, new metrics
- [ ] **P6** training (30 runs, one transport)
- [ ] **P7** study (bank) + live validation
- [ ] **P8** results and claim ledger

### Log

**2026-11-26 (P1, P2 in progress)**
- P1 frame sizes (`simulation/measure/frame_sizes.py`, `data/v7/frame_sizes.json`): 150 VisDrone images resampled to 4.5 cm/px, 1280 x 720 mono JPEG. q75 131 kB, **q85 180 kB** (p10-p90 131-235), q95 345 kB with sensor noise (sigma 2 DN). Default: lognormal mu 12.075, sigma 0.269 (q85 + noise). VisDrone is urban: conservative for rural terrain.
- P1 detection curve: YOLOv9-tiny fine-tuning on VisDrone (one class, person) running on node 192.168.1.40 (`~/v7_detector`, `simulation/measure/train_person.sh`), ~67 min/epoch, 15 epochs.
- P2 `simulation/ns3/v7_lte.cc` (new; `p2_lte.cc` kept for paper 2's comparison mode) and `simulation/ns3/v7_bank.py`. Rician LOS fading trace (`fading/make_rician_trace.py`: K 7 dB, DS 32 ns, 42 Hz; 1 % fades -10 dB vs EVA -20 dB).
- Findings while building (each changed the design):
  1. Real background users in all 12 cells cost 8x real time (each user is computed at every cell every TTI). Neighbour cells' users are now spectrum waveforms LENA hears as interference (UL: 3 power-controlled ground transmitters per cell; DL: 5 x 10-RB groups per mast; own periods 7-19 ms, 40 % activity); real users stay in the two serving cells. 4.5x faster than real users everywhere.
  2. LENA's default RLC buffer is 10 kB; the old bank never changed it. Now 300 kB, discard timer 1.5 s.
  3. Fractional power control (alpha 0.8, P0 -90) caps an aerial UE in line of sight at ~8 dB uplink SINR: paper 2's tiers would be unreachable. Full compensation (alpha 1, P0 -85) reaches 14-30 dB until the drone hits 23 dBm; the tiers' excess loss then sets SINR. alpha 0.8 = sensitivity case.
  4. A dedicated QCI 7 bearer for MAVLink did not change uplink routing at all in this LENA build (bit-identical runs), and a commercial SIM would not get one: ONE default bearer. A relay that writes each frame into the modem at once delays MAVLink by 1.5-3 s (it waits behind the frame). The relay now paces frame chunks with a delay-based controller (GCC/NADA style: 250 ms receiver feedback of bytes and queueing delay). Two naive controllers (rate x 1.25 goodput; AIMD on frame transfer time) were tried first and either built a queue or spiralled to the floor.
  5. Measured with the final controller (N = 3, 180 s, one seed): excess 0-12 dB -> UL SINR 14-27 dB, goodput 1.0-1.75 Mb/s per drone, 0.5-0.7 frames/s decoded, telemetry 27-49 ms; excess 24 -> 4-5 dB, 0.5-0.75 Mb/s, ~0.2 frames/s; excess 32 -> -3 dB, 0.15 Mb/s, ~0.03 frames/s, telemetry 0.6-1.7 s. Without FEC or repair ~19 % of frames lose a chunk (~0.16 % residual loss per packet after HARQ); FEC + repair cut that to 3-8 % but add latency and load (at a capacity-bound link FEC lowers delivered frames/s: paper 1's "delay dominates" corner).
  6. Radio-link failures now happen (1-4 per 3 drones x 180 s at the weakest links; the old two-cell network never had one). Downlink small-packet loss is ~6-7 % with 12 sites, ~1 % with 2: LENA transmits every cell's control region at full power every TTI, so an aerial UE that sees 12 masts in line of sight loses some control channels. Aerial downlink control reliability is a real 3GPP TR 36.777 issue, but LENA's always-full control region is pessimistic: `--ctrl-error false` bounds it.
- Calibration launched (`python -m simulation.ns3.v7_bank calibrate`, 60 + 24 runs of 600 s, log `logs/v7/calibrate_20261126_120833.log`).
- P4 tooling: `v7_bank.py build` (per fleet x tier x transport: 12 / 6 runs of 30 min for N = 3 / 6, every 4th held out; transports none, fec, repair, fecrepair (fixed 25 % parity), adaptive (adaptive parity + repair, the trained transport)). `env/v7_link.py` replays it (frame events with delivery times; MAVLink command retries from the 2 Hz probes; heartbeat; the live daemon in lockstep). 9 tests.
- P5 (env, wired in; 16 v7 tests + full suite pass): `env/v7_sensing.py` = 8 mm camera (57.6 x 32.4 m footprint, person 11 px at 120 m), evidence applied on DELIVERY from the CAPTURE pose, 5 m coverage raster, Koopman belief update weighted by the imaged fraction of each 200 m cell, detection pd(px) (placeholder until the YOLO curve), PX4 datalink-loss RTL after 10 s, controller's position view from delivered GLOBAL_POSITION_INT, link slot = frame-decoded EWMA (obs layout unchanged).
  - Design consequence of D1: a 58 m swath cannot image a 200 m cell from its centre, so a CPPO action is now a cell to SEARCH: its 5-track sweep (40 m apart) is uploaded as one message and flown onboard (~80 s); the drone picks again when the sweep ends.
  - Ideal-tier smoke, N = 6, 1 h: lawnmower (19 tracks per band) coverage 0.13 / 0.26 / 0.48 at 15 / 30 / 60 min; ~1 frame/s per drone.
  - OPEN (user decision): with 640 envs x 64-step rollouts a 3 M-step run gives each env ~4,700 steps, under half of a 3 h (10,800-step) mission: the late mission is never trained. Either 1 h missions (3 M steps, ~30 h for 30 runs) or 3 h missions with ~9 M steps (~90 h).
- Calibration attempt 1 (log `calibrate_20261126_120833.log`) ABORTED: `summary()` read the serving-cell column as UL SINR (mean ~1.9 = cell ids 1-2), so the fit chose nonsense. Fixed (column 4), pass-1 summaries now persisted to `data/v7/calibration_pass1.json`, Ray tasks SPREAD over nodes (8 runs packed on a shared, loaded node ran at >6x real time). Relaunched: `logs/v7/calibrate_20261126_133029.log`.
  Usable from the aborted pass 1 (six drones, 3 x 600 s per point; these columns were right): goodput per drone ~1.4-1.6 Mb/s up to 16 dB excess, 0.95 at 19, 0.80 at 22, 0.58 at 25, 0.36 at 28, 0.22 at 32, 0.09 at 35, ~0 beyond 38; decoded frames/s 0.44-0.53 -> 0.33 -> 0.24 -> 0.16 -> 0.08 -> 0.06 -> 0.02; telemetry median ~30 ms up to 19 dB, 63-141 ms at 22-28, 0.3 s at 32, 1 s at 35, 11-33 s beyond 38 (the uplink is gone).

**2026-11-26 afternoon: user chose 1 h missions ("configure 1hr mission"; supersedes D2's 3 h), then: justify everything, prepare the final run, do NOT run it.**
- `V7_MISSION_S = 3600`; hold 900 s (> the longest transit, 471 s: a drone is re-tasked when its sweep ends).
- Command path made realistic: a CPPO cell assignment = MAVLink MISSION UPLOAD of the 10-point sweep + MISSION_START (12 request/answer exchanges; QGroundControl's 250 ms retry timeout, 5 retries per message for the "action" arm; each message once with a 1.5 s wait for "none"); PX4 flies the sweep onboard. The controller tasks a drone only when it knows it is idle (a position report within 1 s) and no upload is in flight. The lawnmower's whole plan is uploaded on the pad (no in-flight commands). Measured: ~0.52 s per upload on a good link; at SINR ~0 dB 83 % complete with retries, 73 % without.
- LENA's PDCCH error model OFF by default (no aggregation-level adaptation; lost ~7 % of small DL packets at 7-25 dB mean DL SINR with 12 masts in view); `--ctrl-error true` = sensitivity.
- Transport fixes (each measured): (1) the adaptive FEC counted not-yet-received parity of an early-decoded frame as loss and ratcheted to 50 % parity on a clean link -> loss now counted among packets sent before the last one received; (2) a decoded frame's remaining parity is now purged at the relay; (3) the pacer measured received rate over the whole 250 ms window (idle gaps included) and held ~2 Mb/s, so every other frame was skipped even at 23 dB SINR -> rate over the window's ACTIVE span. N = 3 mild: 0.5 -> 1.00 frames/s, latency 0.14 s; parity 13 %.
- REAL BUG found and fixed: v7 discoveries earned NO reward (the reward weights each discovery by its survival, `p_alive_at_detect`, which the v7 path did not record). Test added.
- Infrastructure: per-run cache (`data/v7/runs/`, excluded from sync), free-CPU-aware placement (busy shared nodes made 6x stragglers), bank MANIFEST in the worker fingerprint, `ppo/study_v7.py` (study / pre-training gate / post-training live validation), `cluster/run_v7.sh`, `simulation/measure/detection_curve.py`.
- Calibration pass 1 (6 drones, 3 x 600 s per point): excess mild 2.16 / medium 12.75 / harsh 20.98 / extreme 35.09 dB. Grid (UL SINR dB): mild 0-8 dB excess -> 23.0, 24.9, 21.7, 20.9, 19.2 (saturates: power control targets P0); medium 8-16 -> 18.9 ... 12.4; harsh 16-28 -> 13.0, 8.4, 6.1, 2.6, -0.1; extreme 32-44 -> -3.4, -6.6, -9.6, -12.7, -17.0. Made with an earlier binary (REPOSITION probes, PDCCH errors on, old pacer); uplink SINR does not depend on those, and the check pass (final binary) verifies the targets.
- Provisional detection curve (epoch 3 of 15, grayscale, 1280 px; `data/v7/detection_curve_provisional_epoch3.json`): recall 0.04 at 3 px, 0.15 at 5, 0.21 at 7, 0.29 at 9, 0.37 at 11 (a person at 120 m), plateau ~0.37 above (the early model's recall ceiling, matching its own validation recall 0.38); precision 0.83 at conf 0.25. The pipeline's `curve` stage replaces it with the finished detector's and refuses to train otherwise.
- Evening 2026-11-26: medium re-fitted with the final binary (grid 8 / 9.5 / 11 dB -> 18.6 / 18.1 / 15.5 dB, + 12.75 -> 12.5): excess 11.43 dB, check 15.7 dB (N = 6). All N = 6 tiers within 1 dB.
- Placement bug in my own Ray dispatch fixed (slots grouped by node: a short run list landed on 2-3 nodes; a node advertising more Ray CPUs than cores took 6 runs): `v7_bank.dispatch` keeps at most each node's FREE real cores in flight, re-measures every 10 tasks, moves a failed task to another node. (`nproc` reads 1 on .20-.28: OMP_NUM_THREADS=1 in their shells; they have 8 threads.)
- One bank run (N = 3, extreme, none, run 73308) aborted (SIGABRT) on 192.168.1.39; the same binary and arguments completed cleanly on .48 (stderr empty); all 29 nodes have the identical libns3-lte (sha db1abd7df31f): a transient node fault, not the realisation. The retry produced it. `run_all(substitute=True)` now replaces a run that aborts twice with run + 50000 (recorded in the bank meta); not needed this time.
- Banks: 360 runs of 30 min (mild / harsh / extreme first, 270 runs, ~4.2 h; medium 90 runs). Wall: N = 6 ~2-5.7x real time, N = 3 ~2.8-3.5x, depending on node load.
- **First gate FAILED (48 PASS / 17 MARGINAL / 47 FAIL; archived logs/v7/invalid_gate_20261126/), two causes, both fixed:**
  1. A bug in the LIVE path of `env/v7_sensing.py`: the live link reports fractional capture times; rounding (1.6 s -> 2) looked up a capture pose
     not recorded yet, so a frame decoded within its own second was counted captured but neither decoded nor applied -> live read 0.2-0.3 below the
     bank at mild/medium (short latency), ~0 at harsh. Now the floor of the capture time; a decoded frame always counts. Regression test added.
  2. The held-out split was ONE run for N = 6 (6 runs, every 4th), the worst harsh realisation (0.18 frames/s decoded vs 0.18-0.56 across runs;
     UL SINR 4.5 vs 4.5-8.3 dB): bank (that run) 0.27-0.29 vs live 0.37-0.44 at harsh N = 6. The replay itself is UNBIASED: replaying the held-out
     runs along their own drones' paths reproduces their frame outcomes (0.179 / 0.180, 0.827 / 0.831, 0.390 / 0.394). Banks extended to 12 runs
     (N = 6) / 16 (N = 3): 3 / 4 held out (200 new runs).
- Gate tolerance for coverage at 15 min made relative (+-10 %; it was +-0.03 absolute on values of 0.05-0.13), decided before the re-run.
- 2026-11-27 night: banks extended to 560 runs (N = 3: 16 per row, 4 held out; N = 6: 12, 3 held out); final tiers N = 6 mild 23.5-23.8, medium 15.5-15.8, harsh 6.6-6.8, extreme -6.9 dB. Even with 3-4 held-out runs the harsh held-out worlds are harsher than average (N = 6: 0.26 vs 0.42 frames/s decoded for the training runs) -- the every-4th rule was kept (fixed before results).
- Gate re-run (576 missions of 900 s; `logs/v7/gate/results.md`): bank world generator vs ns-3 frames decoded live - bank: mild -0.013, medium -0.008, harsh -0.047, extreme -0.005 (tier means); coverage at 15 min within ~5 %; position reports within ~0.01; latency at harsh 10-20 % longer live. Upload-delivery gap = live accounting bug (late successes not counted), fixed after the gate. A duplicate gate driver (the launch command ran twice across a session restart) was killed by PID; the surviving driver's CSV has no duplicates.
- Dispatcher: cap growth bounded by each node's CPUs (load averages lag: it had queued 556 tasks on 214 free cores; Ray's own per-node CPU limit kept the real concurrency right).
- Detector finished (15 epochs; its validation: precision 0.69, recall 0.51, mAP50 0.58). FINAL curve installed (`data/v7/detection_curve.json`, source "... final ..."): recall 0.21 / 0.45 / 0.53 / 0.60 / 0.64 at 3 / 5 / 7 / 9 / 11 px, ~0.64 above; precision 0.72. pd at 120 m = 0.64 (provisional epoch-3: 0.37). The pipeline's curve stage accepts it as is.
- 2026-11-27 afternoon (user: ideal N = 6 coverage and discovery > 90 %, ideal N = 3 CPPO must beat the lawnmower; first run killed at seed 43 of
  v7_ideal_d3): the first run never learned (cell entropy at ln 625 for 3 M steps, KL ~1e-6; its eval curve was argmax noise) and the 25 km2 map
  could not be covered by a 57.6 m swath. REWORK (docs/paper3_v7.md Section 0): 3 x 3 km search area at the LKP placed in the 5 km radio world,
  600 m action cells, person drawn from the prior and findable all hour, dense area + probability-of-success reward with potential-based shaping,
  decision-normalised PPO loss / advantage / KL, sweeps that skip imaged tracks, 10 s launch stagger. Probe (seed 42, 400 envs): N = 6 >= 0.92 /
  0.93 at every evaluation from 179k steps (0.98 / 1.00 at 1.1 M); N = 3 coverage ~0.58, discovery 0.67-0.80. Banks / calibration unchanged
  (lawnmower frames decoded in the new geometry within ~0.02 of the gate's at N = 3).
- 2026-11-27 evening, learning fixes found by the probes (docs/paper3_v7.md Section 0, items 4-5): cell_lr_mult 10 -> 1, entropy 0.003 -> 0.01,
  KL guard per decision (k3) with an in-epoch stop; incident-specific prior (travel 400-900 m); desynchronised first missions in the pool.
  Pipeline: training now runs TWO runs at a time on 100 Ray workers each (the probes' validated 400 envs, ~117 updates in 3 M steps); the
  trainer's mid-run scale-up is capped at an explicit `ray_workers` (both probes stalled at update 50 growing into each other's CPUs: every new
  actor timed out at init).
