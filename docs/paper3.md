# Paper 3: retransmission and FEC for a CPPO drone swarm over rural LTE

Paper 2 (WiMob 2026) trained a centralised PPO controller (CPPO) for 3 or 6 drones searching a 5 x 5 km square for one lost person over five LTE tiers, and compared it with a fixed lawnmower sweep. Paper 3 asks one question on top of it: **when the link degrades, how much of the search does application-level reliability buy back, and on which path?** The reliability options are paper 1's four retransmission protocols, with and without FEC.

## Experiments (every one has a purpose)

| | what | why |
|---|---|---|
| **A. Tiers** | CPPO trained per tier vs the lawnmower and vs the same network untrained, no protocol, 5 tiers x N = 3, 6 | paper 2's mandatory experiment, re-run on a real (ns-3) link: the baseline every protocol is measured against. The untrained network is the control that says what training bought (see the caveat under Training) |
| **B. Retransmission** | `observation`, `action`, `both` vs `none`, per degraded tier, both controllers | the main result: which path to protect, and how much each recovers |
| **C. FEC** | each protocol with one redundant copy vs the same protocol without | proactive (FEC) against reactive (ACK + retransmission) recovery, and their combination |
| validation | ns-3 bank vs ns-3 in lockstep: N = 6 medium and harsh, N = 3 harsh, `none` and `both` | checks that the bank, which the study flies on, stands for the simulator; N = 3 harsh is in it because the ns-3 uplink's severity depends on how many drones transmit at once (Limits) |

> **Audit 2026-11-26: the 2026-11-25 study (`logs/paper3/study`, `study_live`) is not valid; do not quote it.** Three defects in the evaluation, all fixed in code and covered by tests (the trained models are unaffected; the study and validation stages must be re-run after a worker sync):
> 1. **Godot airframes collided** (0.5 m spheres on one physics layer). Drones sent to the same waypoint along the same line (every pad and every cell centre share x = 2500) met head on and froze in a column, reporting 15 m/s, until their batteries ran out and they were counted as crashes. 51 % of CPPO N = 6 missions lost drones this way (coverage at 15 min 0.79 against 0.95 in missions without), none in the training physics, never the lawnmower. Fixed: no collision layer (`FlightBridge.cs`); `tests/test_godot_parity.py` fails on the old airframe.
> 2. **The N = 6 lawnmower left gaps.** Each 833 m band got one 600 m track, so the top row of the square was never searched and the sweep stopped at 0.934 coverage (three drones: 1.000). Fixed: each band is tiled (`env/lanes.py`). On the study's 30 episodes, ideal N = 6: coverage at 15 min 0.861 → 0.933, at the end 0.934 → 1.000, time to find 470 → 529 s. CPPO's N = 6 coverage leads in table A came from this bug; its time-to-find lead at ideal/mild/medium does not depend on it.
> 3. **Zero delivery was tabulated as perfect** (`v or 1.0` in `ppo/study.py`): 114 extreme-tier missions; CPPO N = 6 extreme report delivery read 0.162, the true value is 0.006.
>
> Open, not fixed: the bank is 2-3x pessimistic at the map edges against ns-3 in lockstep (Limits), and the sensor's 500 m detection radius makes a lost report almost free (Limits).

These are 10 training cells (`p3_<tier>_d<3|6>`) x 3 seeds (42, 43, 44) x 3 M steps, trained with no protocol as in paper 2. The protocol arms are evaluation settings applied to the same trained policy, so a difference between arms is the transport alone. The ideal tier runs `none` only, because nothing is lost there.

The study runs 30 held-out episodes per setting, with the same episode seeds for every controller and arm. CPPO is evaluated per training seed; the lawnmower once, since it does not learn; the untrained network per training seed with `none` only. That gives 5,940 CPPO episodes, 900 untrained-network episodes and 1,980 lawnmower episodes (8,820 in all). Every episode is flown in Godot 4 over the ns-3 bank's held-out runs.

Metrics:
- **Mission:** discovery (one victim, found or not), time to the find (a miss counts as 3,600 s), and coverage at 15 min and at the end. End-of-mission coverage saturates (six drones for an hour over 25 km²), so the time-resolved metrics carry the signal.
- **Link (the mechanism):** report and command delivery before the deadline, delay, and packets per message (the cost).
- **Intervals:** 95 % bootstraps. CPPO resamples training seeds, then episodes; the lawnmower resamples episodes.

## The network: ns-3 LENA, built to paper 2's specification

`simulation/ns3/p2_lte.cc` (ns-3.41) sets up the network as paper 2's text describes it:
- **Geometry:** a 5 x 5 km square with two eNBs 2.5 km apart on its mid-line, (1250, 2500) and (3750, 2500), on 35 m masts.
- **Radio:** Band 20 (EARFCN 6300/24300, 806/847 MHz), 10 MHz / 50 RBs, 46 dBm eNB / 23 dBm UE, proportional-fair scheduler, HARQ.
- **Mobility:** X2 handover (A3-RSRP, 3 dB hysteresis, 256 ms time to trigger).
- **Load:** the swarm on a dedicated partition.
- **Propagation:** 3GPP TR 36.777 RMa-AV (the aerial-UE rural model; line of sight above 40 m), log-normal shadowing σ = 4.2·exp(−0.0046 h) dB, spatially correlated and shared by UL and DL, and LENA's EVA 60 km/h fading trace.
- **RLC:** unacknowledged mode (a UDP command-and-control bearer). The application therefore sees HARQ failures, handover interruptions, radio-link failures and the controller link's loss.

Paper 2's own daemon did not implement this. It used an 8 km square with 4 km spacing and a fixed attachment, and it reported congestion of a 15 Mb/s flood as "BLER". Its text also says "900 MHz Band 20", but Band 20 is 800 MHz.

**Tiers** follow paper 2's published table, applied as written:
- The loss (3 / 7 / 15 / 25 %, each direction), bandwidth (15 / 10 / 5 / 3 Mb/s) and delay sit on the controller link.
- The only fitted value is an excess path loss. It is chosen so the mean uplink SINR matches paper 2's per-tier SINR (`python -m simulation.ns3.bank calibrate`: three passes, three 600 s runs per point, six drones).
- The controller-link delay is then set so the median RTT matches paper 2's RTT. The radio's own delay depends on how many drones are in the cell (below), so the delay is calibrated per fleet size: `calibrate` for N = 6 (paper 2's three clients per cell on two cells), `calibrate-fleet 3` for N = 3 (the same excess loss, its own delay).

Result (`data/ns3/calibration.json`; the statistics are those of the built banks, `python -m simulation.ns3.bank stats`; report / command delivery are the 50 Hz probes' one-way delivery, before the 1 s deadline and the protocols):

| fleet | tier | excess loss | controller-link delay | UL SINR (paper 2) | median RTT (paper 2) | report delivery | command delivery | P(loss \| loss 150 ms earlier) vs mean loss |
|---|---|---|---|---|---|---|---|---|
| 6 | mild | 3.9 dB | 23.5 ms | 24.0 (23.0) dB | 63 (64) ms | 0.952 | 0.967 | 0.35 vs 0.05 |
| 6 | medium | 12.4 dB | 37.9 ms | 15.9 (14.7) dB | 93 (94) ms | 0.899 | 0.927 | 0.32 vs 0.10 |
| 6 | harsh | 21.1 dB | 34.8 ms | 7.3 (7.1) dB | 142 (134) ms | 0.691 | 0.847 | 0.60 vs 0.31 |
| 6 | extreme | 35.3 dB | 0.5 ms | -6.7 (-6.6) dB | 401 (184) ms | 0.079 | 0.745 | 0.97 vs 0.92 |
| 3 | mild | 3.9 dB | 23.5 ms | 23.2 (23.0) dB | 63 (64) ms | 0.926 | 0.967 | 0.56 vs 0.07 |
| 3 | medium | 12.4 dB | 38.0 ms | 15.6 (14.7) dB | 93 (94) ms | 0.866 | 0.927 | 0.49 vs 0.13 |
| 3 | harsh | 21.1 dB | 14.2 ms | 7.3 (7.1) dB | 142 (134) ms | 0.596 | 0.848 | 0.73 vs 0.40 |
| 3 | extreme | 35.3 dB | 0.5 ms | -6.7 (-6.6) dB | 388 (184) ms | 0.057 | 0.745 | 0.98 vs 0.94 |

The excess loss is calibrated with six drones and used for three; the controller-link delay is calibrated per fleet size, from 8 runs per point (`calibrate-fleet 3`). The median round trip of a HARQ-quantised delay jumps between levels about 35 ms apart (harsh, N = 3: 125 or 165 ms in different run sets at nearly the same delay), so it is matched to paper 2's table within about 10 % at mild, medium and harsh, not exactly.

- **Losses are bursty:** a packet that follows a loss is lost 1.1–7 times more often than on average (7 at mild, 3 at medium and harsh, 1.1 at extreme where nearly everything is lost). That is what makes the retransmission question non-trivial; an independent-loss model would flatter retransmission.
- **Extreme is an uplink outage:** 82 % (N = 6) to 87 % (N = 3) of drone-seconds deliver no report. Its RTT cannot reach paper 2's 184 ms because the radio alone queues for about 390-400 ms. This agrees with paper 2's "radio hard limit"; it is a property of LTE at −6.6 dB mean SINR, not a bug.

**The bank** (`python -m simulation.ns3.bank build`, `data/ns3/n{3,6}/`):
- **Traces:** for each fleet size and tier, 86,400 drone-seconds of ns-3 flights (8 runs of six drones, or 16 of three; random 3-D waypoints at 15 m/s, 40/80/120 m). Every 20 ms each drone sent a report-sized packet (200 B) up and the controller sent a command-sized packet (100 B) down. Each packet's delay or loss is stored.
- **Replay:** a drone in the environment follows one ns-3 drone's series while it stays in the same place-bin (a 250 m square, folded over the layout's two mirror axes, plus its altitude level). When it moves to another bin, it continues from a random second ns-3 spent there.
- **Split:** every fourth ns-3 run is held out for the study (2 runs of six drones or 4 of three: 12 drone flights of 30 minutes per tier), so policies are judged on channel realisations they never trained on. Training and the checkpoint selection inside it use the other runs (`val` is the same runs as `train`); only the study reads the held-out ones. The first bank held out 6 flights per tier, too few channel realisations for 30 episodes x 3 seeds x 8 arms to draw from.
- **Consistency:** `python -m simulation.ns3.bank verify` (run by `cluster/run_paper3.sh`) refuses banks built by another ns-3 program, with other parameters than `calibration.json` holds, or with another number of runs than the code expects.

## The protocols (paper 1) and FEC

Each second, every airborne drone sends a **report**: position, altitude, battery and that second's sensor result.
- **Lost report:** that second's evidence never reaches the controller, and the controller keeps the drone's last received report (paper 2's zero-order hold).

When a drone takes a new waypoint (every 14 s, or on arrival), the controller sends a **command**.
- **Lost command:** the drone keeps flying to its previous waypoint for another hold.

A message is generated at the environment's step instant and counts only if it arrives before its deadline, the next 1 s decision step. The bank and the lockstep link both send it at once (an earlier bank draw a random 0-0.5 s send offset per drone; that cost the bank 0.6-2.3 points of delivery against the lockstep link at medium and harsh, a gap that came from the bank alone). A lost command changes neither the waypoint nor the altitude level: the command carries both (an earlier version still took the altitude).

| arm | report | command |
|---|---|---|
| `none` | once | once |
| `observation` | ACKed, retransmitted once after the RTO | once |
| `action` | once | ACKed, retransmitted once after the RTO |
| `both` | ACKed + one retransmission | ACKed + one retransmission |
| `fec_<arm>` | the arm, plus one redundant copy of every message 20 ms later | same |

- **RTO:** RFC 6298 (SRTT + 4·RTTVAR, α = 1/8, β = 1/4, initial 1 s, Karn's rule), with paper 1's changes: no 1 s floor and no back-off.
- **ACKs** travel the reverse path. A lost ACK causes a spurious retransmission, which is counted as cost.
- **FEC** for a one-packet message is a rate-1/2 repetition code, the only erasure code such a message admits.
- **On the bank,** a retransmission, ACK or copy uses the packet ns-3 sent at that instant. Its extra load (at most one small packet a second per drone) is not fed back into ns-3. The lockstep validation runs the protocol inside ns-3, real ACKs included, to check this.

### What the protocols buy on the link (measured 2026-11-23 on the rebuilt bank, no policy)

Setup: six drones flying random 15 m/s waypoints for 30 min, six flights, over the bank's held-out N = 6 runs, the same flights for every arm. Values are report delivery / command delivery before the deadline, then (packets per report / per command).

| tier | none | observation | action | both | fec_none | fec_both |
|---|---|---|---|---|---|---|
| mild | 0.951 / 0.966 (1.00 / 1.00) | 0.982 / 0.966 (1.17 / 1.00) | 0.951 / 0.999 (1.00 / 1.21) | 0.982 / 0.999 (1.17 / 1.21) | 0.981 / 0.998 (2.00 / 2.00) | 0.983 / 1.000 (2.17 / 2.21) |
| medium | 0.895 / 0.928 (1.00 / 1.00) | 0.957 / 0.928 (1.42 / 1.00) | 0.895 / 0.995 (1.00 / 1.46) | 0.957 / 0.995 (1.42 / 1.46) | 0.952 / 0.996 (2.00 / 2.00) | 0.961 / 1.000 (2.41 / 2.45) |
| harsh | 0.630 / 0.848 (1.00 / 1.00) | 0.735 / 0.848 (1.72 / 1.00) | 0.630 / 0.973 (1.00 / 1.73) | 0.735 / 0.973 (1.72 / 1.73) | 0.730 / 0.977 (2.00 / 2.00) | 0.756 / 0.995 (2.65 / 2.63) |
| extreme | 0.062 / 0.745 (1.00 / 1.00) | 0.071 / 0.745 (1.48 / 1.00) | 0.062 / 0.826 (1.00 / 1.43) | 0.071 / 0.826 (1.48 / 1.43) | 0.078 / 0.932 (2.00 / 2.00) | 0.082 / 0.962 (2.48 / 2.55) |

- **Mild and medium:** one retransmission recovers almost every loss, at 0.17–0.46 extra packets per message.
- **Harsh:** commands recover well (0.85 → 0.97), but reports only partly (0.63 → 0.74). Uplink losses come in bursts longer than one RTO, so the retry usually lands inside the same fade.
- **FEC vs retransmission:** the FEC copy matches or beats one retransmission everywhere, at twice the packets and with no added delay.
- **Extreme:** nothing recovers the uplink.

Whether these link gains become faster finds is what experiments B and C measure.

**Bank vs ns-3 in lockstep** (the protocol running inside ns-3, real ACK packets; the same 15-minute random-waypoint flight for both, one flight per row, measured 2026-11-23 on the rebuilt bank's held-out runs; the study's `--validate-live` repeats this with the missions):

| fleet, tier | arm | report delivery (bank / live) | command delivery (bank / live) | packets per report (bank / live) | median report delay ms (bank / live) |
|---|---|---|---|---|---|
| N = 6, medium | `none` | 0.894 / 0.873 | 0.932 / 0.928 | 1.00 / 1.00 | 51 / 51 |
| N = 6, medium | `both` | 0.964 / 0.941 | 0.996 / 0.992 | 1.38 / 1.45 | 51 / 51 |
| N = 6, harsh | `none` | 0.681 / 0.652 | 0.848 / 0.853 | 1.00 / 1.00 | 61 / 56 |
| N = 6, harsh | `both` | 0.785 / 0.756 | 0.974 / 0.963 | 1.69 / 1.70 | 87 / 81 |
| N = 3, harsh | `none` | 0.599 / 0.614 | 0.856 / 0.854 | 1.00 / 1.00 | 78 / 63 |
| N = 3, harsh | `both` | 0.678 / 0.655 | 0.964 / 0.960 | 1.61 / 1.50 | 97 / 75 |

The bank is 2-3 points above the lockstep link on report delivery at N = 6 (and 1.5 points below it at N = 3, `none`), within a point on commands, and its report delay is a little longer (probably the 50 Hz probes loading the cell more than one report a second does; not tested). One 15-minute flight per row is itself uncertain by a couple of points, so this is agreement to about that size, not a calibration. It also found one real difference, since fixed: ns-3 takes a late ACK as an RTT sample (RFC 6298), the bank skipped it, kept the RTO short and retransmitted more than ns-3 does.

## Flight physics: Godot 4

`simulation/godot` is a headless Godot 4.3 (mono) project:
- **Airframe:** paper 2's kinematic quadrotor at 100 Hz, in lockstep with the Python environment (one step = 100 physics ticks).
- **Limits:** set to an X500 on PX4 v1.14 defaults instead of paper 2's 20 m/s and 50 m/s²: 15 m/s (paper 2's survey speed), 3 m/s² horizontal acceleration, 3 m/s climb, 1.5 m/s descent.
- **Training env:** uses the same law (`fleet.position_law = "approach"`) at 0.1 s substeps.
- **Parity** (`tests/test_godot_parity.py`): step response within 1.1 m horizontally and 0.14 m vertically. Three 60-minute N = 6 lawnmower missions give the same coverage at 15 min (0.861), end coverage 0.933 vs 0.934, and the same find times (measured with the untiled lanes, before 2026-11-26). Lawnmower missions never test drones that share a waypoint, and until 2026-11-26 the airframes collided there (Audit, item 1); the parity tests now include six drones sent to one waypoint along one line.
- **No contact model:** the airframes do not collide (no collision layer). Separation is a property of the flown mission to report, not a physical contact.

This also fixed a real defect. Paper 2's analytic PID wound up on a held waypoint and flew past it at full speed to the edge of the map.

## Training (paper 2's recipe, with measured deviations)

`config/paper3.toml`: PPO, entropy 0.003, argmax readout, 3 M steps, lr **1e-3 → 1e-4** (paper 2: 1e-4 → 1e-5), the spatial waypoint head's cell network at **10x** that rate, no 0.92 lock.

Deviations from paper 2, each for a measured reason (`PPO_DEPLOY_archive/removed_20261123/docs/paper3_plan.md` has the evidence for 1-4, the Pilot section below for 5-10):
1. **The information-gain reward is zeroed in every tier.** With it, a random policy out-earns a full sweep; paper 2 zeroed it for harsh and extreme only.
2. **The decision mask:** the policy is trained only on the steps where a waypoint takes effect. Otherwise 13 of 14 samples are noise.
3. **The link is packets,** not an eta factor multiplying the camera's detection probability.
4. **The airframe** has finite acceleration and climb rates.
5. **The waypoint head is spatial** (`ActorCritic.cell_net`). Paper 2's 2 x 256 MLP maps the flattened belief map to 625 unrelated logits per drone; it did not learn (below). The spatial head scores every cell with ONE small network shared by all cells and drones (169 weights), from that cell's belief and visited flag, their 3 x 3 neighbourhood means, its offset and distance from the drone, and the density of the other drones' targets and positions. Its output layer starts at exactly zero, so every seed begins from the same uniform policy (with small random weights the untrained network's argmax was a deterministic score over cells that was a perfect sweep for some seeds and useless for others: seed 43 read coverage 1.000 before any learning, seed 42 0.025). The value and altitude heads keep the MLP body.
6. **Learning rates:** lr 1e-3 → 1e-4 for the body and the value path (value head: `value_lr`), and `cell_lr_mult = 10` for the cell network. The head's weights start near zero and Adam moves a weight about one learning rate per step; with the body's rate the policy had barely left uniform after 13 updates (KL 0.006).
7. **No target lock.** Paper 2 freezes the learning rate once one evaluation reads 0.92 coverage and discovery. Here that happened at update 13 at 0.946 / 0.933 and left time to find at 634 s against the lawnmower's 470 s; without the lock the same run reached 0.983 / 1.000 by update 11. Best-model selection (the 3-evaluation mean of the combined score) guards against regressions instead.
8. **No throughput guardrail** (`ppo.target_sps = 0`). The trainer's guardrail drops the evaluation interval to 50 updates when the windowed steps/s falls under its target, which in a 55-update run silently ends the evaluations.
9. **The belief prior is 750 m off the victim** (`LKP_OFFSET_M`, `ppo/config.py`). Paper 2 seeds the belief with a Gaussian (sigma 750 m, peak 0.10) around the last known position, and calls it imperfect. sigma is the median distance between a last known position and where subjects are found (ISRID), so the victim lies that far from the prior's centre, in a random direction each episode. A prior centred exactly on the victim (the code's default) makes the search a walk to the belief peak. Belief-greedy still finds the victim in 174 s against the lawnmower's 442 s with the offset.

10. **One survey altitude, 120 m** (`SURVEY_ALT_M`, `ppo/config.py`). Paper 2 lets the policy pick 40 / 80 / 120 m per drone. Coverage does not depend on altitude (a fixed 300 m footprint) and discovery events are rare, so the altitude head gets almost no signal: the trained policy flew at 40 m 49 % of the time (80 m 15 %, 120 m 36 %) and lost 15 points of discovery (0.85, time to find 755 s) against the same waypoints pinned at 120 m (1.00, 199 s; 20 episodes, ideal N = 6). 120 m is the legal maximum in most places, paper 2's "most efficient altitude", and where the lawnmower already flies; a survey flies at one altitude. The ns-3 bank bins by altitude (40 / 80 / 120 m), so the link is the 120 m one.

The readout is paper 2's: the argmax of each head. **The untrained control is the same network of each training seed before any update, read out the same way.** Its waypoint distribution is uniform (entropy 6.438 = ln 625) and identical for every seed, so its argmax is a constant tie-break (every drone to the same cell); "CPPO - untrained" in table A is what training bought. Read CPPO against the lawnmower AND against the untrained network.

### Pilot (2026-11-23 / 24)

**1. Paper 2's recipe does not learn.** One cell (`p3_lte_medium_d6`, seed 42, 3 M steps, the whole cluster, 81 min). Over all 55 updates the waypoint entropy stayed at 3.7528 (constant to 4 decimals), the KL between successive policies at 0.0000, the policy loss at -0.0002, and explained variance under 0.2 until update 45. The trained network was indistinguishable from the untrained one when sampled (coverage 0.291 against 0.293). Paper 2's own log (entropy 3.7, explained variance 0.01) shows the same frozen state. Raising the learning rate to 1e-3 moved the policy but gained only +0.10 coverage over the untrained network under a sampled readout, and left CPPO far behind the lawnmower (0.39 against 0.934).

**2. The headroom is real.** At N = 6 ideal a belief-greedy rule (nearest unvisited cell, weighted by belief, one claim per drone; a throwaway diagnostic, not in the repo) reaches coverage 0.980, discovery 1.00, time to find 151 s (174 s with the 750 m offset), against the lawnmower's 0.933, 1.00, 440 s. So beating the lawnmower on an ideal link is possible in this world; the MLP simply could not learn it.

**3. With the spatial head, one survey altitude and no lock, PPO learns the search in about 7-13 updates** (0.4-0.7 M steps) and keeps improving. Study, 30 held-out episodes per setting flown in Godot over the ns-3 bank, in the final recipe:

| cell | controller | discovery | time to find (s) | coverage | coverage @15 min |
|---|---|---|---|---|---|
| N = 6 ideal (seed 43, full 3 M run, the model the run selects) | CPPO | 1.000 | **304** [231, 377] | **1.000** | **0.957** |
| | lawnmower | 1.000 | 470 [406, 529] | 0.934 | 0.861 |
| | CPPO - lawnmower | 0.000 | **-166 [-254, -67]** | **+0.066 [+0.065, +0.066]** | **+0.097 [+0.084, +0.107]** |
| | untrained | 0.033 | 3,483 | 0.138 | 0.134 |
| N = 6 harsh (seed 42, mid-run model) | CPPO | 1.000 | 229 [163, 304] | 0.996 | 0.954 |
| | lawnmower | 0.933 | 727 [482, 1,039] | 0.938 | 0.859 |
| | CPPO - lawnmower | +0.067 [0, +0.167] | **-498 [-812, -251]** | +0.058 | +0.094 |
| N = 6 extreme (seed 42, mid-run model) | CPPO | 0.000 | 3,600 | 0.069 | 0.000 |
| | lawnmower | 0.067 | 3,403 | 0.160 | 0.135 |
| | untrained | 0.000 | 3,600 | 0.044 | 0.036 |
| N = 3 ideal (seed 43, full 3 M run, the model the run selects) | CPPO | 0.967 | 530 [323, 812] | 0.950 | 0.681 |
| | lawnmower | 0.967 | 753 [571, 990] | 1.000 | 0.701 |
| | CPPO - lawnmower | 0.000 | -223 [-542, +108] | -0.050 [-0.058, -0.043] | -0.020 |

On an ideal N = 6 link CPPO beats the lawnmower on every metric: the same 100 % discovery, the victim found 166 s sooner (significant), and more of the area covered at 15 minutes and at the end. On the harsh link (report delivery 0.56, command delivery 0.85) it still does: a policy that works from an accumulated belief map needs only some of the evidence to arrive, whereas a fixed sweep that misses a detection cannot look again (lawnmower: 470 s at ideal, 727 s at harsh); the link shows in the delivery figures and in the lawnmower. The extreme tier is the radio hard limit, as in paper 2: report delivery 0.05 (CPPO) and 0.02 (lawnmower) leave the controller blind, and neither can search (CPPO 0 % discovery, the lawnmower 7 %; training bought nothing there). At N = 3 CPPO is level with the lawnmower on discovery (0.967 each), finds the victim sooner (223 s, not significant on 30 episodes) and is level at 15 minutes, but the lawnmower finishes the whole area within the hour (1.000) and CPPO ends 5 points short; N = 3 also learned more slowly and more variably than N = 6 (seed 42 read 0.95 coverage at update 13, seed 43 0.54). Training bought 0.7-0.9 coverage and 0.9-1.0 discovery over the untrained network in every cell but extreme.

**What the pilots do not show.** One seed each, and most models taken mid-run by hand; the final study repeats everything with three seeds and the models each run selects. Mild, medium and N = 3 harsh were not studied. The policy has no separation layer (paper 2 has none): drones come within the guard distance in almost every N = 6 evaluation mission (N = 3: between none and most of them, depending on the model), so the safety of the flown system is a separate question.

## Run

```bash
tmux new -s paper3
cd ~/PPO_DEPLOY && EXCLUDE_NODES="192.168.1.29 192.168.1.36" bash cluster/run_paper3.sh     # those two have a full, shared /home: syncing them is skipped
# detach: Ctrl-b d      reattach: tmux attach -t paper3      progress: tail -f logs/paper3/pipeline_*.log
```

Stages, in order (`STAGES="..."` runs a subset; re-running continues where it stopped):
1. checks
2. ns3: calibrate and build, skipped when `data/ns3/` holds them; `simulation.ns3.bank verify` stops the run when the banks, the calibration and the ns-3 source disagree
3. sync: `cluster/sync_repo.sh` pushes code, banks, the ns-3 program and the Godot build to every worker; `cluster/check_study.py` then tests each node (code fingerprint, ns-3 program, banks, one Godot step) and stops the run only when too few study-capable nodes remain, more than `MAX_STALE_NODES` (default 3) run out-of-date code, or more than `MAX_STUDY_GAP_NODES` (default 4) have current code but cannot fly the study (no Godot). A node that did not sync is dropped by training (its actors refuse to start) and skipped by the study; a node without Godot still trains (training never runs Godot) and is skipped by the study. Syncing overwrites files in each worker's copy of the repository; the workers held the code of the previous projects until it was run (2026-11-23), and 192.168.1.29 (a shared, full `/home`) cannot be synced
4. train: 30 runs; a finished run is skipped and an interrupted one resumed
5. study
6. validate

Results go to `logs/paper3/study/results.md` and `logs/paper3/study_live/results.md`.

Rough cost:
- training: measured on the whole cluster with the final recipe, about 70 min per N = 6 run (7-9 min of pool start-up, 55 updates of about 34 s, 10 evaluations of about 2.5 min, a final evaluation block) and about 50 min per N = 3 run (25 s per update), so about 30 h for the 30 runs;
- study: 8,820 Godot missions at about 100 s each (510 episodes took 6 min on 216 CPUs, 23 nodes), so about 1.7 h;
- validation: 48 live episodes of ~30 min (ns-3 in lockstep runs at ~2x real time, measured 0.4 s per step with Godot), about an hour on the cluster.

The study pins its tasks to the nodes that pass `cluster/check_study.py` (spark1a-1c have no Godot).

## Limits

- **How harsh a tier is depends on how many drones transmit at once (an ns-3 property).** Same tier, same calibrated parameters, harsh, measured 2026-11-23 with 400 s runs: uplink delivery 0.51 / 0.60 / 0.67 / 0.77 and median uplink delay 205 / 158 / 117 / 72 ms for 1 / 3 / 6 / 12 drones, at an unchanged mean SINR (7.8 / 7.2 / 6.6 / 7.2 dB). More users make the link better, the opposite of a real cell. ns-3's uplink scheduler gives each user with data an equal share of the whole band however small its packet, so a lone transmitter gets the least robust allocation. Consequences: (1) N = 3 is harsher than N = 6 in the same tier (the study's A comparison across fleet sizes carries this; the RTT is re-calibrated per fleet, the delivery is not); (2) the bank (50 Hz probes from every drone) and the lockstep link (one report and one command a second, all drones at the start of the second) differ in how many transmit at once, which is part of what the validation measures; (3) a real eNB grants by buffer size and would not show it. It is reported, not corrected.

- **The bank is pessimistic at the map edges (measured 2026-11-26, harsh).** Three drones held 300 s at 120 m on the edge (y = 300 m): report delivery 0.30-0.37 in ns-3 in lockstep against 0.10-0.15 from the bank (held-out or training split); near the eNBs the two agree (0.69-0.82 against 0.72-0.80). Lawnmower tracks along the edge: 0.25-0.33 live, 0.19-0.21 bank. The study's validation shows the same at N = 3 harsh: the lawnmower's report delivery is 0.385 on the bank and 0.594 live, its end coverage 0.777 and 0.999. So the N = 3 harsh rows that favour CPPO on coverage are a bank artefact (live, the lawnmower finishes the area). Part of the cause is the bank's probe load: the same ns-3 runs with one 200 B report a second instead of one every 20 ms deliver about 40 % more at the edges (N = 3 harsh, 0.19 → 0.27) and about twice as much at extreme (0.04 → 0.08); N = 6 harsh is unchanged. The rest is thin edge bins at 120 m in the held-out runs (0-40 s of data), which borrow other altitudes. Since training also reads the bank, a fix changes the trained policies.
- **The sensor makes a lost report almost free.** A 500 m detection radius at 0.99 true-positive rate per second and a 300 m coverage radius (paper 2's model, not an optical camera at 120 m) give a drone at 15 m/s up to ~67 consecutive one-second chances on the victim and ~40 s over each cell. Only outages longer than that change a mission metric, so the protocols' link gains (+0.03 to +0.13 delivery) cannot show in discovery, time to find or coverage except where the link is dead for a minute. In the 2026-11-25 study, B had 7 of 134 mission comparisons with an interval excluding zero and C had 11 of 204: what chance alone gives at 95 %.
- **Simulation, not flight:** the airframe is kinematic (no attitude dynamics, no wind), and there is no PX4.
- **Network scope:** the cell carries only the swarm (paper 2's dedicated partition), with no other users.
- **Bank replay:** the bank replays ns-3 packet series by place-bin, not the drones' exact paths; the lockstep validation measures the gap. Measured 2026-11-23 on the first pilot policy (paper 2's MLP head, since replaced; the validate stage re-measures this for the final policies) (N = 6 medium, `none`, 4 episodes): the lawnmower agrees with ns-3 (report delivery 0.907 bank, 0.890 live; identical coverage), but the **bank is optimistic for CPPO's flights**: report delivery 0.922 against 0.822 live (-0.101 [-0.121, -0.076]), 0.967 against 0.916 with `both`. Cause, partly: CPPO (argmax) spends 27 % of its time in bins the held-out bank has under 20 s of ns-3 data for (the lawnmower 13 %), and a thin bin borrows the nearest populated square, which is nearer the cell and better. The same CPPO flights replayed through the 3x richer training-split bank read 0.866 (the lawnmower: 0.906 either way), so thin bins explain about half of the gap; the other ~4 points are not explained. So the CPPO rows' delivery and the protocols' recovered share are optimistic by up to ~0.10 at this tier, which the validate stage (N = 6 medium and harsh, N = 3 harsh) re-measures for the real policies; report it beside the CPPO results. Doubling the runs per tier (`BANK_RUNS`, about an hour on the cluster) would roughly halve the thin bins.
- **No separation layer:** paper 2 has none, and neither does the trained policy. Drones may fly arbitrarily close: at N = 6 almost every evaluation mission has two drones inside the guard distance (N = 3: between none and most of them). The study reports coverage, discovery and time to find, not flight safety; a deployed system needs the deconfliction layer (`env/deconflict.py`) on top.
- **One stationary victim** (`config`: `victims.mobility`), as the kit's scenario; paper 2 drew among six mobility profiles.
- **Policies are fixed:** a policy trained with a protocol might exploit it differently. That is a separate experiment and is not run.
