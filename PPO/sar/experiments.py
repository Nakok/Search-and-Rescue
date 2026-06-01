"""Full 3-dimensional experiment matrix for mobile-victim SAR training.

Hierarchy (May 2026 redesign — v4):

  LTE Condition × Drone Team Size × Victim Behavior Model
  + Time-of-Day × Sensor Mode × Drone Team Size

  - 2 ideal baselines (``ideal_d3``, ``ideal_d6``) — static victims + perfect
    LTE.  Lower/upper-bound coverage reference.
  - 4 LTE severity levels × 2 drone counts × 6 victim behaviors
    = 48 fully-crossed LTE experiments.
  - 4 TOD levels × 2 sensor modes × 2 drone counts
    = 16 TOD ablation experiments (wander behaviour, ideal LTE).

  Total: 66 entries in SAR_EXPERIMENTS.

Naming convention:
  ``{lte_level}_d{n}_{behavior}``   e.g. ``lte_harsh_d6_climbing``
  ``ideal_d{n}``                    e.g. ``ideal_d3``

Victim behaviors (per Koester 2008 lost-person taxonomy):
  stationary, linear_feature, straight_line, wander, climbing, retrace

For every behavior experiment the full ``behavior_probs`` dict is set to
100 % for that single behavior so victims in that run use ONLY that motion
pattern.  This isolates the victim-mobility effect within each
LTE × drone-count slice of the matrix.
"""
from __future__ import annotations

from typing import Any, Dict, List


BASE_EXPERIMENT: Dict[str, Any] = {
    # ── World geometry ────────────────────────────────────────────────────
    # 5 km × 5 km = 25×25 = 625 cells at 200 m resolution.
    #
    # Why 5 km (down from 8 km):
    #   8 km → 40×40=1600 cells.  At 20 m/s with action_hold=20 each drone
    #   traverses only 60 cells per 600-step episode.  6 drones × 60 = 360
    #   cells, so the PHYSICAL CEILING is 360/1600 = 22.5 %.  The 1M-step
    #   baseline hit 21 % — agents were ALREADY near-optimal but the geometry
    #   made 100 % impossible.
    #
    #   5 km → 625 cells.  With episode_steps=3600 and action_hold=14, each
    #   drone makes ≈257 action commits.  6 × 257 = 1542 ≫ 625 → 100 %
    #   coverage is physically achievable by a well-trained policy.
    #   For 3-drone experiments: 3 × 257 = 771 ≫ 625 → full coverage is
    #   also geometrically reachable with a non-redundant sweep pattern.
    "world_km": 5.0,
    "cell_m": 200,
    # action_grid_n=25: aligns action space 1:1 with the 25×25 observation grid
    # (625 actions/drone, entropy start = ln(625) ≈ 6.44 nats).
    # (200m action cell = 200m coverage cell).  This lets the policy directly
    # target unvisited cells seen in the visited-map observation, breaking the
    # ~63% structural ceiling caused by the 10x10 grid misalignment.
    "action_grid_n": 25,
    "n_drones": 3,
    # ── Single-victim SAR scenario (May 2026 redesign) ────────────────────
    # Realistic SAR ops involve ONE missing person.  Previous matrix used 10
    # victims to amortise discovery noise across an evaluation episode, but
    # this hid the dominant per-drone failure mode (drone runs out of battery
    # before the single high-priority target is found).  With n_victims=1 the
    # discovery_bonus must be large (200) so a single find dominates the
    # episode reward signal — making the policy actually prioritise rescue
    # over coverage padding.
    "n_victims": 1,
    # ── Episode length: 60-minute SAR mission ─────────────────────────────
    # 3600 steps × dt=1 s = 60 min.  Each drone has ~20 min endurance
    # (battery_capacity_j=1.0 / max_drain=0.0008 = 1250 steps), so EACH SLOT
    # completes ≈ 3 sorties per episode via the swap rotation system.  This
    # exposes the policy to real drone-rotation dynamics: drones return home,
    # are swapped, and resume search from the home base while the global
    # belief/visited maps persist.
    "episode_steps": 3600,
    "speed_mps": 15.0,
    "controller": {
        # action_hold_steps=14: each commitment lasts 14 steps = 14 s at dt=1 s.
        # At 15 m/s a drone travels 210 m ≈ one coverage cell (200 m) per hold.
        # With episode_steps=3600: 3600/14 ≈ 257 holds/drone per episode.
        # 15 m/s matches the lower end of operational SAR drone survey speeds
        # (DJI Matrice 300 RTK, typical grid-search speed 10–15 m/s) vs the
        # previous 20 m/s which exceeded effective thermal-camera dwell limits.
        "action_hold_steps": 14,
        # arrival_radius_m = 1/3 of cell_m (200 m). Tight enough for 10-step targeting.
        "arrival_radius_m": 60.0,
    },
    # ── Battery realism ───────────────────────────────────────────────────
    # Battery calibrated for the swap-rotation model: each sortie lasts
    # ~943 s before RTH triggers; drones are never expected to survive the
    # full 3600-step episode on a single charge — each slot swaps 3–4 times.
    #
    #   max_drain = drain_per_step + drain_speed_coef = 0.0008 / step
    #   Endurance:    capacity / max_drain = 1.0 / 0.0008 = 1250 s ≈ 20.8 min
    #   RTH trigger:  (capacity − low_threshold) / max_drain
    #                = (1.0 − 0.20) / 0.0008 = 1000 s from launch
    #   T_field:      1000 − safety(1.3) × t_rth(236) ≈ 943 s ≈ 15.7 min
    #   Per-sortie coverage: 943 × 9 cells/step = 8,487 cell-touches ≫ 625
    #   unique cells → a single sortie is geometrically sufficient for
    #   complete coverage of a well-planned sweep pattern.
    "battery": {
        "capacity_j": 1.0,
        "drain_per_step": 0.0005,
        "drain_speed_coef": 0.0003,
        "low_threshold": 0.20,
        "dead_penalty": 8.0,
    },
    # ── Drone rotation / swap ─────────────────────────────────────────────
    # Each slot autonomously triggers RTH when remaining battery endurance
    # ≤ safety_factor × (time_to_home @ v_max) + rth_buffer_s.  At home the
    # depleted drone is replaced by a fresh one (battery refilled) and the
    # slot resumes ACTIVE under policy control.  This keeps the fleet of
    # ``n_drones`` continuously in the air across a 60-minute episode while
    # respecting realistic 20-minute per-airframe endurance.
    # Math:
    #   Endurance E ≈ capacity_j / max_drain × dt_s ≈ 1250 s ≈ 20.8 min.
    #   t_rth_max  ≈ √2 × world_m/2 / v_max ≈ 236 s.
    #   T_field   ≈ E − safety×t_rth_max ≈ 1250 − 1.3×236 ≈ 943 s ≈ 15.7 min.
    #   T_cycle   ≈ T_field + t_rth_max + swap_latency_s ≈ 943+236+25 = 1204 s.
    #   Sorties/slot ≈ episode_steps / T_cycle ≈ 3600/1204 ≈ 3.
    "swap": {
        "enable": True,
        # Empirical/aviation rule-of-thumb: 30% reserve above the worst-case
        # return time.  Trading safety_factor down → more on-station time
        # per sortie at the cost of risking touch-down on empty.
        "rth_safety_factor": 1.3,
        # Automated battery swap: the same airframe remains on the FOB pad
        # while a robotic battery-swap arm replaces the depleted pack.
        # 25 s matches the DJI Dock 2 autonomous swap cycle (land → battery
        # extracted → fresh pack inserted → ready for takeoff).  The drone
        # never leaves the pad and its IMU/GNSS lock is maintained, so no
        # re-initialisation time is needed on departure.
        # For a hand-managed crew swap set 90–180 s (FEMA SAR protocol).
        "swap_latency_s": 25.0,
        # Effectively unlimited; cap can be set to model spare-battery stock.
        "max_sorties_per_slot": 99,
        # Absolute time buffer added to dynamic RTH threshold to cover PID
        # transients and gusts on final approach.
        "rth_buffer_s": 5.0,
    },
    # ── Victim survival ───────────────────────────────────────────────────
    # V15 forensic finding: survival_min_s=200 created victims that expire at
    # steps 236-264 (id=9,8,0).  At action_hold=10 that's only 23-26 action
    # decisions per drone, when the coverage sweep has visited only ~19-22%
    # of cells.  The greedy policy found exactly 8/10 every eval episode
    # (disc_std = machine-epsilon) because victims 8 and 9 ALWAYS expired
    # before the left-side sweep reached (609,1430)/(697,2175).
    #
    # Fix: survival_min_s=600 ensures every victim lives for at least 50% of
    # the episode.  By step 600 the coverage sweep has reached ~45-50% of
    # cells (interpolating from 90% at step 1200), and with sensing_radius=
    # 600m the detection footprint spans 28 cells — any drone passing within
    # 3 cells of the victim detects it.  Victims 1, 8, 9 are all clustered
    # on the left side (x=576-697); the greedy policy DOES visit that region
    # (it finds victim 1, window_end=839) — it just arrives after step 260.
    # Extending all windows to ≥600 steps removes the expiry cliff and allows
    # systematic coverage to accumulate discovery naturally.
    "victims": {
        # 60-minute episode: keep victim alive for at least the first 30 min
        # (1800 s) so the rotation system has a chance to find them even if
        # the first sortie ends in RTH before discovery.  Max 3000 s ≈ 50 min
        # ensures the lost-penalty signal is still active for late episodes.
        "survival_min_s": 1800.0,
        "survival_max_s": 3000.0,
        # ── Mobility ────────────────────────────────────────────────────
        # Disabled by default in BASE so the ideal_* presets inherit static
        # victims without an explicit override.  The four lte_* presets
        # enable mobility=True; the 6-behaviour distribution below is then
        # used to sample a behaviour per victim at episode reset.
        "mobility": {
            "enabled": False,
            # Six SAR-victim behaviours (Koester 2008 lost-person taxonomy).
            "behavior_probs": {
                "stationary":     0.20,  # injured / sheltering
                "linear_feature": 0.20,  # follow trail / river / road
                "straight_line":  0.15,  # constant compass bearing
                "wander":         0.20,  # disoriented random walk
                "climbing":       0.10,  # ascend to local high point
                "retrace":        0.15,  # return toward last-known location
            },
            # Time-of-day mode:
            #   "random"  — uniform U[0, 1] per episode (captures full diurnal
            #               variation across an evaluation batch).
            #   "fixed"   — use ``time_of_day_fixed`` every episode.
            #   "diurnal" — episode seed mod 24 / 24 (deterministic sweep).
            "time_of_day_mode": "random",
            "time_of_day_fixed": 0.5,
            # Number of linear features (trails / rivers / roads) stamped
            # across the world.  4 features ≈ 1 every 1.25 km on a 5 km map.
            "n_linear_features": 4,
        },
    },
    "seed_victim_layout": 20260430,
    "detection": {
        # V17: reverted 600→500m.  Wider sensing in V16 decoupled coverage
        # from discovery — the policy could find ~93% of victims while only
        # covering ~70% of cells, so the coverage gradient collapsed.  With
        # 500m and survival_min_s=600, victims are alive long enough for the
        # systematic coverage sweep to reach them (the V15 root cause), so
        # tight cov↔disc coupling restores the joint learning signal.
        "sensing_radius_m": 500.0,
        # Raised 0.97 → 0.99 to compensate for the mean terrain slope
        # attenuation (~2-3% average reduction from slope_map × 0.40 factor).
        # Net effective TP at typical slope/forest stays close to the V18
        # calibrated value so ideal_d6/d3 results are preserved.
        "base_tp": 0.99,
        "fp_rate": 0.02,
        "discovery_threshold": 0.50,
        # V18: coverage footprint radius increased 200→300m (9-cell diamond).
        # At 200m radius (= 1 cell): footprint = centre + 4 NSEW = 5 cells/step.
        # At 300m radius (= 1.5 cells): footprint = centre + 4 NSEW + 4 diagonal
        #   = 9 cells/step (cells at (±1,±1) are exactly 283m < 300m ✓).
        # With 6 drones × ~3000 air-steps × 9 cells = ~162,000 cell-touches vs
        # 625 unique cells — geometric ceiling remains 100% and the policy
        # reaches 90%+ coverage much earlier in training, stabilising the
        # terminal gradient.  For 3 drones: ~81,000 touches ≫ 625.
        # Set to 0.0 to revert to legacy single-cell visit counting.
        "coverage_radius_m": 300.0,
    },
    # ── Reward calibration ────────────────────────────────────────────────
    "reward": {
        # discovery_bonus=200 (single-victim regime): with n_victims=1 the
        # discovery event happens at most ONCE per episode, so the reward
        # spike must dominate the per-step exploration/coverage signal to
        # steer the policy toward rescue.  Total per-episode exploration
        # reward ≈ 3.0 × 625 = 1875.  A 200-unit discovery spike weighted
        # by P_alive ≈ 0.7 gives ~140 expected reward → ~7% of base —
        # comparable to the coverage_terminal_coef gradient and large
        # enough that LTE-driven detection differences translate to clear
        # score gaps across experiments.
        "discovery_bonus": 200.0,
        # exploration_coef=3.0: the `newly_visited` counter fires ONCE per
        # unique centre-cell first-visit (max 625 fires / episode).  With a
        # non-zero revisit_penalty the net exploration signal was negative at
        # all coverage levels — the fix was exploration_coef=2.0 and
        # revisit_penalty=0.0.  Raised to 3.0 (May 2026) to strengthen the
        # per-step coverage incentive; episodes now run the full 3600 s even
        # after victim discovery, so sustained sweeping must remain
        # rewarding through the entire episode.  Coverage gradient
        # 70%→100%: +562 from this term alone (vs +376 at 2.0).
        "exploration_coef": 3.0,
        "step_cost": 0.004,
        "terminal_mse_coef": 5.0,
        # info_gain_coef=8.0: keeps Bayesian belief shaping toward uncertain
        # (unexplored) regions, complementing the exploration bonus.
        "info_gain_coef": 8.0,
        # lost_penalty=200 (symmetric with discovery_bonus in single-victim
        # regime): missing the only victim must cost as much as finding them
        # would have rewarded, so the policy treats rescue as the dominant
        # objective rather than coverage padding.
        "lost_penalty": 200.0,
        "dispersion_coef": 0.08,
        # revisit_penalty_coef=0.0: REMOVED.  With 21,600 fleet-steps/episode
        # (6 drones × 3600 s) and only 625 unique cells, the vast majority
        # of steps are revisits even at 100% coverage.  Any non-zero penalty
        # inverts the net exploration signal; removing it lets exploration_coef
        # function as intended.
        "revisit_penalty_coef": 0.0,
        # coverage_terminal_coef=500: terminal coverage gradient.  At 90%
        # coverage the bonus = 500×0.9 = 450; at 70% it is 350.  Delta = +100
        # per 20 pp coverage improvement, captured by the value function and
        # propagated back through the episode (γ=0.997).  Combined with the
        # exploration_coef=3.0 gradient (+562 for 70%→100%), total uplift from
        # 70%→90% coverage is +582 per episode.
        "coverage_terminal_coef": 500.0,
        # lte_quality_coef=0.0: LTE quality propagates through the principled
        # pathway only — eta_conf → tp_eff = base_tp × eta → detection
        # probability → discovery_bonus — rather than as a per-step dense
        # reward.  A per-step LTE bonus anchors drones near towers to maximise
        # eta, suppressing map coverage and inverting cross-experiment rankings.
        "lte_quality_coef": 0.0,
    },
    # ── Training hyperparams ──────────────────────────────────────────────
    "training": {
        "target_sps": 1000.0,  # guardrail fires only below 1000 sps
        "num_envs": 12,
        # V11 (May 2026): Ray-distributed env pool.  When use_ray=True the
        # trainer auto-sizes ``ray_workers`` from the connected cluster
        # resources (up to 80% of CPUs, capped at 64).  Each worker holds
        # ``envs_per_worker`` env instances and steps them sequentially in
        # its own process; the driver dispatches one batched RPC per worker
        # per rollout step.  Total parallel envs = ray_workers × envs_per_worker.
        "use_ray": True,
        "ray_workers": 0,           # 0 = auto-size from cluster
        "envs_per_worker": 4,       # 64 workers × 4 envs = 256 parallel envs
        # training_lite=True skips per-step diagnostic accumulation that the
        # learner does not consume (belief snapshots, per-step LTE rows,
        # per-step flight rows).  ~15-20% extra speedup on the env hot path.
        # Eval/inspection runs still get full diagnostics by overriding to
        # False at the top of evaluate_policy()'s env construction if needed.
        "training_lite": True,
        # rollout_steps=64: 640 envs × 64 = 40,960 transitions/rollout.
        # GAE covers 64/3600 ≈ 1.8% of each episode — enough to reduce
        # bootstrap dependency and stabilise EV.  With rollout_steps=32,
        # EV oscillated between 0.19 and 0.009 across iters causing policy
        # regression; 64 steps reliably avoids this.
        "rollout_steps": 64,
        # update_epochs=2: V14 keeps 2 epochs (same as V12/V13).  The stability
        # fix is the halved LR (5e-5 vs 1e-4): 2 epochs × 5e-5 = same gradient
        # steps as V13 but half the per-step displacement.  Dropping to 1 epoch
        # (tried in early V14) made the policy learn 4× slower, preventing it
        # from reaching the V13 93.4% peak within 5M steps at all.
        "update_epochs": 2,
        "minibatch_size": 1024,   # V14: 16384 transitions / 1024 = 16 minibatches × 2 epochs = 32 gradient steps per rollout
        # learning_rate=1e-4: restored to V13 level for fast initial convergence.
        # V14 experiments with lr=5e-5 converged too slowly to reach >=90%
        # coverage within 5M steps (eval monotonically rose 0.52->0.82 but
        # never peaked).  V13's lr=1e-4 peaked at 93.4% by 835k steps — that
        # speed is required to reach the target within the 5M budget.
        "learning_rate": 1e-4,
        # lr_final=1e-5: keep a small positive LR floor (V16 forensic fix).
        # Previous value (0.0) combined with lr_decay_fraction=0.75 caused
        # complete training freeze for 510K steps (25% of budget).  1e-5
        # is ~10× below peak LR but non-zero — the policy continues refining
        # even at the end of the schedule rather than hard-locking to whatever
        # policy was learned at the 75% mark.
        "lr_final": 1e-5,
        # lr_decay_fraction=1.0 (V16 forensic fix): LR decays from 1e-4 → 1e-5
        # over the FULL training budget.  Previous value (0.75) caused LR to
        # reach lr_final=0.0 at step 1.49M (iter 91 of 123), freezing the
        # policy for the final 25% of training (~510K wasted steps).
        # Forensic analysis of 12 experiments confirmed all runs hit LR=0 at
        # exactly iter 91 and received zero gradient for the remaining 30 iters.
        # With decay_fraction=1.0 the LR at step 835K (historical peak) is
        # 1e-4*(0.5+0.5*cos(π*0.42))≈7.3e-5 — fast enough for continued learning.
        # At step 2M the LR is exactly lr_final=1e-5 (not 0), keeping tiny
        # gradient updates active through the full run.
        "lr_decay_fraction": 1.0,  # decay over full 2M steps — no frozen tail
        # value_lr=1e-3 (May 16 2026 forensic update, was 3e-4):
        # 12-experiment forensic showed EV trajectory: 0.00 @ 368k →
        # 0.05 @ 778k → 0.27 @ 1.19M → 0.86 @ 1.59M → 0.95 @ 2M.
        # The value function only reaches usable accuracy at step 1.5M
        # (75% of the budget) by which time the cosine LR schedule has
        # decayed the policy LR to 1.87e-5 — the policy can no longer
        # move on the (now-meaningful) advantages.  Raising value_lr to
        # 1e-3 pulls EV>0.5 forward to ~600-800k steps so the policy has
        # ~1.2M steps of useful gradient signal before LR decay locks it.
        # Dual optimizer keeps policy LR conservative at 1e-4.
        "value_lr": 1e-3,
        # gamma=0.997: effective planning horizon = 333 steps.  Kept from V13
        # which peaked at 93.4% coverage with this value.  The 0.999 experiment
        # (V14-abandoned) caused entropy to collapse to 6.008 early (vs 6.33
        # with gamma=0.997), triggering premature convergence.  gamma=0.997
        # provides the right balance: the terminal coverage bonus propagates
        # back meaningfully while not dominating the step rewards so strongly
        # that the policy collapses before exploring sufficiently.
        "gamma": 0.997,
        "gae_lambda": 0.95,
        # entropy_coef=0.003: entropy starts at ln(625)=6.44 nats (uniform
        # over 625 actions).  Total bonus = 0.003 × 6.44 × 6 drones × 3600 s
        # ≈ +418/ep — below the exploration gradient (+1250) so the policy
        # can converge.  At 0.01 the bonus (+1394/ep) dominated the coverage
        # signal, keeping logits near-uniform for the full 2M-step budget.
        # 0.003 cuts the pull by 3.3× while still preventing premature
        # collapse to a single deterministic sweep.
        "entropy_coef": 0.003,
        # entropy_coef_final=0.003: flat schedule — matches entropy_coef.
        # Entropy will decline naturally as the policy specialises; forcing
        # it lower via annealing risks premature convergence.
        "entropy_coef_final": 0.003,
        # target_kl=0.01: per-epoch KL early-stopping (V18 global baseline).
        # Stops SGD epochs that would push the policy too far from the rollout
        # distribution, acting as a second line of defence against policy
        # collapse on top of entropy regularisation.  0.01 is the standard
        # PPO trust-region threshold (Schulman et al. 2017).
        "target_kl": 0.01,
        "value_coef": 0.5,
        # eval_interval_updates=6: ~20 eval checkpoints across 2M steps,
        # keeping best_combined_score within ≤98,304 steps of the true peak.
        # Fewer intervals (10, 20) left too few eval points to reliably
        # detect peak vs. regression.  Wall-time overhead: +~7%.
        "eval_interval_updates": 6,
        "detailed_step_logging": False,
        "torch_threads": 8,
    },
    "lte": {
        # loss_rate: additional packet error probability layered on top of BLER.
        # 0.0 = no extra loss (baseline); >0 models backhaul congestion or X2.
        "loss_rate": 0.0,
        # latency_ms: base E2E round-trip (RAN + EPC + application).
        # 18 ms matches measured LTE median RTT in rural deployments
        # (3GPP TR 36.912; Qualcomm field data 2019).
        "latency_ms": 18.0,
        # bandwidth_mbps: LTE system bandwidth.  Valid LTE channel widths are
        # 1.4, 3, 5, 10, 15, 20, 50, 100 MHz (3GPP TS 36.104 Table 5.6-1).
        # 20 MHz (default) = maximum standard LTE allocation per eNB.
        "bandwidth_mbps": 20.0,
        # path_loss_exp: 3GPP TR 36.873 Rural Macro (RMa) OLoS/NLoS blended.
        # 2.0 = free space (UAV direct LoS); 3.5–4.0 = dense urban NLoS.
        # 2.2 is empirically validated for UAV-to-ground LTE at 120 m AGL
        # (Amorim et al. 2017; ITU-R M.2101 Table A1-3 Rural LoS PLE = 2.08).
        "path_loss_exp": 2.2,
        # rural_shadowing_db: lognormal shadowing std dev in dB.
        # 3GPP TR 36.873 RMa LoS: σ_SF = 4 dB; NLoS: 6–8 dB.
        # 6.0 dB = industry-standard default for rural outdoor UAV corridors
        # (ITU-R M.2101 Table A1-3 Rural macro NLoS; Amorim et al. 2017).
        # Individual experiments override this: ideal=0.0, mild=3.0, medium=5.0,
        # harsh=8.0, extreme=12.0 (via _LTE_SEVERITY_OVERRIDES).
        "rural_shadowing_db": 6.0,
        # rssi_floor_dbm: LTE UE receiver sensitivity floor.
        # −120 dBm = 3GPP TS 36.101 reference sensitivity (Category 4 UE).
        "rssi_floor_dbm": -120.0,
        # carrier_freq_mhz: LTE downlink centre frequency.
        # 900 MHz = Band 8 / Band 20 (EU 800 MHz band, common for rural SAR
        # coverage; designated for public safety in many countries).
        # Path-loss constant 32.4 dB is anchored at 1000 MHz (1 GHz) per
        # ITU-R P.525 / 3GPP TR 36.873.  Other bands apply a
        # 20·log10(fc/1000) correction in _sample_lte_metrics_batch:
        #   900 MHz → −0.9 dB; 2 GHz → +6.0 dB; 2.6 GHz → +8.3 dB.
        # 3GPP TS 36.101 Table 5.5-1: Band 20 DL 791–821 MHz (≈800 MHz);
        # Band 8 DL 935–960 MHz (≈950 MHz).
        "carrier_freq_mhz": 900.0,
    },
    # ── LTE infrastructure ────────────────────────────────────────────────
    # 2 LTE eNodeB macro towers positioned at left/right quadrant centres
    # of the 5 km × 5 km operational area.
    #
    # Positions as fractions of world_km (resolved to metres at runtime):
    #   Tower A: (0.25×5000, 0.50×5000) = (1250 m, 2500 m)
    #   Tower B: (0.75×5000, 0.50×5000) = (3750 m, 2500 m)
    #
    # This gives EQUAL max drone-to-nearest-tower distance at all 4 corners:
    #   sqrt(1250² + 2500²) = 2795 m  for every corner.
    # Compare to diagonal placement (0.25,0.25)/(0.75,0.75) which leaves
    # two corners at 3953 m — 41% farther, degrading RSSI by 6.5 dB.
    #
    # RSSI at 2795 m (path_loss_exp=2.2, tx=43 dBm):
    #   43 - 32.4 - 10×2.2×log10(2795) ≈ -66.9 dBm  (floor = -120 dBm ✓)
    # Degraded scenario (path_loss_exp=3.8):
    #   threshold distance ≈ 2735 m → corners at 2795 m experience RSSI floor
    #   in rural_combo_extreme, which is INTENDED (realistic connectivity loss).
    "lte_towers": [
        [0.25, 0.50],  # Tower A — left mid-span
        [0.75, 0.50],  # Tower B — right mid-span
    ],
}


# ── Victim behavior catalogue ──────────────────────────────────────────────
# Six SAR lost-person behaviors (Koester 2008).  In every LTE experiment the
# behavior_probs dict is set to 100 % for one behavior so that the single
# victim uses exactly that motion pattern.  This fully isolates the
# victim-mobility axis of the 3-way experimental matrix.
VICTIM_BEHAVIOR_NAMES: List[str] = [
    "stationary",      # injured / sheltering — no movement
    "linear_feature",  # follows nearest trail / river / road
    "straight_line",   # holds a fixed compass bearing
    "wander",          # disoriented Brownian walk, terrain-friction biased
    "climbing",        # ascends toward local high point in 3×3 neighborhood
    "retrace",         # returns toward spawn-point (last-known location)
]

# ── LTE severity levels ────────────────────────────────────────────────────
# Each entry overrides the five LTE channel knobs relative to BASE_EXPERIMENT.
# Severity calibration (3GPP TR 36.873 Rural Macro reference):
#   mild    — suburban / rural LoS links, modest fading.
#   medium  — rural valley, partial NLoS, foliage shadowing.
#   harsh   — dense forest / mountainous, mostly NLoS.
#   extreme — remote wilderness, long range from nearest eNB.
#
# The ``bandwidth_mbps`` field is the shared cell channel bandwidth in MHz
# (it doubles as a coarse throughput cap in Mbps via the Mbps≈MHz×1 SE
# approximation used by the bw_factor heuristic).  Values are restricted to
# the 3GPP TS 36.104 Table 5.6-1 valid LTE channel bandwidths:
# {1.4, 3, 5, 10, 15, 20} MHz.  Severity tiers map to:
#     mild=15, medium=10, harsh=5, extreme=3   (strictly monotonically
# decreasing across the standard set).
LTE_SEVERITY_NAMES: List[str] = ["lte_mild", "lte_medium", "lte_harsh", "lte_extreme"]

# Maps severity name → dict of LTE overrides (channel knobs only).
_LTE_SEVERITY_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "lte_mild": {
        "loss_rate": 0.03,
        "latency_ms": 40.0,
        "bandwidth_mbps": 15.0,         # 15 MHz — 3GPP TS 36.104 valid BW
        "path_loss_exp": 2.4,
        "rural_shadowing_db": 3.0,
    },
    "lte_medium": {
        "loss_rate": 0.07,
        "latency_ms": 90.0,
        "bandwidth_mbps": 10.0,         # 10 MHz — 3GPP TS 36.104 valid BW
        "path_loss_exp": 2.9,
        "rural_shadowing_db": 5.0,
    },
    "lte_harsh": {
        "loss_rate": 0.15,
        "latency_ms": 150.0,
        "bandwidth_mbps": 5.0,          # 5 MHz  — 3GPP TS 36.104 valid BW
        "path_loss_exp": 3.4,
        "rural_shadowing_db": 8.0,
    },
    "lte_extreme": {
        "loss_rate": 0.25,
        "latency_ms": 220.0,
        "bandwidth_mbps": 3.0,          # 3 MHz  — 3GPP TS 36.104 valid BW
        "path_loss_exp": 4.0,
        "rural_shadowing_db": 12.0,
    },
}


# ── Merge helpers ──────────────────────────────────────────────────────────

def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge *override* into *base*, returning a new dict."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def apply_overrides(config: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy with recursive overrides applied."""
    return deep_merge(config, overrides)


# ── Config builders ────────────────────────────────────────────────────────

def _forced_behavior_probs(behavior: str) -> Dict[str, float]:
    """Return a behavior_probs dict that forces 100 % of one behavior.

    All 6 keys are present (required by deep_merge to overwrite the BASE
    values rather than merge them) with 0.0 for all non-target behaviors.
    """
    return {b: (1.0 if b == behavior else 0.0) for b in VICTIM_BEHAVIOR_NAMES}


def _build_ideal_cfg(n_drones: int) -> Dict[str, Any]:
    """Ideal baseline: stationary victims + perfect LTE + n_drones.

    Design intent: maximum performance upper bound.
      - Perfect LTE (0 % loss, 0 ms latency, 100 Mbps): cleanest belief updates.
      - Stationary victims: easiest to find — they do not move, so the agent
        only needs to reach the spawn cell once.  This gives the highest
        achievable coverage score for any drone count.
      - Noon TOD (tod=0.5, day_factor=1.0): full optical sensor sensitivity,
        consistent across episodes.
      - mobility.enabled=True: victim speed=0 (stationary), but the flag keeps
        belief diffusion active (gaussian_filter every 30 steps).  Without
        diffusion the belief sharpens to a spike after the first positive
        observation and the agent stops sweeping, yielding lower coverage than
        LTE experiments that do diffuse.

    Ordering guarantee:
        ideal > mild LTE > medium LTE > harsh LTE > extreme LTE
    Ideal has the best channel AND the easiest victim behaviour; every LTE
    tier degrades at least one of those dimensions.

    (May 2026 forensic: prior mobility.enabled=False disabled diffusion AND
    mixed behavior_probs made some episodes very hard, causing ideal_d3 to
    underperform lte_mild_d3_stationary.  Fix: stationary-only + enabled=True.)
    """
    cfg = deep_merge(BASE_EXPERIMENT, {
        "lte": {
            "loss_rate": 0.0,
            "latency_ms": 0.0,
            "bandwidth_mbps": 100.0,
            "path_loss_exp": 2.0,
            "rural_shadowing_db": 0.0,
        },
        "victims": {
            "mobility": {
                "enabled": True,             # keeps belief diffusion active
                "behavior_probs": _forced_behavior_probs("stationary"),  # victim does not move
                "time_of_day_mode": "fixed",
                "time_of_day_fixed": 0.5,    # noon → day_factor=1.0
            },
        },
    })
    cfg["n_drones"] = n_drones
    # Regression guard: stationary victims have lower episode variance than mixed,
    # but keep 500K for d3 to match the guard used for lte_mild_d3 experiments
    # (symmetric guard prevents ideal from locking early while mild can keep improving).
    if n_drones == 3:
        cfg["training"] = dict(cfg["training"])
        cfg["training"]["regression_min_steps_since_best"] = 500_000
    return cfg


def _build_lte_behavior_cfg(
    lte_name: str,
    behavior: str,
    n_drones: int,
) -> Dict[str, Any]:
    """Build one cell of the LTE × drone × behavior matrix.

    *lte_name* selects the channel-severity overrides.
    *behavior* forces the victim to use exactly that motion pattern.
    *n_drones* sets the fleet size (3 or 6).

    Reward-regime calibration per severity tier (forensic analysis May 2026):
    Under harsh/extreme LTE the Bayesian sensor is marginally informative
    (harsh: tp_eff=0.072, ratio tp/fp=3.6×) or paradoxical (extreme:
    tp_eff=0.012 < fp_rate=0.02).  The noisy belief-map updates from the
    marginal sensor pollute the policy observation with semi-coherent gradients
    that pull the drone away from systematic sweeping — producing lower coverage
    than the fully-paradoxical extreme tier.  Setting info_gain_coef=0.0 for
    harsh and extreme removes the confounding shaped reward so the policy relies
    purely on exploration_coef + discovery_bonus, mirroring the clean
    exploration-dominant regime that lets extreme converge to 93.7% coverage.
    Mild/medium keep info_gain_coef=8.0 (sensor is clearly informative; Bayesian
    shaping accelerates discovery and is net-positive there).
    """
    lte_overrides = _LTE_SEVERITY_OVERRIDES[lte_name]
    # behavior_probs dict has ALL 6 keys so deep_merge replaces rather than
    # merges into the BASE_EXPERIMENT mixed-distribution defaults.
    cfg = deep_merge(BASE_EXPERIMENT, {
        "lte": lte_overrides,
        "victims": {
            "mobility": {
                "enabled": True,
                "behavior_probs": _forced_behavior_probs(behavior),
                # Fix: force noon so victims always exhibit the intended
                # behaviour at full speed.  "random" TOD blends 50% of
                # every forced-behaviour episode into STATIONARY (day_factor=0
                # at midnight), destroying the 3-way behaviour×LTE×drone
                # isolation that the experiment matrix is designed to measure.
                "time_of_day_mode": "fixed",
                "time_of_day_fixed": 0.5,
            },
        },
    })
    # For harsh/extreme: zero out info_gain shaping so the noisy belief map
    # does not confuse the policy (see docstring above).
    if lte_name in ("lte_harsh", "lte_extreme"):
        cfg["reward"] = dict(cfg["reward"])
        cfg["reward"]["info_gain_coef"] = 0.0
    # Regression guard tuning (seed-42 forensic, May 2026):
    #
    # medium_d6 early-lock trap: the first eval at 40k steps captures a
    # coverage spike (0.698) that is never beaten.  With the default 200k
    # min_steps_since_best, regressions fire at 286k and 532k (both valid:
    # >200k since best=40k), cutting LR to near-minimum and freezing the
    # policy permanently (cov_std=0.000 across all 6 medium_d6 experiments).
    # Fix: raise min_steps_since_best to 500k so the 40k spike cannot anchor
    # the best model before the policy has had ~10 evals to develop.
    #
    # mild_d3 instability: 5 regressions in 2M steps because mild SINR
    # (30 dB, η≈0.58) creates competing coverage/detection gradients causing
    # repeated coverage oscillations.  Raising min_steps_since_best to 400k
    # halves the regression frequency, giving the policy more exploration
    # time between each LR cut (expected: 2-3 regressions vs 5 previously).
    if lte_name == "lte_medium" and n_drones == 6:
        cfg["training"] = dict(cfg["training"])
        cfg["training"]["regression_min_steps_since_best"] = 500_000
    elif lte_name == "lte_mild" and n_drones == 3:
        cfg["training"] = dict(cfg["training"])
        cfg["training"]["regression_min_steps_since_best"] = 400_000
    cfg["n_drones"] = n_drones
    return cfg


# ── Time-of-day (TOD) level catalogue ─────────────────────────────────────
# Four canonical 6-hour windows spanning the diurnal cycle.  Encoded as the
# fraction of the 24-hour day used by VictimMobilityModel and the detection
# physics (day_factor = (1 − cos(2π × tod)) / 2).
#
#  Label      tod    day_factor  Victim speed   Body-ambient ΔT
#  midnight   0.00     0.00      0 % (frozen)   max (~28 °C) → peak thermal
#  dawn_6am   0.25     0.50     50 %            high (~20 °C)
#  noon       0.50     1.00    100 %            low  (~10 °C) → peak optical
#  dusk_6pm   0.75     0.50     50 %            high (~20 °C)
#
# Refs:
#   Koester (2008) Lost Person Behavior §3.7 — night mobility 15-20 % daytime.
#   Nikulin et al. (2019) Sensors 19(13):2949 — body-to-ambient ΔT diurnal.
#   NASAR Field Practices Guidelines (2012) §4.3 — night optical requires NVG.
#   IAMSAR Vol II (2016) §5 — TOD is a primary determinant of SAR effectiveness.
TOD_LEVEL_NAMES: List[str] = ["midnight", "dawn_6am", "noon", "dusk_6pm"]

_TOD_LEVEL_VALUES: Dict[str, float] = {
    "midnight": 0.00,   # 00:00 — darkest, coldest ambient, victim immobile
    "dawn_6am": 0.25,   # 06:00 — pre-sunrise, victim at half-speed
    "noon":     0.50,   # 12:00 — peak insolation, full victim mobility
    "dusk_6pm": 0.75,   # 18:00 — post-sunset, victim slowing
}

# ── Sensor mode catalogue ──────────────────────────────────────────────────
# "optical" — visible-spectrum EO camera (Waharte & Trigoni 2010).
# "thermal" — FLIR/LWIR imager (Nikulin et al. 2019; Steinberg et al. 2017).
# At noon (day_factor=1.0) both modes yield identical (base_tp, fp_rate).
SENSOR_MODE_NAMES: List[str] = ["optical", "thermal"]


def _build_tod_cfg(tod_name: str, sensor_mode: str, n_drones: int) -> Dict[str, Any]:
    """Build one cell of the TOD × sensor-mode × drone matrix.

    All TOD experiments share:
      - Ideal LTE  — perfect channel, so TOD is the sole independent variable.
      - Wander behavior (forced) — Koester (2008) most prevalent non-stationary
        wilderness category; maximally sensitive to TOD mobility suppression
        because victims shelter at night and are active midday.
      - Fixed TOD   — every episode uses exactly the specified time window.
      - Sensor mode controls how detection probability responds to illumination.

    TOD effects under study:
      1. Victim mobility suppression at night (day_factor → 0 collapses wander
         into stationary via the VictimMobilityModel's blend).
      2. Optical sensor degradation at night (tp falls to 30 % of noon value).
      3. Thermal sensor advantage at night (tp improves 30 % via high ΔT).
      4. Interaction: thermal partially compensates for victim immobility +
         optical loss, providing operational justification for night thermal ops.
    """
    tod_val = _TOD_LEVEL_VALUES[tod_name]
    cfg = deep_merge(BASE_EXPERIMENT, {
        "lte": {
            "loss_rate": 0.0,
            "latency_ms": 0.0,
            "bandwidth_mbps": 100.0,
            "path_loss_exp": 2.0,
            "rural_shadowing_db": 0.0,
        },
        "victims": {
            "mobility": {
                "enabled": True,
                "behavior_probs": _forced_behavior_probs("wander"),
                "time_of_day_mode": "fixed",
                "time_of_day_fixed": tod_val,
            },
        },
        "detection": {
            "sensor_mode": sensor_mode,
        },
    })
    cfg["n_drones"] = n_drones
    return cfg


# ── Populate SAR_EXPERIMENTS ───────────────────────────────────────────────
# 2 ideal + (4 LTE × 2 drone-counts × 6 behaviors) + (4 TOD × 2 sensors × 2
# drone-counts) = 2 + 48 + 16 = 66 total.

SAR_EXPERIMENTS: Dict[str, Dict[str, Any]] = {}

# Ideal baselines (static victims, perfect LTE).
IDEAL_EXPERIMENTS: List[str] = []
for _n in (3, 6):
    _key = f"ideal_d{_n}"
    SAR_EXPERIMENTS[_key] = _build_ideal_cfg(_n)
    IDEAL_EXPERIMENTS.append(_key)

# LTE × drone × behavior cross-product (48 experiments).
for _lte in LTE_SEVERITY_NAMES:
    for _n in (3, 6):
        for _beh in VICTIM_BEHAVIOR_NAMES:
            _key = f"{_lte}_d{_n}_{_beh}"
            SAR_EXPERIMENTS[_key] = _build_lte_behavior_cfg(_lte, _beh, _n)

# TOD × sensor × drone cross-product (4 × 2 × 2 = 16 experiments).
# Fixed behavior: wander (maximum TOD sensitivity per Koester 2008).
# Fixed LTE: ideal channel (TOD is the sole independent variable).
TOD_EXPERIMENTS: List[str] = []
for _tod in TOD_LEVEL_NAMES:
    for _sensor in SENSOR_MODE_NAMES:
        for _n in (3, 6):
            _key = f"tod_{_tod}_{_sensor}_d{_n}"
            SAR_EXPERIMENTS[_key] = _build_tod_cfg(_tod, _sensor, _n)
            TOD_EXPERIMENTS.append(_key)


# ── Convenience list exports ───────────────────────────────────────────────
# LTE_IMPACT_EXPERIMENTS_D3/D6: the 24-entry d3 and d6 slices of the matrix.
# Ordered: severity-level major, behavior minor (matches _LTE_SEVERITY_NAMES
# × VICTIM_BEHAVIOR_NAMES iteration order above).

LTE_IMPACT_EXPERIMENTS_D3: List[str] = [
    f"{lte}_d3_{beh}"
    for lte in LTE_SEVERITY_NAMES
    for beh in VICTIM_BEHAVIOR_NAMES
]
LTE_IMPACT_EXPERIMENTS_D6: List[str] = [
    f"{lte}_d6_{beh}"
    for lte in LTE_SEVERITY_NAMES
    for beh in VICTIM_BEHAVIOR_NAMES
]
LTE_IMPACT_EXPERIMENTS: List[str] = LTE_IMPACT_EXPERIMENTS_D3 + LTE_IMPACT_EXPERIMENTS_D6
