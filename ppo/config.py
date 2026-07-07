"""Experiment config for static-target SAR training.

Single real-hardware target: one physical drone (see
``single_drone_px4_experiment`` / ``SAR_EXPERIMENTS["px4_single_drone"]``),
curriculum-driven across LTE severity via ``ppo.curriculum`` /
``EnvPool.apply_env_overrides`` rather than a static offline sweep. LTE
severity tiers (``LTE_SEVERITY_NAMES`` / ``LTE_SEVERITY_OVERRIDES``) remain
here as the shared calibration data the curriculum schedules through, and
as ``BASE_EXPERIMENT``'s shared reward/training defaults.

(Sensor mode is not an experiment axis: the real hardware plan is a single
fixed thermal camera -- see env/analytical_env.py's
_compute_sensor_tod().  Victim behavior is not an experiment axis either:
the real target is a stationary chemical hand warmer -- see
env/detection_core.py's TARGET_TEMP_MIN_C/MAX_C and the removed
env/victim_mobility.py, deleted 2026-07-03 once the target was fixed to
something that never moves.)

(An earlier version of this module built an 18-entry LTE x TOD x
drone-team-size analytical matrix -- ``ideal_d3``/``ideal_d6``,
``lte_harsh_d6``, etc. -- for a since-retired multi-drone swarm research
track. Removed 2026-07-04 once the project settled on the single real
backyard drone as the only target deployment; the env/ray_env_pool code
underneath is still generic over ``n_drones`` if a multi-drone matrix is
ever needed again.)
"""
from __future__ import annotations

from typing import Any, Dict, List


BASE_EXPERIMENT: Dict[str, Any] = {
    # ── World geometry ────────────────────────────────────────────────────
    # 5 km × 5 km = 25×25 = 625 cells at 200 m resolution -- a wilderness-
    # survey scale.  ``single_drone_px4_experiment`` (the only registered
    # experiment) overrides world_km/cell_m/action_grid_n down to the real
    # 100 m x 100 m backyard scale; these are shared defaults for anything
    # that doesn't override them (reward/training hyperparams below), not a
    # geometry actually flown.
    "world_km": 5.0,
    "cell_m": 200,
    # action_grid_n=25: aligns action space 1:1 with the 25×25 observation grid
    # (625 actions, entropy start = ln(625) ≈ 6.44 nats).
    # (200m action cell = 200m coverage cell).  This lets the policy directly
    # target unvisited cells seen in the visited-map observation, breaking the
    # ~63% structural ceiling caused by the 10x10 grid misalignment.
    "action_grid_n": 25,
    "n_drones": 1,
    # ── Single-victim SAR scenario (May 2026 redesign) ────────────────────
    # Realistic SAR ops involve ONE missing person.  Previous matrix used 10
    # victims to amortise discovery noise across an evaluation episode, but
    # this hid the dominant per-drone failure mode (drone runs out of battery
    # before the single high-priority target is found).  With n_victims=1 the
    # discovery_bonus must be large (200) so a single find dominates the
    # episode reward signal — making the policy actually prioritise rescue
    # over coverage padding.
    "n_victims": 1,
    # ── Episode length ────────────────────────────────────────────────────
    # Wilderness-scale default (3600 steps × dt=1 s = 60 min). The single
    # registered experiment (single_drone_px4_experiment) overrides this for
    # its backyard-scale mission; this is only a shared template default.
    # On low battery the drone returns home and lands (see the rth block
    # below); recharge_enable=False here means the sortie simply ends.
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
    # ── Battery ───────────────────────────────────────────────────────────
    # Wilderness-scale endurance defaults (single_drone_px4_experiment
    # overrides these for the backyard sortie). max_drain = drain_per_step +
    # drain_speed_coef; the drone returns to home to land once its remaining
    # endurance falls to the RTH threshold (see the rth block).
    "battery": {
        "capacity_j": 1.0,
        "drain_per_step": 0.0005,
        "drain_speed_coef": 0.0003,
        "low_threshold": 0.20,
        "dead_penalty": 8.0,
    },
    # ── Low-battery return-to-home ────────────────────────────────────────
    # The drone triggers RTH when remaining endurance ≤ safety_factor ×
    # (time_to_home @ v_max) + buffer_s, flies back to the launch pad and
    # lands, ending the sortie (a real PX4 low-battery RTL failsafe). Single
    # vehicle -- no battery-swap rotation.
    "rth": {
        # 30% reserve above the worst-case return time (aviation rule-of-thumb).
        "safety_factor": 1.3,
        # Absolute time buffer on top of the dynamic threshold to cover PID
        # transients and gusts on final approach.
        "buffer_s": 5.0,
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
        # (1800 s) so the search has a chance to find them even if a
        # low-battery RTH interrupts before discovery.  Max 3000 s ≈ 50 min
        # ensures the lost-penalty signal is still active for late episodes.
        "survival_min_s": 1800.0,
        "survival_max_s": 3000.0,
        # Target is a single stationary chemical hand warmer (see
        # env/detection_core.py's TARGET_TEMP_MIN_C/MAX_C) -- there is no
        # motion model.  Time-of-day still varies per episode because it
        # drives the SENSOR physics (background-temperature contrast against
        # the fixed target band -- see _compute_sensor_tod()), not victim
        # movement.
        #   "random"  — uniform U[0, 1] per episode (captures full diurnal
        #               variation across an evaluation batch).
        #   "fixed"   — use ``time_of_day_fixed`` every episode.
        #   "diurnal" — episode seed mod 24 / 24 (deterministic sweep).
        "time_of_day_mode": "random",
        "time_of_day_fixed": 0.5,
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
        # calibrated value.
        "base_tp": 0.99,
        "fp_rate": 0.02,
        "discovery_threshold": 0.50,
        # V18: coverage footprint radius increased 200→300m (9-cell diamond).
        # At 200m radius (= 1 cell): footprint = centre + 4 NSEW = 5 cells/step.
        # At 300m radius (= 1.5 cells): footprint = centre + 4 NSEW + 4 diagonal
        #   = 9 cells/step (cells at (±1,±1) are exactly 283m < 300m ✓), so
        #   cumulative cell-touches over an episode vastly exceed the 625
        #   unique cells — geometric ceiling remains 100% and the policy
        #   reaches 90%+ coverage much earlier in training, stabilising the
        #   terminal gradient.
        # Set to 0.0 to revert to legacy single-cell visit counting.
        # (This wilderness-scale default is unused by the single registered
        # experiment, which overrides it to a backyard-appropriate 6 m.)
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
        # revisit_penalty_coef=0.0: REMOVED.  Across a full episode the vast
        # majority of steps are revisits even at 100% coverage, so any
        # non-zero penalty inverts the net exploration signal; removing it
        # lets exploration_coef function as intended.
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
        # target_minibatches=16 (not a fixed minibatch_size): V14's original
        # tuning was 16384 transitions / 1024 = 16 minibatches x 2 epochs =
        # 32 gradient steps per rollout. A fixed minibatch_size silently
        # breaks that ratio whenever the pool's transitions/rollout changes
        # (auto-scaling workers, cluster growth) -- confirmed stale
        # 2026-07-05: at the current 908-env topology (58,112 transitions),
        # minibatch_size=1024 gave 57 minibatches x 2 epochs = 113 gradient
        # steps/rollout, 3.5x the tuned target, for the same nominal LR.
        # target_minibatches keeps the 16-minibatch ratio regardless of pool
        # size (see PPOConfig.target_minibatches / _cfg_to_ppo in train_sar.py).
        "target_minibatches": 16,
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
        # over 625 actions) at this wilderness-scale action_grid_n=25; kept
        # low enough that the per-step entropy bonus stays below the
        # exploration gradient so the policy can converge.  At 0.01 the
        # bonus dominated the coverage signal, keeping logits near-uniform
        # for the full 2M-step budget.
        # 0.003 cuts the pull by 3.3× while still preventing premature
        # collapse to a single deterministic sweep.
        "entropy_coef": 0.003,
        # entropy_coef_final=0.003: flat schedule. (Entropy annealing to 0.0002
        # was TRIED 2026-07-06 and REVERTED: entropy is pinned ~2.2 by the
        # advantage landscape and did not respond through 65% of a run.) The
        # greedy-eval gap was never a sharpness problem to anneal away -- it was
        # the argmax READOUT. Coverage/search is a SPREADING task, so the SAME
        # diffuse policy sampled at low temperature covers ~2x more than its
        # argmax (forensic: argmax combined 0.36 vs temp-0.5 sample 0.73 on an
        # identical mixed_severe checkpoint -- beating seed 42's 0.53 and seed
        # 43's 0.63). We WANT the policy diffuse (that is what yields the strong
        # sampled coverage) and read it out via sampling (eval_temperature +
        # deploy/fly.py), so the entropy schedule stays flat.
        "entropy_coef_final": 0.003,
        # eval_temperature=0.5: eval, best-model selection and the regression
        # guard read the policy out by SAMPLING at this temperature instead of
        # argmax (see ppo.train_sar.evaluate_policy_parallel); deploy/fly.py
        # matches. This is THE fix that lets the policy's real (stochastic)
        # capability show up in the reported/deployed metric.
        "eval_temperature": 0.5,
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
# Public (renamed from ``_LTE_SEVERITY_OVERRIDES``): consumed cross-module by
# ``ppo.curriculum`` and ``env.detection_core``.  ``"ideal"`` mirrors the
# perfect-link overrides used inline by ``single_drone_px4_experiment`` so
# curriculum code can look up all three of its stages ("ideal" /
# "lte_mild" / "lte_medium") uniformly by name instead of special-casing
# ideal.
LTE_SEVERITY_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "ideal": {
        "loss_rate": 0.0,
        "latency_ms": 0.0,
        "bandwidth_mbps": 100.0,
        "path_loss_exp": 2.0,
        "rural_shadowing_db": 0.0,
    },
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

# Backward-compat alias — this module's own builders (below) were written
# against the private name before it was promoted to a public export.
_LTE_SEVERITY_OVERRIDES = LTE_SEVERITY_OVERRIDES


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


# ── SAR_EXPERIMENTS registry ────────────────────────────────────────────────
# Single entry: the real backyard drone (see single_drone_px4_experiment()
# below). An earlier LTE x TOD x drone-team-size analytical matrix builder
# lived here; removed 2026-07-04 (see module docstring).

SAR_EXPERIMENTS: Dict[str, Dict[str, Any]] = {}


def single_drone_px4_experiment(lte_severity: str = "ideal") -> Dict[str, Any]:
    """Config for curriculum-driven single-drone PX4/Gazebo training,
    scaled to a REAL 100 m x 100 m backyard (not the 5 km wilderness-SAR
    world BASE_EXPERIMENT was calibrated for).

    This builder produces the *starting* config for a single long-running
    curriculum-driven training job (see ``ppo.curriculum``): one real drone,
    LTE severity mutated in-place across training via
    ``CurriculumScheduler``/``EnvPool.apply_env_overrides`` rather than picked
    once at config-build time.

    Every physical quantity below is rescaled from BASE_EXPERIMENT's 5 km /
    120 m AGL wilderness-survey calibration down to a real backyard's scale
    and must be read alongside the matching Gazebo world
    (gazebo/sar_backyard_world.sdf), which places actual
    tree/building/vegetation collision geometry at the SAME 100 m x 100 m
    footprint and coordinate origin so the analytical belief/coverage model
    here and the real PX4/Gazebo physics agree on where obstacles are:

      - ``world_km=0.1`` (100 m), ``cell_m=5`` -> 20x20=400 belief/coverage
        cells (vs. 5 km / 200 m -> 25x25 for the wilderness matrix).
      - ``action_grid_n=10`` -> 10 m per waypoint action cell.
      - ``alt_levels_m=[3, 6, 10]``: low under-canopy pass (below typical
        ornamental/young backyard tree crowns), mid (single-story eave/roof
        height), high (just above the tallest tree in a residential yard) --
        not the wilderness matrix's 40/80/120 m (that would put the drone
        far above any real backyard obstacle, defeating obstacle-avoidance
        training entirely).
      - ``speed_mps=3.0``: careful navigation among trees/buildings/
        vegetation, not the 15 m/s open-area survey speed (which would
        cross this entire yard in ~7s and leave no time to react to
        obstacles or domain-randomized wind).
      - ``sensing_radius_m=12`` / ``coverage_radius_m=6``: a small onboard
        camera's realistic detection/footprint radius at backyard altitudes,
        not open-terrain long-range sensing.
      - ``episode_steps=720`` (12 min at dt_s=1s) with ``rth.recharge_enable``
        -> up to 3 sequential sorties per mission (recharge, not a fleet
        swap -- see the ``rth`` block below). A single ~180-step sortie
        geometrically caps achievable coverage at ~65% even for a perfect
        lawnmower sweep: episode_steps x speed_mps = 540m max flight
        distance, but a full-coverage sweep of the 100m x 100m yard at
        coverage_radius_m=6 needs track_spacing=12m -> ~8.3 tracks x 100m =
        833m (833/540≈0.65 ceiling). 3 sorties gives ~1620m of flight
        budget against the same 833m requirement -- geometrically enough
        for full coverage even with real turning/overshoot losses eaten
        into the margin. (Found + fixed 2026-07-05; the original 180-step
        single-sortie framing was "a short verification flight," which is a
        different, legitimate objective from "maximize achievable coverage
        of a real search area" -- this config now targets the latter.)
      - ``lte_towers`` uses fraction values >1 (e.g. 5.0 -> 5.0*100m=500m):
        the config schema always multiplies by ``world_km*1000``, so
        deliberately using multipliers >1 places the eNB towers several
        hundred metres OUTSIDE the yard -- a realistic suburban macrocell
        standoff distance -- rather than literally inside the 100 m plot
        (which the default 0.25/0.75 *fractions* would do, giving
        unrealistically strong signal everywhere in the yard).
      - Battery/controller timings (``arrival_radius_m``, ``action_hold_steps``,
        LKP sigma) all shrunk proportionally -- see inline comments.

    Real-hardware-driven deviations from BASE_EXPERIMENT:
      - ``n_drones=1``: this targets one physical backyard vehicle (the whole
        env is single-drone only now).
      - ``rth.recharge_enable=True``: on low battery the vehicle returns home,
        recharges, and resumes the SAME mission (up to 3 sorties) -- a real
        single-vehicle capability, not the multi-drone fleet-swap mechanic
        removed 2026-07-04 (see the ``rth`` block below).
    """
    lte_overrides = LTE_SEVERITY_OVERRIDES[lte_severity]
    cfg = deep_merge(BASE_EXPERIMENT, {
        "world_km": 0.1,
        "cell_m": 5,
        "action_grid_n": 10,
        "n_drones": 1,
        "n_victims": 1,
        "episode_steps": 720,
        "speed_mps": 3.0,
        "alt_levels_m": [3.0, 6.0, 10.0],
        # Terrain-safety margins scaled down from the 20m/40m wilderness
        # defaults (which, at these altitudes, would force the drone to
        # always fly at the single highest level regardless of local slope).
        "agl_safety_margin_m": 1.0,
        "slope_agl_bonus_m": 2.0,
        "controller": {
            # 3 m/s * 8 s = 24 m per hold -- a few action cells' worth of
            # travel, not the wilderness 14s/15m/s=210m hold distance.
            "action_hold_steps": 8,
            # 1/3 of the 10 m action cell, mirroring BASE_EXPERIMENT's own
            # arrival_radius_m = cell_m/3 convention at backyard scale.
            "arrival_radius_m": 3.0,
        },
        "battery": {
            # max_drain = drain_per_step + drain_speed_coef = 0.0044/step at
            # full speed -- PER SORTIE (the RTH/recharge cycle below repeats
            # this, it does not change per-sortie drain). Over ~180-215
            # steps of continuous full-speed flight before RTH safely arms:
            # ~0.79-0.95 total drain, leaving little slack -- an efficient
            # sortie barely avoids early RTH while any inefficiency
            # (backtracking, hovering at high commanded speed, extra search
            # passes) crosses the threshold and actually triggers RTH. This
            # makes battery awareness a real, sometimes-binding constraint
            # the policy has to learn each sortie, not one that's never
            # approached (the previous 0.0015/0.0015 config left ~46%
            # unused at episode end -- see the 2026-07-02 forensic audit
            # finding on this).
            "capacity_j": 1.0,
            "drain_per_step": 0.0022,
            "drain_speed_coef": 0.0022,
            "low_threshold": 0.20,
            "home_x_m": 50.0,
            "home_y_m": 50.0,
            "dead_penalty": 8.0,
        },
        # Single-vehicle recharge-and-resume (2026-07-05): after a low-battery
        # RTH lands the drone, it recharges and re-launches the SAME mission
        # up to max_sorties times -- see AnalyticalDetectionEnv.__init__'s
        # comment on this block for why this is a real single-vehicle
        # capability, not the multi-drone fleet-swap mechanic removed
        # 2026-07-04. This is what makes episode_steps=720 (~3 sorties'
        # worth) achieve meaningfully higher coverage than a single
        # ~180-step sortie's ~65% geometric ceiling.
        "rth": {
            "recharge_enable": True,
            # 25s matches the DJI Dock 2 autonomous battery-swap cycle
            # (same value this codebase's now-removed fleet-swap model used).
            "recharge_s": 25.0,
            "max_sorties": 3,
        },
        "victims": {
            # Must exceed episode_steps=720: window_end = window_start(0-60s)
            # + survival_s, so survival_min_s=820 guarantees window_end > 720
            # regardless of window_start/survival_s draw -- same reasoning as
            # the original 180-step calibration (a lower value risks an
            # unwinnable-by-construction subset of episodes where the window
            # closes before a sortie can realistically reach the victim),
            # rescaled for the new 3-sortie episode length. survival_max_s
            # keeps the same ~1.4x ratio to survival_min_s the original
            # 200/300 pair used.
            "survival_min_s": 820.0,
            "survival_max_s": 1150.0,
            "time_of_day_mode": "random",
        },
        "detection": {
            "sensing_radius_m": 12.0,
            "coverage_radius_m": 6.0,
            # LKP prior spread: Koester-style find-distance prior rescaled
            # from the 750 m wilderness value to a yard-appropriate radius.
            "lkp_sigma_m": 15.0,
            # This is the one experiment with a real Gazebo world/vehicle
            # carrying an actual thermal camera sensor (see
            # gazebo/models/sar_x500_1500g_base/model.sdf) -- the only
            # config where real-time YOLOv9t detection (detector/realtime.py)
            # has anything to subscribe to. Purely observational: logged to
            # real_detections.csv, never folds into obs/reward (see
            # PX4GazeboDetectionEnv.step()).
            "realtime_enabled": True,
        },
        "lte": lte_overrides,
        # Fractions >1 deliberately place towers hundreds of metres OUTSIDE
        # the 100 m yard (world_km=0.1 -> *1000 = 100 m per unit fraction) --
        # a realistic suburban macrocell standoff, not literally-in-the-yard
        # towers the default 0.25/0.75 wilderness fractions would imply here.
        "lte_towers": [[5.0, 0.5], [-4.0, 0.5]],
        "reward": {
            # near_threshold_bonus_coef: REVERTED to 0.0 (the mechanism's own
            # default) 2026-07-06 after a seed-44 validation run. The 10.0
            # value tried the same day was meant to reward sticking with a
            # near-confirmed victim cell rather than moving on (see the
            # coefficient's __init__ comment in AnalyticalDetectionEnv for
            # the mechanic) -- but seed-44 stagnated at best_combined=0.386
            # for 17M+ steps (43% of the training budget) and never once
            # reached the mixed_severe curriculum stage, versus seed-42/43
            # (same experiment, coef=0.0) both reaching mixed_severe early
            # and posting best_combined>=0.53. Consistent with the
            # coefficient causing the policy to loiter near suspected-but-
            # unconfirmed cells (more common, and lasting longer, whenever
            # tp_eff is reduced -- i.e. more often under mixed-severity
            # curriculum stages than pure "ideal") instead of sweeping
            # broadly, suppressing the exploration/coverage signal the
            # curriculum's advance threshold depends on. Not disproven with
            # a controlled ablation (n=1 vs n=2), but the evidence was
            # strong enough not to carry a live, unvalidated regression into
            # the next run. The mechanism itself (near_threshold_bonus_coef,
            # env/analytical_env.py) stays implemented and tested in
            # isolation (tests/test_analytical_env.py::TestNearThresholdBonus)
            # in case a smaller value or a different shaping approach is
            # worth trying later -- just not enabled here for now.
            "near_threshold_bonus_coef": 0.0,
        },
    })
    return cfg


# Registered under a stable name so the existing CLI entrypoint
# (`--experiment px4_single_drone --sim-backend px4_gazebo --curriculum`)
# can reach it without a separate code path for curriculum-driven runs.
SAR_EXPERIMENTS["px4_single_drone"] = single_drone_px4_experiment("ideal")
