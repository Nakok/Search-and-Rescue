"""Experiment definitions: paper 2's world (``BASE_EXPERIMENT``) and paper 3's cells (``paper3_experiment``, registered in ``SAR_EXPERIMENTS``).

Ten training cells, ``p3_<tier>_d<n>``: the five link tiers of paper 2 (ideal / mild / medium / harsh / extreme) for N = 3 and 6 drones. The protocol
arms (paper 1's four, with and without FEC) are evaluation settings of a trained cell, not cells of their own (ppo/study.py). The optimiser, cluster and
checkpoint cadence come from config/paper3.toml (settings/).
"""
from __future__ import annotations

import math

from typing import Any, Dict, List, Optional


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


# ── Paper 2's analytic link tiers ───────────────────────────────────────────
# Paper 3 does NOT use them: its link is ns-3 LENA (env/lte_link.py, config "link"). The analytic block stays at the ideal values so the old
# eta path (env/analytical_env.py _sample_lte_metrics_batch) is neutral; tests/test_lte_eta_formula.py still checks paper 2's formula.
LTE_SEVERITY_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "ideal": {"loss_rate": 0.0, "latency_ms": 0.0, "bandwidth_mbps": 100.0, "path_loss_exp": 2.0, "rural_shadowing_db": 0.0},
    "lte_mild": {"loss_rate": 0.03, "latency_ms": 40.0, "bandwidth_mbps": 15.0, "path_loss_exp": 2.4, "rural_shadowing_db": 3.0},
    "lte_medium": {"loss_rate": 0.07, "latency_ms": 90.0, "bandwidth_mbps": 10.0, "path_loss_exp": 2.9, "rural_shadowing_db": 5.0},
    "lte_harsh": {"loss_rate": 0.15, "latency_ms": 150.0, "bandwidth_mbps": 5.0, "path_loss_exp": 3.4, "rural_shadowing_db": 8.0},
    "lte_extreme": {"loss_rate": 0.25, "latency_ms": 220.0, "bandwidth_mbps": 3.0, "path_loss_exp": 4.0, "rural_shadowing_db": 12.0},
}
LTE_SEVERITY_NAMES: List[str] = list(LTE_SEVERITY_OVERRIDES)[1:]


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


from settings import central as _central  # noqa: E402

# The link tiers and protocol arms (env/lte_link.py runs them). PAPER2_TIERS is paper 2's published tier table (Thesis/wimob2026.tex, Table "LTE channel
# tiers"): its configured loss, RTT and bandwidth go onto ns-3's controller link as written; its SINR is the target ns-3's excess loss is calibrated to
# (simulation/ns3/bank.py calibrate).
TIERS = ("ideal", "lte_mild", "lte_medium", "lte_harsh", "lte_extreme")
DEGRADED = TIERS[1:]
PAPER2_TIERS: Dict[str, Dict[str, float]] = {
    "lte_mild": {"loss": 0.03, "rtt_ms": 64.0, "bw_mbps": 15.0, "sinr_db": 23.0},
    "lte_medium": {"loss": 0.07, "rtt_ms": 94.0, "bw_mbps": 10.0, "sinr_db": 14.7},
    "lte_harsh": {"loss": 0.15, "rtt_ms": 134.0, "bw_mbps": 5.0, "sinr_db": 7.1},
    "lte_extreme": {"loss": 0.25, "rtt_ms": 184.0, "bw_mbps": 3.0, "sinr_db": -6.6},
}
PROTOCOLS = ("none", "observation", "action", "both")      # paper 1 (MobilityIoT 2026): which path is ACKed and retransmitted once
ARMS = PROTOCOLS + tuple("fec_" + p for p in PROTOCOLS)    # with "fec_": one redundant copy of every message

_C = _central()

# ── Paper 3's experiment (docs/paper3.md) ────────────────────────────────────────────────────────────────────────────────────────────────────────
# Paper 2's world (BASE_EXPERIMENT, checked key by key against PPO_3_LTE/PPO/sar/experiments.py): 5 x 5 km, 200 m cells, 625 waypoints per drone, 15 m/s at
# 40 / 80 / 120 m, a 500 m optical sensor, ONE stationary victim, 60-minute missions, N = 3 or 6 drones from one pad at the centre with a 25 s dock swap.
# Its link is ns-3 LENA built to paper 2's own specification (simulation/ns3/p2_lte.cc) in one of its five tiers, carrying each drone's report and command
# as packets under one of paper 1's protocol arms (env/lte_link.py). Airframe limits are PX4 v1.14's multicopter defaults (MPC_ACC_HOR 3 m/s^2,
# MPC_Z_VEL_MAX_UP 3 m/s, MPC_Z_VEL_MAX_DN 1.5 m/s) and the position law is the Godot airframe's (paper 2's KinematicQuadrotor approach law, Kp 0.7):
# the Godot 4 airframe that flies the evaluations has the same (simulation/godot), so training and evaluation differ only in integration step.
SURVEY_ALT_M = 120.0              # the one altitude every drone flies at (paper3_experiment)
LKP_OFFSET_M = 750.0              # how far the belief prior's centre is from the victim (see paper3_experiment)
KINEMATICS = {"position_law": "approach", "pid_accel_limit_mps2": 3.0, "climb_mps": 3.0, "descent_mps": 1.5}
SAR_EXPERIMENTS: Dict[str, Dict[str, Any]] = {}
CELLS: "tuple[str, ...]" = ()          # the ten training cells, in order (fleet size, then tier)


def cell_name(n_drones: int, tier: str) -> str:
    return f"p3_{tier}_d{n_drones}"


def parse_cell(name: str) -> "tuple[int, str]":
    """(drones, tier) of a training cell's name, p3_<tier>_d<n>."""
    if not name.startswith("p3_") or "_d" not in name:
        raise ValueError(f"not a paper-3 cell: {name!r}")
    tier, _, n = name[3:].rpartition("_d")
    if tier not in TIERS or n not in ("3", "6"):
        raise ValueError(f"not a paper-3 cell: {name!r} (tiers {TIERS}, drones 3 or 6)")
    return int(n), tier


def with_link_split(cfg: Dict[str, Any], split: str) -> Dict[str, Any]:
    """``cfg`` drawing its ns-3 bank from the runs of ``split``: "train" (training and its in-training evaluations; "val" is the same runs: checkpoint
    selection happens during training) or "test" (the held-out runs: the study). A cell without a bank link is returned unchanged."""
    lk = cfg.get("link")
    if not lk or lk.get("tier", "ideal") == "ideal":
        return cfg
    return {**cfg, "link": {**lk, "split": "test" if split == "test" else "train"}}


def paper3_experiment(n_drones: int, tier: str = "ideal", arm: str = "none", link_source: str = "bank", split: str = "train") -> Dict[str, Any]:
    """One cell: ``n_drones`` (3 or 6) over link ``tier`` with protocol ``arm`` (none / observation / action / both, optionally fec_-prefixed).

    Training uses ``arm = "none"`` (paper 2 had no application protocol); the evaluation applies every arm to the same trained policy. ``link_source``
    "bank" = the ns-3 packet bank, "live" = ns-3 in lockstep (the bank's check); ``split`` = which ns-3 runs the bank draws ("train" for training,
    "test" = the held-out quarter of the runs, for the study). Deviations from paper 2, each for a measured reason (docs/paper3.md):
    the information-gain reward is zeroed in every tier (paper 2 zeroed it for harsh / extreme only: with it a random policy out-earns a full sweep),
    the decision mask trains only on the steps a waypoint takes effect, the link is packets rather than an eta factor on the detection probability,
    and the airframe has finite acceleration and climb rates."""
    if n_drones not in (3, 6):
        raise ValueError(f"paper 2's fleets are 3 or 6 drones, not {n_drones}")
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}; one of {TIERS}")
    if arm not in ARMS:
        raise ValueError(f"unknown protocol arm {arm!r}; one of {ARMS}")
    world_m = float(BASE_EXPERIMENT["world_km"]) * 1000.0
    return deep_merge(BASE_EXPERIMENT, {
        "n_drones": int(n_drones),
        # One survey altitude, 120 m: the legal maximum in most places, paper 2's "most efficient altitude" (the sensor and the 500 m sensing radius are best there), and where the
        # lawnmower flies. Paper 2 also lets the policy pick 40 / 80 / 120 m, but coverage does not depend on altitude and discovery events are rare, so the altitude head gets
        # almost no signal: the trained policy flew at 40 m half the time and lost 15 points of discovery (0.85 against 1.00, time to find 755 s against 199 s with the same
        # waypoints pinned at 120 m). A survey flies at one altitude.
        "n_alt_levels": 1, "alt_levels_m": [SURVEY_ALT_M],
        "lte": dict(LTE_SEVERITY_OVERRIDES["ideal"]),
        "link": {"tier": tier, "arm": arm, "source": link_source, "split": split},
        # The belief prior is paper 2's Gaussian around the last known position (sigma 750 m, peak 0.10), and the victim is NOT at its centre: sigma is the median distance
        # between a last known position and where subjects are found (Koester 2008, ISRID), so the victim lies LKP_OFFSET_M from it in a random direction each episode.
        # A prior centred exactly on the victim (the code's default, 0) makes the search a walk to the belief peak: no real last known position is that good.
        "detection": {"sensor_mode": "optical", "lkp_offset_m": LKP_OFFSET_M},
        "victims": {"mobility": {
            "enabled": True,              # stationary victim; the flag keeps the belief diffusing as in paper 2's matrix
            "behavior_probs": {"stationary": 1.0, "linear_feature": 0.0, "straight_line": 0.0, "wander": 0.0, "climbing": 0.0, "retrace": 0.0},
            "time_of_day_mode": "fixed", "time_of_day_fixed": 0.5,
        }},
        "battery": {"home_x_m": world_m / 2.0, "home_y_m": world_m / 2.0},
        "fleet": {
            "swap_stations": int(n_drones), "swap_s": 25.0, "launch_stagger_s": 0.0, "takeoff_s": 0.0, "landing_s": 0.0,
            "pad_spacing_m": 15.0, "voluntary_swap": False, "stagger_battery": True,
            "separation_penalty": 0.0, "model_guard_holds": False, "hard_separation_m": 0.0,
            **KINEMATICS,
        },
        "reward": {"dispersion_coef": 0.08, "info_gain_coef": 0.0},
        "training": deep_merge(BASE_EXPERIMENT["training"], _C.training_block()),
    })


for _n in (3, 6):
    for _t in TIERS:
        SAR_EXPERIMENTS[cell_name(_n, _t)] = paper3_experiment(_n, _t)
CELLS = tuple(cell_name(n, t) for n in (3, 6) for t in TIERS)

# ---------------------------------------------------------------------------------------------------------------- v7 (docs/paper3_v7_plan.md)
V7_ARMS = ARMS + ("adaptive",)       # paper 1's arms for the frames and the commands, + the transport a fielded system ships (training, D5)
V7_MISSION_S = 4800                  # 80 min (user, 2026-11-27; was 1 h): with the realistic X500 cycle six drones need ~80 min to image ~90 % of the 3 km area
V7_SWATH_HALF_M = 23.0               # the lawnmower's track spacing / 2: a 57.6 m swath (8 mm lens at 120 m) with 20 % sidelap
V7_RADIO_WORLD_M = 5000.0            # the ns-3 world (paper 2's two eNBs + 10 neighbour sites, the calibrated tiers)
# The planner's search area around the LKP (side, km) and the action (= belief) cell, the block one assignment surveys (2026-11-27, measured
# with the realistic fleet -- full packs, 60 s takeoff, 90 s landing, 75 s swaps, 15 min packs, 12 m/s -- 32 one-hour missions per setting,
# belief-greedy controller, JUSTIFY.md): 3 km is the prior's +-2 sigma (91 % of the probability; kept by the user); 500 m blocks (11 tracks,
# ~10 min) fit about one sortie and gave the best discovery / time to find (N = 6: 0.69 / 0.88 / 1417 s; 375 m 0.63 / 0.72 / 1808 s; 600 m
# 0.70 / 0.66 / 1982 s -- 600 m blocks, ~14 min, were cut short by most battery returns); 200 m cells cost ~120 s for 77 s of track (turns).
V7_SEARCH_KM = 3.0
V7_CELL_M = 500
assert abs(V7_SEARCH_KM * 1000.0 / V7_CELL_M - round(V7_SEARCH_KM * 1000.0 / V7_CELL_M)) < 1e-9, "the search area must be whole action cells"
V7_SPEED_MPS = 12.0                  # survey speed (PX4's default MPC_XY_VEL_MAX); see v7_experiment
V7_SWATH_M = 1280 * 120.0 / (8.0e-3 / 3.0e-6)      # 57.6 m: the 8 mm lens' footprint across the track at 120 m
V7_SIDELAP = 0.2
# The MAVLink mission one block's sweep uploads: 2 waypoints per track (env/v7_sensing.V7Sensing.sweep). ns-3 measures uploads of exactly this
# size (simulation/ns3/v7_bank.py --mission-items, the live link): 2026-11-27 the banks still measured 10 (the old 200 m sweep).
V7_MISSION_ITEMS = 2 * int(math.ceil(V7_CELL_M / (V7_SWATH_M * (1.0 - V7_SIDELAP)) - 1e-9))
V7_LKP_SIGMA_M = 750.0               # the prior's (and the person's) spread around the LKP, per axis (paper 2's prior)


def v7_cell_name(n_drones: int, tier: str) -> str:
    return f"v7_{tier}_d{n_drones}"


def v7_experiment(n_drones: int, tier: str = "ideal", arm: str = "adaptive", link_source: str = "bank", split: str = "train") -> Dict[str, Any]:
    """One v7 cell: paper 3's world and fleet (paper3_experiment) with the realistic network and camera (env/v7_link.py, env/v7_sensing.py):
    camera frames over LTE with the arm's transport, evidence applied on delivery, the policy assigning 200 m cells to search (each cell's sweep is
    uploaded by the MAVLink mission protocol and flown onboard), PX4's datalink-loss failsafe, a one-hour mission."""
    if arm not in V7_ARMS:
        raise ValueError(f"unknown v7 arm {arm!r}; one of {V7_ARMS}")
    base = paper3_experiment(n_drones, tier)
    return deep_merge(base, {
        "link": {"model": "v7", "tier": tier, "arm": arm, "source": link_source, "split": split, "radio_world_m": V7_RADIO_WORLD_M},
        "episode_steps": V7_MISSION_S,
        # arrival within 10 m ends a sweep leg; a drone mid-sweep is never re-tasked (env/v7_sensing.choosing), and the hold (900 s) is longer
        # than any transit in the 3 km area (4.2 km / 15 m/s = 283 s)
        "controller": {"arrival_radius_m": 10.0, "action_hold_steps": 900},
        "camera": {"f_px": 8.0e-3 / 3.0e-6, "img_w": 1280, "img_h": 720, "person_m": 0.5, "sidelap": V7_SIDELAP, "detect_s": 0.13},
        # THE SEARCH AREA (2026-11-27). A real mission does not search a whole 5 x 5 km map with a 58 m swath (six drones image ~12 km2 an
        # hour: the lawnmower covered 0.48 of 25 km2); the planner draws a search area around the last known position sized to the resources
        # and launches from there. The environment's world is that area (V7_SEARCH_KM, 200 m action cells), the base at its centre (the LKP),
        # and each episode places it somewhere in the 5 km radio world (env/v7_sensing.py), so the calibrated network is unchanged.
        "world_km": V7_SEARCH_KM, "cell_m": V7_CELL_M, "action_grid_n": int(round(V7_SEARCH_KM * 1000.0 / V7_CELL_M)),
        "battery": {"home_x_m": V7_SEARCH_KM * 500.0, "home_y_m": V7_SEARCH_KM * 500.0,
                    # THE AIRFRAME (2026-11-27, JUSTIFY.md): a Holybro X500 V2 is rated ~18 min of hover on a 4S 5000 mAh pack with NO payload;
                    # with the camera, Pi, modem and mount (~300 g) ~15 min. Drain per second at full survey speed = 1/900 (15 min to empty), hover
                    # ~1/1000 (16.7 min): a quadrotor at 10-12 m/s needs about its hover power. (Paper 2/3: 20.8 min, hover 40 % cheaper than cruise.)
                    "drain_per_step": 0.001, "drain_speed_coef": 0.000111},
        # Survey speed 12 m/s: PX4's default horizontal limit (MPC_XY_VEL_MAX); paper 2 flew 15 m/s. At 1 frame/s a ground point is in ~2.7 frames.
        "speed_mps": V7_SPEED_MPS,
        # The person is drawn from the prior's own Gaussian around the LKP (sigma 750 m per axis), truncated to the area; the prior is centred
        # on the LKP. (Paper 3 up to here: anywhere in the map, the prior's centre exactly 750 m away.) A stationary person: no belief smoothing
        # (it re-spread searched-out probability, which the search reward below would pay for twice).
        # The incident's probability map (2026-11-27): the person walked 400-900 m from the LKP in a direction drawn per incident (a trail, a
        # drainage, a phone ping), and the planner's prior is centred there; the search area stays centred on the LKP (where the team is). With
        # the prior always on the LKP every mission had the same map: CPPO learned one fixed plan and the lawnmower's centre-out bands already
        # were one (paired, 96 missions, N = 3: discovery -0.06 [-0.18, +0.06]) -- nothing for a belief-guided search to use.
        "victims": {"placement": "lkp_gaussian", "margin_m": 25.0, "dies_at_window_end": False, "travel_m": [400.0, 900.0]},
        "detection": {"coverage_radius_m": V7_SWATH_HALF_M, "lkp_offset_m": 0.0, "lkp_sigma_m": V7_LKP_SIGMA_M, "belief_diffuse_sigma": 0.0,
                      "belief_floor": 0.001},
        # THE REWARD, dense and aligned with the mission (2026-11-27): the first v7 training never learned (entropy at ln 625 for 3 M steps,
        # explained variance ~0) because its terms were tuned for 20-minute missions with a 300 m sensor: a 500 x coverage lump at the end of the
        # hour (beyond the 333 s horizon), a -200 when the person's survival window closed (most hours, at a random time), 3 per 200 m cell
        # half imaged and paper 2's dispersion bonus (larger than the search terms). Now: 500 x the area newly imaged (the same total as the
        # terminal bonus, paid as it is earned), 200 x the prior probability searched out (search theory's probability of success), the
        # find (200 x the survival weight, unchanged).
        # Potential-based shaping (Ng et al. 1999, env/v7_sensing.potential): a cell's expected search reward is credited when a drone commits to
        # it and drawn down as it is earned; the optimal policy is unchanged. Without it the second v7 probe's policy stayed ~uniform: a choice's
        # payoff arrives over the next ~10 min, the advantage (lambda 0.95) sees ~20 s of transit, which looks the same for every cell.
        "reward": {"coverage_dense_coef": 500.0, "pos_coef": 200.0, "coverage_terminal_coef": 0.0, "exploration_coef": 0.0, "lost_penalty": 0.0,
                   "terminal_mse_coef": 0.0, "dispersion_coef": 0.0, "potential_shaping": True},
        # Drones launch 10 s apart (each from its own pad), as a crew launches a fleet; with simultaneous launches every drone asked for its first
        # cell in the same second and an argmax readout sent them all to the same one.
        # THE SORTIE CYCLE (2026-11-27): every drone launches on a FULL pack, 10 s apart (paper 2's stagger_battery started drones 2..N on 84..18 %
        # charge, which no crew does); launch -> survey height 60 s (PX4 takeoff + climb to 120 m at ~2-3 m/s); landing 90 s (RTL descent at ~1.5 m/s,
        # 0.7 m/s near the ground; it also enlarges the return reserve, which is dynamic: 1.3 x time home + 5 s + landing, as PX4's remaining-flight-time
        # failsafe); a crew pack swap 75 s (land, disarm, swap, arm); spare packs unlimited (a field charging station: ~4-5 packs per drone-hour).
        "fleet": {"launch_stagger_s": 10.0, "stagger_battery": False, "takeoff_s": 60.0, "landing_s": 90.0, "swap_s": 75.0},
        # The cell network at 3x the body's learning rate and a 0.01 entropy bonus (2026-11-27). Paper 3's 10x (cell_lr_mult) made up for a
        # policy gradient diluted by the non-deciding samples; with the loss over the deciding samples only, and the KL guard not yet per
        # decision, one update made the policy deterministic (third probe); at 1x it learned slowly (fifth probe: below belief-greedy at 640k).
        # desync_first_episode: each training env's first mission ends at a random step (ppo/ray_env_pool.py), so the pool's missions do not
        # ask for cells in lockstep bursts (with ~12-minute sweeps most rollouts otherwise held no decision).
        "training": {"cell_lr_mult": 3.0, "entropy_coef": 0.01, "entropy_coef_final": 0.01, "desync_first_episode": True},
    })


for _n in (3, 6):
    for _t in TIERS:
        SAR_EXPERIMENTS[v7_cell_name(_n, _t)] = v7_experiment(_n, _t)
V7_CELLS = tuple(v7_cell_name(n, t) for n in (3, 6) for t in TIERS)
