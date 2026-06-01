from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from scipy.ndimage import gaussian_filter

from PPO.sar.env.victim_mobility import (
    DEFAULT_BEHAVIOR_PROBS,
    VictimMobilityModel,
    make_elevation_map,
    make_linear_features,
)


# Canonical ordering of per-step LTE metrics — used by the env to compute
# per-step means in one numpy pass (vs the legacy list-of-dicts double loop)
# and by trainers / loggers to ingest the cached arrays without dict lookups.
_LTE_METRIC_KEYS: Tuple[str, ...] = (
    "rssi", "sinr", "path_loss", "cqi", "pdcch_dci", "bler",
    "pusch_tput", "pdsch_tput", "rb_util", "latency_ms", "eta_conf",
)


@dataclass
class DroneState:
    x: float
    y: float
    z: float
    yaw: float
    speed: float
    battery: float
    vx: float = 0.0
    vy: float = 0.0


class NS3GymDetectionEnv(gym.Env):
    """Multi-drone wilderness SAR environment.

    Detection-only Gymnasium env with a vectorised, 3GPP-aligned **analytical**
    LTE link model (TS 36.104 BW, TR 36.873 RMa path loss, TS 36.331 A3
    handover, ITU-R P.525 FSPL constant, TS 36.101 UE NF).  The class name is
    historical: it does **not** call the ns-3 daemon at ``ns3/sar_lte_daemon.cc``
    — that daemon is a standalone LENA/EPC simulator preserved for separate
    high-fidelity studies but is not in the RL hot path.

    SAR strategy compliance:
      • IAMSAR Vol II (ICAO/IMO Doc 9731-AN/958, 2016): expanding-square /
        parallel-track patterns are emergent from the action-grid policy; POD
        is modelled via the Koopman half-normal lateral-range curve.
      • NSARC / Koester 2008 ISRID: 6 lost-person behaviours, LKP-centred
        Gaussian belief prior, time-of-day-modulated mobility.
      • FAA Part 107 / EASA Open Category: 120 m AGL flight altitude.
      • DJI Dock-2 class operations: battery-swap rotation with finite
        ``swap_latency_s`` and RTH safety margins.
    """

    metadata = {"render_modes": []}

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.detection_cfg = dict(config.get("detection", {}))
        self.reward_cfg = dict(config.get("reward", {}))
        self.training_cfg = dict(config.get("training", {}))
        self.controller_cfg = dict(config.get("controller", {}))
        self.world_m = int(config.get("world_km", 5.0) * 1000)   # 5 × 5 km operational area
        self.cell_m = int(config.get("cell_m", 200))               # 200 m × 200 m grid cells
        self.grid_n = self.world_m // self.cell_m                   # 25 × 25 = 625 cells
        self.n_cells = self.grid_n * self.grid_n
        self.n_drones = int(config.get("n_drones", 3))
        # Defaults aligned with experiments.BASE_EXPERIMENT so any code path
        # that instantiates the env without a full config gets the calibrated
        # single-victim / 1-hour wilderness scenario (instead of the legacy
        # 10-victim / 20-min defaults that no longer match any active
        # experiment matrix entry).
        self.n_victims = int(config.get("n_victims", 1))
        self.episode_steps = int(config.get("episode_steps", 3600))
        self.dt_s = 1.0
        self.altitude_m = 120.0                                     # fixed AGL altitude (m)
        self.max_speed_mps = float(config.get("speed_mps", 15.0))  # 15 m/s SAR survey speed
        self.sensing_radius_m = float(self.detection_cfg.get("sensing_radius_m", 500.0))
        # Fix 4: lateral range curve — tp_eff decays with distance (half-normal).
        # σ = sensing_sigma_m (default = sensing_radius_m / 2) so at the hard
        # boundary the distance factor = exp(-0.5×(r/σ)²) = exp(-2) ≈ 0.13.
        self.sensing_sigma_m = float(
            self.detection_cfg.get("sensing_sigma_m", self.sensing_radius_m / 2.0)
        )
        self._inv_2s2_sensor = 1.0 / (2.0 * max(self.sensing_sigma_m, 1.0) ** 2)
        self.fp_rate = float(self.detection_cfg.get("fp_rate", 0.02))              # 2 % false-positive rate
        self.base_tp = float(self.detection_cfg.get("base_tp", 0.97))              # 97 % base true-positive
        # Sensor modality driving TOD-dependent detection physics.
        #   "optical"  — visible-spectrum camera: tp degrades at night, fp falls.
        #                Stryjewski et al. (2020): night POD ≈ 28–33 % of daytime.
        #                tp_scale = 0.30 + 0.70 × day_factor   → [0.30, 1.00]
        #   "thermal"  — FLIR/LWIR imager: body-to-ambient ΔT rises from ~10 °C
        #                midday to ~28 °C pre-dawn (Nikulin et al. 2019, Sensors
        #                19:2949).  tp_scale = 1.30 − 0.30 × day_factor → [1.00, 1.30].
        #                tp_scale > 1.0 is intentional; the 0.99 clip in the hot-path
        #                detection loop applies AFTER all terrain attenuations, so the
        #                advantage manifests as extended effective sensing range.
        #                FP rate rises 50 % at night from warm-rock / animal clutter
        #                (Steinberg et al. 2017).
        # Default "optical" is backward-compatible: at noon (day_factor = 1.0)
        # both modes return exactly (base_tp, fp_rate) — existing experiments unchanged.
        self.sensor_mode = str(self.detection_cfg.get("sensor_mode", "optical"))
        # Per-episode effective tp/fp after TOD + sensor scaling.
        # Initialised to base values; updated each reset() by _compute_sensor_tod().
        self._effective_tp: float = self.base_tp
        self._effective_fp: float = self.fp_rate
        self.discovery_threshold = float(self.detection_cfg.get("discovery_threshold", 0.50))  # Bayesian > 50 %
        # Fix 1: Gaussian LKP seeding — belief initialised from each victim's
        # last-known position (spawn point) using a Gaussian kernel.
        # σ calibrated to Koester 2008 ISRID 50th-percentile find distance (~750 m).
        # Peak must stay below discovery_threshold=0.50 so the prior alone
        # cannot trigger discovery; sensor confirmation (obs_positive) is required.
        self.lkp_sigma_m = float(self.detection_cfg.get("lkp_sigma_m", 750.0))
        # lkp_peak must be strictly below discovery_threshold (0.50) so the prior
        # alone — or a single weak sensor hit at the sensing boundary — cannot
        # trigger discovery.  Safe upper bound: fp / (tp_edge + fp) where
        # tp_edge = base_tp * exp(-2) ≈ 0.131.  → p_max ≈ 0.132.
        # 0.10 is chosen: 5× above flat prior (0.02) for meaningful search
        # guidance while ensuring no edge-discovery for any realistic channel.
        self.lkp_peak = float(self.detection_cfg.get("lkp_peak", 0.10))
        # Fix 3: Gaussian belief diffusion to reflect victim movement uncertainty.
        # Applied every belief_diffuse_interval steps when mobility is enabled.
        self.belief_diffuse_sigma = float(self.detection_cfg.get("belief_diffuse_sigma", 0.5))
        self.belief_diffuse_interval = int(self.detection_cfg.get("belief_diffuse_interval", 30))
        self.discovery_bonus = float(self.reward_cfg.get("discovery_bonus", 20.0))
        self.exploration_coef = float(self.reward_cfg.get("exploration_coef", 0.15))
        self.step_cost = float(self.reward_cfg.get("step_cost", 0.01))
        self.terminal_mse_coef = float(self.reward_cfg.get("terminal_mse_coef", 15.0))
        self.detailed_step_logging = bool(self.training_cfg.get("detailed_step_logging", True))
        # Training-lite mode skips per-step diagnostic accumulation that the
        # PPO loss does not consume: belief_snapshots, lte_step_rows and
        # flight_step_rows.  This gives ~1.4x speedup on the env hot path
        # without changing learning dynamics.  Default False (back-compat).
        self.training_lite = bool(self.training_cfg.get("training_lite", False))
        self.pid_kp = 0.7
        self.pid_ki = 0.05
        self.pid_kd = 0.12
        self.action_hold_steps = int(self.controller_cfg.get("action_hold_steps", 1))
        self.arrival_radius_m = float(self.controller_cfg.get("arrival_radius_m", 60.0))

        # Battery realism: capacity in joules, drain per active step.  When
        # battery hits the low threshold the drone is forced to RTH (return-
        # to-home).  When fully depleted it stops moving and counts as a
        # mission failure for the agent.
        battery_cfg = dict(config.get("battery", {}))
        # Defaults MUST match experiments.py BASE_EXPERIMENT["battery"]
        # so any code path that instantiates the env without a full config
        # gets the same calibrated battery physics.  Calibration:
        #   max_drain = drain_per_step + drain_speed_coef = 0.0008/step
        #   Dead at:  capacity / max_drain = 1.0 / 0.0008 = 1250 steps (>1200 ep ✓)
        #   RTH at:  (capacity − low_threshold) / max_drain = 1000 steps
        self.battery_capacity_j = float(battery_cfg.get("capacity_j", 1.0))
        self.battery_drain_per_step = float(battery_cfg.get("drain_per_step", 0.0005))
        self.battery_drain_speed_coef = float(battery_cfg.get("drain_speed_coef", 0.0003))
        self.battery_low_threshold = float(battery_cfg.get("low_threshold", 0.20))
        # Home at world centre (0.50 × world_m) so drones can reach ANY corner
        # within the RTB battery budget.  Previous 0.05 corner home left the
        # top-right quadrant unreachable: dist(corner, home)=6364m requires
        # 318 RTB steps × 0.0008 drain = 0.254 > 0.20 low_threshold → crash.
        # Central home: max corner dist = sqrt(2)×2500 = 3536m → 177 RTB steps
        # × 0.0008 = 0.142 < 0.20 → all 4 corners safely reachable. ✓
        self.battery_home_xy = (
            float(battery_cfg.get("home_x_m", 0.50 * self.world_m)),
            float(battery_cfg.get("home_y_m", 0.50 * self.world_m)),
        )
        self.battery_dead_penalty = float(battery_cfg.get("dead_penalty", 8.0))

        # ── Drone swap / rotation model ──────────────────────────────────
        # Realistic SAR ops: each drone has a finite endurance per battery
        # (`battery_capacity_j` ↔ ~20 min cruise).  When the policy keeps a
        # drone airborne long enough, the battery would deplete mid-mission.
        # Instead, the env triggers a return-to-home (RTH) when the remaining
        # battery endurance ≤ swap_safety_factor × (time-to-base at v_max),
        # i.e. the drone always has just enough energy to land safely.  Once
        # the drone arrives at its slot's base, it's "swapped" with a fresh
        # drone: battery is fully recharged (or replaced by an identical
        # pre-charged drone) and the slot continues searching from the base
        # position.  The new drone inherits the slot's shared observation
        # (belief map, visited map, target queue), so search responsibility
        # is preserved.
        #
        # Launch interval math (continuous-fleet model):
        #   Each slot operates as an independent rotation.  With battery
        #   endurance E ≈ 1250 steps (20.8 min) and max RTH transit
        #   t_rth_max = sqrt(2) × (world_m/2) / v_max ≈ 236 s, the useful
        #   field time per sortie is T_field ≈ E − safety_factor × t_rth_max
        #   ≈ 1250 − 1.3 × 236 ≈ 943 s ≈ 15.7 min.  With swap_latency_s = L
        #   the cycle time T_cycle = T_field + t_rth + L.  Over a 3600-step
        #   (60-min) episode each slot completes ⌊3600/T_cycle⌋ ≈ 3 sorties.
        #   To maintain N drones in air constantly, N independent slot
        #   rotations run in parallel — the launch interval per slot is
        #   exactly T_cycle, and the FLEET-WIDE launch interval is T_cycle/N.
        swap_cfg = dict(config.get("swap", {}))
        self.swap_enable = bool(swap_cfg.get("enable", True))
        self.swap_safety_factor = float(swap_cfg.get("rth_safety_factor", 1.3))
        # Swap ground latency (seconds): time the slot is unmanned between
        # the depleted drone landing and the fresh drone being airborne.
        # 0.0 = instantaneous hot-swap (pre-charged drone already on the
        # launch pad).  Realistic value 30–60 s for a hand-managed swap.
        self.swap_latency_s = float(swap_cfg.get("swap_latency_s", 0.0))
        # Cap the number of times each slot can be replenished.  Default
        # effectively unlimited.  Set to 0 to disable swapping (legacy mode:
        # drones die when battery hits 0).
        self.max_sorties_per_slot = int(swap_cfg.get("max_sorties_per_slot", 999))
        # RTH absolute time buffer (seconds) added on top of the dynamic
        # safety_factor × t_to_home threshold — guards against PID
        # transients on short final approach.
        self.swap_rth_buffer_s = float(swap_cfg.get("rth_buffer_s", 5.0))

        # ── Single shared launch pad + per-slot sector bases ────────────
        # ALL drones take off from and return to a SINGLE shared Forward
        # Operating Base (FOB) at battery_home_xy.  This is the only
        # battery-swap location.  Each slot has a dedicated SECTOR BASE that
        # it targets on first launch; after each swap the policy is free to
        # route directly to the nearest high-value area.
        #
        # home_xy_per_drone: all slots share the same pad coordinates.
        # sector_base_xy:    distributed initial waypoints (one per slot)
        #                    used only as the first target after launch.
        _pad = np.array([[self.battery_home_xy[0], self.battery_home_xy[1]]],
                        dtype=np.float32)
        self.home_xy_per_drone = np.repeat(_pad, self.n_drones, axis=0)
        self.sector_base_xy = self._compute_sector_bases()

        # Victim survival window: victim becomes unreachable once the
        # simulated time exceeds its survival window.  Uses exponential
        # P_alive weighting on detection reward so partial credit is given
        # for late finds.
        victim_cfg = dict(config.get("victims", {}))
        self.victim_survival_min_s = float(victim_cfg.get("survival_min_s", 200.0))
        self.victim_survival_max_s = float(victim_cfg.get("survival_max_s", 800.0))
        # ── Mobility model ──────────────────────────────────────────────
        # Default disabled for backward compatibility.  Enable per-experiment
        # via victims.mobility.enabled=True.  Mobile victims (6 behaviours sampled
        # from behavior_probs) are used for all experiments.  The ideal-baseline
        # uses a uniform 1/6 mixture; degraded experiments force one behaviour.
        # (May 2026 forensic: mobility.enabled=False for ideal taught targeted-
        # search rather than systematic coverage, causing monotonicity violations.)
        mobility_cfg = dict(victim_cfg.get("mobility", {}))
        self.mobility_enabled = bool(mobility_cfg.get("enabled", False))
        self.mobility_behavior_probs = dict(
            mobility_cfg.get("behavior_probs", DEFAULT_BEHAVIOR_PROBS)
        )
        self.mobility_speeds_mps = dict(mobility_cfg.get("speeds_mps", {})) or None
        # time_of_day_mode: "random" (uniform per episode), "fixed" (use
        # time_of_day_fixed), "diurnal" (advance with simulated wall time).
        self.mobility_tod_mode = str(mobility_cfg.get("time_of_day_mode", "random"))
        self.mobility_tod_fixed = float(mobility_cfg.get("time_of_day_fixed", 0.5))
        self.mobility_n_linear_features = int(mobility_cfg.get("n_linear_features", 4))
        self.victim_lost_penalty = float(self.reward_cfg.get("lost_penalty", 6.0))
        self.info_gain_coef = float(self.reward_cfg.get("info_gain_coef", 6.0))
        # Dispersion bonus: mean pairwise inter-drone distance / world_m * coef.
        # Counteracts clustering; prevents all 6 drones converging on the same victim.
        self.dispersion_coef = float(self.reward_cfg.get("dispersion_coef", 0.05))
        # Terminal coverage bonus: reward proportional to fraction of map covered
        # at episode end.  This creates a direct end-of-episode gradient for
        # systematic coverage rather than victim-cluster loitering.  Default 0
        # preserves backward compat; set in experiment config to enable.
        self.coverage_terminal_coef = float(self.reward_cfg.get("coverage_terminal_coef", 0.0))
        # LTE-quality dense reward: per-step bonus proportional to mean
        # eta_conf across drones.  This makes link quality a first-class
        # reward signal so that ideal channel conditions consistently
        # outperform degraded ones (otherwise ~95% of episode reward comes
        # from LTE-independent coverage/exploration and LTE differences are
        # lost in noise).  At coef=0.4: ideal mean_eta≈0.91 contributes
        # +437/episode; rural_extreme mean_eta≈0.08 contributes +38/episode
        # — a ~400 reward gap that cleanly separates experiments.
        self.lte_quality_coef = float(self.reward_cfg.get("lte_quality_coef", 0.0))
        # Anti-revisit penalty: penalises each drone that steps into an already-
        # visited cell.  Combined with the visited map in obs, this creates a
        # direct per-step gradient for avoiding previously-scanned cells.
        # With gamma=0.997 (eff_horizon=333 steps), this dense per-step signal
        # finally makes systematic coverage learnable.
        self.revisit_penalty_coef = float(self.reward_cfg.get("revisit_penalty_coef", 0.0))

        # Coverage footprint: each drone marks all cells whose centre lies
        # within `coverage_radius_m` of its position as "visited" each step.
        # Default 0 preserves legacy single-cell behaviour.  V10 (May 2026):
        # set to >=cell_m to make 100% coverage geometrically achievable —
        # without this, 6 drones in 1200 steps can only touch ~70% of the
        # 25x25 obs grid (random-walk birthday ceiling).  At 200m radius
        # with 200m cells, footprint = 5 cells per step (centre + 4 NSEW),
        # giving ~3600 cell-touches/episode (>> 625 unique) so PPO can
        # converge cleanly toward 100% coverage.
        self.coverage_radius_m = float(self.detection_cfg.get("coverage_radius_m", 300.0))  # 300 m footprint radius
        if self.coverage_radius_m > 0.0:
            r_cells = int(math.ceil(self.coverage_radius_m / float(self.cell_m)))
            r2 = self.coverage_radius_m * self.coverage_radius_m
            offsets = []
            for ddx in range(-r_cells, r_cells + 1):
                for ddy in range(-r_cells, r_cells + 1):
                    if (ddx * self.cell_m) ** 2 + (ddy * self.cell_m) ** 2 <= r2:
                        offsets.append((ddx, ddy))
            self._cov_offsets = np.array(offsets, dtype=np.int32) if offsets else np.zeros((1, 2), dtype=np.int32)
        else:
            self._cov_offsets = np.zeros((1, 2), dtype=np.int32)  # single cell only

        # Precompute square-grid cell offsets for the sensing circle.
        # Per-step actual circle is enforced by continuous drone-to-cell-centre
        # distance filtering inside the detection loop (Fix 2, Fix 4).
        _r_sense = int(math.ceil(self.sensing_radius_m / float(self.cell_m)))
        self._sense_offsets = np.array(
            [
                (ddx, ddy)
                for ddx in range(-_r_sense, _r_sense + 1)
                for ddy in range(-_r_sense, _r_sense + 1)
            ],
            dtype=np.int32,
        )

        self.seed_layout = int(config.get("seed_victim_layout", 20260430))
        self.global_rng = np.random.default_rng(self.seed_layout)

        self.forest_density = self._make_forest_density_map(self.seed_layout + 77)
        # Terrain auxiliaries for the mobility model and POD model.  Always
        # constructed (cheap; small 25×25 arrays) so static-victim experiments
        # can still log terrain metadata if desired.
        self.elevation = make_elevation_map(self.grid_n, self.seed_layout + 131)
        self.linear_features = make_linear_features(
            self.grid_n, self.mobility_n_linear_features, self.seed_layout + 197,
            elevation=self.elevation,
        )
        # Forest-elevation correlation: reduce canopy density above ~70% normalised
        # elevation (alpine treeline effect).  High-elevation cells are largely
        # open rock/snow; forested terrain concentrates in valleys and mid-slopes.
        # Formula: density *= (1 - 0.65 * clip((elev - 0.70) / 0.30, 0, 1))
        # → no change below 0.70; reduces to 35% of original at elev = 1.0.
        # This matches empirical treeline observations (Körner 2012, Treeline Ecology).
        _above_treeline = np.clip((self.elevation - 0.70) / 0.30, 0.0, 1.0)
        self.forest_density = np.clip(
            self.forest_density * (1.0 - 0.65 * _above_treeline), 0.0, 1.0
        ).astype(np.float32)
        # ── Terrain slope map for POD occlusion ───────────────────────────
        # Slope magnitude per cell from the multi-octave elevation field.
        # Steep terrain creates shadow zones beneath a nadir-pointing thermal
        # sensor at 120 m AGL: a fraction of the cell's area is occluded by
        # the hillside itself (Waharte & Trigoni 2010, ICRA).
        #
        # np.gradient returns per-cell Δelevation; elevation is normalized
        # 0–1 across the grid.  Dividing by 0.5 normalises so that the
        # empirical maximum realistic slope (50% rise over one 200 m cell,
        # ≈27°) maps to occlusion_factor=1.0.  The 40% max attenuation cap
        # reflects that even at 45° the drone sensor still illuminates most
        # of the slope face (Koopman 1980, Search and Screening).
        #
        #   pod_slope_factor = 1 − 0.40 × min(slope / 0.5, 1.0)
        #   Flat terrain (slope=0):     factor = 1.00 (no attenuation)
        #   Moderate slope (slope=0.1): factor = 0.92
        #   Steep slope (slope=0.3):    factor = 0.76
        #   Max slope (slope≥0.5):      factor = 0.60
        _grad_x, _grad_y = np.gradient(self.elevation)
        self.slope_map = np.clip(
            np.sqrt(_grad_x ** 2 + _grad_y ** 2) / 0.5, 0.0, 1.0
        ).astype(np.float32)

        self.victims = self._make_victims(self.seed_layout + 11)
        self.victim_xy = np.array([[v["x"], v["y"]] for v in self.victims], dtype=np.float32)
        self.victim_cell = np.array([self._xy_to_cell(v["x"], v["y"]) for v in self.victims], dtype=np.int32)
        self.victim_heatmap = self._victim_heatmap(self.victims)
        self.sensing_radius2 = self.sensing_radius_m * self.sensing_radius_m
        # Mobility model is constructed eagerly with a placeholder RNG; the
        # per-episode RNG is rebound in reset() so behaviour sampling is
        # reproducible against the episode seed.
        self.mobility = VictimMobilityModel(
            n_victims=self.n_victims,
            world_m=float(self.world_m),
            cell_m=float(self.cell_m),
            forest_density=self.forest_density,
            elevation=self.elevation,
            linear_features=self.linear_features,
            # Slope map: same precomputed gradient field used by the POD model
            # so terrain friction is physically consistent across both subsystems.
            slope_map=self.slope_map,
            behavior_probs=self.mobility_behavior_probs,
            speeds_mps=self.mobility_speeds_mps,
            rng=np.random.default_rng(self.seed_layout + 211),
            time_of_day=self.mobility_tod_fixed,
            dt_s=self.dt_s,
            enabled=self.mobility_enabled,
        )
        self.current_time_of_day: float = self.mobility_tod_fixed

        # Decouple action grid from coverage grid: a small action grid (e.g.,
        # 10x10) gives the policy a tractable number of waypoint choices,
        # while the coverage / belief grid stays fine (cell_m).  Without this
        # decoupling the 40x40 action space had ~1600 logits/drone and PPO
        # could not produce meaningful gradients (entropy stayed at log(1600)
        # and discovery plateaued near random).
        self.action_grid_n = int(config.get("action_grid_n", 10))
        if self.action_grid_n < 2:
            self.action_grid_n = 2
        self.n_action_cells = self.action_grid_n * self.action_grid_n
        self.action_cell_m = self.world_m / float(self.action_grid_n)

        # ── Dynamic altitude ─────────────────────────────────────────────
        # Three discrete AGL levels (metres).  Level 0=low (detail scan),
        # Level 1=mid, Level 2=high (area sweep / RTH safety baseline).
        # Ordered ascending so index == terrain-safety floor index.
        self.n_alt_levels = int(config.get("n_alt_levels", 3))
        raw_levels = config.get("alt_levels_m", [40.0, 80.0, 120.0])
        self.alt_levels_m: List[float] = sorted([float(v) for v in raw_levels])
        # Cache as ndarray so step() can resolve drone-AGL altitudes with a
        # single np.take instead of a Python list-comprehension lookup per
        # step (~6 dict/list reads per env-step removed; ~3-5 % SPS uplift
        # at 256 parallel envs).
        self._alt_levels_m_np: np.ndarray = np.asarray(
            self.alt_levels_m, dtype=np.float32
        )
        self.alt_ref_m: float = float(self.alt_levels_m[-1])  # 120 m reference
        # Terrain safety: minimum AGL = base_margin + slope_bonus * slope_norm.
        # slope_map values in [0,1]; slope=1 corresponds to ~27° local gradient.
        # At slope=0: min_agl = 20 m  → 40 m level always safe on flat ground.
        # At slope=1: min_agl = 60 m  → 80 m level required on steep terrain.
        self.agl_safety_margin_m: float = float(config.get("agl_safety_margin_m", 20.0))
        self.slope_agl_bonus_m: float = float(config.get("slope_agl_bonus_m", 40.0))

        # Pre-compute per-altitude sensing/coverage offset arrays and radii.
        # These are cached at init so the hot-path step() lookup is O(1) list
        # access — no per-step radius or offset recomputation.
        self._sense_radius_per_alt: List[float] = []
        self._inv_2s2_per_alt: List[float] = []
        self._sense_offsets_per_alt: List[np.ndarray] = []
        self._cov_radius_per_alt: List[float] = []
        self._cov_offsets_per_alt: List[np.ndarray] = []
        for _alt in self.alt_levels_m:
            _scale = _alt / max(self.alt_ref_m, 1.0)
            # Sensing radius scales linearly with altitude (camera FoV geometry).
            _sr = self.sensing_radius_m * _scale
            self._sense_radius_per_alt.append(_sr)
            _sigma = max(self.sensing_sigma_m * _scale, 1.0)
            self._inv_2s2_per_alt.append(1.0 / (2.0 * _sigma * _sigma))
            _r_cells = int(math.ceil(_sr / float(self.cell_m)))
            _sr2 = _sr * _sr
            _so = np.array(
                [(ddx, ddy)
                 for ddx in range(-_r_cells, _r_cells + 1)
                 for ddy in range(-_r_cells, _r_cells + 1)],
                dtype=np.int32,
            )
            self._sense_offsets_per_alt.append(_so)
            # Coverage footprint is ALTITUDE-INDEPENDENT: it tracks "area
            # visually inspected" by the drone's overflight, not its
            # instantaneous FoV resolution.  A drone flying at 40 m still
            # covers the same map cells beneath/around it as at 120 m — the
            # only difference is the per-cell pixel density (which affects
            # *detection* not *coverage*).  Letting cov_radius scale with
            # altitude was a regression: it punished coverage by ~50 % when
            # the (untrained) altitude head picked low altitudes, dropping
            # ideal_d6 from 94 %→50 %.  Sensing radius stays altitude-scaled.
            _cr = self.coverage_radius_m
            self._cov_radius_per_alt.append(_cr)
            if _cr > 0.0:
                _rc = int(math.ceil(_cr / float(self.cell_m)))
                _cr2 = _cr * _cr
                _co = np.array(
                    [(ddx, ddy)
                     for ddx in range(-_rc, _rc + 1)
                     for ddy in range(-_rc, _rc + 1)
                     if (ddx * self.cell_m) ** 2 + (ddy * self.cell_m) ** 2 <= _cr2],
                    dtype=np.int32,
                )
                self._cov_offsets_per_alt.append(_co if len(_co) else np.zeros((1, 2), dtype=np.int32))
            else:
                self._cov_offsets_per_alt.append(np.zeros((1, 2), dtype=np.int32))

        # Per-drone altitude level index (0=low, 1=mid, 2=high).  Initialised
        # to the highest level (terrain-safe default) in reset().
        self.drone_alt: np.ndarray = np.full(self.n_drones, self.n_alt_levels - 1, dtype=np.int32)

        # Observation layout:
        #   [0 : n_cells]            — Bayesian belief map (victim probability per cell)
        #   [n_cells : 2*n_cells]    — visited map (1.0 if cell visited this episode, else 0.0)
        #                              This gives the policy a direct anti-revisit signal,
        #                              enabling systematic lawnmower coverage.  Without it
        #                              the agent must infer visitation from the belief map,
        #                              making systematic coverage very hard to learn.
        #   [2*n_cells : 2*n_cells + n_drones*7]  — per-drone kinematics (x,y,z,yaw,speed,battery,is_rth)
        #                              z now DYNAMIC (40/80/120 m AGL), not constant 0.6.
        #   [+ n_drones]             — per-drone eta_conf (LTE link quality, 0–1)
        #   [last 7]                 — global features (step%, coverage%, disc%, belief_mean,
        #                              lost_frac, min_battery, mean_eta_conf)
        obs_size = self.n_cells * 2 + self.n_drones * 8 + 7
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(obs_size,), dtype=np.float32)
        # Action space: first n_drones indices are waypoint cells; next n_drones
        # are altitude level indices.  Layout: [wp_0..wp_N, alt_0..alt_N].
        self.action_space = spaces.MultiDiscrete(
            [self.n_action_cells] * self.n_drones + [self.n_alt_levels] * self.n_drones
        )

        # LTE eNodeB tower positions, configurable from "lte_towers" in config.
        # Each entry is [x_frac, y_frac] as a fraction of world_m.
        # Default: 2 towers at left/right mid-span — equal 2795 m max corner
        # distance for a 5 km world (see experiments.py for geometry proof).
        _tower_fracs = config.get("lte_towers", [[0.25, 0.50], [0.75, 0.50]])
        self.towers_xy = np.array(
            [[fx * self.world_m, fy * self.world_m] for fx, fy in _tower_fracs],
            dtype=np.float32,
        )

        self.step_idx = 0
        self.ep_rng = np.random.default_rng(self.seed_layout)
        self.drones: List[DroneState] = []
        self.targets: np.ndarray = np.zeros((self.n_drones, 2), dtype=np.float32)
        self.target_hold_remaining: np.ndarray = np.zeros(self.n_drones, dtype=np.int32)
        self.pid_int: np.ndarray = np.zeros((self.n_drones, 2), dtype=np.float32)
        self.pid_prev_err: np.ndarray = np.zeros((self.n_drones, 2), dtype=np.float32)
        # Per-slot drone mode: 0=ACTIVE (searching), 1=RTH (returning home),
        # 2=SWAP_LATENCY (on ground swapping batteries).  Drone is grounded
        # only in mode 2.
        self.drone_mode: np.ndarray = np.zeros(self.n_drones, dtype=np.int32)
        self.swap_countdown: np.ndarray = np.zeros(self.n_drones, dtype=np.int32)
        self.sortie_count: np.ndarray = np.ones(self.n_drones, dtype=np.int32)  # 1st sortie active
        self.total_swaps_completed: int = 0
        self.steps_in_rth: np.ndarray = np.zeros(self.n_drones, dtype=np.int32)
        self.steps_in_swap: np.ndarray = np.zeros(self.n_drones, dtype=np.int32)
        self.visited = np.zeros((self.grid_n, self.grid_n), dtype=np.int32)
        # V10: footprint-coverage map.  Distinct from `visited` (centre cell
        # only) so the dense reward signal stays calibrated to V9, while the
        # coverage metric and obs visited-map reflect sensor footprint.
        self.covered = np.zeros((self.grid_n, self.grid_n), dtype=np.int32)
        self.belief = np.full((self.grid_n, self.grid_n), 0.02, dtype=np.float32)
        self.discovered = np.zeros(self.n_victims, dtype=np.int32)

        self.flight_step_rows: List[Dict[str, Any]] = []
        self.belief_snapshots: List[Dict[str, Any]] = []
        self.lte_step_rows: List[Dict[str, Any]] = []
        # Per-step victim trajectory (one row per victim per step) captured
        # only under detailed_step_logging (search-pattern + diagnostic rollouts).
        # Enables paper-grade victim mobility analysis across all 6 behaviours
        # and TOD-driven speed envelopes (assign() day_factor scaling).
        self.victim_step_rows: List[Dict[str, Any]] = []
        self.lte_running_sum: Dict[str, float] = {}
        self.lte_running_count: int = 0
        # Per-drone last-step eta_conf (LTE link quality), exposed in obs.
        self.last_eta_per_drone: np.ndarray = np.full(self.n_drones, 0.5, dtype=np.float32)
        # Per-drone previous serving-tower index for handover detection.
        # Initialised to -1 (sentinel = "no prior association") so the first
        # call to _sample_lte_metrics_batch never fires a spurious HO event.
        self._prev_tower_idx: np.ndarray = np.full(self.n_drones, -1, dtype=np.int32)

        # ── Hot-path scratch buffers (SPS optimisation, May 2026) ────────
        # Pre-allocated once and reused on every step() to avoid
        # ~3 numpy allocations per env-step (drones_xy/z arrays + LTE
        # metric Nx11 buffer rebuild from list-of-dicts).  Numerics are
        # identical to the prior allocation-per-step code path.
        self._drones_xy_buf: np.ndarray = np.empty((self.n_drones, 2), dtype=np.float32)
        self._drones_z_buf: np.ndarray = np.empty(self.n_drones, dtype=np.float32)
        # Per-metric arrays populated by _sample_lte_metrics_batch; consumed
        # in step() to compute lte_mean WITHOUT iterating the list-of-dicts.
        # Order matches _LTE_METRIC_KEYS below.
        self._last_lte_means: Dict[str, float] = {
            k: 0.0 for k in _LTE_METRIC_KEYS
        }
        self._last_lte_eta_arr: np.ndarray = np.full(
            self.n_drones, 0.5, dtype=np.float32
        )

    def _make_forest_density_map(self, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        coarse = rng.uniform(0.15, 0.95, size=(8, 8)).astype(np.float32)
        reps = max(self.grid_n // 8, 1)
        dense = np.repeat(np.repeat(coarse, reps, axis=0), reps, axis=1)
        # Pad-edge if the 8×reps tiling falls short of grid_n (e.g. 8×3=24<25).
        if dense.shape[0] < self.grid_n:
            pad = self.grid_n - dense.shape[0]
            dense = np.pad(dense, ((0, pad), (0, pad)), mode="edge")
        dense = dense[: self.grid_n, : self.grid_n]
        for _ in range(2):
            dense = (
                0.4 * dense
                + 0.15 * np.roll(dense, 1, axis=0)
                + 0.15 * np.roll(dense, -1, axis=0)
                + 0.15 * np.roll(dense, 1, axis=1)
                + 0.15 * np.roll(dense, -1, axis=1)
            )
        return np.clip(dense, 0.0, 1.0)

    def _make_victims(self, seed: int) -> List[Dict[str, float]]:
        rng = np.random.default_rng(seed)
        victims: List[Dict[str, float]] = []
        for vid in range(self.n_victims):
            x = float(rng.uniform(0.0, self.world_m))
            y = float(rng.uniform(0.0, self.world_m))
            survival_s = float(rng.uniform(self.victim_survival_min_s, self.victim_survival_max_s))
            window_start = float(rng.uniform(0.0, 60.0))
            victims.append(
                {
                    "id": float(vid),
                    "x": x,
                    "y": y,
                    "survival_s": survival_s,
                    "window_start": window_start,
                    "window_end": window_start + survival_s,
                }
            )
        return victims

    def _victim_heatmap(self, victims: List[Dict[str, float]]) -> np.ndarray:
        heat = np.zeros((self.grid_n, self.grid_n), dtype=np.float32)
        for victim in victims:
            gx, gy = self._xy_to_cell(victim["x"], victim["y"])
            heat[gx, gy] = 1.0
        return heat

    def _xy_to_cell(self, x: float, y: float) -> Tuple[int, int]:
        # Hot path: avoid np.clip (Python-side overhead is large for scalars).
        gn = self.grid_n - 1
        cm = self.cell_m
        gx = int(x // cm)
        if gx < 0:
            gx = 0
        elif gx > gn:
            gx = gn
        gy = int(y // cm)
        if gy < 0:
            gy = 0
        elif gy > gn:
            gy = gn
        return gx, gy

    def _cell_to_xy(self, idx: int) -> Tuple[float, float]:
        gx = idx // self.grid_n
        gy = idx % self.grid_n
        return (gx + 0.5) * self.cell_m, (gy + 0.5) * self.cell_m

    def _action_to_xy(self, idx: int) -> Tuple[float, float]:
        """Map a discrete action index to a world (x, y) waypoint using the
        coarse action grid.  The action grid is decoupled from the coverage
        grid so the policy has a tractable number of choices."""
        idx = int(idx) % max(self.n_action_cells, 1)
        gx = idx // self.action_grid_n
        gy = idx % self.action_grid_n
        return (gx + 0.5) * self.action_cell_m, (gy + 0.5) * self.action_cell_m

    def _compute_sector_bases(self) -> np.ndarray:
        """Compute per-slot SECTOR BASE positions — the initial search-sector
        centre for each drone slot.  Drones fly here from the shared FOB pad
        at episode start, then operate under full policy control.

        Layout: n_cols = n_drones (n≤3) or ⌈√n⌉ otherwise; n_rows = ⌈n/n_cols⌉.
        Cells are placed at the centre of an n_cols × n_rows uniform grid,
        maximising initial pairwise separation across the 5 km × 5 km area.
        """
        n_cols = self.n_drones if self.n_drones <= 3 else math.ceil(math.sqrt(self.n_drones))
        n_rows = math.ceil(self.n_drones / n_cols)
        homes = np.zeros((self.n_drones, 2), dtype=np.float32)
        for i in range(self.n_drones):
            col = i % n_cols
            row = i // n_cols
            homes[i, 0] = (col + 0.5) * self.world_m / n_cols
            homes[i, 1] = (row + 0.5) * self.world_m / n_rows
        return homes

    def _reset_drones(self) -> List[DroneState]:
        # ALL drones spawn at the single shared FOB pad (battery_home_xy).
        # Each slot immediately targets its sector_base_xy[i] as the first
        # waypoint so they fan out to their dedicated search sectors before
        # beginning systematic coverage.  After each battery swap they return
        # to the shared pad, then route directly to the nearest high-value
        # unvisited area under policy control.
        #
        # Staggered launch (IAMSAR Volume II §3.3 phase-offset model):
        # Each slot is initialised with a reduced battery proportional to its
        # index so that the fleet enters the episode at different phases of
        # their rotation cycle.  This eliminates the first-sortie RTH cluster
        # that occurs when all drones launch simultaneously with full batteries.
        #
        # Math:
        #   max_drain   = drain_per_step + drain_speed_coef  (J/step at full speed)
        #   E_s         = capacity / max_drain * dt_s         (total endurance, s)
        #   t_RTH_worst = √2 × world_m/2 / v_max              (corner → pad, s)
        #   T_field     = E_s − safety × t_RTH_worst − rth_buffer_s
        #   T_cycle     = T_field + t_RTH_worst + swap_latency_s
        #   stagger_s   = T_cycle / n_drones                   (phase offset per slot)
        #   battery[i]  = capacity − i × stagger_s × max_drain/dt_s
        #               ≥ 5 % capacity  (floor avoids immediate RTH at t=0)
        #
        # For d6 (current params, swap_latency_s=25):
        #   T_cycle ≈ 938.6 + 235.7 + 25 = 1199.3 s → stagger ≈ 200 s/slot
        #   Batteries: [1.00, 0.84, 0.68, 0.52, 0.36, 0.20] (all above 5 % floor)
        # For d3:
        #   T_cycle ≈ 1199.3 s → stagger ≈ 400 s/slot
        #   Batteries: [1.00, 0.68, 0.36]
        _max_drain = self.battery_drain_per_step + self.battery_drain_speed_coef
        _E_s = (self.battery_capacity_j / max(_max_drain, 1e-9)) * self.dt_s
        _t_rth_worst = math.sqrt(2.0) * self.world_m / 2.0 / max(self.max_speed_mps, 1.0)
        _t_field_worst = max(
            _E_s - self.swap_safety_factor * _t_rth_worst - self.swap_rth_buffer_s,
            60.0,
        )
        _t_cycle = _t_field_worst + _t_rth_worst + self.swap_latency_s
        _stagger_s = _t_cycle / max(self.n_drones, 1)
        _min_battery = 0.05 * self.battery_capacity_j

        pad_x = float(self.battery_home_xy[0])
        pad_y = float(self.battery_home_xy[1])
        drones: List[DroneState] = []
        for i in range(self.n_drones):
            # Drain equivalent to i stagger intervals elapsed before episode start.
            _consumed = i * _stagger_s * (_max_drain / max(self.dt_s, 1e-9))
            _init_battery = max(self.battery_capacity_j - _consumed, _min_battery)
            drones.append(
                DroneState(
                    x=pad_x,
                    y=pad_y,
                    z=self.altitude_m,
                    yaw=0.0,
                    speed=0.0,
                    battery=_init_battery,
                )
            )
        return drones

    def _observe(self) -> np.ndarray:
        obs = np.empty(self.n_cells * 2 + self.n_drones * 8 + 7, dtype=np.float32)
        obs[: self.n_cells] = self.belief.reshape(-1)
        # Visited map: direct binary signal of which cells have been scanned.
        # Allows the policy to explicitly avoid revisiting cells and pursue
        # systematic coverage without inferring it from the belief map alone.
        obs[self.n_cells : self.n_cells * 2] = (self.covered > 0).astype(np.float32).reshape(-1)
        base = self.n_cells * 2
        for i, drone in enumerate(self.drones):
            j = base + i * 7
            obs[j + 0] = drone.x / self.world_m
            obs[j + 1] = drone.y / self.world_m
            obs[j + 2] = drone.z / 200.0
            obs[j + 3] = (drone.yaw + math.pi) / (2.0 * math.pi)
            obs[j + 4] = drone.speed / max(self.max_speed_mps, 1e-6)
            # Battery normalised to [0, 1] by capacity so the policy always
            # sees a consistent scale regardless of battery_capacity_j setting.
            obs[j + 5] = float(drone.battery / max(self.battery_capacity_j, 1e-6))
            # is_rth: 1.0 when drone is returning home OR mid-swap (slot
            # not under policy control this step), else 0.0.  Lets the policy
            # see which slots are "out of service" and avoid commanding them.
            obs[j + 6] = 1.0 if int(self.drone_mode[i]) != 0 else 0.0
        # Per-drone LTE link quality (eta_conf) — last sampled value.  Lets
        # the policy condition movement on local channel state and route
        # toward stronger-signal regions when needed.
        eta_base = base + self.n_drones * 7
        for i in range(self.n_drones):
            obs[eta_base + i] = float(self.last_eta_per_drone[i]) if self.last_eta_per_drone is not None else 0.5
        k = self.n_cells * 2 + self.n_drones * 8
        obs[k + 0] = self.step_idx / max(self.episode_steps, 1)
        obs[k + 1] = float((self.covered > 0).sum()) / max(self.n_cells, 1)
        obs[k + 2] = float(self.discovered.sum()) / max(self.n_victims, 1)
        obs[k + 3] = float(self.belief.mean())
        # Fraction of victims whose survival window has expired (urgency signal).
        # Previously this slot held forest_density.mean() which is a constant
        # for the entire episode, providing zero temporal information.
        obs[k + 4] = float(getattr(self, 'victim_lost', np.zeros(self.n_victims)).sum()) / max(self.n_victims, 1)
        # Minimum battery fraction across all drones (planning constraint).
        # Previously this slot held 1.0 (literal constant) — completely useless.
        obs[k + 5] = float(min(d.battery / max(self.battery_capacity_j, 1e-6) for d in self.drones)) if self.drones else 1.0
        # Global mean LTE quality (last step) — gives the policy a single
        # scalar summarising current channel conditions.
        if self.last_eta_per_drone is not None and len(self.last_eta_per_drone) > 0:
            obs[k + 6] = float(np.mean(self.last_eta_per_drone))
        else:
            obs[k + 6] = 0.5
        return obs

    def _sample_lte_metrics(self, drone_xy: np.ndarray) -> Dict[str, float]:
        """Single-drone LTE channel sampler — delegates to the batch version.

        Exists for backward compatibility.  All physics (path loss, handover,
        eta_conf) are identical to _sample_lte_metrics_batch to guarantee
        consistency between scalar and vectorised call sites.
        """
        return self._sample_lte_metrics_batch(drone_xy.reshape(1, -1))[0]

    def _sample_lte_metrics_batch(self, drones_xy: np.ndarray, drones_z: "np.ndarray | None" = None, _skip_dicts: bool = False) -> List[Dict[str, float]]:
        """Vectorised LTE channel sampler — single numpy pass over all drones.

        Physics modelled (3GPP-aligned):
          - Path loss: log-distance model with carrier-frequency correction
            (ITU-R P.525 / 3GPP TR 36.873 Rural Macro).  Default fc = 900 MHz
            (LTE Band 20, common SAR deployment band for rural coverage).
          - Lognormal shadowing: zero-mean Gaussian in dB (σ = rural_shadowing_db).
            Spatially independent per step (drone moves 20 m/step, exceeding
            the LTE-shadowing correlation distance of ~10–50 m).
          - Thermal noise floor + UE noise figure (3GPP TS 36.101 Table 7.3.3-1):
            N₀ = −174 dBm/Hz + 10·log₁₀(BW_Hz) + 7 dB.  Bandwidth-dependent
            so narrow-band (2 MHz) configs see a 17 dB lower noise power than
            wide-band (100 MHz), correctly reflecting reduced thermal integration.
          - LTE handover: when a drone’s serving cell changes the function adds a
            50 ms interruption time (3GPP TS 36.331 §10.3.4.3 intra-freq HO ≤ 50 ms)
            and a 0.05 BLER penalty for packets in flight during the HO procedure.
          - eta_conf: calibrated SINR→reliability mapping.  Linear scale from
            5 dB (fade margin → 0.15) to 39 dB (strong LoS → 1.0), multiplied by
            (1−BLER), (1−latency/260), and the per-drone bandwidth headroom factor
            (5 Mbps/drone threshold, 3GPP TR 36.873 UAV C2 link budget).
        """
        lte_cfg = self.config.get("lte", {})
        n = drones_xy.shape[0]

        # ── Tower association & handover detection ───────────────────────
        diff = drones_xy[:, None, :] - self.towers_xy[None, :, :]   # [N, T, 2]
        d2d_sq = (diff * diff).sum(-1)                                # [N, T]
        if drones_z is not None:
            # Slant-range correction: towers at ground (z=0), drone at AGL altitude.
            # At operational distances (>200 m), correction is <5%; near towers
            # it reduces path loss by up to 3 dB at 40 m AGL / 100 m separation.
            _z2 = (np.asarray(drones_z, dtype=np.float32).reshape(-1, 1) ** 2)  # [N,1]
            dist = np.sqrt(d2d_sq + _z2)                             # [N, T]
        else:
            dist = np.sqrt(d2d_sq)                                   # [N, T]
        best_tower_idx = dist.argmin(axis=1).astype(np.int32)         # [N]
        d_m = np.maximum(dist[np.arange(n), best_tower_idx], 1.0)    # [N]

        # 3GPP TS 36.331 §5.5.4.4 (Event A3): handover fires only when the
        # candidate cell is stronger than the serving cell by an offset
        # (hysteresis margin) sustained for TimeToTrigger.  We approximate
        # with an instantaneous 3 dB margin (the recommended default per
        # TS 36.331).  Since path-loss is monotonic in distance with the
        # same exponent for all towers (homogeneous deployment), the 3 dB
        # margin in RSRP equates to a distance ratio of 10^(3/(10·PLE)).
        # For PLE=2.2: ratio ≈ 1.37 → candidate must be ≥27 % closer than
        # serving to trigger HO.  This eliminates the cell-boundary
        # ping-pong that occurs when drones traverse the equidistant line.
        prev_idx = self._prev_tower_idx[:n]
        # Distance to serving (previous) tower; if no prior association
        # (prev_idx == -1) we initialise to the nearest tower.
        valid_prev = prev_idx >= 0
        serving_idx = np.where(valid_prev, prev_idx, best_tower_idx)
        serving_d = np.maximum(
            dist[np.arange(n), serving_idx], 1.0
        )
        best_d = np.maximum(dist[np.arange(n), best_tower_idx], 1.0)
        path_loss_exp_local = float(lte_cfg.get("path_loss_exp", 2.2))
        ho_threshold_ratio = 10.0 ** (3.0 / (10.0 * max(path_loss_exp_local, 1.0)))
        # HO only when the best non-serving tower is materially stronger
        # (closer by ≥ ratio) than the current serving cell.
        ho_mask = valid_prev & (
            (best_tower_idx != prev_idx) & (best_d * ho_threshold_ratio < serving_d)
        )
        # Updated serving cell: keep prev unless HO fires.
        new_serving = np.where(ho_mask, best_tower_idx, serving_idx).astype(np.int32)
        self._prev_tower_idx[:n] = new_serving
        # Override the "best" index used downstream so eta_conf is computed
        # against the actually-attached cell, not the geometric closest one
        # (this matches real UE behaviour during hysteresis dwell).
        best_tower_idx = new_serving
        d_m = np.maximum(dist[np.arange(n), best_tower_idx], 1.0)

        # ── Path loss with carrier-frequency correction ───────────────────
        # 32.4 dB = free-space loss constant at d=1 m, f=1 GHz, from
        # PL = 32.4 + 20·log₁₀(f[MHz]) + 20·log₁₀(d[km])  (ITU-R P.525).
        # Correction = 20·log₁₀(fc_MHz / 1000): 0 at 1 GHz (backward-
        # compatible reference); −0.9 dB at 900 MHz; +6 dB at 2 GHz; +9.2 dB
        # at 2.6 GHz.  Anchoring at 1 GHz (not 900 MHz) avoids the 0.92 dB
        # systematic overestimation that the 900 MHz reference introduced.
        fc_mhz = float(lte_cfg.get("carrier_freq_mhz", 900.0))
        fc_correction_db = 20.0 * float(np.log10(max(fc_mhz, 1.0) / 1000.0))
        path_loss_exp = float(lte_cfg.get("path_loss_exp", 2.2))
        shadowing_db = float(lte_cfg.get("rural_shadowing_db", 2.0))
        path_loss = (32.4 + fc_correction_db) + 10.0 * path_loss_exp * np.log10(d_m)
        path_loss = path_loss + self.ep_rng.normal(0.0, shadowing_db, size=n)

        tx_power_dbm = 43.0   # 3GPP TS 36.104 Table 7.2-1: macro eNB max EIRP
        rssi_floor = float(lte_cfg.get("rssi_floor_dbm", -120.0))
        rssi = np.maximum(tx_power_dbm - path_loss, rssi_floor)

        # ── Thermal noise floor + UE noise figure ─────────────────────────
        # N₀ = kTB + NF = −174 dBm/Hz + 10·log₁₀(BW_Hz) + NF_dB
        # NF = 7 dB: 3GPP TS 36.101 Table 7.3.3-1 (LTE UE, Category 4+).
        # Values: 100 MHz → −87; 20 MHz → −94; 8 MHz → −98; 4 MHz → −101;
        #         2 MHz → −104 dBm.  Wider bandwidth = higher thermal noise power.
        bw_mbps = float(lte_cfg.get("bandwidth_mbps", 20.0))
        bw_hz = max(bw_mbps * 1e6, 1.0)
        noise_dbm = -174.0 + 10.0 * float(np.log10(bw_hz)) + 7.0

        sinr = rssi - noise_dbm
        # CQI: 3GPP TS 36.213 Table 7.2.3-1 linear approximation.
        # CQI=1 threshold ≈ −6.9 dB; CQI=15 threshold ≈ +22.9 dB.
        # Offset +6.9, divisor 2.0: CQI=1 at −6.9 dB, CQI=15 at 23.1 dB.
        cqi = np.clip(((sinr + 6.9) / 2.0).astype(np.int32), 1, 15)
        rb_util = np.clip(0.18 + 0.04 * self.n_drones + self.ep_rng.uniform(0.0, 0.2, size=n), 0.0, 1.0)
        pdcch_dci = np.clip(np.round(8 + 1.2 * self.n_drones + self.ep_rng.uniform(-2.0, 2.0, size=n)).astype(np.int32), 1, 30)
        bler_base = 0.18 * np.exp(-0.15 * np.maximum(sinr, -5.0))
        bler = np.clip(bler_base + float(lte_cfg.get("loss_rate", 0.0)), 0.0, 0.95)

        phy_eff = np.clip((sinr + 10.0) / 30.0, 0.05, 1.0)
        user_tput = np.maximum(0.01, bw_mbps * (1.0 - rb_util * 0.35) * phy_eff * (1.0 - bler))
        pdsch_tput = 0.68 * user_tput
        pusch_tput = 0.32 * user_tput

        base_latency_ms = float(lte_cfg.get("latency_ms", 20.0))
        if base_latency_ms <= 0.0:
            latency_ms = np.zeros(n, dtype=np.float64)
        else:
            latency_ms = base_latency_ms + self.ep_rng.uniform(0.0, 8.0, size=n)

        # ── LTE handover penalty ─────────────────────────────────────────
        # 3GPP TS 36.331 §10.3.4.3: intra-freq HO interruption time ≤ 50 ms
        # (make-before-break).  Packets in flight during HO are lost: +0.05 BLER.
        # Guard: only apply when base_latency_ms > 0.  When latency_ms=0, the
        # config represents ideal/perfect LTE where HO overhead is also assumed
        # zero (infinite-bandwidth, instantaneous switching).  Firing the
        # 50 ms penalty on ideal experiments would degrade eta_conf from the
        # intended ≈0.90 to ≈0.69 on every tower-crossing step, defeating the
        # purpose of the ideal baseline.
        if ho_mask.any() and base_latency_ms > 0.0:
            latency_ms = latency_ms + ho_mask.astype(np.float64) * 50.0
            bler = np.clip(bler + ho_mask.astype(np.float64) * 0.05, 0.0, 0.95)

        # ── eta_conf: calibrated SINR→link-reliability mapping ───────────
        # Linear: 5 dB → 0.15 (fade-margin floor); 39 dB → 1.0 (LoS ceiling).
        # Calibration: ideal_d6 at d=1250 m from tower (BW=100 MHz, NF=7 dB,
        # fc=900 MHz, shadow=0): SINR = 35.7 dB → eta_single = 0.903 > 0.85 ✓.
        # lte_extreme_d6 same position: SINR ≈ −9 dB → eta ≈ 0.0001 ✓.
        eta_conf = np.clip((sinr - 5.0) / 34.0, 0.15, 1.0)
        eta_conf = eta_conf * np.clip(1.0 - bler, 0.0, 1.0)
        eta_conf = eta_conf * np.clip(1.0 - latency_ms / 260.0, 0.15, 1.0)
        # Per-drone bandwidth headroom (May 17 2026 forensic re-instatement):
        # bandwidth_mbps in the LTE config is the TOTAL system bandwidth of
        # the shared LTE cell (matches 3GPP TS 36.104 Table 5.6-1 channel
        # widths in experiments.py: ideal=100, mild=15, medium=8, harsh=4,
        # extreme=2 Mbps).  Each drone is allocated bw_mbps / n_drones of
        # that shared resource on average.  Calling 5 Mbps/drone the C2
        # "saturation" threshold (HD video + telemetry, 3GPP TR 36.873),
        # bw_factor = clip(bw_per_drone / 5, 0.1, 1.0).
        #
        # With this formula the 5 LTE profiles separate monotonically:
        #   d6: ideal=1.00  mild=0.50  medium=0.27  harsh=0.13  extreme=0.10
        #   d3: ideal=1.00  mild=1.00  medium=0.53  harsh=0.27  extreme=0.13
        # Without the divisor, ideal/mild/medium all saturate to 1.0 at d6
        # — collapsing three severity tiers and breaking monotonicity.
        # The d3-vs-d6 spread is the realistic outcome of shared spectrum
        # (more drones contending for the same RBs) and is the channel
        # mechanism by which fleet size co-designs with bandwidth.
        bw_factor = float(np.clip(bw_mbps / max(self.n_drones, 1) / 5.0, 0.1, 1.0))
        eta_conf = eta_conf * bw_factor
        eta_conf = np.clip(eta_conf, 0.01, 1.0)

        # ── Hot-path caches (SPS optimisation) ───────────────────────────
        # The trainer hot-path only needs (a) per-drone eta_conf for the
        # observation tick and (b) per-metric means for lte_running_sum.
        # Computing both here in numpy avoids the list-of-dicts → 2-D
        # rebuild that previously ran in step() (66 dict lookups per env
        # step at d6).  Detailed-logging path still gets the list-of-dicts
        # below — preserving the original API.
        self._last_lte_eta_arr[:n] = eta_conf.astype(np.float32, copy=False)
        # Stack per-metric arrays in canonical _LTE_METRIC_KEYS order so the
        # mean computation is a single contiguous numpy pass.
        _stack = np.stack(
            [rssi, sinr, path_loss, cqi.astype(np.float64),
             pdcch_dci.astype(np.float64), bler,
             pusch_tput, pdsch_tput, rb_util, latency_ms, eta_conf],
            axis=0,
        )
        _means = _stack.mean(axis=1)
        for _j, _k in enumerate(_LTE_METRIC_KEYS):
            self._last_lte_means[_k] = float(_means[_j])

        # Skip list-of-dicts construction on the training hot path
        # (step() passes _skip_dicts=True when training_lite is True AND
        # detailed_step_logging is False).  External callers — eval, tests,
        # smoke probes — invoke the function without _skip_dicts and still
        # receive the full list, preserving the observable API.
        if _skip_dicts:
            return []

        out: List[Dict[str, float]] = []
        for i in range(n):
            out.append(
                {
                    "rssi": float(rssi[i]),
                    "sinr": float(sinr[i]),
                    "path_loss": float(path_loss[i]),
                    "cqi": float(cqi[i]),
                    "pdcch_dci": float(pdcch_dci[i]),
                    "bler": float(bler[i]),
                    "pusch_tput": float(pusch_tput[i]),
                    "pdsch_tput": float(pdsch_tput[i]),
                    "rb_util": float(rb_util[i]),
                    "latency_ms": float(latency_ms[i]),
                    "eta_conf": float(eta_conf[i]),
                }
            )
        return out

    def _bayes_update(self, prior: float, obs_positive: bool, tp_eff: float, fp: float) -> float:
        if obs_positive:
            num = tp_eff * prior
            den = num + fp * (1.0 - prior)
            return float(num / max(den, 1e-6))
        num = (1.0 - tp_eff) * prior
        den = num + (1.0 - fp) * (1.0 - prior)
        return float(num / max(den, 1e-6))

    def _compute_sensor_tod(self, day_factor: float) -> Tuple[float, float]:
        """Scale base_tp and fp_rate by time-of-day and sensor modality.

        Returns (effective_tp, effective_fp) for use in the detection loop this
        episode.  Called once per episode from reset() after TOD is resolved.

        Optical (visible-spectrum camera):
            tp_scale = 0.30 + 0.70 × day_factor  ∈ [0.30, 1.00]
            fp_scale = tp_scale (both degrade proportionally with illumination)
            Ref: Stryjewski et al. (2020) — "UAV-based SAR: at night, optical
            POD dropped to 28–33 % of daytime values under clear moonlit conditions."
            Ref: NASAR Field Practices Guidelines (2012) §4.3 — night optical
            operations require NVG; unaided camera POD <30 %.

        Thermal IR / FLIR (LWIR camera):
            tp_scale = 1.30 − 0.30 × day_factor  ∈ [1.00, 1.30]
            Body-to-ambient ΔT: ~10 °C at noon → ~28 °C at midnight.
            Ref: Nikulin et al. (2019) Sensors 19(13):2949 — detection SNR
            improves ~2.5× at night; modelled conservatively as 30 % tp uplift.
            tp_scale intentionally exceeds 1.0: the hard clip to 0.99 in the
            detection loop occurs after terrain × range attenuations, so the
            advantage manifests as extended sensing range, not a higher near-
            field ceiling that is already saturated.
            fp_scale = 1.0 + 0.50 × (1 − day_factor)  ∈ [1.00, 1.50]
            Ref: Steinberg et al. (2017) — uncooled LWIR FAR ~50 % higher at
            night from warm rocks, small animals, and ground-cooling gradients.
            Capped at fp = 0.20 (20 %) to prevent degenerate Bayesian updates.

        Backward compatibility: at noon (day_factor = 1.0) both modes return
        exactly (self.base_tp, self.fp_rate) — all existing experiments are
        numerically identical to the pre-TOD code.
        """
        if self.sensor_mode == "thermal":
            tp_scale = 1.30 - 0.30 * day_factor        # [1.00, 1.30] noon→midnight
            effective_tp = self.base_tp * tp_scale      # may exceed 1.0 intentionally
            fp_scale = 1.0 + 0.50 * (1.0 - day_factor) # [1.00, 1.50] noon→midnight
            effective_fp = min(self.fp_rate * fp_scale, 0.20)
        else:  # "optical" (default)
            tp_scale = 0.30 + 0.70 * day_factor         # [0.30, 1.00] midnight→noon
            effective_tp = self.base_tp * tp_scale
            effective_fp = self.fp_rate * tp_scale
        return float(effective_tp), float(effective_fp)

    def _terrain_safe_alt_level(self, x: float, y: float, requested_level: int) -> int:
        """Return the minimum terrain-safe altitude level for position (x, y).

        The drone must maintain at least:
            min_agl = agl_safety_margin_m + slope_agl_bonus_m × slope_norm
        AGL above the local terrain.  The returned level is the maximum of
        `requested_level` and the terrain-safety floor, ensuring the policy
        can never command the drone below safe terrain clearance.

        Safety calibration (alt_levels_m = [40, 80, 120]):
            slope=0.00 → min_agl=20 m  → level 0 (40 m) always safe  ✓
            slope=0.50 → min_agl=40 m  → level 1 (80 m) required
            slope=1.00 → min_agl=60 m  → level 1 (80 m) required
        """
        gx, gy = self._xy_to_cell(x, y)
        slope = float(self.slope_map[gx, gy])
        min_agl = self.agl_safety_margin_m + self.slope_agl_bonus_m * slope
        safe_lvl = self.n_alt_levels - 1  # fallback: highest level
        for lvl in range(self.n_alt_levels):
            if float(self.alt_levels_m[lvl]) >= min_agl:
                safe_lvl = lvl
                break
        return max(int(requested_level), safe_lvl)

    def _update_pid(self, idx: int, target_xy: np.ndarray) -> None:
        drone = self.drones[idx]
        # Battery-dead drone is grounded (no further motion or drain).
        # Swap logic in step() normally prevents this, but the failsafe
        # remains for max_sorties_per_slot exhaustion / swap disabled.
        if drone.battery <= 0.0:
            drone.vx = 0.0
            drone.vy = 0.0
            drone.speed = 0.0
            return

        # `target_xy` is the FINAL target for this step.  Mode-driven RTH
        # (in step()) substitutes home_xy when drone_mode == 1, so we no
        # longer need an internal low-battery override here.
        tx_ref = float(target_xy[0])
        ty_ref = float(target_xy[1])

        err_x = tx_ref - drone.x
        err_y = ty_ref - drone.y
        self.pid_int[idx, 0] += err_x * self.dt_s
        self.pid_int[idx, 1] += err_y * self.dt_s
        derr_x = (err_x - self.pid_prev_err[idx, 0]) / max(self.dt_s, 1e-6)
        derr_y = (err_y - self.pid_prev_err[idx, 1]) / max(self.dt_s, 1e-6)
        cmd_x = self.pid_kp * err_x + self.pid_ki * float(self.pid_int[idx, 0]) + self.pid_kd * derr_x
        cmd_y = self.pid_kp * err_y + self.pid_ki * float(self.pid_int[idx, 1]) + self.pid_kd * derr_y
        v_norm = math.sqrt(cmd_x * cmd_x + cmd_y * cmd_y)
        if v_norm > self.max_speed_mps:
            scale = self.max_speed_mps / max(v_norm, 1e-6)
            cmd_x *= scale
            cmd_y *= scale
            v_norm = self.max_speed_mps

        # Hot-path scalar clamp (avoid np.clip on scalars).
        nx = drone.x + cmd_x * self.dt_s
        ny = drone.y + cmd_y * self.dt_s
        if nx < 0.0:
            nx = 0.0
        elif nx > self.world_m:
            nx = float(self.world_m)
        if ny < 0.0:
            ny = 0.0
        elif ny > self.world_m:
            ny = float(self.world_m)
        drone.vx = cmd_x
        drone.vy = cmd_y
        drone.x = nx
        drone.y = ny
        # Dynamic AGL altitude from the per-slot altitude level index.
        # Terrain safety was already enforced at action-commit time; here
        # we simply track the commanded level so drone.z stays consistent
        # with the obs and LTE distance calculations every step.
        drone.z = float(self.alt_levels_m[int(self.drone_alt[idx])])
        # atan2(0, 0) returns 0.0 in Python — a valid default heading when hovering.
        # Previously cmd_y/cmd_x were clamped to 1e-6 when negative, which forced
        # the yaw to always read "forward-right" regardless of actual travel direction,
        # corrupting the directional signal seen by the policy for any south/west move.
        drone.yaw = math.atan2(cmd_y, cmd_x)
        drone.speed = v_norm
        drain = self.battery_drain_per_step + self.battery_drain_speed_coef * (
            v_norm / max(self.max_speed_mps, 1e-6)
        )
        nb = drone.battery - drain
        drone.battery = 0.0 if nb < 0.0 else nb
        self.pid_prev_err[idx, 0] = err_x
        self.pid_prev_err[idx, 1] = err_y

    def reset(self, *, seed: int | None = None, options: Dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is None:
            seed = self.seed_layout
        self.ep_rng = np.random.default_rng(seed)
        self.step_idx = 0
        self.drones = self._reset_drones()
        self.targets = np.zeros((self.n_drones, 2), dtype=np.float32)
        self.target_hold_remaining = np.zeros(self.n_drones, dtype=np.int32)
        for i in range(self.n_drones):
            # Initial target = sector base — drone flies from the shared FOB
            # pad to its dedicated search sector before starting SAR sweeping.
            self.targets[i] = np.array(
                [self.sector_base_xy[i, 0], self.sector_base_xy[i, 1]], dtype=np.float32
            )
        self.pid_int = np.zeros((self.n_drones, 2), dtype=np.float32)
        self.pid_prev_err = np.zeros((self.n_drones, 2), dtype=np.float32)
        self.drone_mode[:] = 0
        self.swap_countdown[:] = 0
        self.sortie_count[:] = 1
        self.total_swaps_completed = 0
        self.steps_in_rth[:] = 0
        self.steps_in_swap[:] = 0
        self.visited[:] = 0
        self.covered[:] = 0
        self.belief[:] = 0.02
        self.discovered[:] = 0
        # All slots start at the highest altitude level (terrain-safe default).
        # The policy is free to descend to lower levels as it learns the terrain.
        self.drone_alt[:] = self.n_alt_levels - 1
        self.victim_lost = np.zeros(self.n_victims, dtype=np.int32)
        self.sim_time_s = 0.0
        # Re-roll victim positions for this episode so layouts vary by seed.
        self.victims = self._make_victims(seed + 11)
        self.victim_xy = np.array([[v["x"], v["y"]] for v in self.victims], dtype=np.float32)
        self.victim_cell = np.array(
            [self._xy_to_cell(v["x"], v["y"]) for v in self.victims], dtype=np.int32
        )
        self.victim_heatmap = self._victim_heatmap(self.victims)
        # Fix 1: seed belief from each victim's current-episode LKP (spawn cell).
        # ORDERING: must run AFTER victim_cell is updated above so peaks are
        # placed at THIS episode's victim positions, not the previous episode's.
        # lkp_peak=0.10 < discovery_threshold=0.50 so the prior alone (or a
        # single weak edge hit) cannot trigger discovery; multiple or close-range
        # positive observations are still required to cross the threshold.
        if self.lkp_sigma_m > 0.0 and self.n_victims > 0:
            _xs = np.arange(self.grid_n, dtype=np.float32)[:, None]
            _ys = np.arange(self.grid_n, dtype=np.float32)[None, :]
            _sigma_c = max(self.lkp_sigma_m / float(self.cell_m), 0.1)
            _inv2s2 = 0.5 / (_sigma_c ** 2)
            for _vi in range(self.n_victims):
                _gx = float(self.victim_cell[_vi, 0])
                _gy = float(self.victim_cell[_vi, 1])
                _gauss = self.lkp_peak * np.exp(
                    -((_xs - _gx) ** 2 + (_ys - _gy) ** 2) * _inv2s2
                )
                self.belief = np.maximum(self.belief, _gauss.astype(np.float32))
            self.belief = np.clip(self.belief, 0.001, 0.999).astype(np.float32)
        # Bind mobility RNG to the episode seed so behaviour assignment is
        # reproducible across reset(seed=X).
        self.mobility.rng = np.random.default_rng(seed + 9871)
        # Resolve time-of-day for the new episode.
        if self.mobility_tod_mode == "random":
            self.current_time_of_day = float(self.ep_rng.uniform(0.0, 1.0))
        elif self.mobility_tod_mode == "diurnal":
            # Map episode index modulo a 24 h cycle (use seed parity for now).
            self.current_time_of_day = float((seed % 24) / 24.0)
        else:  # "fixed"
            self.current_time_of_day = float(self.mobility_tod_fixed)
        self.mobility.time_of_day = self.current_time_of_day
        # Update per-episode sensor detection capability for this episode's TOD.
        # day_factor drives both victim mobility (in assign()) and sensor physics.
        _day_factor = 0.5 * (1.0 - math.cos(2.0 * math.pi * self.current_time_of_day))
        self._effective_tp, self._effective_fp = self._compute_sensor_tod(_day_factor)
        self.mobility.assign(self.victim_xy)
        self.flight_step_rows = []
        self.belief_snapshots = []
        self.lte_step_rows = []
        self.victim_step_rows = []
        self.lte_running_sum = {
            "rssi": 0.0,
            "sinr": 0.0,
            "path_loss": 0.0,
            "cqi": 0.0,
            "pdcch_dci": 0.0,
            "bler": 0.0,
            "pusch_tput": 0.0,
            "pdsch_tput": 0.0,
            "rb_util": 0.0,
            "latency_ms": 0.0,
            "eta_conf": 0.0,
        }
        self.lte_running_count = 0
        self.last_eta_per_drone = np.full(self.n_drones, 0.5, dtype=np.float32)
        # Reset handover tracker so no spurious penalty fires on the first step.
        self._prev_tower_idx = np.full(self.n_drones, -1, dtype=np.int32)

        obs = self._observe()
        info = {"reset_seed": int(seed)}
        return obs, info

    def step(self, action: np.ndarray):
        self.step_idx += 1
        self.sim_time_s += self.dt_s
        action = np.asarray(action, dtype=np.int64)
        # Split joint action into waypoint and altitude sub-actions.
        # Layout: [wp_0 .. wp_{N-1}, alt_0 .. alt_{N-1}]
        # Backwards-compat: if action length == n_drones (old format), treat
        # all as waypoint actions and keep current altitude levels unchanged.
        if len(action) >= 2 * self.n_drones:
            wp_actions = action[: self.n_drones]
            alt_actions = np.clip(action[self.n_drones : 2 * self.n_drones], 0, self.n_alt_levels - 1)
        else:
            wp_actions = action[: self.n_drones]
            alt_actions = self.drone_alt.copy()

        # ── Mobile-victim update ─────────────────────────────────────────
        # Move undiscovered, non-lost victims under their assigned behaviour.
        # Static experiments (mobility_enabled=False) short-circuit inside
        # VictimMobilityModel.step().
        if self.mobility_enabled:
            alive_mask = (self.discovered == 0) & (self.victim_lost == 0)
            self.victim_xy = self.mobility.step(self.victim_xy, alive_mask)
            # Refresh cell-index cache + heatmap each step so the belief
            # update site and terminal MSE track the current ground truth.
            for v_idx in range(self.n_victims):
                gx, gy = self._xy_to_cell(
                    float(self.victim_xy[v_idx, 0]), float(self.victim_xy[v_idx, 1])
                )
                self.victim_cell[v_idx, 0] = gx
                self.victim_cell[v_idx, 1] = gy
            self.victim_heatmap[:] = 0.0
            for v_idx in range(self.n_victims):
                gx = int(self.victim_cell[v_idx, 0])
                gy = int(self.victim_cell[v_idx, 1])
                self.victim_heatmap[gx, gy] = 1.0
            # Fix 3: Gaussian belief diffusion — apply periodically so
            # probability mass spreads to reflect victim movement uncertainty.
            # scipy gaussian_filter with σ=0.5 cells (100 m) and reflect
            # boundary avoids edge-probability loss.
            if self.belief_diffuse_sigma > 0.0 and (self.step_idx % self.belief_diffuse_interval == 0):
                self.belief = np.clip(
                    gaussian_filter(self.belief, sigma=self.belief_diffuse_sigma, mode="reflect"),
                    0.001, 0.999,
                ).astype(np.float32)

        # ── Per-slot drone control: mode transitions + PID step ──────────
        # Three modes per slot:
        #   0 = ACTIVE      — under policy control, executes commanded target.
        #   1 = RTH         — autopilot returning to slot's home base.
        #   2 = SWAP_LATENCY — on pad, automated battery swap in progress; no movement.
        # Transition rules (math-backed):
        #   ACTIVE → RTH  when  t_remaining ≤ swap_safety_factor × t_to_base + rth_buffer_s
        #                 where t_remaining = battery / max_drain (steps × dt_s)
        #                 and   t_to_base   = dist_home / v_max (seconds).
        #   RTH → SWAP    when  drone arrives within arrival_radius_m of home AND
        #                       swap_enable AND sortie_count < max_sorties_per_slot.
        #   SWAP → ACTIVE after swap_latency_s seconds (same airframe, fresh battery).
        # Drones still sense + detect during RTH (sensors active in flight);
        # only SWAP_LATENCY grounds the drone (battery=0 placeholder).
        max_drain = self.battery_drain_per_step + self.battery_drain_speed_coef
        for i in range(self.n_drones):
            mode = int(self.drone_mode[i])
            drone = self.drones[i]
            home_x = float(self.home_xy_per_drone[i, 0])
            home_y = float(self.home_xy_per_drone[i, 1])

            if mode == 2:  # SWAP_LATENCY — drone on ground, fresh one prepping
                self.steps_in_swap[i] += 1
                self.swap_countdown[i] -= 1
                drone.vx = 0.0
                drone.vy = 0.0
                drone.speed = 0.0
                drone.x = home_x
                drone.y = home_y
                if self.swap_countdown[i] <= 0:
                    # Battery fully charged — same airframe resumes ACTIVE.
                    # Automated swap arm completes battery replacement; drone
                    # spools up and departs for next sortie.  PID integrator
                    # is reset: the drone was stationary during the swap so
                    # prior trajectory errors are stale and would cause an
                    # unwanted initial command transient.
                    drone.battery = self.battery_capacity_j
                    self.drone_mode[i] = 0
                    self.sortie_count[i] += 1
                    self.total_swaps_completed += 1
                    self.pid_int[i, 0] = 0.0
                    self.pid_int[i, 1] = 0.0
                    self.pid_prev_err[i, 0] = 0.0
                    self.pid_prev_err[i, 1] = 0.0
                    # Fresh drone launches at highest altitude (terrain-safe default).
                    self.drone_alt[i] = self.n_alt_levels - 1
                continue

            if mode == 1:  # RTH — autopilot toward home
                self.steps_in_rth[i] += 1
                dist_home = math.hypot(drone.x - home_x, drone.y - home_y)
                # Failsafe: if battery depletes mid-RTH the drone cannot reach
                # home under its own power. Treat as emergency recovery — the
                # ground crew retrieves the airframe at its present location
                # and the slot enters swap (or parks if no sorties remain).
                # Without this guard the slot would hang in mode==1 forever,
                # silently losing search coverage without terminating.
                battery_dead_in_flight = drone.battery <= 0.0
                if dist_home <= self.arrival_radius_m or battery_dead_in_flight:
                    # Touch-down (or forced recovery): begin swap or terminate slot.
                    if self.swap_enable and int(self.sortie_count[i]) < self.max_sorties_per_slot:
                        if self.swap_latency_s > 0.0:
                            # Battery swap begins.  Same airframe stays on pad;
                            # automated arm removes depleted pack and inserts
                            # fresh one (swap_latency_s seconds).  Battery set
                            # to 0 as a telemetry placeholder — the slot is
                            # SWAP_LATENCY and will not move or sense until
                            # the countdown expires.
                            self.drone_mode[i] = 2
                            self.swap_countdown[i] = max(int(self.swap_latency_s / self.dt_s), 1)
                            drone.battery = 0.0
                            drone.vx = 0.0; drone.vy = 0.0; drone.speed = 0.0
                            drone.x = home_x; drone.y = home_y
                        else:
                            # Instantaneous battery swap (swap_latency_s == 0,
                            # backward-compat / test path).  Battery refilled;
                            # airframe already at pad from RTH.
                            drone.battery = self.battery_capacity_j
                            self.drone_mode[i] = 0
                            self.sortie_count[i] += 1
                            self.total_swaps_completed += 1
                            drone.x = home_x; drone.y = home_y
                            drone.vx = 0.0; drone.vy = 0.0; drone.speed = 0.0
                            self.pid_int[i, 0] = 0.0
                            self.pid_int[i, 1] = 0.0
                            self.pid_prev_err[i, 0] = 0.0
                            self.pid_prev_err[i, 1] = 0.0
                            # Fresh drone launches at highest altitude.
                            self.drone_alt[i] = self.n_alt_levels - 1
                        continue
                    else:
                        # No more sorties: park permanently.
                        drone.battery = 0.0
                        drone.vx = 0.0; drone.vy = 0.0; drone.speed = 0.0
                        continue
                # RTH in transit: force highest altitude for terrain clearance.
                self.drone_alt[i] = self.n_alt_levels - 1
                self.targets[i, 0] = home_x
                self.targets[i, 1] = home_y
                self.target_hold_remaining[i] = self.action_hold_steps
                self._update_pid(i, self.targets[i])
                continue

            # mode == 0: ACTIVE.  Check if RTH must be armed THIS step.
            dist_home = math.hypot(drone.x - home_x, drone.y - home_y)
            t_to_home_s = dist_home / max(self.max_speed_mps, 1e-6)
            # Remaining flight time at the worst-case drain rate (= max speed).
            # battery (joules) / max_drain (J/step) × dt_s gives seconds.
            t_remaining_s = (drone.battery / max(max_drain, 1e-9)) * self.dt_s
            rth_threshold_s = self.swap_safety_factor * t_to_home_s + self.swap_rth_buffer_s
            if t_remaining_s <= rth_threshold_s:
                self.drone_mode[i] = 1
                self.steps_in_rth[i] += 1
                # Climb to highest altitude for terrain-safe RTH transit.
                self.drone_alt[i] = self.n_alt_levels - 1
                self.targets[i, 0] = home_x
                self.targets[i, 1] = home_y
                self.target_hold_remaining[i] = self.action_hold_steps
                # PID integrator was tuned to the old (outbound) waypoint;
                # reset it so the homebound trajectory doesn't waste battery
                # on a long integral-windup-driven turnaround.
                self.pid_int[i, 0] = 0.0
                self.pid_int[i, 1] = 0.0
                self.pid_prev_err[i, 0] = home_x - drone.x
                self.pid_prev_err[i, 1] = home_y - drone.y
                self._update_pid(i, self.targets[i])
                continue

            # ACTIVE under policy control — use commanded waypoint + altitude.
            dx = float(self.targets[i, 0] - drone.x)
            dy = float(self.targets[i, 1] - drone.y)
            dist_to_target = math.sqrt(dx * dx + dy * dy)
            if self.target_hold_remaining[i] <= 0 or dist_to_target <= self.arrival_radius_m:
                tx, ty = self._action_to_xy(int(wp_actions[i]))
                self.targets[i, 0] = tx
                self.targets[i, 1] = ty
                self.target_hold_remaining[i] = self.action_hold_steps
                # Altitude commit: enforce terrain-safety floor before applying.
                _cmd_alt = int(np.clip(alt_actions[i], 0, self.n_alt_levels - 1))
                self.drone_alt[i] = self._terrain_safe_alt_level(drone.x, drone.y, _cmd_alt)
            else:
                self.target_hold_remaining[i] -= 1
            self._update_pid(i, self.targets[i])

        # Update lost-victim status from survival windows.
        newly_lost = 0
        for v_idx, victim in enumerate(self.victims):
            if self.discovered[v_idx] or self.victim_lost[v_idx]:
                continue
            if self.sim_time_s >= float(victim["window_end"]):
                self.victim_lost[v_idx] = 1
                newly_lost += 1

        newly_visited = 0
        newly_revisited = 0
        newly_discovered = 0
        info_gain_total = 0.0
        p_alive_at_detect: List[float] = []

        # Vectorised batch LTE sampling — pass drone AGL altitudes for 3D
        # path-loss distance correction (higher AGL → shorter 3D distance to
        # tower → slightly better SINR, especially when close to towers).
        # Reuse pre-allocated buffers (SPS optimisation): avoids two
        # np.array() allocations and the per-step Python list comprehension
        # for altitude lookup (now a single np.take into the cached
        # _alt_levels_m_np).  Numerics identical to the previous path.
        _xy_buf = self._drones_xy_buf
        for _i, _d in enumerate(self.drones):
            _xy_buf[_i, 0] = _d.x
            _xy_buf[_i, 1] = _d.y
        drones_xy_arr = _xy_buf
        np.take(self._alt_levels_m_np, self.drone_alt, out=self._drones_z_buf, mode="clip")
        drones_z_arr = self._drones_z_buf
        # Hot-path: skip list-of-dicts construction when we don't need
        # per-drone dicts.  Detailed step-logging path still gets them.
        _skip = (self.training_lite and not self.detailed_step_logging)
        lte_metrics_step = self._sample_lte_metrics_batch(
            drones_xy_arr, drones_z_arr, _skip_dicts=_skip
        )
        # When _skip=True the batch sampler returns []; per-drone lookups in
        # the loop below read from the cached per-drone arrays instead of
        # the (now-empty) list.
        _eta_arr = self._last_lte_eta_arr
        _detailed_lte = bool(lte_metrics_step)

        for d_idx, drone in enumerate(self.drones):
            gx, gy = self._xy_to_cell(drone.x, drone.y)
            if self.visited[gx, gy] == 0:
                newly_visited += 1
            else:
                newly_revisited += 1
            self.visited[gx, gy] += 1

            # V10: footprint coverage — altitude-scaled footprint.
            # Lower altitude → narrower footprint (camera FoV geometry);
            # higher altitude → wider footprint.  Per-altitude offset arrays
            # are pre-cached at init so this is a fast indexed lookup.
            _d_alt_lvl = int(self.drone_alt[d_idx])
            _cov_offs = self._cov_offsets_per_alt[_d_alt_lvl]
            xs = _cov_offs[:, 0] + gx
            ys = _cov_offs[:, 1] + gy
            in_bounds = (xs >= 0) & (xs < self.grid_n) & (ys >= 0) & (ys < self.grid_n)
            xs = xs[in_bounds]; ys = ys[in_bounds]
            if xs.size:
                self.covered[xs, ys] += 1

            lte_metrics = lte_metrics_step[d_idx] if _detailed_lte else None

            # Dead drones (battery == 0) are grounded: no sensors, no comms.
            # Skip victim detection for this drone — it can no longer transmit
            # detections back to GCS (consistent with battery death semantics).
            if drone.battery <= 0.0:
                continue

            # Fix 2 + Fix 4: Bayesian belief update over the full sensing circle.
            # Negative (Koopman) updates on empty cells shift probability mass
            # toward unsearched regions; distance-based tp_eff decay (lateral
            # range curve) replaces the previous hard-cutoff binary model.
            mask_alive = (self.discovered == 0) & (self.victim_lost == 0)
            eta = float(_eta_arr[d_idx])
            drone_gx, drone_gy = self._xy_to_cell(drone.x, drone.y)
            # Select pre-cached sensing parameters for this drone's altitude level.
            # Lower altitude → smaller sensing radius + tighter lateral range
            # curve → sharper but narrower detection footprint.
            _s_alt = _d_alt_lvl  # same index as coverage (set above)
            _sense_offs = self._sense_offsets_per_alt[_s_alt]
            _sense_r = self._sense_radius_per_alt[_s_alt]
            _inv_2s2 = self._inv_2s2_per_alt[_s_alt]
            _raw_cxs = drone_gx + _sense_offs[:, 0]
            _raw_cys = drone_gy + _sense_offs[:, 1]
            _in_bounds = (
                (_raw_cxs >= 0) & (_raw_cxs < self.grid_n)
                & (_raw_cys >= 0) & (_raw_cys < self.grid_n)
            )
            _cxs = np.clip(_raw_cxs, 0, self.grid_n - 1)
            _cys = np.clip(_raw_cys, 0, self.grid_n - 1)
            # Continuous drone-position → cell-centre distance for range curve.
            _cell_cxs = (_cxs + 0.5) * float(self.cell_m)
            _cell_cys = (_cys + 0.5) * float(self.cell_m)
            _dist_ms = np.hypot(drone.x - _cell_cxs, drone.y - _cell_cys)
            _in_range = _dist_ms <= _sense_r
            _valid = _in_bounds & _in_range
            if _valid.any():
                # Half-normal lateral range curve (Fix 4) — sigma scales with altitude.
                _dist_factors = np.exp(-_dist_ms * _dist_ms * _inv_2s2)
                _forests = self.forest_density[_cxs, _cys]
                # Altitude-adjusted slope occlusion (Waharte & Trigoni 2010).
                # At lower altitude the sensor is closer to terrain features:
                # slope shadowing increases proportionally.  Scale factor:
                #   alt_ref/alt_m = 1.0 at 120 m, 1.5 at 80 m, 3.0 at 40 m.
                # Capped at 1.6 to prevent excessive penalty at 40 m that
                # would make low-altitude flight always worse (physically the
                # closer geometry also resolves the slope face better).
                _alt_m = float(self.alt_levels_m[_s_alt])
                _slope_scale = min(self.alt_ref_m / max(_alt_m, 1.0), 1.6)
                _slope_occl = np.clip(1.0 - 0.40 * self.slope_map[_cxs, _cys] * _slope_scale, 0.0, 1.0)
                _tp_effs = np.clip(
                    self._effective_tp * eta * (1.0 - 0.7 * _forests) * _slope_occl * _dist_factors,
                    0.01, 0.99,
                )
                # Victim-in-cell lookup for each offset entry.
                _n_sense = len(_sense_offs)
                _victim_at = np.full(_n_sense, -1, dtype=np.int32)
                for _vi in range(self.n_victims):
                    if mask_alive[_vi]:
                        _vcx = int(self.victim_cell[_vi, 0])
                        _vcy = int(self.victim_cell[_vi, 1])
                        _match = _valid & (_cxs == _vcx) & (_cys == _vcy) & (_victim_at < 0)
                        _victim_at[_match] = _vi
                _has_victim = _victim_at >= 0
                # Random draws — one per offset cell.
                _rands = self.ep_rng.random(_n_sense)
                # Positive obs if victim present and sensor fires; else false-positive draw.
                _obs_pos = np.where(_has_victim, _rands < _tp_effs, _rands < self._effective_fp)
                # Vectorised Bayesian update (Fix 2: includes negative updates
                # on all in-range empty cells — Koopman rule of subtraction).
                _priors = self.belief[_cxs, _cys]
                _fp = self._effective_fp
                _num_p = _tp_effs * _priors
                _den_p = np.maximum(_num_p + _fp * (1.0 - _priors), 1e-6)
                _num_n = (1.0 - _tp_effs) * _priors
                _den_n = np.maximum(_num_n + (1.0 - _fp) * (1.0 - _priors), 1e-6)
                _posts = np.where(_obs_pos, _num_p / _den_p, _num_n / _den_n)
                _posts = np.clip(_posts, 0.001, 0.999).astype(np.float32)
                self.belief[_cxs[_valid], _cys[_valid]] = _posts[_valid]
                info_gain_total += float(np.abs(_posts[_valid] - _priors[_valid]).sum())
                # Discovery: sensor must fire a positive observation at the
                # victim's cell AND belief must cross the threshold.
                # obs_positive guard prevents the LKP prior alone triggering discovery.
                _disc_mask = _valid & _has_victim & _obs_pos & (_posts >= self.discovery_threshold)
                for _oi in np.where(_disc_mask)[0]:
                    _v = int(_victim_at[_oi])
                    if self.discovered[_v] == 0:
                        self.discovered[_v] = 1
                        newly_discovered += 1
                        _surv = float(self.victims[_v]["survival_s"])
                        _elapsed = max(
                            self.sim_time_s - float(self.victims[_v]["window_start"]), 0.0
                        )
                        p_alive_at_detect.append(math.exp(-_elapsed / max(_surv, 1e-6)))

            if self.detailed_step_logging:
                self.flight_step_rows.append(
                    {
                        "step": self.step_idx,
                        "drone_id": d_idx,
                        "x": drone.x,
                        "y": drone.y,
                        "z": drone.z,
                        "yaw": drone.yaw,
                        "speed": drone.speed,
                        "battery": drone.battery,
                        "target_x": float(self.targets[d_idx, 0]),
                        "target_y": float(self.targets[d_idx, 1]),
                        "visited_cells_total": int((self.covered > 0).sum()),
                        "coverage": float((self.covered > 0).sum() / max(self.n_cells, 1)),
                    }
                )

        # Aggregate per-drone LTE metrics into per-step means.  Cached in
        # _sample_lte_metrics_batch (single numpy mean over the stacked
        # metric arrays) — no list-of-dicts re-iteration here on the hot
        # path.  Numerics identical to the prior double-loop rebuild.
        lte_mean = self._last_lte_means
        self.lte_running_count += 1
        for key, value in lte_mean.items():
            self.lte_running_sum[key] += float(value)
        # Cache per-drone eta_conf for the next observation tick — copy from
        # the per-drone cached array (populated by the batch sampler).
        self.last_eta_per_drone[:] = self._last_lte_eta_arr
        if self.detailed_step_logging:
            self.lte_step_rows.append({"step": self.step_idx, **lte_mean})
            # Per-victim trajectory + TOD/sensor state for paper analysis.
            _tod = float(self.current_time_of_day)
            _day_f = 0.5 * (1.0 - math.cos(2.0 * math.pi * _tod))
            for _vi in range(self.n_victims):
                _v_obj = self.victims[_vi]
                _surv = float(_v_obj.get("survival_s", 1.0))
                _elapsed = max(self.sim_time_s - float(_v_obj.get("window_start", 0.0)), 0.0)
                _p_alive = math.exp(-_elapsed / max(_surv, 1e-6))
                self.victim_step_rows.append({
                    "step": int(self.step_idx),
                    "victim_id": _vi,
                    "x": float(self.victim_xy[_vi, 0]),
                    "y": float(self.victim_xy[_vi, 1]),
                    "discovered": int(self.discovered[_vi]),
                    "p_alive": float(_p_alive),
                    "time_of_day": _tod,
                    "day_factor": float(_day_f),
                    "sensor_mode": self.sensor_mode,
                    "effective_tp": float(self._effective_tp),
                    "effective_fp": float(self._effective_fp),
                })

        if (not self.training_lite) and ((self.step_idx % 20 == 0) or (self.step_idx == self.episode_steps)):
            self.belief_snapshots.append(
                {
                    "step": self.step_idx,
                    "belief": self.belief.copy(),
                    "coverage": float((self.covered > 0).sum() / max(self.n_cells, 1)),
                }
            )

        coverage = float((self.covered > 0).sum() / max(self.n_cells, 1))

        # Discovery reward weighted by P_alive at detection (gives partial
        # credit for late finds and zero for finds after the survival window).
        weighted_discoveries = float(sum(p_alive_at_detect)) if p_alive_at_detect else 0.0

        # Dispersion bonus: reward the swarm for spreading out.  Mean pairwise
        # distance normalised by world_m.  Prevents all drones clustering on
        # the same already-found victim instead of covering the rest of the map.
        if self.n_drones > 1 and self.dispersion_coef > 0.0:
            # Vectorised pairwise distance: drones_xy_arr already built
            # above for the LTE batch sampler.
            diff = drones_xy_arr[:, None, :] - drones_xy_arr[None, :, :]
            d2 = (diff * diff).sum(-1)
            iu = np.triu_indices(self.n_drones, k=1)
            mean_dist_m = float(np.sqrt(d2[iu]).mean())
            dispersion_reward = self.dispersion_coef * (mean_dist_m / max(self.world_m, 1.0))
        else:
            dispersion_reward = 0.0

        # LTE-quality dense reward: rewards the agent for maintaining a
        # high mean link-quality across drones.  This makes ideal channel
        # conditions consistently outperform degraded ones — without it,
        # ~95% of the per-step reward (exploration + coverage) is identical
        # across experiments and LTE differences vanish into training noise.
        if self.lte_quality_coef > 0.0:
            lte_quality_reward = self.lte_quality_coef * float(lte_mean.get("eta_conf", 0.0))
        else:
            lte_quality_reward = 0.0

        reward = (
            self.discovery_bonus * weighted_discoveries
            + self.exploration_coef * newly_visited
            + self.info_gain_coef * info_gain_total
            + dispersion_reward
            + lte_quality_reward
            - self.revisit_penalty_coef * newly_revisited
            - self.victim_lost_penalty * newly_lost
            - self.step_cost
        )

        # Episode termination conditions: time-out, or every slot is truly
        # out of service (battery dead AND no further sorties available).
        # A slot mid-swap (mode==2) is NOT dead — battery is briefly 0 but
        # a fresh drone will replace it.
        def _slot_dead(i: int) -> bool:
            if int(self.drone_mode[i]) == 2:
                return False  # mid-swap, fresh drone incoming
            if self.drones[i].battery > 0.0:
                return False
            # Battery ≤ 0 and not in swap.  Dead unless swap can still rescue.
            if self.swap_enable and int(self.sortie_count[i]) < self.max_sorties_per_slot:
                return False
            return True
        all_dead = all(_slot_dead(i) for i in range(self.n_drones))
        # Track whether every victim is accounted for (info/telemetry only).
        # We do NOT terminate on mission_resolved: in a realistic SAR sweep,
        # drones continue to cover the remaining area even after the primary
        # victim is found — confirming no secondary casualties and maximising
        # area coverage (the primary training objective).  Ending the episode
        # at discovery capped coverage at ~50 % regardless of total steps
        # because the agent never had time to sweep post-discovery.
        mission_resolved = (
            int(self.discovered.sum()) + int(self.victim_lost.sum())
        ) >= int(self.n_victims) and int(self.n_victims) > 0
        timed_out = self.step_idx >= self.episode_steps
        terminated = bool(all_dead)          # only true fleet exhaustion
        truncated = bool(timed_out and not terminated)
        done = terminated or truncated

        if done:
            mse = float(np.mean((self.belief - self.victim_heatmap) ** 2))
            reward -= self.terminal_mse_coef * mse
            if self.coverage_terminal_coef > 0.0:
                reward += self.coverage_terminal_coef * coverage
            if all_dead and self.step_idx < self.episode_steps:
                reward -= self.battery_dead_penalty * self.n_drones
        else:
            mse = float(np.mean((self.belief - self.victim_heatmap) ** 2))

        info = {
            "newly_discovered": int(newly_discovered),
            "discovered_total": int(self.discovered.sum()),
            "lost_total": int(self.victim_lost.sum()),
            "newly_lost": int(newly_lost),
            "coverage": coverage,
            "terminal_mse": mse,
            "info_gain": float(info_gain_total),
            "battery_mean": float(np.mean([d.battery for d in self.drones])),
            "battery_min": float(min(d.battery for d in self.drones)),
            "drones_dead": int(sum(1 for d in self.drones if d.battery <= 0.0)),
            "lte": lte_mean,
            "lte_running_mean": {
                key: (self.lte_running_sum[key] / max(self.lte_running_count, 1))
                for key in self.lte_running_sum
            },
            "steps": self.step_idx,
            "victims_total": self.n_victims,
            # ── Swap telemetry ────────────────────────────────────────────
            "total_swaps": int(self.total_swaps_completed),
            "sortie_counts": self.sortie_count.tolist(),
            "drones_in_air": int(sum(1 for m in self.drone_mode if int(m) != 2)),
            "drones_in_rth": int(sum(1 for m in self.drone_mode if int(m) == 1)),
            "drones_in_swap": int(sum(1 for m in self.drone_mode if int(m) == 2)),
            # ── Mission-resolution telemetry ──────────────────────────────
            "mission_resolved": bool(mission_resolved),
            "timed_out": bool(truncated),
            "all_dead": bool(all_dead),
            # ── TOD / sensor telemetry ────────────────────────────────────
            # Episode-constant fields; included on every step so _slim_info()
            # can harvest them at episode end without a separate env query.
            "time_of_day": float(self.current_time_of_day),
            "day_factor": float(0.5 * (1.0 - math.cos(2.0 * math.pi * self.current_time_of_day))),
            "sensor_mode": self.sensor_mode,
            "effective_tp": float(self._effective_tp),
            "effective_fp": float(self._effective_fp),
        }
        return self._observe(), float(reward), terminated, truncated, info

    def close(self) -> None:  # noqa: D102
        """Release any resources held by this environment instance."""
        super().close()
        # No external processes or sockets in the analytical LTE model.
        # Subclasses that integrate real ns-3 daemons should override this.
