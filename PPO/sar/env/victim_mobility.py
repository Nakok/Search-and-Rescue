"""Mobile victim model: behaviour-driven random process for lost-person motion.

Each victim is assigned one of 6 behaviours at episode reset, sampled from a
configurable probability distribution.  Per-step motion is then a random
process driven by:

  - behaviour type (stationary, linear-feature follow, straight-line, wander,
    climbing, retrace).
  - terrain (forest density AND slope both slow movement; elevation drives
    climbing).
  - time-of-day (night raises stationary share and scales speed down).

Behaviour catalogue (informed by lost-person SAR literature, e.g. Koester
2008 "Lost Person Behavior"):
  - STATIONARY       — injured, exhausted, sheltering.
  - LINEAR_FEATURE   — follow nearest trail / river / road.
  - STRAIGHT_LINE    — hold a constant compass bearing.
  - WANDER           — disoriented random walk biased by terrain friction.
  - CLIMBING         — ascend toward the nearest local high point.
  - RETRACE          — return toward the last-known location (spawn point).

Outputs: per-step position update for every victim.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np


BEHAVIOR_STATIONARY = "stationary"
BEHAVIOR_LINEAR_FEATURE = "linear_feature"
BEHAVIOR_STRAIGHT_LINE = "straight_line"
BEHAVIOR_WANDER = "wander"
BEHAVIOR_CLIMBING = "climbing"
BEHAVIOR_RETRACE = "retrace"

ALL_BEHAVIORS: Tuple[str, ...] = (
    BEHAVIOR_STATIONARY,
    BEHAVIOR_LINEAR_FEATURE,
    BEHAVIOR_STRAIGHT_LINE,
    BEHAVIOR_WANDER,
    BEHAVIOR_CLIMBING,
    BEHAVIOR_RETRACE,
)

DEFAULT_BEHAVIOR_PROBS: Dict[str, float] = {
    BEHAVIOR_STATIONARY: 0.20,
    BEHAVIOR_LINEAR_FEATURE: 0.20,
    BEHAVIOR_STRAIGHT_LINE: 0.15,
    BEHAVIOR_WANDER: 0.20,
    BEHAVIOR_CLIMBING: 0.10,
    BEHAVIOR_RETRACE: 0.15,
}

# Baseline ground speed per behaviour (metres / second).
# Calibrated to realistic lost-person motion: ~0.3-0.8 m/s ground speed
# (1-3 km/h walking pace, slower than able-bodied 1.4 m/s).
DEFAULT_SPEEDS_MPS: Dict[str, float] = {
    BEHAVIOR_STATIONARY: 0.0,
    BEHAVIOR_LINEAR_FEATURE: 0.6,
    BEHAVIOR_STRAIGHT_LINE: 0.6,
    BEHAVIOR_WANDER: 0.3,
    BEHAVIOR_CLIMBING: 0.5,
    BEHAVIOR_RETRACE: 0.7,
}


def make_elevation_map(grid_n: int, seed: int) -> np.ndarray:
    """Multi-octave fractional Brownian motion elevation field in [0, 1].

    Three octaves with amplitude weights 0.60 / 0.30 / 0.10 at coarse
    resolutions of 3, 7, and 13 cells produce terrain with:
      - Large-scale ridgelines and valley systems (dominant 0.60 octave,
        ~1.67 km feature scale on a 5 km map).
      - Subsidiary ridges and saddle points (0.30 octave, ~714 m scale).
      - Local topographic roughness (0.10 octave, ~385 m scale).

    This multi-octave approach is the standard fractional Brownian motion
    (fBm) terrain synthesis method (Mandelbrot 1975; Fournier et al. 1982).
    Compared to the previous single-octave model it produces:
      - Realistic ridgeline / valley contrast used by the CLIMBING behaviour.
      - Natural gradient channels for terrain-aware river routing.
      - Spatially correlated open-summit / forested-valley zones after the
        treeline correction applied in NS3GymDetectionEnv.__init__.
    """
    rng = np.random.default_rng(seed)
    result = np.zeros((grid_n, grid_n), dtype=np.float32)
    # Octave definitions: (coarse_resolution, amplitude_weight)
    for coarse_n, weight in ((3, 0.60), (7, 0.30), (13, 0.10)):
        coarse = rng.uniform(0.0, 1.0, size=(coarse_n, coarse_n)).astype(np.float32)
        reps = max(grid_n // coarse_n + 1, 1)
        dense = np.repeat(np.repeat(coarse, reps, axis=0), reps, axis=1)
        if dense.shape[0] < grid_n:
            pad = grid_n - dense.shape[0]
            dense = np.pad(dense, ((0, pad), (0, pad)), mode="edge")
        dense = dense[:grid_n, :grid_n].copy()
        # 4-pass diffusion smoothing per octave for natural spatial correlation.
        for _ in range(4):
            dense = (
                0.4 * dense
                + 0.15 * np.roll(dense, 1, axis=0)
                + 0.15 * np.roll(dense, -1, axis=0)
                + 0.15 * np.roll(dense, 1, axis=1)
                + 0.15 * np.roll(dense, -1, axis=1)
            )
        result += weight * dense
    lo = float(result.min())
    hi = float(result.max())
    if hi > lo:
        result = (result - lo) / (hi - lo)
    return result.astype(np.float32)


def make_linear_features(
    grid_n: int,
    n_features: int,
    seed: int,
    elevation: np.ndarray | None = None,
) -> np.ndarray:
    """Stamp ``n_features`` terrain-aware linear features on the grid.

    When *elevation* is provided the routing is physically motivated:

      - ``ceil(n_features / 2)`` **rivers**: steepest-descent walk from a
        high-elevation edge cell toward the valley bottom.  Biased to start
        from high-elevation boundary cells so rivers originate in the
        mountains (Hack 1957 stream-network geometry; rivers are gravity-
        driven). Rivers stop at local minima (lakes) or the world boundary.

      - ``floor(n_features / 2)`` **roads**: greedy minimum-slope-cost path
        connecting random near-midpoint pairs on opposite edges.  Roads
        avoid steep terrain to minimise construction cost and travel effort
        (Tobler's hiking function; roads built through passes, not over
        peaks).  Slope penalty coefficient = 15 × raw gradient.

    When *elevation* is ``None`` the function falls back to straight-line
    polylines (original behaviour — backward-compatible with tests that
    construct VictimMobilityModel without passing elevation).

    Returns a binary float32 mask (1.0 on a feature cell, 0.0 elsewhere).
    """
    rng = np.random.default_rng(seed)
    out = np.zeros((grid_n, grid_n), dtype=np.float32)
    n_f = max(int(n_features), 0)
    if n_f == 0:
        return out

    if elevation is None:
        # ── Backward-compatible straight polylines ──────────────────────
        for _ in range(n_f):
            side_a = int(rng.integers(0, 4))
            side_b = (side_a + 2) % 4
            # Endpoint helper — must close over the *current* rng state.
            def _ep(side: int, _r: np.random.Generator = rng) -> Tuple[int, int]:
                if side == 0:
                    return int(_r.integers(0, grid_n)), 0
                if side == 1:
                    return grid_n - 1, int(_r.integers(0, grid_n))
                if side == 2:
                    return int(_r.integers(0, grid_n)), grid_n - 1
                return 0, int(_r.integers(0, grid_n))
            ax, ay = _ep(side_a)
            bx, by = _ep(side_b)
            steps = max(abs(bx - ax), abs(by - ay)) + 1
            xs = np.linspace(ax, bx, steps).astype(np.int32)
            ys = np.linspace(ay, by, steps).astype(np.int32)
            xs = np.clip(xs, 0, grid_n - 1)
            ys = np.clip(ys, 0, grid_n - 1)
            out[xs, ys] = 1.0
        return out

    # ── Terrain-aware routing ────────────────────────────────────────────
    n_rivers = (n_f + 1) // 2   # ceil — rivers
    n_roads  = n_f // 2         # floor — roads
    card = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # 4-connected cardinal dirs

    # --- Rivers: steepest-descent from high-elevation edge cells ---------
    for _ in range(n_rivers):
        side = int(rng.integers(0, 4))
        # Build all candidate edge cells for this side.
        edge_cells: List[Tuple[int, int]] = [
            (k, 0)          if side == 0 else
            (grid_n - 1, k) if side == 1 else
            (k, grid_n - 1) if side == 2 else
            (0, k)
            for k in range(grid_n)
        ]
        # Probability proportional to elevation so rivers start high up.
        elev_vals = np.array([float(elevation[cx, cy]) for cx, cy in edge_cells])
        probs = elev_vals - elev_vals.min() + 1e-6
        probs /= probs.sum()
        idx = int(rng.choice(len(edge_cells), p=probs))
        cur_x, cur_y = edge_cells[idx]
        visited: set = set()
        for _ in range(grid_n * 5):
            out[cur_x, cur_y] = 1.0
            visited.add((cur_x, cur_y))
            best_e = float(elevation[cur_x, cur_y])
            best_next: Tuple[int, int] | None = None
            for dx, dy in card:
                nx, ny = cur_x + dx, cur_y + dy
                if 0 <= nx < grid_n and 0 <= ny < grid_n and (nx, ny) not in visited:
                    e = float(elevation[nx, ny])
                    if e < best_e:
                        best_e = e
                        best_next = (nx, ny)
            if best_next is None:
                break   # local minimum — river forms a lake
            cur_x, cur_y = best_next
            if cur_x in (0, grid_n - 1) or cur_y in (0, grid_n - 1):
                out[cur_x, cur_y] = 1.0
                break   # reached the world boundary

    # --- Roads: greedy minimum-slope-cost path between midpoint pairs ----
    for _ in range(n_roads):
        side_a = int(rng.integers(0, 4))
        side_b = (side_a + 2) % 4
        half = grid_n // 2
        span = max(half // 2, 1)

        def _mid(side: int) -> Tuple[int, int]:
            off = int(rng.integers(-span, span + 1))
            pos = max(0, min(grid_n - 1, half + off))
            if side == 0:   return pos, 0
            if side == 1:   return grid_n - 1, pos
            if side == 2:   return pos, grid_n - 1
            return 0, pos

        ax, ay = _mid(side_a)
        bx, by = _mid(side_b)
        cur_x, cur_y = ax, ay
        out[cur_x, cur_y] = 1.0
        for _ in range(grid_n * 5):
            if cur_x == bx and cur_y == by:
                break
            best_score = float("inf")
            best_step: Tuple[int, int] | None = None
            for ddx in (-1, 0, 1):
                for ddy in (-1, 0, 1):
                    if ddx == 0 and ddy == 0:
                        continue
                    nx, ny = cur_x + ddx, cur_y + ddy
                    if not (0 <= nx < grid_n and 0 <= ny < grid_n):
                        continue
                    # Cost = Manhattan distance to target + 15 × slope magnitude.
                    # Factor 15 makes a 0.07-normalised slope unit cost equal to
                    # ~1 grid cell of distance — enough to route around all but
                    # the most direct paths over steep terrain.
                    dist = abs(nx - bx) + abs(ny - by)
                    slope = abs(float(elevation[nx, ny]) - float(elevation[cur_x, cur_y]))
                    score = dist + slope * 15.0
                    if score < best_score:
                        best_score = score
                        best_step = (nx, ny)
            if best_step is None:
                break
            cur_x, cur_y = best_step
            out[cur_x, cur_y] = 1.0
    return out


class VictimMobilityModel:
    """Per-victim random-process motion model.

    Lifecycle:
      1. Construct once with terrain + linear-feature maps.
      2. Call ``assign(positions)`` at the start of every episode after
         victims are spawned — this samples a behaviour per victim,
         captures origins for retrace, and chooses straight-line bearings.
      3. Call ``step(positions, alive_mask)`` each simulation tick to get
         updated positions.  Detected / lost victims (``alive_mask=False``)
         freeze in place.
    """

    def __init__(
        self,
        n_victims: int,
        world_m: float,
        cell_m: float,
        forest_density: np.ndarray,
        elevation: np.ndarray,
        linear_features: np.ndarray,
        slope_map: np.ndarray | None = None,
        behavior_probs: Dict[str, float] | None = None,
        speeds_mps: Dict[str, float] | None = None,
        rng: np.random.Generator | None = None,
        time_of_day: float = 0.5,
        dt_s: float = 1.0,
        enabled: bool = True,
    ) -> None:
        self.n = int(n_victims)
        self.world_m = float(world_m)
        self.cell_m = float(cell_m)
        self.grid_n = int(forest_density.shape[0])
        if elevation.shape != forest_density.shape:
            raise ValueError("elevation and forest_density must share shape")
        if linear_features.shape != forest_density.shape:
            raise ValueError("linear_features and forest_density must share shape")
        self.forest = forest_density.astype(np.float32, copy=False)
        self.elevation = elevation.astype(np.float32, copy=False)
        self.linear = linear_features.astype(np.float32, copy=False)
        # Normalised slope map [0, 1] — same grid as forest/elevation.
        # Used to apply Tobler-style slope friction: steep terrain slows victims
        # by up to 50% (consistent with the slope occlusion model in the POD
        # sensor model).  Optional: None disables slope friction.
        if slope_map is not None and slope_map.shape != forest_density.shape:
            raise ValueError("slope_map and forest_density must share shape")
        self.slope: np.ndarray | None = (
            slope_map.astype(np.float32, copy=False) if slope_map is not None else None
        )
        self.dt_s = float(dt_s)
        self.time_of_day = float(np.clip(time_of_day, 0.0, 1.0))
        self.enabled = bool(enabled)

        probs_in = dict(behavior_probs) if behavior_probs else dict(DEFAULT_BEHAVIOR_PROBS)
        # Use canonical ordering so RNG draws are reproducible.
        self._behavior_keys: List[str] = list(ALL_BEHAVIORS)
        vals = np.asarray(
            [max(float(probs_in.get(k, 0.0)), 0.0) for k in self._behavior_keys],
            dtype=np.float64,
        )
        s = float(vals.sum())
        if s <= 0.0:
            vals = np.zeros_like(vals)
            vals[self._behavior_keys.index(BEHAVIOR_STATIONARY)] = 1.0
            s = 1.0
        self._behavior_probs = vals / s

        self.speeds = dict(DEFAULT_SPEEDS_MPS)
        if speeds_mps:
            self.speeds.update({k: float(v) for k, v in speeds_mps.items()})

        self.rng = rng if rng is not None else np.random.default_rng()

        # Per-victim state (populated by assign()).
        self.behavior: List[str] = [BEHAVIOR_STATIONARY] * self.n
        self.bearing: np.ndarray = np.zeros(self.n, dtype=np.float32)
        self.origin_xy: np.ndarray = np.zeros((self.n, 2), dtype=np.float32)
        self.retrace_target: np.ndarray = np.zeros((self.n, 2), dtype=np.float32)
        self._speed_mps: np.ndarray = np.zeros(self.n, dtype=np.float32)

    # ──────────────────────────────────────────────────────────────────────
    def assign(self, victim_positions: np.ndarray) -> List[str]:
        """Sample per-victim behaviour and capture origin positions.

        Time-of-day modulation:
          - ``day_factor = (1 - cos(2π · tod)) / 2`` in [0, 1].
            tod=0.5 (noon) → 1.0 (use configured probs).
            tod=0 or 1 (midnight) → 0.0 (force stationary).
          - Speed envelope = 0.3 + 0.7 · day_factor (night runs at 30 % speed).
        """
        if not self.enabled:
            self.behavior = [BEHAVIOR_STATIONARY] * self.n
            self.origin_xy = victim_positions.astype(np.float32).copy()
            self.retrace_target = self.origin_xy.copy()
            self.bearing = np.zeros(self.n, dtype=np.float32)
            self._speed_mps = np.zeros(self.n, dtype=np.float32)
            return list(self.behavior)

        day_factor = 0.5 * (1.0 - math.cos(2.0 * math.pi * self.time_of_day))
        # Blend configured distribution with a stationary-only night dist.
        night_probs = np.zeros_like(self._behavior_probs)
        night_probs[self._behavior_keys.index(BEHAVIOR_STATIONARY)] = 1.0
        probs = day_factor * self._behavior_probs + (1.0 - day_factor) * night_probs
        s = float(probs.sum())
        probs = probs / s if s > 0.0 else self._behavior_probs

        self.behavior = [
            self._behavior_keys[int(self.rng.choice(len(self._behavior_keys), p=probs))]
            for _ in range(self.n)
        ]
        self.bearing = self.rng.uniform(0.0, 2.0 * math.pi, size=self.n).astype(np.float32)
        self.origin_xy = victim_positions.astype(np.float32).copy()
        self.retrace_target = self.origin_xy.copy()

        tod_scale = 0.3 + 0.7 * day_factor
        for i, b in enumerate(self.behavior):
            self._speed_mps[i] = float(self.speeds.get(b, 0.0)) * tod_scale
        return list(self.behavior)

    # ──────────────────────────────────────────────────────────────────────
    def step(self, positions: np.ndarray, alive_mask: np.ndarray) -> np.ndarray:
        """Advance victim positions one tick.  Returns updated [N, 2] array.

        Detected or expired victims (``alive_mask[i] == 0``) stay put.
        """
        if not self.enabled or self.n == 0:
            return positions
        new_pos = positions.astype(np.float32, copy=True)
        for i in range(self.n):
            if not bool(alive_mask[i]):
                continue
            spd = float(self._speed_mps[i])
            if spd <= 0.0:
                continue
            b = self.behavior[i]
            x = float(positions[i, 0])
            y = float(positions[i, 1])
            # Terrain friction: dense forest AND steep slope both slow movement.
            # Forest factor: 1 − 0.60 × density  →  range [0.40, 1.00]
            #   (60% max slow-down for impenetrable thicket).
            # Slope factor:  1 − 0.50 × norm_slope → range [0.50, 1.00]
            #   Tobler (1993) hiking function gives ≈50% speed reduction at
            #   a 30° slope (≡ norm_slope ≈ 1.0 on our 0.5-normalised scale).
            # Combined minimum (dense thicket on cliff): 0.40 × 0.50 = 0.20
            # i.e. victim crawls at 20% of base speed — physically plausible.
            gx, gy = self._cell(x, y)
            terr = 1.0 - 0.6 * float(self.forest[gx, gy])  # 0.40 … 1.00
            if self.slope is not None:
                terr *= 1.0 - 0.5 * float(self.slope[gx, gy])  # 0.50 … 1.00

            if b == BEHAVIOR_STRAIGHT_LINE:
                dx = spd * math.cos(float(self.bearing[i]))
                dy = spd * math.sin(float(self.bearing[i]))
            elif b == BEHAVIOR_LINEAR_FEATURE:
                dx, dy = self._along_linear(x, y, spd, i)
            elif b == BEHAVIOR_WANDER:
                # Ornstein–Uhlenbeck-style biased random walk.
                # 1. Persist a slowly-drifting heading (self.bearing) so the
                #    victim does not teleport direction every tick — matches
                #    the auto-correlated bearing of a disoriented walker.
                # 2. Bias the heading update toward the open-terrain direction
                #    (away from the local forest-density gradient): a lost
                #    person physically pushes through gaps rather than dense
                #    cover, so steps preferentially align with reduced
                #    forest resistance.  This is the "terrain friction bias"
                #    promised by the module docstring.
                # κ = 0.6 ⇒ ~half the bearing comes from the previous
                # heading; σ = 0.6 rad ⇒ moderate per-tick jitter.
                fx = self._grad(self.forest, gx, gy, axis=0)
                fy = self._grad(self.forest, gx, gy, axis=1)
                gnorm = math.hypot(fx, fy)
                if gnorm > 1e-6:
                    # Step toward LOWER forest density (open ground).
                    bias_ang = math.atan2(-fy / gnorm, -fx / gnorm)
                else:
                    bias_ang = float(self.bearing[i])
                noise = float(self.rng.normal(0.0, 0.6))
                # Circular-mean blend of previous heading and bias heading.
                cur_c = math.cos(float(self.bearing[i]))
                cur_s = math.sin(float(self.bearing[i]))
                bias_c = math.cos(bias_ang)
                bias_s = math.sin(bias_ang)
                # 60 % previous heading, 40 % open-terrain bias.
                blend_c = 0.6 * cur_c + 0.4 * bias_c
                blend_s = 0.6 * cur_s + 0.4 * bias_s
                ang = math.atan2(blend_s, blend_c) + noise
                self.bearing[i] = ang
                dx = spd * math.cos(ang)
                dy = spd * math.sin(ang)
            elif b == BEHAVIOR_CLIMBING:
                dx, dy = self._uphill(x, y, spd)
            elif b == BEHAVIOR_RETRACE:
                tx = float(self.retrace_target[i, 0])
                ty = float(self.retrace_target[i, 1])
                vx = tx - x
                vy = ty - y
                d = math.hypot(vx, vy)
                if d > 1e-3:
                    dx = spd * vx / d
                    dy = spd * vy / d
                else:
                    dx = 0.0
                    dy = 0.0
            else:  # STATIONARY or unknown
                dx = 0.0
                dy = 0.0

            # Apply terrain friction × dt.
            dx *= terr * self.dt_s
            dy *= terr * self.dt_s
            nx = x + dx
            ny = y + dy
            # Reflect at world boundaries.  We flip each axis independently
            # using the cos/sin components of the bearing — this gives the
            # correct symmetric reflection at corners (where BOTH axes cross
            # the boundary in the same step).  The previous implementation
            # applied (π − bearing) on x-crossings AND (−bearing) on
            # y-crossings sequentially, producing the wrong post-corner
            # bearing (−π − θ instead of π − θ) which broke straight-line
            # determinism near the world edges.
            cos_b = math.cos(float(self.bearing[i]))
            sin_b = math.sin(float(self.bearing[i]))
            reflected = False
            if nx < 0.0:
                nx = -nx
                cos_b = -cos_b
                reflected = True
            elif nx > self.world_m:
                nx = 2.0 * self.world_m - nx
                cos_b = -cos_b
                reflected = True
            if ny < 0.0:
                ny = -ny
                sin_b = -sin_b
                reflected = True
            elif ny > self.world_m:
                ny = 2.0 * self.world_m - ny
                sin_b = -sin_b
                reflected = True
            if reflected:
                self.bearing[i] = math.atan2(sin_b, cos_b)
            new_pos[i, 0] = nx
            new_pos[i, 1] = ny
        return new_pos

    # ──────────────────────────────────────────────────────────────────────
    def _cell(self, x: float, y: float) -> Tuple[int, int]:
        gn = self.grid_n - 1
        cm = self.cell_m
        gx = int(x // cm)
        gy = int(y // cm)
        if gx < 0:
            gx = 0
        elif gx > gn:
            gx = gn
        if gy < 0:
            gy = 0
        elif gy > gn:
            gy = gn
        return gx, gy

    def _uphill(self, x: float, y: float, spd: float) -> Tuple[float, float]:
        """Head toward the highest elevation cell in the 3×3 neighbourhood."""
        gx, gy = self._cell(x, y)
        best = float(self.elevation[gx, gy])
        bx, by = gx, gy
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nx = gx + dx
                ny = gy + dy
                if 0 <= nx < self.grid_n and 0 <= ny < self.grid_n:
                    v = float(self.elevation[nx, ny])
                    if v > best:
                        best = v
                        bx, by = nx, ny
        tx = (bx + 0.5) * self.cell_m
        ty = (by + 0.5) * self.cell_m
        vx = tx - x
        vy = ty - y
        d = math.hypot(vx, vy)
        if d < 1e-3:
            return 0.0, 0.0
        return spd * vx / d, spd * vy / d

    def _along_linear(self, x: float, y: float, spd: float, idx: int) -> Tuple[float, float]:
        """Follow the nearest linear feature with direction persistence.

        The victim maintains a heading ``self.bearing[idx]`` along the
        feature.  On a feature cell we move tangent to the feature gradient
        and align the tangent direction (±) with the persisted heading so
        a victim does not flip direction every step.  Off-feature we move
        toward the nearest feature cell within 3 cells.  The heading is
        updated after each step so the walk smoothly tracks curving
        features and continues in the same direction after a brief gap.
        """
        gx, gy = self._cell(x, y)
        if self.linear[gx, gy] > 0.5:
            gxg = self._grad(self.linear, gx, gy, axis=0)
            gyg = self._grad(self.linear, gx, gy, axis=1)
            tx_dir = -gyg
            ty_dir = gxg
            n = math.hypot(tx_dir, ty_dir)
            if n < 1e-6:
                # Feature blob with zero local gradient — keep current bearing.
                br = float(self.bearing[idx])
                return spd * math.cos(br), spd * math.sin(br)
            tx_dir /= n
            ty_dir /= n
            # Choose tangent sign that best matches the persisted heading,
            # giving smooth along-feature motion instead of stochastic flips.
            br = float(self.bearing[idx])
            dot = tx_dir * math.cos(br) + ty_dir * math.sin(br)
            if dot < 0.0:
                tx_dir = -tx_dir
                ty_dir = -ty_dir
            # Update bearing to the chosen tangent so curvature is tracked.
            self.bearing[idx] = math.atan2(ty_dir, tx_dir)
            return spd * tx_dir, spd * ty_dir
        # Search outward for nearest feature cell.  A radius of 5 cells
        # (1000 m) is needed to reach a feature from dead zones: with 4
        # linear features spanning a 25-cell world, the mean distance to
        # the nearest feature is ~600–800 m; a 3-cell (600 m) radius left
        # ~60% of victim starts unable to find any feature and effectively
        # degrading to STRAIGHT_LINE behaviour.
        best_d2 = -1
        bx, by = -1, -1
        for r in range(1, 6):   # 1..5 cells = up to 1000 m search radius
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if max(abs(dx), abs(dy)) != r:
                        continue
                    nx = gx + dx
                    ny = gy + dy
                    if 0 <= nx < self.grid_n and 0 <= ny < self.grid_n and self.linear[nx, ny] > 0.5:
                        d2 = dx * dx + dy * dy
                        if best_d2 < 0 or d2 < best_d2:
                            best_d2 = d2
                            bx, by = nx, ny
            if best_d2 >= 0:
                break
        if best_d2 < 0:
            # No feature within 3 cells — continue along persisted heading.
            br = float(self.bearing[idx])
            return spd * math.cos(br), spd * math.sin(br)
        tx = (bx + 0.5) * self.cell_m
        ty = (by + 0.5) * self.cell_m
        vx = tx - x
        vy = ty - y
        d = math.hypot(vx, vy)
        if d < 1e-3:
            return 0.0, 0.0
        # Persist the approach heading so we resume along the feature.
        self.bearing[idx] = math.atan2(vy, vx)
        return spd * vx / d, spd * vy / d

    @staticmethod
    def _grad(field: np.ndarray, gx: int, gy: int, axis: int) -> float:
        gn = field.shape[0]
        if axis == 0:
            x0 = max(gx - 1, 0)
            x1 = min(gx + 1, gn - 1)
            return float(field[x1, gy] - field[x0, gy])
        y0 = max(gy - 1, 0)
        y1 = min(gy + 1, gn - 1)
        return float(field[gx, y1] - field[gx, y0])
