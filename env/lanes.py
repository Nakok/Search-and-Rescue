"""The fixed lawnmower sweep: paper 2's non-learning baseline, and the flight stack's scripted fallback (``--controller lawnmower``).

One class, used by BOTH the evaluation (``ppo.eval_sar.LawnmowerBaseline``) and the flight coordinator (``deploy.fleet.coordinator``), so the baseline
the paper compares PPO with is the very planner that flies: each drone sweeps its own band of the square with parallel tracks, no messages between
drones, tracks no farther apart than the camera's guaranteed swath (2 x the coverage radius), looping when the band is done (paper 2, section 4.5:
"divides the grid into N strips with no inter-drone messages ... flies at a fixed [maximum] altitude to maximize its sensing footprint").
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np


class LanePlanner:
    """Boustrophedon over one drone's band of the square (``lane`` = its (y0, y1) edges), tracks at most ``spacing_m`` apart.

    The band is TILED: ceil(band / spacing) tracks, evenly spaced, each covering an equal strip, so the swaths meet at the band's edges. (Before
    2026-11-26 the tracks were placed at y0 + spacing/2, y0 + 3 spacing/2, ... and stopped short of y1: with six drones (833 m bands, 600 m swath)
    every band got ONE track, the outer 233 m of each band was never swept and the N = 6 sweep plateaued at 0.934 coverage -- the whole top row of
    the square was never searched -- while three drones covered 1.000.)"""

    def __init__(self, world_m: float, lane: Tuple[float, float], spacing_m: float, arrival_m: float,
                 margin_m: float = 2.0, base_y: Optional[float] = None) -> None:
        y0, y1 = lane
        width = float(y1) - float(y0)
        k = max(1, int(math.ceil(width / float(spacing_m) - 1e-9)))
        step = width / k
        ys = [float(y0) + step * (j + 0.5) for j in range(k)]
        if base_y is not None and ys[-1] < base_y:             # the strip lies wholly on the low side of the base: its first track is the one nearest the base
            ys = ys[::-1]
        self.ys = ys
        self.wps: List[Tuple[float, float]] = []
        for j, y in enumerate(ys):
            xs = (margin_m, world_m - margin_m) if j % 2 == 0 else (world_m - margin_m, margin_m)
            self.wps += [(xs[0], float(y)), (xs[1], float(y))]
        self.i = 0
        self.arrival_m = arrival_m

    def next_target(self, x: float, y: float) -> Tuple[float, float]:
        if math.hypot(self.wps[self.i][0] - x, self.wps[self.i][1] - y) <= self.arrival_m:
            self.i = (self.i + 1) % len(self.wps)
        return self.wps[self.i]


def swath_spacing_m(coverage_radius_m: float) -> float:
    """Largest track spacing: the camera's guaranteed swath, 2 x the coverage radius (never below 2 m). The coordinator's rule, unchanged."""
    return max(2.0 * float(coverage_radius_m), 2.0)


def band_planners(world_m: float, n_drones: int, coverage_radius_m: float, arrival_radius_m: float, base_y: Optional[float] = None) -> List[LanePlanner]:
    """One planner per drone: the square cut into ``n_drones`` equal bands, drone ``i`` sweeps band ``i`` (the coordinator's lanes). ``base_y``: where the base is, so a
    strip on its low side starts with the track nearest it instead of spending the sortie in transit (a strip on the high side already does)."""
    span = float(world_m) / n_drones
    return [LanePlanner(world_m, (i * span, (i + 1) * span), swath_spacing_m(coverage_radius_m), max(float(arrival_radius_m), 2.0), base_y=base_y)
            for i in range(n_drones)]
