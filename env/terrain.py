"""Elevation-field generation, shared by the sensor occlusion model in
``analytical_env.py`` (forest-treeline correlation, slope-based POD
attenuation) — split out of the deleted victim-mobility module since terrain
generation is independent of whether a victim moves.
"""

from __future__ import annotations

import numpy as np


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
    Produces the forest-treeline correlation and slope-occlusion inputs
    consumed by ``AnalyticalDetectionEnv.__init__`` (see its comments for how
    each is derived from this field).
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
