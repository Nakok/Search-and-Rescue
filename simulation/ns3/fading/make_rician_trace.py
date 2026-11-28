"""A LENA fading trace (TraceFadingLossModel format) for an aerial UE in line of sight: Rician, not the EVA Rayleigh trace.

Model (documented assumptions, 3GPP TR 38.901 RMa LOS, Table 7.5-6):
  * Rician K-factor 7 dB (RMa LOS mean K): a fixed line-of-sight component + a diffuse part with 1/(K+1) of the power;
  * diffuse part: exponential power-delay profile, RMS delay spread 10^-7.49 s ~ 32 ns (RMa LOS lgDS mean), 8 taps, each tap Rayleigh with a
    Jakes (sum-of-sinusoids) Doppler spectrum;
  * maximum Doppler 42 Hz: 15 m/s at 847 MHz (the uplink carrier; the downlink at 806 MHz differs by 5 %, ignored);
  * LENA's format: one line per resource block (180 kHz apart, 100 lines = 20 MHz), 10,000 samples at 1 ms (10 s), values in dB; LENA draws a
    random start offset per link.

    python simulation/ns3/fading/make_rician_trace.py simulation/ns3/fading/fading_trace_RMaLOS_K7_42Hz.fad
"""
from __future__ import annotations

import sys

import numpy as np

K_DB, DS_S, FD_HZ = 7.0, 10 ** -7.49, 42.0
N_RB, N_T, DT, RB_HZ, N_TAPS, N_SIN = 100, 10_000, 1e-3, 180e3, 8, 32


def main(out: str, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    k = 10 ** (K_DB / 10)
    tau = np.arange(N_TAPS) * DS_S * 0.75                                   # taps 0 .. ~5 DS
    p = np.exp(-tau / DS_S)
    p /= p.sum()
    t = np.arange(N_T) * DT
    f = (np.arange(N_RB) - N_RB / 2) * RB_HZ
    h = np.full((N_RB, N_T), np.sqrt(k / (k + 1)), dtype=np.complex128)    # LOS (its Doppler phase drops out of |H|^2)
    for l in range(N_TAPS):
        alpha = rng.uniform(0, 2 * np.pi, N_SIN)                            # arrival angles
        phi = rng.uniform(0, 2 * np.pi, N_SIN)
        g = np.exp(1j * (2 * np.pi * FD_HZ * np.cos(alpha)[:, None] * t[None, :] + phi[:, None])).sum(0) / np.sqrt(N_SIN)
        h += np.sqrt(p[l] / (k + 1)) * g[None, :] * np.exp(-2j * np.pi * f * tau[l])[:, None]
    db = 10 * np.log10(np.abs(h) ** 2)
    with open(out, "w") as fh:
        for row in db:
            fh.write(" ".join(f"{v:.5g}" for v in row) + " \n")
    lin = np.abs(h) ** 2
    print(f"{out}: mean power {lin.mean():.3f} (1.0 expected), dB p1 {np.percentile(db, 1):.2f} median {np.median(db):.2f} p99 {np.percentile(db, 99):.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
