"""Unit tests for env.domain_randomization."""

from __future__ import annotations

import numpy as np
import pytest

from env.domain_randomization import (
    MAX_PAYLOAD_KG,
    DomainRandomizationConfig,
    DomainRandomizer,
    ObservationDelayBuffer,
)


def test_default_config_is_a_no_randomization_point_mass():
    cfg = DomainRandomizationConfig()
    dr = DomainRandomizer(config=cfg, rng=np.random.default_rng(0))
    for _ in range(20):
        s = dr.sample()
        assert s.wind_speed_mps == 0.0
        assert s.battery_capacity_scale == 1.0
        assert s.gps_noise_xy_std_m == 0.0
        assert s.camera_latency_ms == 0.0


def test_mass_ceiling_enforced():
    with pytest.raises(ValueError):
        DomainRandomizationConfig(mass_kg_range=(1.0, MAX_PAYLOAD_KG + 0.01))


def test_mass_range_bounds_ordering_enforced():
    with pytest.raises(ValueError):
        DomainRandomizationConfig(mass_kg_range=(1.4, 1.2))


def test_full_range_never_exceeds_payload_ceiling():
    cfg = DomainRandomizationConfig.full_range()
    rng = np.random.default_rng(42)
    dr = DomainRandomizer(config=cfg, rng=rng)
    for _ in range(500):
        s = dr.sample()
        assert 0.0 <= s.mass_kg <= MAX_PAYLOAD_KG


def test_sample_values_within_configured_ranges():
    cfg = DomainRandomizationConfig.full_range()
    dr = DomainRandomizer(config=cfg, rng=np.random.default_rng(7))
    for _ in range(500):
        s = dr.sample()
        assert cfg.wind_speed_mps_range[0] <= s.wind_speed_mps <= cfg.wind_speed_mps_range[1]
        assert cfg.battery_capacity_scale_range[0] <= s.battery_capacity_scale <= cfg.battery_capacity_scale_range[1]
        assert cfg.gps_noise_xy_std_m_range[0] <= s.gps_noise_xy_std_m <= cfg.gps_noise_xy_std_m_range[1]
        assert cfg.camera_latency_ms_range[0] <= s.camera_latency_ms <= cfg.camera_latency_ms_range[1]


def test_px4_params_mapping():
    # Confirmed empirically (2026-07-03): SIM_WIND_SPEED/SIM_WIND_DIR and
    # SIM_GPS_XY_NOISE_DENSITY are not real PX4 parameters for this PX4
    # v1.15 + Gazebo Harmonic build at all (a full source search found no
    # matching PARAM_DEFINE anywhere), so px4_params() no longer attempts
    # them -- every attempt previously logged an "unknown param" error and
    # a multi-second retry-timeout on every episode reset for zero effect.
    cfg = DomainRandomizationConfig.full_range()
    dr = DomainRandomizer(config=cfg, rng=np.random.default_rng(3))
    s = dr.sample()
    assert s.px4_params() == {}


def test_observation_delay_buffer_zero_latency_is_passthrough():
    buf = ObservationDelayBuffer(dt_s=1.0, latency_ms=0.0)
    for i in range(5):
        out = buf.push_and_get(np.array([float(i)], dtype=np.float32))
        assert out[0] == pytest.approx(float(i))


def test_observation_delay_buffer_full_step_latency_lags_by_one_reading():
    buf = ObservationDelayBuffer(dt_s=1.0, latency_ms=1000.0)
    readings = [buf.push_and_get(np.array([float(i)], dtype=np.float32))[0] for i in range(4)]
    # First call has no history yet -> passes through; subsequent calls at
    # delay_frac=1.0 should return the *previous* reading exactly.
    assert readings[0] == pytest.approx(0.0)
    assert readings[1] == pytest.approx(0.0)
    assert readings[2] == pytest.approx(1.0)
    assert readings[3] == pytest.approx(2.0)


def test_observation_delay_buffer_partial_latency_blends():
    buf = ObservationDelayBuffer(dt_s=1.0, latency_ms=150.0)
    buf.push_and_get(np.array([0.0], dtype=np.float32))
    out = buf.push_and_get(np.array([1.0], dtype=np.float32))
    # delay_frac = 0.15 -> 0.85*current + 0.15*prev = 0.85*1 + 0.15*0 = 0.85
    assert out[0] == pytest.approx(0.85)


def test_observation_delay_buffer_reset_clears_history():
    buf = ObservationDelayBuffer(dt_s=1.0, latency_ms=500.0)
    buf.push_and_get(np.array([9.0], dtype=np.float32))
    buf.reset()
    out = buf.push_and_get(np.array([1.0], dtype=np.float32))
    # After reset, no history -> passthrough, not blended with the stale 9.0.
    assert out[0] == pytest.approx(1.0)
