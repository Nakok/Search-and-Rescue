"""Tests for MavsdkBridge telemetry-health hardening (2026-07-06).

Stage-3 fine-tune on the real PX4/Gazebo/ns-3 stack produced a cross-cluster
traceback STORM: the telemetry subscription loops (_odometry/_battery/
_flight_mode_loop) ran as fire-and-forget asyncio tasks with no error
handling, so when the mavsdk gRPC socket closed (PX4/gz or mavsdk_server
dying) each died as an uncaught "Task exception was never retrieved". These
tests lock in the fix: a closed/ended stream is caught, logged ONCE, and marks
the bridge unhealthy so the env restarts+reconnects; arm() retries a transient
COMMAND_DENIED. No live PX4 needed -- the async surfaces are mocked.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from px4.gazebo_env import MavsdkBridge
from px4.launcher import InstanceAddress


def make_bridge() -> MavsdkBridge:
    # detailed_logging=False -> no file I/O; we never connect (mock the loops).
    return MavsdkBridge(InstanceAddress(node_id="testnode", slot=0))


class _RpcClosed(Exception):
    """Stand-in for grpc.aio.AioRpcError('Socket closed')."""


# ── telemetry-loop guard ─────────────────────────────────────────────────

def test_guarded_catches_stream_error_and_marks_unhealthy(capsys):
    b = make_bridge()
    b._telemetry_alive = True  # as if the loops had started

    async def dying_loop():
        raise _RpcClosed("Socket closed")

    asyncio.run(b._guarded("odometry", dying_loop))
    assert b._telemetry_alive is False
    assert b.is_healthy() is False
    out = capsys.readouterr().out
    assert "telemetry closed" in out and "odometry" in out


def test_guarded_normal_stream_end_also_marks_dead():
    b = make_bridge()
    b._telemetry_alive = True

    async def ending_loop():
        return  # async-for fell through: server closed the stream gracefully

    asyncio.run(b._guarded("flight_mode", ending_loop))
    assert b._telemetry_alive is False


def test_guarded_logs_once_across_multiple_loop_deaths(capsys):
    b = make_bridge()
    b._telemetry_alive = True

    async def dying():
        raise _RpcClosed("Socket closed")

    asyncio.run(b._guarded("odometry", dying))     # first: logs
    asyncio.run(b._guarded("battery", dying))      # already dead: silent
    asyncio.run(b._guarded("flight_mode", dying))  # already dead: silent
    assert capsys.readouterr().out.count("telemetry closed") == 1


def test_cancelled_propagates_and_is_not_a_failure():
    b = make_bridge()
    b._telemetry_alive = True

    async def cancelled_loop():
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(b._guarded("odometry", cancelled_loop))
    # A deliberate close()-driven cancellation must NOT read as an unhealthy
    # bridge (it is a clean shutdown, not a socket drop).
    assert b._telemetry_alive is True


# ── is_healthy staleness ─────────────────────────────────────────────────

def test_is_healthy_false_when_not_started():
    assert make_bridge().is_healthy() is False  # _telemetry_alive defaults False


def test_is_healthy_true_when_alive_and_fresh():
    b = make_bridge()
    b._telemetry_alive = True
    with b._lock:
        b._state["sim_time_s"] = time.monotonic()
    assert b.is_healthy() is True


def test_is_healthy_true_before_first_odometry_message():
    b = make_bridge()
    b._telemetry_alive = True  # connected, sim_time_s still 0.0 (no odometry yet)
    assert b.is_healthy() is True


def test_is_healthy_false_when_cache_is_stale():
    b = make_bridge()
    b._telemetry_alive = True
    b._telemetry_stale_s = 10.0
    with b._lock:
        b._state["sim_time_s"] = time.monotonic() - 100.0  # wedged stream
    assert b.is_healthy() is False


# ── arm() retry on transient COMMAND_DENIED ──────────────────────────────

def _fake_system(arm_behavior):
    class _Action:
        async def arm(self):
            arm_behavior()

    class _Health:
        is_armable = True

    class _Telemetry:
        async def health(self):
            yield _Health()

    class _System:
        action = _Action()
        telemetry = _Telemetry()

    return _System()


def test_arm_with_retry_succeeds_after_transient_denials():
    b = make_bridge()
    calls = {"n": 0}

    def behavior():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("COMMAND_DENIED")  # transient

    asyncio.run(b._arm_with_retry(_fake_system(behavior), attempts=5, delay_s=0.0))
    assert calls["n"] == 3  # denied twice, armed on the 3rd


def test_arm_with_retry_raises_after_exhausting_attempts():
    b = make_bridge()

    def behavior():
        raise RuntimeError("COMMAND_DENIED")  # permanent

    with pytest.raises(RuntimeError):
        asyncio.run(b._arm_with_retry(_fake_system(behavior), attempts=3, delay_s=0.0))
