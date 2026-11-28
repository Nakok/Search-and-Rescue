"""The v7 link's replay rules (env/v7_link.py) on a small synthetic bank written by hand: frames as events with their delivery times, the
mission upload replayed from the per-second probes of each kind (with the protocol's retries or without), staying on one ns-3 series inside a
place-bin."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import env.v7_link as V


def make_bank(tmp: Path, seconds: int = 60, x: float = 1000.0, y: float = 1000.0, runs: int = 1) -> Path:
    r, u, s = runs, 1, seconds
    a = {
        "frame_status": np.ones((r, u, s), dtype=np.int8),
        "frame_lat_s": np.full((r, u, s), 0.4, dtype=np.float32),
        "frame_bytes": np.full((r, u, s), 180000, dtype=np.uint32),
        "frame_pkts": np.full((r, u, s), 140, dtype=np.uint16),
        "sec": np.zeros((r, u, s, 9), dtype=np.float32),
        "telem": np.full((r, u, 5 * s), 30.0, dtype=np.float32),
        "mission_arq": np.full((r, u, s), 520.0, dtype=np.float32),
        "mission_none": np.full((r, u, s), 520.0, dtype=np.float32),
        "mission_rtx": np.zeros((r, u, s), dtype=np.float32),
        "hb": np.full((r, u, s), 25.0, dtype=np.float32),
    }
    a["sec"][..., 0], a["sec"][..., 1], a["sec"][..., 2], a["sec"][..., 3] = x, y, 120.0, 1
    a["sec"][..., 4], a["sec"][..., 5] = 10.0, 12.0
    # second 20: frame lost; second 21: skipped by the relay; second 30: the upload without retries fails, with retries it completes in 1.3 s
    # after 2 retransmissions
    a["frame_status"][0, 0, 20], a["frame_lat_s"][0, 0, 20] = 0, np.nan
    a["frame_status"][0, 0, 21], a["frame_lat_s"][0, 0, 21] = -1, np.nan
    a["mission_none"][0, 0, 30] = -1.0
    a["mission_arq"][0, 0, 30], a["mission_rtx"][0, 0, 30] = 1300.0, 2.0
    path = tmp / "lte_harsh_none.npz"
    np.savez(path, meta=np.array(json.dumps({"fleet": 1, "tier": "lte_harsh", "transport": "none"})), **a)
    return path


def link_at(tmp: Path, cmd_arq: bool, start: int) -> V.V7BankLink:
    bank = V.V7Bank(make_bank(tmp), "all")
    lk = V.V7BankLink(bank, 1, cmd_arq)
    lk.cur[0] = (0, 0, start - 1)          # pin the series: the next step reads second `start`
    return lk


def test_paper1_arms_map_to_the_frames_transport_and_the_command_protocol():
    assert V.arm_transport("none") == ("none", False)
    assert V.arm_transport("observation") == ("repair", False)
    assert V.arm_transport("action") == ("none", True)
    assert V.arm_transport("both") == ("repair", True)
    assert V.arm_transport("fec_none") == ("fec", False)
    assert V.arm_transport("fec_both") == ("fecrepair", True)
    assert V.arm_transport("adaptive") == ("adaptive", True)
    with pytest.raises(ValueError):
        V.arm_transport("tcp")


def test_place_bins_fold_over_the_mirror_axes():
    assert V.place_bin(100.0, 100.0) == V.place_bin(4900.0, 4900.0) == V.place_bin(100.0, 4900.0) == (0, 0)
    assert V.place_bin(2499.0, 2499.0) == (9, 9)


def test_a_decoded_frame_is_an_event_delivered_after_its_latency(tmp_path):
    lk = link_at(tmp_path, False, 15)
    st = lk.step(100.0, np.array([[1000.0, 1000.0]]), np.array([True]), np.array([False]))
    assert st.frames == [(0, 100.0, pytest.approx(100.4), 1, 180000.0)]
    assert st.pos_ok[0] and st.hb_ok[0]


def test_lost_and_skipped_frames_carry_no_delivery(tmp_path):
    lk = link_at(tmp_path, False, 20)
    a = lk.step(10.0, np.array([[1000.0, 1000.0]]), np.array([True]), np.array([False]))
    b = lk.step(11.0, np.array([[1000.0, 1000.0]]), np.array([True]), np.array([False]))
    assert a.frames[0][3] == 0 and math.isnan(a.frames[0][2])
    assert b.frames[0][3] == -1 and math.isnan(b.frames[0][2])


def test_a_drone_on_the_pad_sends_no_frame_and_its_command_uses_the_dock(tmp_path):
    lk = link_at(tmp_path, False, 15)
    st = lk.step(0.0, np.array([[1000.0, 1000.0]]), np.array([False]), np.array([True]))
    assert st.frames == [] and st.cmd_deliv_s[0] == 0.0


def test_without_retries_a_failed_upload_is_lost(tmp_path):
    lk = link_at(tmp_path, False, 30)
    st = lk.step(0.0, np.array([[1000.0, 1000.0]]), np.array([True]), np.array([True]))
    assert math.isinf(st.cmd_deliv_s[0]) and st.cmd_tx[0] == 1


def test_with_retries_the_same_upload_completes_late(tmp_path):
    lk = link_at(tmp_path, True, 30)
    st = lk.step(0.0, np.array([[1000.0, 1000.0]]), np.array([True]), np.array([True]))
    assert st.cmd_deliv_s[0] == pytest.approx(1.3) and st.cmd_tx[0] == 3
    lk2 = link_at(tmp_path, True, 15)
    st2 = lk2.step(0.0, np.array([[1000.0, 1000.0]]), np.array([True]), np.array([True]))
    assert st2.cmd_deliv_s[0] == pytest.approx(0.52) and st2.cmd_tx[0] == 1


def test_a_drone_follows_one_series_inside_a_bin(tmp_path):
    lk = link_at(tmp_path, False, 15)
    for k in range(5):
        lk.step(float(k), np.array([[1000.0, 1000.0]]), np.array([True]), np.array([False]))
    assert lk.cur[0] == (0, 0, 19)


def test_the_ideal_link_delivers_every_frame_at_once():
    lk = V.V7IdealLink(2)
    st = lk.step(5.0, np.zeros((2, 2)), np.array([True, False]), np.array([True, False]))
    assert st.frames == [(0, 5.0, 5.0, 1, 0.0)] and st.cmd_deliv_s[0] == 0.0 and math.isnan(st.cmd_deliv_s[1])
