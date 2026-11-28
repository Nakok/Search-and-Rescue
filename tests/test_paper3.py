"""Paper 3's link and experiment: the cells, the four protocols and FEC on ns-3 packet series, the environment's packet semantics, the study's pairing.

The protocol tests run on a small synthetic bank whose packet fates are written by hand, so each rule (one retransmission after the RTO, the ACK over the
reverse path, Karn's rule, the deadline, the FEC copy one slot later, staying on one ns-3 series inside a place-bin) is checked exactly.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import env.lte_link as L
from ppo import study
from ppo.config import ARMS, CELLS, KINEMATICS, SAR_EXPERIMENTS, TIERS, cell_name, paper3_experiment, parse_cell

K = 50          # slots per second (20 ms)


def make_bank(tmp_path: Path, ul: np.ndarray, dl: np.ndarray, pos=(1000.0, 1000.0, 120.0), tier="lte_harsh") -> L.Ns3Bank:
    """A bank of 1 run x 1 drone; ``ul``/``dl`` one-way delays in ms per slot (-1 = lost); the drone hovers at ``pos``."""
    secs = ul.shape[-1] // K
    sec = np.zeros((1, 1, secs, 6), dtype=np.float32)
    sec[..., 0], sec[..., 1], sec[..., 2], sec[..., 3] = pos[0], pos[1], pos[2], 1
    np.save(tmp_path / f"{tier}_ul.npy", ul.reshape(1, 1, -1).astype(np.float16))
    np.save(tmp_path / f"{tier}_dl.npy", dl.reshape(1, 1, -1).astype(np.float16))
    np.save(tmp_path / f"{tier}_sec.npy", sec)
    (tmp_path / "meta.json").write_text(json.dumps({"probe_s": 0.02}))
    return L.Ns3Bank(tmp_path, tier, "all")


def link(bank: L.Ns3Bank, arm: str) -> L.BankLink:
    lk = L.BankLink(bank, L.Protocol.parse(arm), 1)
    lk.reset(np.random.default_rng(0))
    lk.off_up[:] = 0
    lk.off_down[:] = 0
    return lk


def warm_rto(lk: L.BankLink, rto_s: float) -> None:
    for est in (lk.rto_up[0], lk.rto_down[0]):
        est.srtt, est.rttvar = rto_s, 0.0


# ------------------------------------------------------------------------------------------------ the experiment
def test_ten_cells_five_tiers_two_fleets_and_the_arms_are_evaluation_settings():
    assert CELLS == tuple(cell_name(n, t) for n in (3, 6) for t in TIERS) and set(CELLS) <= set(SAR_EXPERIMENTS)
    assert parse_cell("p3_lte_harsh_d6") == (6, "lte_harsh") and parse_cell("p3_ideal_d3") == (3, "ideal")
    with pytest.raises(ValueError):
        parse_cell("p2_ideal_d6")
    assert len(ARMS) == 8 and study.arms_of("ideal") == ("none",) and study.arms_of("lte_mild") == ARMS
    for name in CELLS:
        cfg, (n, tier) = SAR_EXPERIMENTS[name], parse_cell(name)
        assert cfg["link"] == {"tier": tier, "arm": "none", "source": "bank", "split": "train"} and cfg["n_drones"] == n
        assert cfg["victims"]["mobility"]["behavior_probs"]["stationary"] == 1.0 and cfg["reward"]["info_gain_coef"] == 0.0
        assert {k: cfg["fleet"][k] for k in KINEMATICS} == KINEMATICS
    with pytest.raises(ValueError):
        paper3_experiment(4)
    with pytest.raises(ValueError):
        paper3_experiment(6, "lte_harsh", "fec_everything")


def test_protocol_arms_name_the_protected_paths():
    assert L.Protocol.parse("none") == L.Protocol(False, False, False)
    assert L.Protocol.parse("observation") == L.Protocol(True, False, False)
    assert L.Protocol.parse("action") == L.Protocol(False, True, False)
    assert L.Protocol.parse("fec_both") == L.Protocol(True, True, True)


def test_rto_is_rfc6298_without_the_floor():
    e = L.RtoEstimator()
    assert e.rto() == 1.0                                   # no sample yet: RFC 6298's initial 1 s (beyond the 1 s deadline: no retry)
    e.sample(0.1)
    assert math.isclose(e.srtt, 0.1) and math.isclose(e.rttvar, 0.05) and math.isclose(e.rto(), 0.3)
    e.sample(0.2)
    assert math.isclose(e.rttvar, 0.75 * 0.05 + 0.25 * 0.1) and math.isclose(e.srtt, 0.875 * 0.1 + 0.125 * 0.2)


def test_place_bins_fold_over_the_enb_layouts_mirror_axes():
    assert L.place_bin(1000, 1000, 120) == L.place_bin(4000, 1000, 120) == L.place_bin(1000, 4000, 120) == L.place_bin(4000, 4000, 120)
    assert L.place_bin(1000, 1000, 40)[0] == 0 and L.place_bin(1000, 1000, 75)[0] == 1 and L.place_bin(2499, 2499, 120)[1:] == (9, 9)


# ------------------------------------------------------------------------------------------------ the protocols on packet series
def test_no_protocol_takes_the_first_packet_as_it_comes(tmp_path):
    ul = np.full(30 * K, 30.0)
    dl = np.full(30 * K, 20.0)
    ul[15 * K] = -1.0                                     # second 15: the report's packet is lost
    lk = link(make_bank(tmp_path, ul, dl), "none")
    lk.cur[0] = (0, 0, 14)
    st = lk.step(np.array([[1000.0, 1000.0, 120.0]]), np.array([True]))
    assert not st.report_ok[0] and st.report_tx[0] == 1 and st.cmd_ok[0] and st.cmd_lat_ms[0] == pytest.approx(20.0, abs=0.1)


def test_observation_retransmits_once_after_the_rto_on_the_packet_of_that_instant(tmp_path):
    ul = np.full(30 * K, 30.0)
    dl = np.full(30 * K, 20.0)
    ul[15 * K] = -1.0
    lk = link(make_bank(tmp_path, ul, dl), "observation")
    warm_rto(lk, 0.1)                                     # RTO 0.1 s + 1 ms -> the retry goes in slot 6 (120 ms)
    lk.cur[0] = (0, 0, 14)
    st = lk.step(np.array([[1000.0, 1000.0, 120.0]]), np.array([True]))
    assert st.report_ok[0] and st.report_tx[0] == 2 and st.report_lat_ms[0] == pytest.approx(120.0 + 30.0, abs=0.5)
    assert st.cmd_tx[0] == 1                              # the command path is not protected in this arm


def test_a_lost_ack_makes_a_spurious_retransmission_and_karn_keeps_it_out_of_the_rtt(tmp_path):
    ul = np.full(30 * K, 30.0)
    dl = np.full(30 * K, 20.0)
    dl[15 * K + 2] = -1.0                                 # the report arrives at 30 ms; its ACK would go in slot 2 (40 ms): lost
    lk = link(make_bank(tmp_path, ul, dl), "observation")
    warm_rto(lk, 0.1)
    srtt0 = lk.rto_up[0].srtt
    lk.cur[0] = (0, 0, 14)
    st = lk.step(np.array([[1000.0, 1000.0, 120.0]]), np.array([True]))
    assert st.report_ok[0] and st.report_tx[0] == 2 and st.report_lat_ms[0] == pytest.approx(30.0, abs=0.5)
    assert lk.rto_up[0].srtt == srtt0                     # a retransmitted message gives no RTT sample


def test_an_acked_message_samples_the_rtt(tmp_path):
    lk = link(make_bank(tmp_path, np.full(30 * K, 30.0), np.full(30 * K, 20.0)), "observation")
    lk.cur[0] = (0, 0, 14)
    lk.step(np.array([[1000.0, 1000.0, 120.0]]), np.array([True]))
    assert lk.rto_up[0].srtt == pytest.approx(0.04 + 0.02, abs=1e-3)      # sent at 0, arrives 30 ms, ACK leaves at 40 ms, arrives 60 ms


def test_no_retry_past_the_deadline_and_a_late_packet_does_not_count(tmp_path):
    ul = np.full(30 * K, 30.0)
    dl = np.full(30 * K, 20.0)
    ul[15 * K] = 1500.0                                   # delivered, but 1.5 s late
    lk = link(make_bank(tmp_path, ul, dl), "observation")
    lk.cur[0] = (0, 0, 14)                                # RTO still the initial 1 s: no retransmission inside the second
    st = lk.step(np.array([[1000.0, 1000.0, 120.0]]), np.array([True]))
    assert not st.report_ok[0] and st.report_tx[0] == 1
    # nothing was retransmitted, so the late ACK (1.52 s after the send) is still an RTT sample, as in RFC 6298 and in the ns-3 lockstep link
    assert lk.rto_up[0].srtt == pytest.approx(1.52, abs=1e-3)


def test_fec_sends_the_copy_one_slot_later_with_no_ack(tmp_path):
    ul = np.full(30 * K, 30.0)
    dl = np.full(30 * K, 20.0)
    ul[15 * K] = -1.0
    dl[15 * K] = -1.0
    lk = link(make_bank(tmp_path, ul, dl), "fec_none")
    lk.cur[0] = (0, 0, 14)
    st = lk.step(np.array([[1000.0, 1000.0, 120.0]]), np.array([True]))
    assert st.report_ok[0] and st.report_tx[0] == 2 and st.report_lat_ms[0] == pytest.approx(20.0 + 30.0, abs=0.5)
    assert st.cmd_ok[0] and st.cmd_tx[0] == 2


def test_a_drone_follows_one_series_inside_a_bin_and_jumps_when_it_leaves(tmp_path):
    bank = make_bank(tmp_path, np.full(60 * K, 30.0), np.full(60 * K, 20.0))
    lk = link(bank, "none")
    here = np.array([[1000.0, 1000.0, 120.0]])
    lk.step(here, np.array([True]))
    s0 = lk.cur[0][2]
    lk.step(here, np.array([True]))
    assert lk.cur[0][2] == s0 + 1
    on_pad = lk.step(here, np.array([False]))             # on the pad: no radio, nothing advances
    assert on_pad.report_ok[0] and on_pad.report_tx[0] == 0 and lk.cur[0][2] == s0 + 1


def test_the_ideal_tier_delivers_everything():
    st = L.make_link("ideal", "none", 3).step(np.zeros((3, 3)), np.ones(3, dtype=bool))
    assert st.report_ok.all() and st.cmd_ok.all() and (st.report_lat_ms == 0).all()


# ------------------------------------------------------------------------------------------------ the environment's packet semantics
@pytest.fixture
def dead_uplink(tmp_path, monkeypatch):
    """Every report lost, every command delivered (all bins of a 3-drone harsh bank)."""
    secs = 200
    rng = np.random.default_rng(1)
    d = tmp_path / "n3"
    d.mkdir()
    pos = np.zeros((1, 3, secs, 6), dtype=np.float32)
    pos[..., 0] = rng.uniform(0, 5000, (1, 3, secs))
    pos[..., 1] = rng.uniform(0, 5000, (1, 3, secs))
    pos[..., 2] = rng.choice([40.0, 80.0, 120.0], (1, 3, secs))
    np.save(d / "lte_harsh_ul.npy", np.full((1, 3, secs * K), -1.0, dtype=np.float16))
    np.save(d / "lte_harsh_dl.npy", np.full((1, 3, secs * K), 20.0, dtype=np.float16))
    np.save(d / "lte_harsh_sec.npy", pos)
    (d / "meta.json").write_text(json.dumps({"probe_s": 0.02}))
    monkeypatch.setattr(L, "bank_dir", lambda n: d)
    monkeypatch.setattr(L, "MIN_BIN_SECONDS", 1)
    L._BANKS.clear()
    yield
    L._BANKS.clear()


def test_a_lost_report_earns_nothing_and_the_controller_keeps_the_last_one(dead_uplink):
    from env.analytical_env import AnalyticalDetectionEnv

    env = AnalyticalDetectionEnv(paper3_experiment(3, "lte_harsh"))
    obs0, _ = env.reset(seed=5)
    base = env.n_cells * 2
    act = np.array([300, 310, 320, 2, 2, 2])
    for _ in range(40):
        obs, _, _, _, info = env.step(act)
    assert info["coverage"] == 0.0 and info["link_report_delivery"] == 0.0
    assert np.allclose(obs[base: base + 2], obs0[base: base + 2])             # drone 0's position: the one at reset, never refreshed
    moved = math.hypot(env.drones[0].x - obs0[base] * env.world_m, env.drones[0].y - obs0[base + 1] * env.world_m)
    assert moved > 300.0                                                       # while it really moved
    assert obs[base + env.n_drones * 7] < 0.05                                 # the link slot: report delivery the controller measures
    env.close()


@pytest.fixture
def dead_downlink(tmp_path, monkeypatch):
    """Every command lost, every report delivered (all bins of a 3-drone harsh bank)."""
    secs = 200
    rng = np.random.default_rng(1)
    d = tmp_path / "n3"
    d.mkdir()
    pos = np.zeros((1, 3, secs, 6), dtype=np.float32)
    pos[..., 0] = rng.uniform(0, 5000, (1, 3, secs))
    pos[..., 1] = rng.uniform(0, 5000, (1, 3, secs))
    pos[..., 2] = rng.choice([40.0, 80.0, 120.0], (1, 3, secs))
    np.save(d / "lte_harsh_ul.npy", np.full((1, 3, secs * K), 20.0, dtype=np.float16))
    np.save(d / "lte_harsh_dl.npy", np.full((1, 3, secs * K), -1.0, dtype=np.float16))
    np.save(d / "lte_harsh_sec.npy", pos)
    (d / "meta.json").write_text(json.dumps({"probe_s": 0.02}))
    monkeypatch.setattr(L, "bank_dir", lambda n: d)
    monkeypatch.setattr(L, "MIN_BIN_SECONDS", 1)
    L._BANKS.clear()
    yield
    L._BANKS.clear()


def test_a_lost_command_changes_neither_the_waypoint_nor_the_altitude(dead_downlink):
    """The command carries the waypoint and the altitude level; when it is lost the drone keeps both (it used to take the altitude regardless)."""
    from env.analytical_env import AnalyticalDetectionEnv

    env = AnalyticalDetectionEnv(paper3_experiment(3, "lte_harsh"))
    env.reset(seed=5)
    tgt0, alt0 = env.targets.copy(), env.drone_alt.copy()
    for _ in range(30):
        env.step(np.array([300, 310, 320, 0, 0, 0]))              # ask for the lowest level and new waypoints, every step
    assert np.array_equal(env.targets, tgt0) and np.array_equal(env.drone_alt, alt0)
    assert env._net[4] > 0 and env._net[5] == 0                  # commands were issued and none arrived
    env.close()


def _three_levels(n: int = 3, tier: str = "ideal") -> dict:
    """The paper-3 world with paper 2's three altitude levels back (the world itself flies at one: ppo/config.py SURVEY_ALT_M): for the tests of what a command's altitude does."""
    return {**paper3_experiment(n, tier), "n_alt_levels": 3, "alt_levels_m": [40.0, 80.0, 120.0]}


def test_a_delivered_command_takes_the_waypoint_and_the_altitude():
    from env.analytical_env import AnalyticalDetectionEnv

    env = AnalyticalDetectionEnv(_three_levels())
    env.reset(seed=5)
    alt0 = env.drone_alt.copy()
    for _ in range(3):
        env.step(np.array([300, 310, 320, 0, 0, 0]))
    assert (env.drone_alt == 0).all() and (alt0 > 0).all() and not np.allclose(env.targets, 0.0)
    env.close()


def test_the_bank_link_starts_from_the_same_draws_for_every_controller_of_a_seed(dead_uplink):
    from env.analytical_env import AnalyticalDetectionEnv

    a = AnalyticalDetectionEnv(paper3_experiment(3, "lte_harsh"))
    b = AnalyticalDetectionEnv(paper3_experiment(3, "lte_harsh", "both"))
    a.reset(seed=7)
    b.reset(seed=7)
    assert a._link.rng.bit_generator.state == b._link.rng.bit_generator.state          # the same stream: the same ns-3 series wherever the drones go
    assert not a._link.off_up.any() and not a._link.off_down.any()                    # every message leaves at the step instant (as in the lockstep link)
    a.close()
    b.close()


def test_ideal_cells_see_their_drones_as_they_are():
    from env.analytical_env import AnalyticalDetectionEnv

    env = AnalyticalDetectionEnv(paper3_experiment(3, "ideal"))
    env.reset(seed=3)
    for _ in range(20):
        obs, _, _, _, info = env.step(np.array([300, 310, 320, 2, 2, 2]))
    base = env.n_cells * 2
    assert obs[base] == pytest.approx(env.drones[0].x / env.world_m) and info["link_report_delivery"] == 1.0 and info["coverage"] > 0
    env.close()


def test_climb_and_descent_take_time():
    from env.analytical_env import AnalyticalDetectionEnv

    env = AnalyticalDetectionEnv(_three_levels())
    env.reset(seed=3)
    for _ in range(15):                                   # the first decision commands 40 m; 80 m down at 1.5 m/s takes 54 s
        env.step(np.array([300, 310, 320, 0, 0, 0]))
    assert 120.0 - 1.5 * 15 - 1e-6 <= env.drones[0].z < 120.0
    env.close()


# ------------------------------------------------------------------------------------------------ the study
def test_the_plan_runs_every_arm_per_seed_for_cppo_and_once_for_the_lawnmower(tmp_path):
    runs = {(c, s): tmp_path / f"{c}_{s}.pt" for c in CELLS for s in (42, 43, 44)}
    tasks = study.plan(runs, episodes=10, chunk=5, validate_live=False)
    per_cell = 2 * (1 + 4 * 8)                            # chunks x settings, per fleet size
    assert sum(1 for t in tasks if t[2] == "lawnmower") == 2 * per_cell
    assert sum(1 for t in tasks if t[2] == "cppo") == 3 * 2 * per_cell
    assert {t[1] for t in tasks if t[2] == "untrained"} == {"none"} and sum(1 for t in tasks if t[2] == "untrained") == 3 * 2 * 5 * 2   # per seed, cell, chunk
    assert {t[1] for t in tasks if parse_cell(t[0])[1] == "ideal"} == {"none"}
    live = study.plan(runs, episodes=2, chunk=1, validate_live=True)
    assert {parse_cell(t[0]) for t in live} == set(study.VALIDATE_CELLS) and {t[1] for t in live} == {"none", "both"}
    assert {t[2] for t in live} == {"cppo", "lawnmower"}                                  # the live check is about the link, not the readout


def test_every_task_that_flies_a_trained_model_is_given_the_model(tmp_path, monkeypatch):
    """A CPPO task must receive the checkpoint's bytes, and the untrained control and the lawnmower must not."""
    runs = {("p3_lte_medium_d6", 42): tmp_path / "m.pt"}
    runs[("p3_lte_medium_d6", 42)].write_bytes(b"weights")
    seen = {}

    def fake_task(cell, arm, controller, train_seed, first, count, model, physics, link_source):
        seen.setdefault(controller, set()).add(model)
        return [{"train_seed": 0, "episode": 0}]
    monkeypatch.setattr(study, "_task", fake_task)
    rows, failed = study.run(runs, episodes=1, use_ray=False, physics="analytic", validate_live=False)
    assert not failed and set(seen) == set(study.CONTROLLERS)
    assert seen["cppo"] == {b"weights"}
    assert seen["untrained"] == {None} == seen["lawnmower"]


def test_paired_estimates_resample_seeds_then_episodes():
    def row(seed, ep, disc):
        return {"train_seed": seed, "episode": ep, "discovery_rate": disc, "first_find_s": 100.0 if disc else -1.0, "coverage_15min": 0.5,
                "coverage": 0.9, "link_report_delivery": 0.8, "link_command_delivery": 0.9}

    a = [row(s, e, 1.0) for s in (42, 43) for e in range(10)]
    b = [row(s, e, 0.0) for s in (42, 43) for e in range(10)]
    m, lo, hi = study.estimate(a, b, "discovery")
    assert (m, lo, hi) == (1.0, 1.0, 1.0)
    m, _, _ = study.estimate(a, b, "time_to_find_s")
    assert m == pytest.approx(100.0 - study.MISSION_S)
    mower = [dict(row(-1, e, 0.0)) for e in range(10)]
    assert study.estimate(a, mower, "discovery")[0] == 1.0    # every CPPO seed pairs with the lawnmower's one run


def test_a_mission_that_delivered_nothing_reads_zero_delivery_and_only_a_missing_value_reads_one():
    """2026-11-26: ``v or 1.0`` read a measured 0.0 (114 extreme-tier missions with no report delivered) as a perfect 1.0."""
    def row(ep, rep, cmd):
        return {"train_seed": 42, "episode": ep, "discovery_rate": 0.0, "first_find_s": -1.0, "coverage_15min": 0.0, "coverage": 0.0,
                "link_report_delivery": rep, "link_command_delivery": cmd}

    assert study.estimate([row(e, 0.0, 0.0) for e in range(5)], None, "report_delivery")[0] == 0.0
    assert study.estimate([row(e, "0.0", 0.0) for e in range(5)], None, "command_delivery")[0] == 0.0     # as read back from episodes.csv
    assert study.estimate([row(e, "", None) for e in range(5)], None, "report_delivery")[0] == 1.0        # ideal tier: no link
    assert study.estimate([row(e, float("nan"), "") for e in range(5)], None, "command_delivery")[0] == 1.0


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 8])
def test_the_lawnmower_bands_are_tiled_so_every_cell_lies_inside_a_swath(n):
    """2026-11-26: with six drones each 833 m band got one 600 m swath and the sweep never searched the top row (end coverage 0.934, three drones 1.000)."""
    from env.lanes import band_planners

    world, cell, radius = 5000.0, 200.0, 300.0
    lanes = band_planners(world, n, radius, 60.0, base_y=world / 2)
    ys = sorted(y for lane in lanes for y in lane.ys)
    centres = np.arange(cell / 2, world, cell)
    assert all(min(abs(c - y) for y in ys) <= radius for c in centres)
    for i, lane in enumerate(lanes):                                  # each drone stays in its own band and never needs more tracks than the swath allows
        y0, y1 = i * world / n, (i + 1) * world / n
        assert all(y0 < y < y1 for y in lane.ys)
        assert len(lane.ys) == math.ceil((y1 - y0) / (2 * radius) - 1e-9)


# ------------------------------------------------------------------------------------------------ ns-3 in lockstep
from env.ns3_live import BINARY, CALIBRATION                                    # noqa: E402

_live = pytest.mark.skipif(not (BINARY.exists() and CALIBRATION.exists()), reason="the ns-3 program or its calibration is missing")


@_live
def test_the_live_link_sends_packets_through_ns3():
    """The lockstep link is ns-3 itself: every delivered message took at least the controller link's configured one-way delay on top of the LTE
    radio's own (the packet crossed UE -> eNB -> EPC -> the p2p controller link, or back), and its latency is a measured delay, not a constant."""
    import json as _json

    from env.ns3_live import LiveLink

    owd = float(L.tier_params(_json.loads(CALIBRATION.read_text()), 2, "lte_mild")["owd_ms"])
    lk = LiveLink("lte_mild", L.Protocol.parse("none"), 2)
    lk.reset(np.random.default_rng(3))
    pos = np.array([[2300.0, 2500.0, 120.0], [2700.0, 2500.0, 120.0]])
    air = np.array([True, True])
    steps = [lk.step(pos, air) for _ in range(30)]
    lk.close()
    rep = np.concatenate([s.report_lat_ms[s.report_ok] for s in steps])
    cmd = np.concatenate([s.cmd_lat_ms[s.cmd_ok] for s in steps])
    assert np.mean([s.report_ok.mean() for s in steps]) > 0.6 and np.mean([s.cmd_ok.mean() for s in steps]) > 0.6
    assert rep.min() >= owd and cmd.min() >= owd                           # the controller link's one-way delay is in every delivery
    assert len(np.unique(np.round(rep, 1))) >= 3 and rep.mean() < 800.0    # and the radio adds delays of its own (HARQ rounds)
    assert all((s.report_tx == 1).all() and (s.cmd_tx == 1).all() for s in steps)
    assert all(np.isfinite(s.ul_sinr_db).all() and (s.cell > 0).all() for s in steps[5:])


@_live
def test_the_live_link_runs_the_protocol_inside_ns3():
    """With every protection on, ns-3 sends the extra packets itself: the FEC copy (always) and a retransmission when no ACK has returned by the RTO."""
    from env.ns3_live import LiveLink

    lk = LiveLink("lte_harsh", L.Protocol.parse("fec_both"), 2)
    lk.reset(np.random.default_rng(4))
    pos = np.array([[1500.0, 1200.0, 80.0], [3500.0, 3800.0, 120.0]])
    air = np.array([True, True])
    steps = [lk.step(pos, air) for _ in range(40)]
    lk.close()
    rep_tx = np.concatenate([s.report_tx for s in steps])
    cmd_tx = np.concatenate([s.cmd_tx for s in steps])
    assert (rep_tx >= 2).all() and (cmd_tx >= 2).all()                    # original + the FEC copy, at least
    assert rep_tx.max() >= 3 or cmd_tx.max() >= 3                          # a lost ACK / a slow ACK brings a retransmission at harsh


def test_the_report_has_the_untrained_control_and_what_training_bought():
    def row(ctl, seed, ep, arm="none", disc=1.0):
        return {"cell": "p3_lte_harsh_d6", "n_drones": 6, "tier": "lte_harsh", "arm": arm, "controller": ctl, "train_seed": seed, "physics": "godot",
                "link_source": "bank", "episode": ep, "discovery_rate": disc, "first_find_s": 100.0 if disc else -1.0, "coverage_15min": 0.5,
                "coverage": 0.9, "link_report_delivery": 0.7, "link_command_delivery": 0.85, "link_packets_per_report": 1.0, "link_packets_per_command": 1.0}

    rows = [row("cppo", s, e) for s in (42, 43) for e in range(6)] + [row("untrained", s, e, disc=0.5) for s in (42, 43) for e in range(6)] \
        + [row("lawnmower", -1, e) for e in range(6)]
    md = study.render(rows)
    assert "CPPO - untrained (what training bought)" in md and "CPPO - lawnmower" in md and "| p3_lte_harsh_d6 | untrained |" in md


def test_every_drone_flies_at_the_one_survey_altitude():
    """One altitude level, 120 m, for both controllers (ppo/config.py: the policy flew at 40 m half the time and lost 15 points of discovery)."""
    for n in (3, 6):
        from env.analytical_env import AnalyticalDetectionEnv
        cfg = paper3_experiment(n, "ideal")
        assert cfg["n_alt_levels"] == 1 and cfg["alt_levels_m"] == [120.0]
        env = AnalyticalDetectionEnv(cfg)
        env.reset(seed=2)
        assert list(env.action_space.nvec[n:]) == [1] * n
        for _ in range(60):
            env.step(np.concatenate([np.arange(n) * 40 + 11, np.zeros(n, dtype=int)]))
        assert all(abs(d.z - 120.0) < 1e-3 for d in env.drones)
        env.close()


def test_a_node_on_other_code_is_not_ready_for_the_study():
    """A worker one edit behind would build another world (or another network) and fail or report on that: the probe compares the code fingerprint with the driver's."""
    from ppo.ray_env_pool import code_fingerprint

    assert study._node_ready("analytic", code_fingerprint()) is True
    assert study._node_ready("analytic", "0123456789abcdef") is False
