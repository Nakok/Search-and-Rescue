"""The drones' LTE link for paper 3: ns-3 LENA packet outcomes and paper 1's four protocols, with optional repetition FEC.

What travels (one 1 s environment step):
  * each airborne drone's REPORT (uplink, 200 B: position, altitude, battery, this second's sensor result). If it does not reach the controller
    before the next decision step, that second's sensor evidence is lost and the controller keeps the drone's last received report (paper 2's
    zero-order hold);
  * the controller's waypoint COMMAND to a drone (downlink, 100 B), used when that drone takes a new waypoint. A lost command leaves the drone on
    its previous waypoint for another hold (paper 2: "a lost downlink frame triggers ZOH at the drone").

Protocols (paper 1, MobilityIoT 2026): ``none``, ``observation`` (the report is ACKed and retransmitted once), ``action`` (the command is ACKed and
retransmitted once), ``both``. The retransmission timer is RFC 6298's (RTO = SRTT + 4 RTTVAR, alpha 1/8, beta 1/4, initial 1 s, Karn's rule) with
paper 1's changes: no 1 s floor and no back-off. ``fec_<protocol>`` adds one redundant copy of every message 20 ms after the original (packet-level
repetition, rate 1/2: the only erasure code a one-packet message admits). A message counts if it arrives within its deadline (1 s, the next step).

Where the outcomes come from (``link source``):
  * ``ideal``: paper 2's ideal reference tier -- every message arrives at once.
  * ``bank``: ns-3 LENA traces (simulation/ns3/p2_lte.cc, mode trace) of drones flying the same 5 x 5 km square: every 20 ms each drone sent a
    report-sized packet up and the controller a command-sized packet down; the bank stores each packet's one-way delay or its loss. A drone here
    follows one ns-3 drone's series while it stays in the same place-bin (250 m square, folded over the eNB layout's two mirror axes, and altitude
    level); when it moves to another bin it continues from a random second ns-3 spent in that bin. The protocols run on those packet series: a
    retransmission or an ACK uses the packet ns-3 sent at that instant, so burst losses, handover outages and delay spikes act on them as they
    would. Retransmission and ACK packets are not added to the ns-3 load (one extra 40-200 B packet a second per drone).
  * ``live`` (env/ns3_live.py): ns-3 itself in lockstep, the protocol running inside it -- used to check the bank.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ppo.config import ARMS, DEGRADED, PAPER2_TIERS, PROTOCOLS, TIERS  # noqa: E402  (the constants leaf)

PROBE_S = 0.02            # the bank's packet spacing (p2_lte --probe-ms 20)
DEADLINE_S = 1.0          # a message is useful until the next 1 s decision step
FEC_GAP_SLOTS = 1         # the redundant copy goes one probe slot (20 ms) after the original
BIN_M = 250.0
ALT_LEVELS_M = (40.0, 80.0, 120.0)
WORLD_M = 5000.0
WARMUP_S = 10             # ns-3 seconds dropped at the start of every run (attach, first CQI reports)
MIN_BIN_SECONDS = 20
SPLITS = ("train", "test", "all")


@dataclass(frozen=True)
class Protocol:
    obs_arq: bool = False
    cmd_arq: bool = False
    fec: bool = False

    @staticmethod
    def parse(arm: Optional[str]) -> "Protocol":
        arm = arm or "none"
        if arm not in ARMS:
            raise ValueError(f"unknown protocol arm {arm!r}; one of {ARMS}")
        fec = arm.startswith("fec_")
        p = arm.removeprefix("fec_")
        return Protocol(obs_arq=p in ("observation", "both"), cmd_arq=p in ("action", "both"), fec=fec)


@dataclass
class LinkStep:
    """One second of the link for every drone ([n] arrays). ``*_tx`` = packets sent for the message (original + FEC copy + retransmission)."""
    report_ok: np.ndarray
    report_lat_ms: np.ndarray
    report_tx: np.ndarray
    cmd_ok: np.ndarray
    cmd_lat_ms: np.ndarray
    cmd_tx: np.ndarray
    ul_sinr_db: np.ndarray
    dl_sinr_db: np.ndarray
    cell: np.ndarray


def tier_params(cal: Dict[str, object], n: int, tier: str) -> Dict[str, float]:
    """The calibrated ns-3 parameters of ``tier`` for a fleet of ``n`` drones (data/ns3/calibration.json): ``cal["fleets"][str(n)]["tiers"]`` when that
    fleet size was calibrated on its own (N = 3: the controller-link delay that meets paper 2's RTT with three drones), else the six-drone ``cal["tiers"]``."""
    own = cal.get("fleets", {}).get(str(n), {}).get("tiers", {})          # type: ignore[union-attr]
    return own.get(tier, cal["tiers"][tier])                              # type: ignore[index]


class RtoEstimator:
    """RFC 6298 with paper 1's changes (no 1 s floor, no back-off); 1 ms clock granularity."""
    __slots__ = ("srtt", "rttvar")

    def __init__(self) -> None:
        self.srtt = -1.0
        self.rttvar = 0.0

    def rto(self) -> float:
        return 1.0 if self.srtt < 0 else self.srtt + max(0.001, 4.0 * self.rttvar)

    def sample(self, r: float) -> None:
        if self.srtt < 0:
            self.srtt, self.rttvar = r, r / 2.0
        else:
            self.rttvar = 0.75 * self.rttvar + 0.25 * abs(self.srtt - r)
            self.srtt = 0.875 * self.srtt + 0.125 * r


def place_bin(x: float, y: float, z: float) -> Tuple[int, int, int]:
    """(altitude level, ix, iy) of a position: 250 m squares of the quadrant the eNB layout's mirror axes (x = 2500, y = 2500) fold the square onto."""
    fx = min(max(x, 0.0), WORLD_M - x)
    fy = min(max(y, 0.0), WORLD_M - y)
    n = int(WORLD_M / 2 / BIN_M)
    ix = min(max(int(fx / BIN_M), 0), n - 1)
    iy = min(max(int(fy / BIN_M), 0), n - 1)
    alt = int(np.argmin([abs(z - a) for a in ALT_LEVELS_M]))
    return alt, ix, iy


class Ns3Bank:
    """The ns-3 traces of one (fleet size, tier): ``<dir>/<tier>_{ul,dl}.npy`` float16 [runs, drones, slots] one-way delay in ms (-1 = lost),
    ``<tier>_sec.npy`` float32 [runs, drones, seconds, 6] = x, y, z, cell, UL SINR, DL SINR, and ``meta.json``. Loaded memory-mapped: the
    environments on one node share one copy."""

    def __init__(self, root: Path, tier: str, split: str = "all") -> None:
        """``split``: which ns-3 runs this bank replays -- "train" (all but every fourth run), "test" (every fourth run: channel realisations a
        trained policy never saw), "all"."""
        if split not in SPLITS:
            raise ValueError(f"bank split must be one of {SPLITS}, not {split!r}")
        root = Path(root)
        self.split = split
        self.meta = json.loads((root / "meta.json").read_text())
        self.tier = tier
        self.ul = np.load(root / f"{tier}_ul.npy", mmap_mode="r")
        self.dl = np.load(root / f"{tier}_dl.npy", mmap_mode="r")
        self.sec = np.load(root / f"{tier}_sec.npy", mmap_mode="r")
        self.k = int(round(1.0 / float(self.meta["probe_s"])))
        r, u, s, _ = self.sec.shape
        self.seconds = s
        self.bins: Dict[Tuple[int, int, int], np.ndarray] = {}
        self.key_of = np.zeros((r, u, s, 3), dtype=np.int16)
        tmp: Dict[Tuple[int, int, int], List[int]] = {}
        runs = [ri for ri in range(r) if split == "all" or (ri % 4 == 3) == (split == "test")]
        if not runs:
            raise ValueError(f"{root}/{tier}: no ns-3 runs in split {split!r} ({r} runs)")
        for ri in runs:
            for ui in range(u):
                for si in range(WARMUP_S, s - 2):
                    x, y, z = (float(v) for v in self.sec[ri, ui, si, :3])
                    key = place_bin(x, y, z)
                    self.key_of[ri, ui, si] = key
                    tmp.setdefault(key, []).append((ri * u + ui) * s + si)
        self.units = u
        self.bins = {k: np.asarray(v, dtype=np.int64) for k, v in tmp.items()}
        self.sparse_bins = sorted(k for k, v in self.bins.items() if len(v) < MIN_BIN_SECONDS)

    def entries(self, key: Tuple[int, int, int]) -> np.ndarray:
        """Seconds ns-3 spent in this bin; a thin bin borrows the same square at any altitude, then the nearest populated square at that altitude."""
        e = self.bins.get(key)
        if e is not None and len(e) >= MIN_BIN_SECONDS:
            return e
        alt, ix, iy = key
        pooled = [self.bins[k] for k in self.bins if k[1:] == (ix, iy)]
        if pooled and sum(len(p) for p in pooled) >= MIN_BIN_SECONDS:
            return np.concatenate(pooled)
        best = min((k for k in self.bins if len(self.bins[k]) >= MIN_BIN_SECONDS),
                   key=lambda k: (k[0] != alt, (k[1] - ix) ** 2 + (k[2] - iy) ** 2))
        return self.bins[best]

    def unpack(self, flat: int) -> Tuple[int, int, int]:
        s = flat % self.seconds
        ru = flat // self.seconds
        return ru // self.units, ru % self.units, s


class PerfectLink:
    """Paper 2's ideal reference tier: everything arrives, at once."""
    source = "ideal"

    def __init__(self, n: int) -> None:
        self.n = n

    def reset(self, rng: np.random.Generator) -> None:
        pass

    def step(self, xyz: np.ndarray, airborne: np.ndarray) -> LinkStep:
        n = self.n
        one, zero = np.ones(n, dtype=bool), np.zeros(n)
        return LinkStep(one, zero, np.ones(n, dtype=np.int16), one.copy(), zero.copy(), np.ones(n, dtype=np.int16),
                        np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=np.int16))

    def close(self) -> None:
        pass


class BankLink:
    """The ns-3 bank with a protocol running on its packet series (see the module docstring)."""
    source = "bank"

    def __init__(self, bank: Ns3Bank, protocol: Protocol, n: int) -> None:
        self.bank, self.protocol, self.n = bank, protocol, n
        self.p = 1.0 / bank.k
        self.rng = np.random.default_rng(0)
        self.reset(self.rng)

    def reset(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.cur: List[Optional[Tuple[int, int, int]]] = [None] * self.n
        self.rto_up = [RtoEstimator() for _ in range(self.n)]
        self.rto_down = [RtoEstimator() for _ in range(self.n)]
        # A message is generated at the environment's step instant and is useful until the next one (docs/paper3.md), so it leaves at slot 0 of its
        # second, exactly as the lockstep link sends it (p2_lte --mode=daemon). Drones are still not synchronised on the radio: each reads its own
        # ns-3 series, whose probe phases are spread over the 20 ms slot. (An earlier version drew a random 0-0.5 s send offset per drone; it cost the
        # bank 0.6-2.3 points of delivery against the lockstep link at medium and harsh, a gap that was the bank's alone, not the radio's.)
        self.off_up = np.zeros(self.n, dtype=np.int64)
        self.off_down = np.zeros(self.n, dtype=np.int64)

    def _advance(self, i: int, key: Tuple[int, int, int]) -> Tuple[int, int, int]:
        c = self.cur[i]
        b = self.bank
        if c is not None:
            r, u, s = c
            if s + 3 < b.seconds and tuple(int(v) for v in b.key_of[r, u, s + 1]) == key:
                self.cur[i] = (r, u, s + 1)
                return self.cur[i]
        e = b.entries(key)
        self.cur[i] = b.unpack(int(e[int(self.rng.integers(len(e)))]))
        return self.cur[i]

    def _message(self, fwd: np.ndarray, rev: np.ndarray, base: int, slot: int, arq: bool, est: RtoEstimator) -> Tuple[bool, float, int]:
        """Deliver one message whose original leaves at slot ``slot`` of the second starting at ``base`` (slots are PROBE_S apart).
        -> (arrived before the deadline, delay ms, packets sent)."""
        p = self.p
        end = len(fwd)

        def arrival(s: int) -> float:
            if s >= end:
                return math.inf
            lat = float(fwd[s])
            return math.inf if lat < 0 else (s - base) * p + lat / 1000.0

        t0 = slot * p
        sends = [base + slot] + ([base + slot + FEC_GAP_SLOTS] if self.protocol.fec else [])
        arrivals = [arrival(s) for s in sends]
        tx = len(sends)
        if arq:
            # the receiver ACKs each copy it gets, over the reverse path, in the next slot after the copy arrived
            acks = []
            for a in arrivals:
                if math.isfinite(a):
                    s = base + int(math.ceil(a / p - 1e-9))
                    if s < end and float(rev[s]) >= 0:
                        acks.append((s - base) * p + float(rev[s]) / 1000.0)
            ack = min(acks) if acks else math.inf
            rto = est.rto()
            if ack > t0 + rto:
                if t0 + rto < DEADLINE_S:
                    s = base + int(math.ceil((t0 + rto) / p - 1e-9))
                    arrivals.append(arrival(s))
                    tx += 1
                elif math.isfinite(ack):
                    est.sample(ack - t0)                   # no retransmission fits before the deadline, so the late ACK is a clean sample (RFC 6298, and what the
                                                           # ns-3 lockstep link does: left out, the RTO stayed short and the bank retransmitted more than ns-3 does)
            else:
                est.sample(ack - t0)                       # Karn: only an un-retransmitted message gives a sample
        first = min(arrivals)
        ok = first <= DEADLINE_S
        return ok, ((first - t0) * 1000.0 if ok else -1.0), tx

    def step(self, xyz: np.ndarray, airborne: np.ndarray) -> LinkStep:
        n, b, pr = self.n, self.bank, self.protocol
        rep_ok = np.ones(n, dtype=bool)
        rep_lat = np.zeros(n)
        rep_tx = np.zeros(n, dtype=np.int16)
        cmd_ok = np.ones(n, dtype=bool)
        cmd_lat = np.zeros(n)
        cmd_tx = np.zeros(n, dtype=np.int16)
        ul_s = np.full(n, np.nan)
        dl_s = np.full(n, np.nan)
        cell = np.zeros(n, dtype=np.int16)
        for i in range(n):
            if not airborne[i]:
                continue            # on the pad: the dock's own link, not the radio
            r, u, s = self._advance(i, place_bin(float(xyz[i, 0]), float(xyz[i, 1]), float(xyz[i, 2])))
            base = s * b.k
            up, down = b.ul[r, u], b.dl[r, u]
            rep_ok[i], rep_lat[i], rep_tx[i] = self._message(up, down, base, int(self.off_up[i]), pr.obs_arq, self.rto_up[i])
            cmd_ok[i], cmd_lat[i], cmd_tx[i] = self._message(down, up, base, int(self.off_down[i]), pr.cmd_arq, self.rto_down[i])
            row = b.sec[r, u, s]
            cell[i], ul_s[i], dl_s[i] = int(row[3]), float(row[4]), float(row[5])
        return LinkStep(rep_ok, rep_lat, rep_tx, cmd_ok, cmd_lat, cmd_tx, ul_s, dl_s, cell)

    def close(self) -> None:
        pass


_BANKS: Dict[Tuple[str, str], Ns3Bank] = {}


def bank_dir(n_drones: int) -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "ns3" / f"n{n_drones}"


def make_link(tier: str, arm: Optional[str], n_drones: int, source: str = "bank", split: str = "train"):
    """The link of one cell: ``ideal`` -> PerfectLink; a degraded tier -> the ns-3 bank (``source = "bank"``) or ns-3 in lockstep (``"live"``)."""
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}; one of {TIERS}")
    if tier == "ideal":
        return PerfectLink(n_drones)
    protocol = Protocol.parse(arm)
    if source == "live":
        from env.ns3_live import LiveLink
        return LiveLink(tier, protocol, n_drones)
    if source != "bank":
        raise ValueError(f"unknown link source {source!r}")
    root = bank_dir(n_drones)
    key = (str(root), tier, split)
    if key not in _BANKS:
        if not (root / f"{tier}_ul.npy").exists():
            raise FileNotFoundError(f"no ns-3 bank for {tier} at {root}: run `python -m simulation.ns3.bank build` (docs/paper3.md)")
        _BANKS[key] = Ns3Bank(root, tier, split)
    return BankLink(_BANKS[key], protocol, n_drones)
