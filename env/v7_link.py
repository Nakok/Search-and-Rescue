"""The v7 link (docs/paper3_v7_plan.md): camera frames, MAVLink telemetry, REPOSITION commands and the GCS heartbeat of each drone, from the
realistic ns-3 network (simulation/ns3/v7_lte.cc) -- replayed from its banks (``V7BankLink``) or ns-3 itself in lockstep (``V7LiveLink``).

What one environment second gives (``V7Step``):
  * frames        frame EVENTS (drone, capture second, delivery time, status, bytes): status 1 decoded at the controller at the delivery time
                  (environment seconds), 0 lost (the transport gave up), -1 skipped by the relay (its last frame was still in flight). The bank
                  knows a frame's fate when it is captured (the event comes with a future delivery time); the live link reports it when ns-3
                  resolves it. The environment queues each frame's evidence until its delivery time either way;
  * pos_ok        a GLOBAL_POSITION_INT report reached the controller this second (its position view is refreshed), pos_lat_s its delay;
  * cmd_deliv_s   for a drone the controller assigned a cell this second: when its MAVLink MISSION UPLOAD (the cell's sweep + MISSION_START)
                  completed after the send (s), inf if it failed, -1 if not resolved yet (live link only: the result comes later as an event);
                  ``cmd_arq`` = the protocol's retries (paper 1's "action" arm), else each message once -- replayed from the bank's per-second
                  upload probes of each kind;
  * cmd_tx        1 + the upload's retransmissions;
  * cmd_late      (live link) uploads resolved this second that were started in an earlier one: (drone, completion time or nan);
  * hb_ok         the GCS heartbeat reached the drone this second (PX4's datalink-loss failsafe counts the seconds without one);
  * ul_sinr_db, dl_sinr_db, cell.

Bank replay: a drone follows one ns-3 drone's series while it stays in the same place-bin (250 m, folded over the layout's mirror axes x = 2500 and
y = 2500; the swarm flies at one altitude) and continues from a random second ns-3 spent in the new bin when it moves -- the paper 3 bank's rule.
A thin bin (< 20 s) borrows the nearest populated one. Split: every fourth ns-3 run is held out ("test").
"""
from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "data" / "v7" / "bank"
BIN_M, WORLD_M, MIN_BIN_SECONDS, WARMUP_S = 250.0, 5000.0, 20, 10
SPLITS = ("train", "test", "all")
TRANSPORTS = ("none", "fec", "repair", "fecrepair", "adaptive")


@dataclass
class V7Step:
    frames: List[Tuple[int, float, float, int, float]]      # (drone, capture s, delivery s or nan, status, bytes)
    pos_ok: np.ndarray            # bool [n]
    pos_lat_s: np.ndarray         # float [n]
    cmd_deliv_s: np.ndarray       # float [n] (inf = failed; nan = no upload this second; -1 = pending, live only)
    cmd_tx: np.ndarray            # int [n]
    hb_ok: np.ndarray             # bool [n]
    ul_sinr_db: np.ndarray
    dl_sinr_db: np.ndarray
    cell: np.ndarray
    cmd_late: List[Tuple[int, float]] = None      # type: ignore[assignment]


def arm_transport(arm: str) -> Tuple[str, bool]:
    """Paper 1's arms -> (the frames' transport, whether commands use the MAVLink command protocol's ACK + retry).
    none / action: frames once; observation / both: NACK repair; fec_*: + fixed 25 % parity; "adaptive": the trained transport, commands ACKed."""
    if arm == "adaptive":
        return "adaptive", True
    fec = arm.startswith("fec_")
    base = arm.removeprefix("fec_")
    if base not in ("none", "observation", "action", "both"):
        raise ValueError(f"unknown arm {arm!r}")
    repair = base in ("observation", "both")
    frames = ("fecrepair" if repair else "fec") if fec else ("repair" if repair else "none")
    return frames, base in ("action", "both")


def place_bin(x: float, y: float) -> Tuple[int, int]:
    fx = min(max(x, 0.0), WORLD_M - x)
    fy = min(max(y, 0.0), WORLD_M - y)
    n = int(WORLD_M / 2 / BIN_M)
    return min(max(int(fx / BIN_M), 0), n - 1), min(max(int(fy / BIN_M), 0), n - 1)


class V7Bank:
    """One (fleet, tier, transport) bank: per-second arrays [runs, drones, seconds] (simulation/ns3/v7_bank.py ``dense``)."""

    def __init__(self, path: Path, split: str = "train") -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        z = np.load(path)
        self.meta = json.loads(str(z["meta"]))
        self.a = {k: z[k] for k in z.files if k != "meta"}
        r, u, s = self.a["frame_status"].shape
        self.runs, self.units, self.seconds = r, u, s
        runs = [i for i in range(r) if split == "all" or (i % 4 == 3) == (split == "test")]
        if not runs:
            raise ValueError(f"{path}: no runs in split {split!r}")
        sec = self.a["sec"]
        self.key_of = np.full((r, u, s, 2), -1, dtype=np.int16)
        tmp: Dict[Tuple[int, int], List[int]] = {}
        for ri in runs:
            for ui in range(u):
                for si in range(WARMUP_S, s - 6):           # the last seconds' frames may still be in flight when the run ends
                    x, y = float(sec[ri, ui, si, 0]), float(sec[ri, ui, si, 1])
                    if not (math.isfinite(x) and math.isfinite(y)):
                        continue
                    k = place_bin(x, y)
                    self.key_of[ri, ui, si] = k
                    tmp.setdefault(k, []).append((ri * u + ui) * s + si)
        self.bins = {k: np.asarray(v, dtype=np.int64) for k, v in tmp.items()}
        self.populated = [k for k, v in self.bins.items() if len(v) >= MIN_BIN_SECONDS]

    def entries(self, key: Tuple[int, int]) -> np.ndarray:
        e = self.bins.get(key)
        if e is not None and len(e) >= MIN_BIN_SECONDS:
            return e
        best = min(self.populated, key=lambda k: (k[0] - key[0]) ** 2 + (k[1] - key[1]) ** 2)
        return self.bins[best]

    def unpack(self, flat: int) -> Tuple[int, int, int]:
        s = flat % self.seconds
        ru = flat // self.seconds
        return ru // self.units, ru % self.units, s


_BANKS: Dict[Tuple[str, str], V7Bank] = {}


def load_bank(n: int, tier: str, transport: str, split: str) -> V7Bank:
    path = BANK / f"n{n}" / f"{tier}_{transport}.npz"
    key = (str(path), split)
    if key not in _BANKS:
        if not path.exists():
            raise FileNotFoundError(f"no v7 bank {path}: python -m simulation.ns3.v7_bank build")
        _BANKS[key] = V7Bank(path, split)
    return _BANKS[key]


class V7IdealLink:
    """Paper 2's ideal reference tier: every frame decoded at once, every report and command delivered at once."""
    source = "ideal"

    def __init__(self, n: int) -> None:
        self.n = n

    def reset(self, rng: np.random.Generator) -> None:
        pass

    def step(self, t: float, xy: np.ndarray, airborne: np.ndarray, commands: np.ndarray) -> V7Step:
        n = self.n
        z = np.zeros(n)
        return V7Step([(i, t, t, 1, 0.0) for i in range(n) if airborne[i]], airborne.copy(), z.copy(), np.where(commands, 0.0, np.nan),
                      commands.astype(np.int64), np.ones(n, dtype=bool), np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=np.int16))

    def close(self) -> None:
        pass


class V7BankLink:
    source = "bank"

    def __init__(self, bank: V7Bank, n: int, cmd_arq: bool) -> None:
        self.bank, self.n, self.cmd_arq = bank, n, cmd_arq
        self.reset(np.random.default_rng(0))

    def reset(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.cur: List[Optional[Tuple[int, int, int]]] = [None] * self.n

    def _advance(self, i: int, key: Tuple[int, int]) -> Tuple[int, int, int]:
        b, c = self.bank, self.cur[i]
        if c is not None:
            r, u, s = c
            if s + 7 < b.seconds and tuple(int(v) for v in b.key_of[r, u, s + 1]) == key:
                self.cur[i] = (r, u, s + 1)
                return self.cur[i]
        e = b.entries(key)
        self.cur[i] = b.unpack(int(e[int(self.rng.integers(len(e)))]))
        return self.cur[i]

    def _command(self, r: int, u: int, s: int) -> Tuple[float, int]:
        """A mission upload started in second s: the bank's probe upload of the same kind started in that second -> (completion time after the
        start, 1 + retransmissions)."""
        a = self.bank.a
        v = float((a["mission_arq"] if self.cmd_arq else a["mission_none"])[r, u, s])
        rtx = int(a["mission_rtx"][r, u, s]) if self.cmd_arq else 0
        if v < -1.5:
            return math.inf, 1                              # no probe (past the run's end): treat as failed
        return (v / 1000.0 if v >= 0 else math.inf), 1 + max(rtx, 0)

    def step(self, t: float, xy: np.ndarray, airborne: np.ndarray, commands: np.ndarray) -> V7Step:
        n, b, a = self.n, self.bank, self.bank.a
        out = V7Step([], np.zeros(n, dtype=bool), np.full(n, np.nan),
                     np.full(n, np.nan), np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool), np.full(n, np.nan), np.full(n, np.nan),
                     np.zeros(n, dtype=np.int16), [])
        for i in range(n):
            if not airborne[i]:
                if commands[i]:
                    out.cmd_deliv_s[i], out.cmd_tx[i] = 0.0, 1          # on the pad: the dock's own link
                continue
            r, u, s = self._advance(i, place_bin(float(xy[i, 0]), float(xy[i, 1])))
            st = int(a["frame_status"][r, u, s])
            if st != -2:
                out.frames.append((i, t, t + float(a["frame_lat_s"][r, u, s]) if st == 1 else math.nan, st, float(a["frame_bytes"][r, u, s])))
            tel = a["telem"][r, u, 5 * s: 5 * s + 5]
            got = tel[tel >= 0]
            out.pos_ok[i] = got.size > 0 and float(got.min()) <= 1000.0
            out.pos_lat_s[i] = float(got.min()) / 1000.0 if got.size else np.nan
            if commands[i]:
                out.cmd_deliv_s[i], out.cmd_tx[i] = self._command(r, u, s)
            hb = float(a["hb"][r, u, s])
            out.hb_ok[i] = 0.0 <= hb <= 1000.0
            row = a["sec"][r, u, s]
            out.cell[i], out.ul_sinr_db[i], out.dl_sinr_db[i] = int(row[3]) if math.isfinite(row[3]) else 0, float(row[4]), float(row[5])
        return out

    def close(self) -> None:
        pass


class V7LiveLink:
    """ns-3 itself in lockstep (simulation/ns3/v7_lte.cc --mode=daemon): the check on the bank."""
    source = "live"
    BINARY = ROOT / "simulation" / "ns3" / "build" / "v7_lte"
    FADING = ROOT / "simulation" / "ns3" / "fading" / "fading_trace_RMaLOS_K7_42Hz.fad"

    def __init__(self, tier: str, transport: str, n: int, cmd_arq: bool, z: float = 120.0) -> None:
        cal = json.loads((ROOT / "data" / "v7" / "calibration.json").read_text())
        self.excess = float(cal["tiers"][tier]["excess_db"])
        self.transport, self.n, self.cmd_arq, self.z = transport, n, cmd_arq, z
        self.proc: Optional[subprocess.Popen] = None
        self._pending: List[Dict[int, float]] = [dict() for _ in range(n)]      # upload id -> ns-3 time it was started

    def reset(self, rng: np.random.Generator) -> None:
        self.close()
        from ppo.config import V7_MISSION_ITEMS
        args = [str(self.BINARY), "--mode=daemon", f"--n-ues={self.n}", f"--excess-db={self.excess}", f"--transport={self.transport}",
                f"--mission-items={int(V7_MISSION_ITEMS)}",
                f"--fading={self.FADING}", "--seed=13", f"--run={int(rng.integers(1, 2**31 - 1))}"]
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        if not json.loads(self.proc.stdout.readline() or "{}").get("ready"):
            raise RuntimeError("v7 ns-3 daemon did not start")
        self._off: Optional[float] = None          # ns-3 time minus environment time

    def step(self, t: float, xy: np.ndarray, airborne: np.ndarray, commands: np.ndarray) -> V7Step:
        assert self.proc is not None
        n = self.n
        req = {"cmd": "step", "pos": [[float(xy[i, 0]), float(xy[i, 1]), self.z] for i in range(n)], "air": [bool(v) for v in airborne],
               "commands": [bool(v) for v in commands], "cmd_arq": self.cmd_arq}
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        r = json.loads(self.proc.stdout.readline())
        t0 = float(r["t"])
        if self._off is None:
            self._off = t0 - t
        off = self._off
        out = V7Step([], np.zeros(n, dtype=bool), np.full(n, np.nan),
                     np.full(n, np.nan), np.zeros(n, dtype=np.int64), np.ones(n, dtype=bool), np.full(n, np.nan), np.full(n, np.nan),
                     np.zeros(n, dtype=np.int16), [])
        for i, d in enumerate(r["drones"]):
            for fid, cap, done, nbytes, pkts, status in d["frames"]:     # what ns-3 resolved this second (frames captured now or earlier)
                out.frames.append((i, float(cap) - off, (float(done) - off) if status == 1 else math.nan, int(status), float(nbytes)))
            out.pos_ok[i] = d["pos_age_s"] < 1.0
            out.pos_lat_s[i] = d["pos_age_s"]
            new = int(d["cmd_id"])
            if new >= 0:
                self._pending[i][new] = t0
                out.cmd_deliv_s[i], out.cmd_tx[i] = -1.0, 1          # pending unless it resolves within this second (below)
            for cid, done, rtx in d["missions"]:
                sent = self._pending[i].pop(int(cid), None)
                if sent is None:
                    continue
                if int(cid) == new:
                    out.cmd_deliv_s[i] = (float(done) - sent) if float(done) >= 0 else math.inf
                    out.cmd_tx[i] = 1 + int(rtx)
                else:
                    out.cmd_late.append((i, (float(done) - off) if float(done) >= 0 else math.nan))
            out.hb_ok[i] = d["hb_age_s"] < 1.0
            out.cell[i], out.ul_sinr_db[i], out.dl_sinr_db[i] = int(d["cell"]), float(d["ul_sinr_db"]), float(d["dl_sinr_db"])
        return out

    def close(self) -> None:
        if self.proc is not None:
            try:
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=30)
            except Exception:
                self.proc.kill()
            self.proc = None


def make_v7_link(tier: str, arm: str, n: int, source: str = "bank", split: str = "train"):
    if tier == "ideal":
        return V7IdealLink(n)
    transport, cmd_arq = arm_transport(arm)
    if source == "live":
        return V7LiveLink(tier, transport, n, cmd_arq)
    if source != "bank":
        raise ValueError(f"unknown link source {source!r}")
    return V7BankLink(load_bank(n, tier, transport, split), n, cmd_arq)
