"""ns-3 LENA in lockstep with the environment (simulation/ns3/p2_lte.cc --mode=daemon): the check on the bank (env/lte_link.py BankLink).

One ns-3 process per episode, the calibrated tier (data/ns3/calibration.json) and the drones' real positions every second. Each second every airborne
drone sends its report and the controller one command per airborne drone, with the protocol running INSIDE ns-3 (real ACK packets over the reverse
path, RFC 6298 timers, the FEC copy as a second packet). ~2x real time with six drones, so it is used on a subset (ppo.study --validate-live).
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

from env.lte_link import LinkStep, Protocol, tier_params

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "simulation" / "ns3" / "build" / "p2_lte"
FADING = ROOT / "simulation" / "ns3" / "fading" / "fading_trace_EVA_60kmph.fad"
CALIBRATION = ROOT / "data" / "ns3" / "calibration.json"
WARMUP_STEPS = 7          # idle seconds after the daemon's own 3 s: attach and first CQI reports (the bank drops its first 10 s)


class LiveLink:
    source = "live"

    def __init__(self, tier: str, protocol: Protocol, n: int) -> None:
        self.tier, self.protocol, self.n = tier, protocol, n
        self.cal = tier_params(json.loads(CALIBRATION.read_text()), n, tier)            # this fleet size's calibration (the bank was built with the same)
        self.proc: Optional[subprocess.Popen] = None

    def _call(self, msg: dict) -> dict:
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"ns-3 daemon exited ({self.proc.poll()})")
        return json.loads(line)

    def reset(self, rng: np.random.Generator) -> None:
        self.close()
        c = self.cal
        args = [str(BINARY), "--mode=daemon", f"--n-ues={self.n}", f"--excess-db={c['excess_db']}", f"--owd-ms={c['owd_ms']}", f"--loss={c['loss']}",
                f"--bw-mbps={c['bw_mbps']}", f"--fading={FADING}", "--seed=13", f"--run={int(rng.integers(1, 2**31 - 1))}"]
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        ready = json.loads(self.proc.stdout.readline() or "{}")
        if not ready.get("ready"):
            raise RuntimeError(f"ns-3 daemon did not start ({self.proc.poll()})")
        pad = [[2500.0, 2500.0, 120.0]] * self.n
        for _ in range(WARMUP_STEPS):
            self._call({"cmd": "step", "pos": pad, "reports": [False] * self.n, "commands": [False] * self.n})

    def step(self, xyz: np.ndarray, airborne: np.ndarray) -> LinkStep:
        pr = self.protocol
        air = [bool(a) for a in airborne]
        r = self._call({"cmd": "step", "pos": [[float(v) for v in p] for p in xyz], "reports": air, "commands": air,
                        "obs_arq": pr.obs_arq, "cmd_arq": pr.cmd_arq, "fec": pr.fec})
        n = self.n
        out = {k: (np.ones(n, dtype=bool), np.zeros(n), np.zeros(n, dtype=np.int16)) for k in ("reports", "commands")}
        for k in out:
            ok, lat, tx = out[k]
            for i, m in enumerate(r[k]):
                if m is not None:
                    ok[i], lat[i], tx[i] = bool(m["ok"]), float(m["lat_ms"]), int(m["tx"])
        return LinkStep(*out["reports"], *out["commands"], np.asarray(r["ul_sinr_db"], dtype=float), np.asarray(r["dl_sinr_db"], dtype=float),
                        np.asarray(r["cell"], dtype=np.int16))

    def close(self) -> None:
        if self.proc is not None:
            try:
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=30)
            except Exception:
                self.proc.kill()
            self.proc = None
