"""Godot 4 as the flight physics of the evaluation missions (simulation/godot): lockstep, 100 Hz, one environment second = 100 physics ticks.

``GodotFleet`` starts a headless Godot 4.3 (mono) process on a free localhost port and drives it; ``GodotDetectionEnv`` is the environment with its
kinematics replaced by Godot's airframes (simulation/godot/scripts/Quadrotor.cs): every waypoint, return and hover the environment's flight logic
decides is flown by Godot, and the positions, velocities and headings the mission sees are Godot's. Battery, swaps, sensing, belief, reward and the
link are the environment's, unchanged. Training uses the environment's own kinematics, set to the same limits (ppo.config.KINEMATICS); tests/
test_godot_parity.py checks the two agree.
"""
from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from env.analytical_env import AnalyticalDetectionEnv

PROJECT = Path(__file__).resolve().parents[1] / "simulation" / "godot"
DEFAULT_BIN = "/opt/godot-mono/Godot_v4.3-stable_mono_linux_x86_64/Godot_v4.3-stable_mono_linux.x86_64"


def godot_binary() -> str:
    return os.environ.get("GODOT_BIN", DEFAULT_BIN)


def godot_available() -> bool:
    return Path(godot_binary()).is_file() and (PROJECT / ".godot" / "mono" / "temp" / "bin" / "Debug" / "P3Flight.dll").is_file()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class GodotFleet:
    """One headless Godot process flying ``n`` airframes in lockstep."""

    def __init__(self, n: int, timeout_s: float = 120.0) -> None:
        if not godot_available():
            raise FileNotFoundError(f"Godot not ready: {godot_binary()} and {PROJECT}/.godot (build: dotnet build simulation/godot/P3Flight.csproj)")
        self.n = n
        self.port = _free_port()
        env = {**os.environ, "P3_GODOT_PORT": str(self.port), "DOTNET_EnableDiagnostics": "0"}
        self._log = open(os.devnull, "w")
        self.proc = subprocess.Popen([godot_binary(), "--headless", "--fixed-fps", "100", "--path", str(PROJECT)],
                                     env=env, stdout=self._log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while True:
            try:
                self.sock = socket.create_connection(("127.0.0.1", self.port), timeout=timeout_s)
                break
            except OSError:
                if self.proc.poll() is not None or time.time() - t0 > timeout_s:
                    raise RuntimeError(f"Godot did not start (exit {self.proc.poll()})")
                time.sleep(0.2)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._r = self.sock.makefile("r")
        self._w = self.sock.makefile("w")

    def _call(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        self._w.write(json.dumps(msg) + "\n")
        self._w.flush()
        line = self._r.readline()
        if not line:
            raise RuntimeError(f"Godot closed the connection (exit {self.proc.poll()})")
        return json.loads(line)

    def reset(self, xyz: Sequence[Sequence[float]]) -> None:
        self._call({"cmd": "reset", "pos": [list(map(float, p)) for p in xyz]})

    def step(self, fly: List[Optional[Sequence[float]]], park: List[Optional[Sequence[float]]]) -> Dict[str, np.ndarray]:
        r = self._call({"cmd": "step", "fly": [None if f is None else list(map(float, f)) for f in fly],
                        "park": [None if p is None else list(map(float, p)) for p in park]})
        return {"pos": np.asarray(r["pos"], dtype=np.float64), "vel": np.asarray(r["vel"], dtype=np.float64), "yaw": np.asarray(r["yaw"], dtype=np.float64)}

    def close(self) -> None:
        try:
            self._w.write(json.dumps({"cmd": "quit"}) + "\n")
            self._w.flush()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.sock.close()
        self._log.close()


class GodotDetectionEnv(AnalyticalDetectionEnv):
    """The environment flown by Godot 4: ``_update_pid`` records the setpoint instead of integrating, one Godot step flies every drone's second."""

    def __init__(self, config: Dict[str, Any], fleet: Optional[GodotFleet] = None) -> None:
        super().__init__(config)
        self._godot = fleet if fleet is not None else GodotFleet(self.n_drones)
        self._own_godot = fleet is None
        self._fly: List[Optional[List[float]]] = [None] * self.n_drones

    def reset(self, *, seed: int | None = None, options: Dict[str, Any] | None = None):
        obs, info = super().reset(seed=seed, options=options)
        self._godot.reset([[d.x, d.y, d.z] for d in self.drones])
        return obs, info

    def _update_pid(self, idx: int, target_xy: np.ndarray) -> None:
        drone = self.drones[idx]
        if drone.battery <= 0.0:
            drone.vx = drone.vy = drone.speed = 0.0
            return
        self._fly[idx] = [float(target_xy[0]), float(target_xy[1]), float(self.alt_levels_m[int(self.drone_alt[idx])])]
        # the analytic model's drain, at the speed Godot flew the last second
        drain = self.battery_drain_per_step + self.battery_drain_speed_coef * (drone.speed / max(self.max_speed_mps, 1e-6))
        drone.battery = max(drone.battery - drain, 0.0)

    def _fleet_control_step(self, wp_actions: np.ndarray, alt_actions: np.ndarray) -> float:
        self._fly = [None] * self.n_drones
        penalty = super()._fleet_control_step(wp_actions, alt_actions)
        park = [None if self._fly[i] is not None else [d.x, d.y, d.z] for i, d in enumerate(self.drones)]
        out = self._godot.step(self._fly, park)
        for i, d in enumerate(self.drones):
            if self._fly[i] is None:
                continue
            d.x, d.y, d.z = (float(v) for v in out["pos"][i])
            d.vx, d.vy = float(out["vel"][i, 0]), float(out["vel"][i, 1])
            d.speed = math.hypot(d.vx, d.vy)
            d.yaw = float(out["yaw"][i])
        return penalty

    def close(self) -> None:
        if self._own_godot:
            self._godot.close()
        super().close()
