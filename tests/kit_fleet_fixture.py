"""A small fleet world for the generic fleet-mechanics tests: the swap-station queue, the separation guard, the deconfliction layer, domain randomisation.

Frozen 2026-11-22 from the kit-era builder (3 X500s over a 150 m site, 5 m cells, a 10 x 10 waypoint grid, one pad row, one swap station) when that builder was removed with the rest of the kit
(PPO_DEPLOY_archive/removed_20261122). It is a TEST FIXTURE only: the study's worlds are paper 2's (ppo.config.paper2_experiment), and these mechanics are exercised at paper 2's scale in
tests/test_paper2_replica.py. A small world keeps these tests fast and their geometry hand-checkable.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict

_DATA = json.loads((Path(__file__).parent / "data" / "kit_fleet_config.json").read_text())

FIELD_EPISODE_RANDOMIZATION: Dict[str, Any] = copy.deepcopy(_DATA["episode_randomization"])
KIT_EXPERIMENTS: Dict[str, Dict[str, Any]] = _DATA["experiments"]          # field_fleet3, field_fleet6 (3 and 6 drones, 150 m site) and px4_single_drone


def field_fleet_experiment() -> Dict[str, Any]:
    """A fresh copy of the frozen small fleet experiment (3 drones)."""
    return copy.deepcopy(KIT_EXPERIMENTS["field_fleet3"])


def register_kit_experiments(registry: Dict[str, Dict[str, Any]]) -> None:
    """Add the frozen kit-era worlds to ``ppo.config.SAR_EXPERIMENTS`` for the TEST session only (the study's registry is paper 2's)."""
    for name, cfg in KIT_EXPERIMENTS.items():
        registry.setdefault(name, copy.deepcopy(cfg))
