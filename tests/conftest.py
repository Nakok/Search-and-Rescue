"""Every test file belongs to one area (a pytest marker), so `./check.sh fleet` or `pytest -m "link and not slow"` runs
exactly the tests of that part. The map lives here, not in the files, so a test file needs no edit to be re-filed.
test_architecture.py fails when a test file is missing from the map: a new file cannot silently fall outside every area.

`slow` is set by name below; find candidates with `pytest --durations=25` and add them. `./check.sh quick` skips them.
"""

from __future__ import annotations

import pytest

# The generic mechanics tests build their worlds from a frozen small kit-era fleet (tests/kit_fleet_fixture.py); registered here for the session only.
from ppo.config import SAR_EXPERIMENTS as _REGISTRY  # noqa: E402
from tests.kit_fleet_fixture import register_kit_experiments  # noqa: E402

register_kit_experiments(_REGISTRY)

AREAS = {
    "arch": ["test_architecture"],
    "config": ["test_config", "test_progress"],
    "train": ["test_analytical_env", "test_curriculum", "test_domain_randomization", "test_dynamic_topology", "test_eval_select", "test_eval_stratification",
              "test_fleet", "test_ray_env_pool", "test_regression_guard", "test_deconflict", "test_layer_in_training", "test_search_altitude_eval",
              "test_spatial_policy"],
    "link": ["test_lte_eta_formula", "test_paper3", "test_v7_link", "test_v7_sensing", "test_v7_search_area", "test_study_v7"],
    "sim": ["test_godot_parity"],
}
AREA_OF = {mod: area for area, mods in AREAS.items() for mod in mods}

# "file" or "file::part of the test id": tests measured over ~5 s
SLOW = [
    "test_ray_env_pool",                                         # a real local Ray cluster
    "test_godot_parity",                                         # headless Godot missions
]


def pytest_collection_modifyitems(config, items):
    for item in items:
        mod = item.module.__name__.rsplit(".", 1)[-1]
        if mod in AREA_OF:
            item.add_marker(getattr(pytest.mark, AREA_OF[mod]))
        if any(item.nodeid.split("::")[0].endswith(f"{s.split('::')[0]}.py") and (("::" not in s) or s.split("::", 1)[1] in item.nodeid)
               for s in SLOW):
            item.add_marker(pytest.mark.slow)
