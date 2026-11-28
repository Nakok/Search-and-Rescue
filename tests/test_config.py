"""The study's configuration (settings/schema.py, settings/loader.py, config/paper3.toml): the lean schema, the loader's precedence and error messages, ``extends``, and the ``ops`` commands."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from ops import cli as ops_cli
from ops import plan as plan_mod
from settings import loader
from settings.schema import Config, ConfigError, Ppo, Run, fleet_size

REPO = Path(__file__).resolve().parents[1]
FAKE = plan_mod.Cluster(True, cpus=252, nodes=29)


def _write(tmp_path, text, name="c.toml"):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_the_defaults_are_papers_2_recipe_and_validate():
    c = Config().validate()
    assert (c.run.experiment, c.run.timesteps, c.run.seeds) == ("p3_ideal_d6", 3_000_000, (42, 43, 44))
    assert (c.ppo.learning_rate, c.ppo.lr_final, c.ppo.eval_temperature, c.ppo.target_lock, c.ppo.deconflict) == (1e-4, 1e-5, 0.0, True, False)
    assert fleet_size("p3_ideal_d3") == 3 and fleet_size("p3_lte_harsh_d6") == 6 and fleet_size("nonsense") is None and fleet_size("p2_ideal_d6") is None
    assert fleet_size("v7_lte_harsh_d3") == 3 and fleet_size("v7_ideal_d6") == 6 and fleet_size("v7_lte_harsh_d4") is None


def test_the_shipped_file_differs_from_papers_2_defaults_only_where_it_says_so():
    """The measured deviations (docs/paper3.md, "Pilot"): a learning rate 10x paper 2's, and 10x again for the spatial waypoint head's cell network. The readout is paper 2's
    (argmax). Anything else that differs from the defaults is an accident."""
    shipped = loader.load(REPO / "config" / "paper3.toml")
    got, base = dataclasses.asdict(shipped.ppo), dataclasses.asdict(Ppo())
    assert {k for k in got if got[k] != base[k]} == {"learning_rate", "lr_final", "cell_lr_mult", "target_lock"}
    assert (got["learning_rate"], got["lr_final"], got["cell_lr_mult"], got["target_lock"], got["eval_temperature"]) == (1e-3, 1e-4, 10.0, False, 0.0)
    assert dataclasses.asdict(shipped.run) == dataclasses.asdict(Run())


def test_unknown_keys_are_errors_with_a_suggestion(tmp_path):
    with pytest.raises(ConfigError, match="learning_rate"):
        loader.load(_write(tmp_path, "[ppo]\nlearning_rat = 1e-4\n"))
    with pytest.raises(ConfigError):
        loader.load(_write(tmp_path, "[nope]\nx = 1\n"))


def test_out_of_range_values_name_the_key(tmp_path):
    with pytest.raises(ConfigError, match="ppo.learning_rate"):
        loader.load(_write(tmp_path, "[ppo]\nlearning_rate = 0.5\n"))
    with pytest.raises(ConfigError, match="run.experiment"):
        loader.load(_write(tmp_path, '[run]\nexperiment = "field_fleet3"\n'))
    with pytest.raises(ConfigError, match="run.timesteps"):
        loader.load(_write(tmp_path, "[run]\ntimesteps = 1000\n"))


def test_the_readout_may_be_argmax_or_a_sampling_temperature(tmp_path):
    assert loader.load(_write(tmp_path, "[ppo]\neval_temperature = 0.0\n")).ppo.eval_temperature == 0.0
    assert loader.load(_write(tmp_path, "[ppo]\neval_temperature = 0.5\n")).ppo.eval_temperature == 0.5
    with pytest.raises(ConfigError, match="eval_temperature"):
        loader.load(_write(tmp_path, "[ppo]\neval_temperature = 0.01\n"))


def test_precedence_is_defaults_then_file_then_overrides(tmp_path):
    f = _write(tmp_path, '[run]\nexperiment = "p3_ideal_d3"\nseeds = [1, 2]\n')
    assert loader.load(f).run.seeds == (1, 2)
    c = loader.load(f, ["run.seeds=[9]", "ppo.learning_rate=2e-4"])
    assert c.run.seeds == (9,) and c.ppo.learning_rate == 2e-4 and c.run.experiment == "p3_ideal_d3"


def test_a_config_can_extend_another_and_the_child_wins(tmp_path):
    _write(tmp_path, '[run]\nexperiment = "p3_ideal_d6"\nseeds = [7]\n[ppo]\nlearning_rate = 3e-4\n', "base.toml")
    child = _write(tmp_path, 'extends = "base.toml"\n[run]\nexperiment = "p3_ideal_d3"\n')
    c = loader.load(child)
    assert (c.run.experiment, c.run.seeds, c.ppo.learning_rate) == ("p3_ideal_d3", (7,), 3e-4)
    assert [p.name for p in loader.chain(child)] == ["c.toml", "base.toml"]


def test_the_training_block_carries_the_optimiser_and_only_deliberate_changes():
    block = Config().validate().training_block()
    assert block["learning_rate"] == 1e-4 and block["eval_temperature"] == 0.0 and "deconflict" not in block and "target_lock" not in block and "eval_smoothing_window" not in block
    c = dataclasses.replace(Config(), ppo=dataclasses.replace(Ppo(), deconflict=True, target_lock=False, eval_smoothing_window=5))
    b = c.validate().training_block()
    assert b["deconflict"] is True and b["target_lock"] is False and b["eval_smoothing_window"] == 5


def test_the_throughput_guardrail_is_off_so_the_evaluation_cadence_is_fixed():
    """The trainer's guardrail would set the evaluation interval to 50 updates (of 55) whenever the windowed steps/s dips under target_sps; the cadence of
    the in-training evaluations, and so the best model, must not depend on how busy a node is. 0 switches it off."""
    assert Config().validate().training_block()["target_sps"] == 0.0
    with pytest.raises(ConfigError):
        dataclasses.replace(Config(), ppo=dataclasses.replace(Ppo(), target_sps=-1.0)).validate()
    from ppo.config import paper3_experiment
    assert paper3_experiment(6, "lte_medium")["training"]["target_sps"] == 0.0        # what the trainer reads, not only the settings


def test_ops_get_show_and_snapshot(tmp_path, capsys):
    assert ops_cli.get_path(Config(), "ppo.learning_rate") == 1e-4
    with pytest.raises(ConfigError):
        ops_cli.get_path(Config(), "ppo.nope")
    assert ops_cli.main(["--config", str(REPO / "config" / "paper3.toml"), "snapshot", str(tmp_path / "run")]) == 0
    assert (tmp_path / "run" / "run_config.toml").is_file() and json.loads((tmp_path / "run" / "run_config_effective.json").read_text())["run"]["experiment"] == "p3_ideal_d6"
    assert ops_cli.main(["validate"]) == 0 and "OK" in capsys.readouterr().out


def test_the_plan_states_paper_2s_update_count():
    lines = plan_mod.make_plan(Config().validate(), FAKE)
    text = "\n".join(lines)
    assert "214 workers x 4 envs = 856" in text and "55 updates of 54,784" in text and "p3_ideal_d6: 6 drones" in text
    one = plan_mod.make_plan(Config().validate(), FAKE, workers=64)
    assert "64 workers x 4 envs = 256" in "\n".join(one)
