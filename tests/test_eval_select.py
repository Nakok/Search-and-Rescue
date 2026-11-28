"""ppo.eval_select: smoothed best-model selection inputs and the rolling
candidate-checkpoint record that ppo.field_release screens."""

from __future__ import annotations

import json

import pytest
import torch

from ppo.eval_select import (
    CheckpointRecorder,
    EvalSmoother,
    combined_score,
    load_checkpoint_index,
)
from ppo.train_sar import _select_final_checkpoint


@pytest.mark.parametrize("final_score,best_score,expected", [(0.8, 0.7, 2.0), (0.7, 0.8, 1.0)])
def test_selected_model_is_the_model_saved_for_study(tmp_path, final_score, best_score, expected):
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    path = tmp_path / "best_model_seed42.pt"
    torch.save(model.state_dict(), path)
    final_state = {"weight": torch.tensor([[2.0]])}
    selected = _select_final_checkpoint(model, final_state, final_score, best_score, path)
    assert selected == (final_score > best_score)
    assert model.weight.item() == expected
    assert torch.load(path, weights_only=True)["weight"].item() == expected


def test_combined_score_is_the_training_metric():
    assert combined_score(0.65, 0.5) == pytest.approx(0.8 * 0.65 + 0.2 * 0.5)


class TestEvalSmoother:
    def test_mean_of_the_window(self):
        sm = EvalSmoother(window=3)
        sm.push(0.60, 0.5)
        sm.push(0.62, 0.5)
        cov, disc, comb = sm.push(0.64, 0.8)
        assert cov == pytest.approx(0.62)
        assert disc == pytest.approx(0.6)
        assert comb == pytest.approx(combined_score(0.62, 0.6))

    def test_oldest_eval_drops_out(self):
        sm = EvalSmoother(window=2)
        sm.push(0.0, 0.0)
        sm.push(1.0, 1.0)
        cov, _, _ = sm.push(1.0, 1.0)
        assert cov == pytest.approx(1.0)

    def test_full_only_once_the_window_is_filled(self):
        sm = EvalSmoother(window=3)
        assert not sm.full
        sm.push(0.5, 0.5)
        sm.push(0.5, 0.5)
        assert not sm.full  # selection is held off on a part-filled window
        sm.push(0.5, 0.5)
        assert sm.full

    def test_reset_starts_over(self):
        sm = EvalSmoother(window=2)
        sm.push(0.9, 0.9)
        sm.push(0.9, 0.9)
        sm.reset()
        assert not sm.full
        cov, _, _ = sm.push(0.1, 0.1)
        assert cov == pytest.approx(0.1)  # no memory of the previous stage's mix

    def test_a_lucky_spike_is_damped(self):
        """The 2026-10-30 best_model was a 2.6-sigma single-eval draw; the
        smoothed score of the same series is far lower."""
        sm = EvalSmoother(window=3)
        series = [0.60, 0.61, 0.60, 0.67, 0.61, 0.60]
        smoothed = [sm.push(c, 0.1)[2] for c in series]
        raw_best = max(combined_score(c, 0.1) for c in series)
        assert max(smoothed) < raw_best - 0.01


class TestCheckpointRecorder:
    def _model(self):
        return torch.nn.Linear(2, 2)

    def test_saves_on_the_interval_only(self, tmp_path):
        rec = CheckpointRecorder(tmp_path, seed=7, interval_steps=1000)
        m = self._model()
        assert rec.maybe_save(m, 500, "mixed_severe", 2, 0.5) is None
        p = rec.maybe_save(m, 1000, "mixed_severe", 2, 0.5)
        assert p is not None and p.exists()
        assert rec.maybe_save(m, 1500, "mixed_severe", 2, 0.5) is None
        assert rec.maybe_save(m, 2100, "mixed_severe", 2, 0.5) is not None

    def test_disabled_never_saves(self, tmp_path):
        rec = CheckpointRecorder(tmp_path, seed=7, interval_steps=0)
        assert not rec.enabled
        assert rec.maybe_save(self._model(), 10**9, "s", 0, 0.5) is None
        assert rec.maybe_save(self._model(), 10**9, "s", 0, 0.5, force=True) is None
        assert not (tmp_path / "checkpoints").exists()

    def test_stage_end_checkpoint_is_forced_and_does_not_reset_the_schedule(self, tmp_path):
        rec = CheckpointRecorder(tmp_path, seed=7, interval_steps=1000)
        m = self._model()
        rec.maybe_save(m, 1000, "mixed_moderate", 1, 0.6)
        rec.maybe_save(m, 1200, "mixed_moderate", 1, 0.6, force=True)  # stage change
        entries = json.loads(rec.index_path.read_text())
        assert [e["kind"] for e in entries] == ["periodic", "stage_end"]
        assert rec.maybe_save(m, 1900, "mixed_severe", 2, 0.5) is None  # 900 < 1000 since the last periodic
        assert rec.maybe_save(m, 2000, "mixed_severe", 2, 0.5) is not None

    def test_resume_continues_the_schedule_from_the_index(self, tmp_path):
        rec = CheckpointRecorder(tmp_path, seed=7, interval_steps=1000)
        rec.maybe_save(self._model(), 3000, "mixed_severe", 2, 0.5)
        again = CheckpointRecorder(tmp_path, seed=7, interval_steps=1000)
        assert not again.due(3500)
        assert again.due(4000)
        assert len(again.entries) == 1

    def test_saved_file_is_a_plain_state_dict(self, tmp_path):
        rec = CheckpointRecorder(tmp_path, seed=7, interval_steps=1)
        m = self._model()
        p = rec.maybe_save(m, 10, "s", 0, None)
        sd = torch.load(p, map_location="cpu")
        assert set(sd) == set(m.state_dict())  # loadable like best_model.pt


class TestLoadCheckpointIndex:
    def test_missing_index_is_empty(self, tmp_path):
        assert load_checkpoint_index(tmp_path, 42) == []

    def test_sorted_and_drops_missing_files(self, tmp_path):
        rec = CheckpointRecorder(tmp_path, seed=42, interval_steps=1000)
        m = torch.nn.Linear(1, 1)
        rec.maybe_save(m, 2000, "mixed_severe", 2, 0.5)
        rec.maybe_save(m, 1000, "mixed_severe", 2, 0.5, force=True)
        gone = rec.maybe_save(m, 4000, "mixed_severe", 2, 0.5)
        gone.unlink()
        out = load_checkpoint_index(tmp_path, 42)
        assert [e["step"] for e in out] == [1000, 2000]
        assert all(e["path"].exists() for e in out)
