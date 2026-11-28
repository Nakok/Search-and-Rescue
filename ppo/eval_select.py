"""Checkpoint selection helpers for ``train_sar``: smoothing of the noisy
periodic eval, and a rolling record of candidate checkpoints.

Why this exists (forensic, 2026-10-30 field_fleet3 seed 42). The deployed
``best_model.pt`` was the highest of 75 single 30-episode evals, each on
freshly drawn episodes (standard error ~0.011 on coverage): 2.6 sigma above the
mean of those evals, so mostly a lucky draw. Its baseline was also an eval
taken on the previous (easier) stage's mix, which the new stage then had to
beat. And only that one checkpoint was kept, so the release gate had nothing to
choose between. The fixes:

  * ``EvalSmoother`` -- selection and the regression guard see the mean of the
    last few evals, not one; the caller holds off until the window is full
    and resets it on every curriculum stage change.
  * ``CheckpointRecorder`` -- a checkpoint every ``interval_steps`` plus one at
    every stage change, with an index (step, stage, smoothed score), so
    ``ppo.field_release`` can screen several candidates on the real stress
    conditions instead of trusting one noisy training-time number.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import torch

COV_WEIGHT = 0.8
DISC_WEIGHT = 0.2

# Eval episodes are seeded from here (+ the run seed) on every eval when
# PPOConfig.fixed_eval_seed is on: every eval then replays the same scenarios,
# so a difference between two evals is the policy's, not the episode draw's.
# Disjoint from the final-eval seeds (+9_000_000) and the release stress
# seed (900_000).
FIXED_EVAL_SEED_OFFSET = 700_000


def combined_score(coverage: float, discovery: float) -> float:
    """The training metric: 0.8 x coverage + 0.2 x discovery."""
    return COV_WEIGHT * float(coverage) + DISC_WEIGHT * float(discovery)


class EvalSmoother:
    """Mean of the last ``window`` evals' (coverage, discovery)."""

    def __init__(self, window: int = 3) -> None:
        self.window = max(1, int(window))
        self._cov: Deque[float] = deque(maxlen=self.window)
        self._disc: Deque[float] = deque(maxlen=self.window)

    def push(self, coverage: float, discovery: float) -> Tuple[float, float, float]:
        """Record one eval; return the smoothed ``(coverage, discovery,
        combined)`` over the window so far."""
        self._cov.append(float(coverage))
        self._disc.append(float(discovery))
        cov = sum(self._cov) / len(self._cov)
        disc = sum(self._disc) / len(self._disc)
        return cov, disc, combined_score(cov, disc)

    @property
    def full(self) -> bool:
        """True once the window holds ``window`` evals. Selection is held off
        until then: a one-eval 'smoothed' score is just the noisy raw one."""
        return len(self._cov) >= self.window

    def reset(self) -> None:
        self._cov.clear()
        self._disc.clear()


class CheckpointRecorder:
    """Writes ``checkpoints/ckpt_seed<S>_step<N>.pt`` and keeps
    ``checkpoints/index_seed<S>.json`` (a list of
    ``{step, stage, stage_idx, score, file}``) up to date.

    ``interval_steps <= 0`` disables the periodic saves; ``force=True`` (used
    at a stage change) saves regardless. Resuming a crashed run re-reads the
    index, so the schedule continues instead of restarting.
    """

    def __init__(self, log_dir: Path, seed: int, interval_steps: int) -> None:
        self.dir = Path(log_dir) / "checkpoints"
        self.seed = int(seed)
        self.interval = int(interval_steps)
        self.index_path = self.dir / f"index_seed{self.seed}.json"
        self.entries: List[Dict[str, Any]] = []
        if self.index_path.exists():
            try:
                self.entries = list(json.loads(self.index_path.read_text()))
            except Exception:
                self.entries = []
        self._last_periodic = max(
            (int(e["step"]) for e in self.entries if e.get("kind") == "periodic"), default=0
        )

    @property
    def enabled(self) -> bool:
        return self.interval > 0

    def due(self, total_steps: int) -> bool:
        return self.enabled and (int(total_steps) - self._last_periodic) >= self.interval

    def maybe_save(
        self,
        model: torch.nn.Module,
        total_steps: int,
        stage: str,
        stage_idx: int,
        score: Optional[float],
        force: bool = False,
    ) -> Optional[Path]:
        if not self.enabled or not (force or self.due(total_steps)):
            return None
        self.dir.mkdir(parents=True, exist_ok=True)
        name = f"ckpt_seed{self.seed}_step{int(total_steps):010d}.pt"
        path = self.dir / name
        torch.save(model.state_dict(), path)
        kind = "stage_end" if force else "periodic"
        if kind == "periodic":
            self._last_periodic = int(total_steps)
        self.entries.append({
            "step": int(total_steps), "stage": stage, "stage_idx": int(stage_idx),
            "score": None if score is None else float(score), "kind": kind, "file": name,
        })
        self.index_path.write_text(json.dumps(self.entries, indent=2))
        return path


def load_checkpoint_index(run_dir: Path, seed: int) -> List[Dict[str, Any]]:
    """The recorded candidate checkpoints of a finished run, oldest first,
    each with an absolute ``path``. Entries whose file is gone are dropped; a
    run that predates the recorder returns ``[]``."""
    idx = Path(run_dir) / "checkpoints" / f"index_seed{seed}.json"
    if not idx.exists():
        return []
    out = []
    for e in json.loads(idx.read_text()):
        p = idx.parent / e["file"]
        if p.exists():
            out.append({**e, "path": p})
    return sorted(out, key=lambda e: e["step"])
