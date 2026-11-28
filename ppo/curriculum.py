"""Curriculum scheduler for network-aware SAR training.

Progression philosophy (redesigned 2026-07-05). The earlier design ran four
*blocked, single-severity* stages: every episode in a stage used exactly one
fixed LTE tier (ideal, then mild, then medium, then harsh), switching the
whole training distribution at each advance. That is a reasonable difficulty
ramp but a WEAK robustness mechanism -- a policy trained that way specialises
to whatever tier is current, can drift away from earlier tiers, and (the key
gap) NEVER experiences a network that changes *within* a single flight, which
is exactly the real deployment concern.

The redesign keeps an easy-first ramp but trains for robustness the way
domain-randomized sim-to-real policies actually are:

  * Per-episode severity is SAMPLED from a distribution (``severity_weights``)
    rather than fixed. Later stages widen the distribution toward the harder
    tiers, so the policy keeps seeing the full range and cannot forget the
    easy end while learning the hard end.
  * Episodes can carry a mid-flight severity TRANSITION
    (``within_episode_transition_prob``): the channel starts at one sampled
    tier and jumps to another partway through. This is what teaches the
    policy to REACT to a link that degrades (or recovers) during a mission
    -- the scenario the deployed lawnmower fallback also guards.

The scheduler still lives outside the env (in ``train_sar.py``'s eval block)
because stage advancement needs cross-episode aggregated eval metrics (the
same ``combined_score`` the regression guardrail computes). The env stays a
"dumb" executor: it is handed the current stage's severity distribution +
transition probability via ``pool_overrides()`` and does the actual
per-episode sampling and within-episode transitions itself (see
``AnalyticalDetectionEnv._sample_episode_lte`` / ``set_lte_severity``), so the
sampling works identically on the analytical and real-PX4/ns-3 backends.
"""

from __future__ import annotations

import dataclasses
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional

import numpy as np

from env.domain_randomization import DomainRandomizationConfig
from ppo.config import LTE_SEVERITY_OVERRIDES


@dataclass
class CurriculumStage:
    name: str
    # Distribution over LTE severity names (keys must exist in
    # LTE_SEVERITY_OVERRIDES). Sampled per episode. Need not sum to 1 --
    # normalised at sampling time. This is the LIVE distribution:
    # adaptive reweighting rewrites it, always derived from
    # ``base_severity_weights`` below (never from its own previous value).
    severity_weights: Dict[str, float]
    domain_rand: DomainRandomizationConfig
    advance_threshold: float
    # Probability that an episode in this stage carries a single mid-episode
    # severity transition (start tier -> a second sampled tier). 0 = never.
    within_episode_transition_prob: float = 0.0
    min_episodes_before_advance: int = 0
    # Stall guard: advance anyway after this many evals in the stage even if
    # advance_threshold was never met (0 = no cap). A threshold set a little
    # too high must cost a few million steps, not the rest of the run.
    max_evals_before_advance: int = 0
    # The stage's configured distribution, frozen at construction. Adaptive
    # reweighting scales THESE, so a tier's weight is bounded at
    # base * (1 + boost) no matter how many evals have passed.
    base_severity_weights: Dict[str, float] = field(init=False, repr=False, default_factory=dict)

    def __post_init__(self) -> None:
        self.base_severity_weights = dict(self.severity_weights)

    def reset_weights(self) -> None:
        self.severity_weights = dict(self.base_severity_weights)

    @property
    def dominant_severity(self) -> str:
        """The highest-weighted severity -- used as the representative tier
        for logging and for the PX4 daemon's initial reconfigure."""
        return max(self.severity_weights.items(), key=lambda kv: kv[1])[0]

    @property
    def severities(self) -> List[str]:
        return list(self.severity_weights.keys())


def _stage_overrides(name: str) -> Dict[str, Any]:
    """The knobs config/field.toml sets for this stage (``[curriculum.stages.<name>]``); fields it leaves out keep the
    code's value. Applied when the stage is CONSTRUCTED, because a stage freezes its configured severity weights then."""
    from settings import central

    ov = central().curriculum.stages.get(name)
    if ov is None:
        return {}
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in dataclasses.asdict(ov).items() if v is not None}


def default_stages() -> List[CurriculumStage]:
    # Three stages: a clean-channel bootstrap, then two mixed-severity stages
    # of widening difficulty.
    #
    # advance_threshold history. 2026-07-04: the original 0.75/0.70/... were
    # unreachable, so they were recalibrated to 0.30/0.26/0.20 against a
    # ~0.39 combined-score peak (single backyard drone). That peak no longer
    # exists: the 3-drone field run (2026-10-30, seed 42) scored 0.55-0.69 on
    # every stage, so those bars were cleared on the first eval and every
    # advance fired at exactly min_episodes_before_advance -- a timer, not a
    # skill gate. The bars below sit just under what that run's policy
    # actually held on each stage's own mix, so advancing now needs the policy
    # to have learned the stage. max_evals_before_advance keeps a bar set
    # slightly too high from stalling a run.
    #
    # SCALE NOTE (2026-10-30, coverage_follows_footprint): the field configs
    # now credit coverage by the footprint at the current altitude, which
    # lifts every score. Measured on that definition (30 episodes, sampled
    # readout, the stage's own mix): an untrained network scores combined
    # 0.671 / 0.641 / 0.618 (bootstrap / moderate / severe) and the previous
    # run's policy 0.783 / 0.747 / 0.707. The bars sit about midway between
    # those floors and that reference. Re-measure with the same recipe if the
    # sensor model or the mixes change.
    stages = [
        CurriculumStage(
            name="ideal_bootstrap",
            # Clean channel only: "learn to fly and search at all" before any
            # network impairment or domain randomization is layered on.
            severity_weights={"ideal": 1.0},
            domain_rand=DomainRandomizationConfig(),
            within_episode_transition_prob=0.0,
            advance_threshold=0.72,
            min_episodes_before_advance=20,
            max_evals_before_advance=60,
        ),
        CurriculumStage(
            name="mixed_moderate",
            # Ideal through medium, weighted toward the easier end. Domain
            # randomization on. A quarter of episodes degrade/recover mid-flight.
            severity_weights={"ideal": 0.35, "lte_mild": 0.35, "lte_medium": 0.30},
            domain_rand=DomainRandomizationConfig.full_range(),
            within_episode_transition_prob=0.25,
            advance_threshold=0.69,
            min_episodes_before_advance=20,
            max_evals_before_advance=60,
        ),
        CurriculumStage(
            name="mixed_severe",
            # The FIELD ENVELOPE, plus a thin tail of the tiers outside it.
            # ideal..medium is what the link survey accepts and the release
            # gate scores (ppo/field_release.py IN_ENVELOPE); harsh/extreme
            # are report-only there ("do not fly") and the link model puts
            # per-observation detection at eta ~ 0.03 / 0.01 on them (the
            # bench measured ~5 % / ~0 % frame delivery), so they carry almost
            # no discovery signal. The previous 25 % + 15 % share, compounded
            # by the reweighting bug, became 100 % harsh/extreme and spent
            # most of the 2026-10-30 run learning coverage-only on links the
            # deployment declares out of bounds. 13 % keeps the policy
            # honest about a link that degrades mid-flight (40 % of episodes
            # carry a transition, drawn from this same distribution) without
            # letting the tail own the budget.
            severity_weights={
                "ideal": 0.20, "lte_mild": 0.30, "lte_medium": 0.37,
                "lte_harsh": 0.08, "lte_extreme": 0.05,
            },
            domain_rand=DomainRandomizationConfig.full_range(),
            within_episode_transition_prob=0.40,
            advance_threshold=0.66,
            min_episodes_before_advance=20,
        ),
    ]
    return [dataclasses.replace(st, **_stage_overrides(st.name)) if _stage_overrides(st.name) else st for st in stages]


class CurriculumScheduler:
    """Stage-gated curriculum controller.

    ``observe()`` is called once per eval (same cadence as the regression
    guardrail in ``train_sar.py``) with the identical ``combined_score``
    metric; ``pool_overrides()`` is broadcast to every worker on each stage
    change, handing the env the current stage's severity distribution +
    transition probability + domain-randomization config.
    """

    def __init__(
        self,
        stages: Optional[List[CurriculumStage]] = None,
        regression_threshold: float = 0.88,
        regression_min_episodes: int = 20,
        rng: Optional[np.random.Generator] = None,
        severity_reweight_alpha: float = 0.3,
        severity_reweight_boost: float = 0.6,
        score_window: int = 3,
    ) -> None:
        self.stages = stages if stages is not None else default_stages()
        if not self.stages:
            raise ValueError("CurriculumScheduler requires at least one stage")
        self.regression_threshold = regression_threshold
        self.regression_min_episodes = regression_min_episodes
        self.rng = rng if rng is not None else np.random.default_rng()
        # EMA smoothing for per-severity performance tracking, and how
        # strongly reweighting shifts sampling toward underperforming tiers
        # -- see update_severity_performance().
        self.severity_reweight_alpha = float(severity_reweight_alpha)
        self.severity_reweight_boost = float(severity_reweight_boost)
        # Advance / demote decisions use the mean of the last ``score_window``
        # evals, not the latest one. A single 30-episode eval has a standard
        # error of ~0.01 on the combined score; the 2026-10-30 run demoted a
        # whole stage on one eval 0.01 below its threshold and spent the rest
        # of the run near that edge.
        self.score_window = max(1, int(score_window))
        self._recent: Deque[float] = deque(maxlen=self.score_window)
        # Why the last stage change happened ("threshold" | "timeout" |
        # "regression"); None before any change. For the trainer's log line.
        self.last_transition_reason: Optional[str] = None

        self.stage_idx = 0
        # Incremented once per observe() call (i.e. once per eval -- the
        # same cadence as train_sar.py's eval_interval_updates), used for
        # advance/regression gating thresholds.
        self.evals_at_stage = 0
        self.best_score_at_stage = float("-inf")
        self.evals_since_best = 0
        # Per-severity combined-score EMA for the CURRENT stage -- reset on
        # every stage transition (see _reset_stage_counters). Keyed by
        # severity name; only populated for tiers actually in the current
        # stage's distribution.
        self._severity_score_ema: Dict[str, float] = {}

    @property
    def stage(self) -> CurriculumStage:
        return self.stages[self.stage_idx]

    @property
    def stage_name(self) -> str:
        return self.stage.name

    @property
    def at_final_stage(self) -> bool:
        return self.stage_idx == len(self.stages) - 1

    def observe(
        self,
        combined_score: float,
        total_steps: int,
        per_severity: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> None:
        """Call once per eval with the same combined_score used by the
        existing regression guardrail. May advance or demote a stage as a
        side effect.

        ``per_severity``: the eval's per-severity breakdown (see
        train_sar.py's _aggregate_eval_results), when the eval was
        stratified across the current stage's tiers. When given, drives
        adaptive reweighting -- see update_severity_performance().
        """
        del total_steps  # not currently used for gating; kept for the
        # persistence/logging call signature train_sar.py already has handy.
        if per_severity:
            self.update_severity_performance(per_severity)
        self._recent.append(float(combined_score))
        score = float(np.mean(self._recent))
        self.evals_at_stage += 1
        if score > self.best_score_at_stage:
            self.best_score_at_stage = score
            self.evals_since_best = 0
        else:
            self.evals_since_best += 1

        if (
            self.stage_idx > 0
            and self.best_score_at_stage > float("-inf")
            and score < self.regression_threshold * self.best_score_at_stage
            and self.evals_since_best >= self.regression_min_episodes
        ):
            self._demote()
            return

        stage = self.stage
        if self.at_final_stage:
            return
        if score >= stage.advance_threshold and self.evals_at_stage >= stage.min_episodes_before_advance:
            self._advance("threshold")
        elif stage.max_evals_before_advance and self.evals_at_stage >= stage.max_evals_before_advance:
            self._advance("timeout")

    def pool_overrides(self) -> Dict[str, Any]:
        """Bundle everything a worker needs to replicate this scheduler's
        current stage inside each (possibly remote) env.

        ``lte_curriculum`` is consumed by ``AnalyticalDetectionEnv`` at reset to
        sample the per-episode severity (and any within-episode transition).
        ``_lte_severity_name`` is the representative tier, used only for the
        PX4 daemon's initial reconfigure and for logging. The env resolves
        severity names to channel overrides itself via LTE_SEVERITY_OVERRIDES.
        """
        return {
            "lte_curriculum": {
                "severity_weights": dict(self.stage.severity_weights),
                "within_episode_transition_prob": float(
                    self.stage.within_episode_transition_prob
                ),
            },
            "_lte_severity_name": self.stage.dominant_severity,
            "_domain_randomization_config": self.stage.domain_rand,
        }

    def current_domain_randomization(self) -> DomainRandomizationConfig:
        return self.stage.domain_rand

    def _advance(self, reason: str = "threshold") -> None:
        self.stage_idx += 1
        self.last_transition_reason = reason
        self._reset_stage_counters()

    def _demote(self) -> None:
        self.stage_idx = max(0, self.stage_idx - 1)
        self.last_transition_reason = "regression"
        self._reset_stage_counters()

    def _reset_stage_counters(self) -> None:
        self.evals_at_stage = 0
        self.best_score_at_stage = float("-inf")
        self.evals_since_best = 0
        self._severity_score_ema = {}
        self._recent.clear()
        # Every stage goes back to its configured distribution: the one we
        # leave (so a later return starts clean) and the one we enter.
        for st in self.stages:
            st.reset_weights()

    def update_severity_performance(self, per_severity: Dict[str, Dict[str, float]]) -> None:
        """Adaptive (ADR-style) reweighting: track each severity tier's
        combined score (0.8*coverage + 0.2*discovery) as an EMA, and shift
        the CURRENT stage's severity_weights toward tiers the policy is
        currently weakest on -- replacing the static, hand-picked
        percentages default_stages() ships with a live, performance-driven
        mix once enough data has accumulated. Only reweights tiers already
        in the stage's distribution (does not add/remove tiers -- the stage
        definition still owns which tiers are in play at all).

        Mutates self.stage.severity_weights in place; the caller
        (train_sar.py) must re-broadcast pool_overrides() after every
        observe() call (not just on stage transitions) for a reweight to
        actually reach training -- see the eval-block comment there.
        """
        stage = self.stage
        for name, stats in per_severity.items():
            if name not in stage.severity_weights:
                continue  # e.g. "static" from a non-stratified eval, or a
                          # tier not in this stage -- not ours to reweight.
            score = 0.8 * float(stats.get("coverage", 0.0)) + 0.2 * float(stats.get("discovery_rate", 0.0))
            prev = self._severity_score_ema.get(name)
            self._severity_score_ema[name] = score if prev is None else (
                (1.0 - self.severity_reweight_alpha) * prev
                + self.severity_reweight_alpha * score
            )
        # Wait for every tier in the stage to have at least one data point --
        # otherwise an unseen tier reads as "0 score" and would instantly
        # grab most of the weight on the very first eval, before there's
        # been any real chance to observe it.
        if not all(name in self._severity_score_ema for name in stage.base_severity_weights):
            return
        best = max(self._severity_score_ema.values()) or 1e-6
        # Scale the CONFIGURED weights, not the live ones. The previous code
        # multiplied the already-reweighted dict on every eval, so a tier that
        # scored below the best compounded geometrically: in the 2026-10-30
        # run harsh/extreme went from 40 % of the configured mix to ~100 %
        # (replaying that run's evals through the old code reproduces the
        # drift exactly) and ideal/mild/medium fell to 0 %. Computed from
        # base, a tier is bounded at base * (1 + severity_reweight_boost).
        new_weights = {}
        for name, base_w in stage.base_severity_weights.items():
            relative = self._severity_score_ema[name] / best  # 1.0 = as good as the strongest tier
            new_weights[name] = base_w * (1.0 + self.severity_reweight_boost * (1.0 - relative))
        stage.severity_weights = new_weights

    # ── Persistence (mirrors the PyTorch state_dict()/load_state_dict()
    # convention already used for checkpoints elsewhere in this codebase) ──

    def state_dict(self) -> Dict[str, Any]:
        return {
            "stage_idx": self.stage_idx,
            "evals_at_stage": self.evals_at_stage,
            "best_score_at_stage": self.best_score_at_stage,
            "evals_since_best": self.evals_since_best,
            "recent_scores": [float(x) for x in self._recent],
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.stage_idx = int(state["stage_idx"])
        # Guard against a checkpoint written under a different stage count
        # (e.g. the pre-2026-07-05 four-stage curriculum): clamp into range.
        self.stage_idx = max(0, min(self.stage_idx, len(self.stages) - 1))
        self.evals_at_stage = int(state["evals_at_stage"])
        self.best_score_at_stage = float(state["best_score_at_stage"])
        self.evals_since_best = int(state["evals_since_best"])
        # Optional: checkpoints written before smoothing existed resume with
        # an empty window and refill it over the next few evals.
        self._recent.clear()
        self._recent.extend(float(x) for x in state.get("recent_scores", ()))
