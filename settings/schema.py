"""The typed, validated shape of ``config/paper3.toml``: every knob of the study in one place.

The world, link tiers and protocol arms live in code (``ppo.config.paper3_experiment``, ``env.lte_link``); this file holds only what a run chooses: which
cell, seeds and budget (``run``), the optimiser (``ppo``) and where the environments run (``cluster``). Defaults are paper 2's recipe. Unknown keys and
out-of-range values are errors with the dotted name of the offender, never silently ignored.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

STAGE_NAMES = ("ideal_bootstrap", "mixed_moderate", "mixed_severe")


SEVERITIES = ("ideal", "lte_mild", "lte_medium", "lte_harsh", "lte_extreme")


class ConfigError(ValueError):
    """A problem in the configuration, with the dotted path of the key at fault."""


def _check(cond: bool, path: str, msg: str) -> None:
    if not cond:
        raise ConfigError(f"{path}: {msg}")


_CELL = re.compile(r"^(?:p3|v7)_(?:ideal|lte_mild|lte_medium|lte_harsh|lte_extreme)_d([36])$")   # p3_ = paper 3 v6, v7_ = the realistic network


def fleet_size(experiment: str) -> Optional[int]:
    """Drones a training cell flies (p3_<tier>_d<3|6> or v7_<tier>_d<3|6>), or None for a name that is not one."""
    m = _CELL.match(experiment)
    return int(m.group(1)) if m else None


@dataclass(frozen=True)
class Run:
    """What one training run does. Read by ``ppo/train_sar.py`` and ``cluster/run_paper3.sh`` (via ``python -m ops``)."""
    experiment: str = "p3_ideal_d6"                 # a training cell: p3_<tier>_d<3|6> (ppo.config.paper3_experiment)
    log_root: str = "logs/paper3"                   # where the runs go: <log_root>/<cell>/seed_<n>/run_<ts>/
    seeds: Tuple[int, ...] = (42, 43, 44)           # three independent runs, as paper 2
    timesteps: int = 3_000_000                      # JOINT environment steps per cell and seed (paper 2: 2 M)
    checkpoint_interval_steps: int = 500_000        # a candidate checkpoint every N steps
    warm_start: str = ""                            # a checkpoint to continue from; "" = from scratch
    expected_sps: float = 750.0                     # for ETAs only (measured with six drones on 214 workers, evaluations included)

    def validate(self, p: str = "run") -> None:
        _check(fleet_size(self.experiment) is not None, f"{p}.experiment",
               f"unknown {self.experiment!r}: a cell is <p3|v7>_<ideal|lte_mild|lte_medium|lte_harsh|lte_extreme>_d<3|6>")
        _check(bool(self.log_root) and not self.log_root.startswith("/") and ".." not in self.log_root, f"{p}.log_root", "a relative path inside the repo")
        _check(len(self.seeds) >= 1 and len(set(self.seeds)) == len(self.seeds), f"{p}.seeds", "needs at least one seed, no repeats")
        _check(self.timesteps >= 100_000, f"{p}.timesteps", f"{self.timesteps} is too few for even a smoke run (>= 100,000); a real run is millions")
        _check(self.checkpoint_interval_steps >= 100_000, f"{p}.checkpoint_interval_steps", "must be >= 100,000")
        _check(self.expected_sps > 0, f"{p}.expected_sps", "must be > 0")


@dataclass(frozen=True)
class Ppo:
    """The optimiser (paper 2's recipe). Read by ppo/train_sar.py through the experiment's ``training`` block."""
    rollout_steps: int = 64                         # steps each env takes between updates
    update_epochs: int = 2
    target_minibatches: int = 16
    learning_rate: float = 1e-4
    lr_final: float = 1e-5                          # a floor, not zero (paper 2: 1e-4 -> 1e-5 over the run)
    lr_decay_fraction: float = 1.0
    value_lr: float = 1e-3
    gamma: float = 0.997                            # ~333-step planning horizon
    gae_lambda: float = 0.95
    entropy_coef: float = 0.003
    entropy_coef_final: float = 0.003               # flat on purpose: a diffuse policy beats an annealed one (sampling readout)
    target_kl: float = 0.01
    value_coef: float = 0.5
    eval_temperature: float = 0.0                   # 0 = argmax, paper 2's readout; 0.05..2 samples at that temperature (a variant, decided on validation)
    eval_interval_updates: int = 6                  # evaluate (and run the curriculum gate) every N updates
    target_sps: float = 0.0                         # 0 = no throughput guardrail. The trainer's guardrail drops the evaluation interval to 50 updates whenever the windowed steps/s
                                                    # is under this value; in a 55-update run that silently ends the evaluations and with them the best-model selection, and the
                                                    # steady rate (~1,100 steps/s) is only just over the old 1,000: the cadence must not depend on how busy one node is
    eval_smoothing_window: int = 3                  # best-model selection reads the mean of the last N evals (nothing is selected
                                                    # before N exist, and the window restarts at every curriculum stage change)
    deconflict: bool = False                        # the fleet deconfliction layer (env/deconflict.py) in the TRAINING loop and the in-training evaluation; paper 2 has none
    decision_mask: bool = True                      # train only on the steps where an action took effect (a drone holds each waypoint 14 s: the other 13 samples are noise); ppo/train_sar.py PPOConfig
    cell_lr_mult: float = 1.0                       # learning-rate multiplier of the spatial waypoint head's cell network (169 shared weights); 1 = the body's rate
    target_lock: bool = True                        # freeze the LR once an evaluation reaches 0.92 coverage AND discovery (paper 2's lock)
    nominal_world_prob: float = 0.0                 # share of training episodes that are the nominal (un-randomised) world; paper 2 has no randomisation

    def validate(self, p: str = "ppo") -> None:
        _check(self.rollout_steps >= 8, f"{p}.rollout_steps", ">= 8")
        _check(self.update_epochs >= 1 and self.target_minibatches >= 1, f"{p}.update_epochs/target_minibatches", ">= 1")
        _check(0 < self.lr_final <= self.learning_rate <= 1e-2, f"{p}.learning_rate", "0 < lr_final <= learning_rate <= 0.01")
        _check(0.9 <= self.gamma < 1.0 and 0.8 <= self.gae_lambda <= 1.0, f"{p}.gamma/gae_lambda", "gamma 0.9..1, lambda 0.8..1")
        _check(0 <= self.entropy_coef <= 0.1 and 0 <= self.entropy_coef_final <= 0.1, f"{p}.entropy_coef", "0..0.1")
        _check(0 < self.target_kl <= 0.2, f"{p}.target_kl", "(0, 0.2]")
        _check(self.eval_temperature == 0.0 or 0.05 <= self.eval_temperature <= 2.0, f"{p}.eval_temperature",
               "0 (argmax: paper 2's readout) or 0.05..2 (sampling)")
        _check(0.0 <= self.nominal_world_prob <= 0.9, f"{p}.nominal_world_prob", "0..0.9")
        _check(self.eval_interval_updates >= 1 and self.eval_smoothing_window >= 1, f"{p}.eval_interval_updates/eval_smoothing_window", ">= 1")
        _check(self.target_sps >= 0, f"{p}.target_sps", ">= 0 (0 = off)")
        _check(self.cell_lr_mult > 0, f"{p}.cell_lr_mult", "> 0")


@dataclass(frozen=True)
class Cluster:
    """Where the environments run. Read by ppo/train_sar.py and the cluster scripts."""
    use_ray: bool = True
    ray_workers: int = 0                            # 0 = all the cluster allows (about 85% of its CPUs: 214 of 252 measured)
    envs_per_worker: int = 4
    num_envs: int = 12                              # the local fallback when Ray is off
    torch_threads: int = 8                          # the driver's PPO update
    min_nodes: int = 4                              # preflight refuses to start with fewer
    min_cpus: int = 32

    def validate(self, p: str = "cluster") -> None:
        _check(self.ray_workers >= 0 and self.envs_per_worker >= 1 and self.num_envs >= 1, p, "workers >= 0, envs >= 1")
        _check(self.torch_threads >= 1, f"{p}.torch_threads", ">= 1")
        _check(self.min_nodes >= 1 and self.min_cpus >= 1, f"{p}.min_nodes/min_cpus", ">= 1")


@dataclass(frozen=True)
class StageOverride:
    """Per-stage curriculum knobs (ppo/curriculum.py ``default_stages``). A field left out keeps the code's value."""
    advance_threshold: Optional[float] = None       # combined score the policy must hold on the stage's own mix to advance
    min_episodes_before_advance: Optional[int] = None
    max_evals_before_advance: Optional[int] = None  # stall guard
    within_episode_transition_prob: Optional[float] = None
    severity_weights: Optional[Dict[str, float]] = None

    def validate(self, p: str) -> None:
        if self.advance_threshold is not None:
            _check(0.0 < self.advance_threshold < 1.0, f"{p}.advance_threshold", "(0, 1)")
        if self.within_episode_transition_prob is not None:
            _check(0.0 <= self.within_episode_transition_prob <= 1.0, f"{p}.within_episode_transition_prob", "[0, 1]")
        if self.severity_weights is not None:
            bad = set(self.severity_weights) - set(SEVERITIES)
            _check(not bad, f"{p}.severity_weights", f"unknown link tiers {sorted(bad)} (allowed {SEVERITIES})")
            _check(sum(self.severity_weights.values()) > 0 and min(self.severity_weights.values()) >= 0, f"{p}.severity_weights", "non-negative, not all zero")


@dataclass(frozen=True)
class Curriculum:
    stages: Dict[str, StageOverride] = field(default_factory=dict)
    # Demotion (ppo/curriculum.py CurriculumScheduler): a stage is left for the easier one when its smoothed score falls below ``regression_threshold`` x the
    # stage's own best AND no new best has appeared for ``regression_min_evals`` evals. None = the code's 0.88 / 20. The best is the max of noisy 30-episode
    # evals, so it is biased upward: 0.88 read a 12 % dip below a lucky spike as a regression (the three 2026-11-14 runs all demoted at 22-24 M steps and
    # spent ~7 M steps back on the ideal stage).
    regression_threshold: Optional[float] = None
    regression_min_evals: Optional[int] = None

    def validate(self, p: str = "curriculum") -> None:
        if self.regression_threshold is not None:
            _check(0.3 <= self.regression_threshold < 1.0, f"{p}.regression_threshold", "[0.3, 1): a fraction of the stage's best score")
        if self.regression_min_evals is not None:
            _check(self.regression_min_evals >= 1, f"{p}.regression_min_evals", ">= 1")
        bad = set(self.stages) - set(STAGE_NAMES)
        _check(not bad, f"{p}.stages", f"unknown stage(s) {sorted(bad)}; the stages are {STAGE_NAMES}")
        for name, ov in self.stages.items():
            ov.validate(f"{p}.stages.{name}")


@dataclass(frozen=True)
class Config:
    run: Run = field(default_factory=Run)
    ppo: Ppo = field(default_factory=Ppo)
    cluster: Cluster = field(default_factory=Cluster)
    curriculum: Curriculum = field(default_factory=Curriculum)

    def validate(self) -> "Config":
        for f in dataclasses.fields(self):
            getattr(self, f.name).validate(f.name)
        per_update_min = self.cluster.envs_per_worker * self.ppo.rollout_steps * max(self.cluster.min_nodes, 1)
        _check(self.run.timesteps >= 50 * per_update_min, "run.timesteps",
               f"{self.run.timesteps:,} steps is fewer than 50 updates even on the smallest allowed cluster "
               f"({self.cluster.min_nodes} workers x {self.cluster.envs_per_worker} envs x {self.ppo.rollout_steps} steps = {per_update_min:,} per update)")
        return self

    def training_block(self) -> Dict[str, Any]:
        """The keys of the experiment's ``training`` block this file owns (merged over the code's own)."""
        p, c = self.ppo, self.cluster
        block = {
            "rollout_steps": p.rollout_steps, "update_epochs": p.update_epochs, "target_minibatches": p.target_minibatches,
            "learning_rate": p.learning_rate, "lr_final": p.lr_final, "lr_decay_fraction": p.lr_decay_fraction,
            "value_lr": p.value_lr, "gamma": p.gamma, "gae_lambda": p.gae_lambda, "entropy_coef": p.entropy_coef,
            "entropy_coef_final": p.entropy_coef_final, "target_kl": p.target_kl, "value_coef": p.value_coef,
            "eval_temperature": p.eval_temperature, "eval_interval_updates": p.eval_interval_updates, "target_sps": p.target_sps,
            "checkpoint_interval_steps": self.run.checkpoint_interval_steps,
            "use_ray": c.use_ray, "ray_workers": c.ray_workers, "envs_per_worker": c.envs_per_worker,
            "num_envs": c.num_envs, "torch_threads": c.torch_threads,
        }
        if p.eval_smoothing_window != 3:     # 3 is the trainer's own default; only a deliberate change is written into the experiment
            block["eval_smoothing_window"] = p.eval_smoothing_window
        if p.decision_mask:                  # False is the trainer's own default
            block["decision_mask"] = True
        if p.cell_lr_mult != 1.0:            # 1 is the trainer's own default
            block["cell_lr_mult"] = p.cell_lr_mult
        if p.deconflict:                     # off is the trainer's default: an unlayered experiment stays bit-identical
            block["deconflict"] = True
        if not p.target_lock:
            block["target_lock"] = False
        return block

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)
