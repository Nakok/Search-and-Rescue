"""PPO.sar — LTE-impact SAR detection training stack.

Modules:
- env/           NS3GymDetectionEnv  (detection + LTE environment)
- experiments.py Experiment matrix (28 LTE ablation configs)
- train_sar.py   PPO trainer (single + distributed via Ray)
- eval_sar.py    Greedy / stochastic policy evaluator
"""

__all__ = ["env", "experiments", "train_sar", "eval_sar"]
