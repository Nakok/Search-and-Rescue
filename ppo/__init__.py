"""ppo — PPO trainer and orchestration for the single-drone SAR policy.

Modules:
- config.py        The SAR experiment config (px4_single_drone) + LTE severity tiers.
- curriculum.py     Network-aware curriculum: bootstrap -> mixed-severity stages.
- ray_env_pool.py   Ray-distributed vectorized env pool + fault tolerance.
- train_sar.py      PPO trainer, CLI entrypoint, 3-stage pipeline orchestrator.
- eval_sar.py       Standalone evaluator CLI (incl. --severity-sweep).
"""
