"""The typed, validated loader for the study's configuration file, ``config/paper3.toml`` (which holds only data).

    from settings import central
    central().ppo.learning_rate

``python -m ops --help`` shows, validates and plans it. Stdlib only: this package is imported by every Ray worker.
"""

from settings.loader import central, load, reset_cache  # noqa: F401
from settings.schema import Config, ConfigError  # noqa: F401
