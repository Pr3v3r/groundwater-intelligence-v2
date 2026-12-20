"""GW2 — Groundwater Intelligence Data and Evaluation Foundation.

Clean, modular, reproducible v2 package.  Nothing in this package writes to
the raw source files; all outputs go to ``outputs/`` (configurable).
"""

__version__ = "2.0.0"

from gw2.config import Config, load_config  # noqa: F401
