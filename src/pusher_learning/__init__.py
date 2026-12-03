"""Receding-horizon mass learning for the simulated sphere pusher."""

__version__ = "0.1.0"

import jax

# All controller regressions and tolerances use double precision.
jax.config.update("jax_enable_x64", True)
