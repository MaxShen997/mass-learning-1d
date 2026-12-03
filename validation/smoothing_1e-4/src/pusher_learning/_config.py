from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import jax
import numpy as np

MEASUREMENT_ERROR = np.array([1e-6, 1e-6, 1e-5, 1e-5])
X_LO = np.array([-1.5, -1.5, -2.0, -2.0])
X_HI = np.array([1.5, 1.5, 2.0, 2.0])
STATE_TRUST = np.array([0.05, 0.05, 0.5, 0.5])
COMMAND_TRUST = 0.25
U_LIMIT = 1.5
SCALES = dict(position=0.05, velocity=0.5, command=1.5, jump=0.25)
WEIGHTS = dict(position=1.0, velocity=0.1, command=0.01, jump=0.01)
RESULT_NAMES = (
    "dX",
    "dU",
    "dV",
    "q",
    "r",
    "w",
    "y",
    "rho",
    "backoffs",
    "Phi_x",
    "Phi_u",
    "feedback",
    "beta",
    "mu",
    "disturbance",
    "estimator_gain",
    "L",
    "parameter_generators",
    "measurement_map",
    "nominal_parameter",
    "sls_converged",
    "sls_residual",
    "admm_converged",
    "admm_iterations",
    "admm_primal_residual",
    "admm_dual_residual",
    "admm_primal_tolerance",
    "admm_dual_tolerance",
    "admm_worst_index",
    "admm_worst_z",
    "admm_worst_w",
)
CARRY_KEYS = (
    "backoffs",
    "beta",
    "mu",
    "Phi_x",
    "Phi_u",
    "disturbance",
    "estimator_gain",
    "parameter_generators",
    "measurement_map",
    "w",
    "y",
    "rho",
)
RESPONSE_KEYS = ("Phi_x", "Phi_u", "estimator_gain", "measurement_map", "parameter_generators")


@dataclass(frozen=True)
class Config:
    execution_mode: str = "nonsmooth"
    true_mass: float = 0.95  # evaluation / simulator only
    execution_steps: int = 8
    horizon: int = 8
    information_weight: float = 0.1
    initial_state: tuple[float, ...] = (-0.110, 0.0, 0.0, 0.0)
    initial_mass_estimate: float = 1.0
    initial_generators: tuple[float, float] = (0.1, 0.0)
    initial_previous_command: float = 0.0
    initial_command_guess: float = 0.4
    outer_cap: int = 50  # backup maximum of completed IPOPT-SLS outer attempts
    outer_notice: int = 20
    outer_stagnation_window: int = 10
    outer_relative_improvement: float = 0.01
    ipopt_cap: int = 500
    ipopt_tolerance: float = 1e-8
    nominal_tolerance: float = 1e-6
    tube_cap: int = 10
    tube_tolerance: float = 1e-7
    response_tolerance: float = 1e-5
    remainder_tolerance: float = 1e-10
    correction_tolerance: float = 1e-3
    admm_cap: int = 100
    admm_absolute_tolerance: float = 1e-3
    information_gap_tolerance: float = 0.01
    schedule_change_tolerance: float = 0.01
    negligible_trace: float = 1e-14  # kg^2; disables reward when the episode starts with no useful set


@dataclass(frozen=True)
class Region:
    # [qp, qo, vp, vo, mass, command]; [m,m,m/s,m/s,kg,m/s]
    low: tuple[float, ...] = (-0.4, -0.3, -1.0, -1.0, 0.85, -0.8)
    high: tuple[float, ...] = (0.3, 0.4, 1.0, 1.0, 1.15, 0.8)

    def arrays(self):
        lo, hi = np.asarray(self.low, float), np.asarray(self.high, float)
        if lo.shape != (6,) or hi.shape != (6,) or not np.all(lo < hi) or lo[4] <= 0:
            raise ValueError("Region needs six increasing endpoints and positive mass")
        return lo, hi


@dataclass
class Belief:
    physical: np.ndarray  # [qp, qo, vp, vo]
    mass: float
    generators: np.ndarray  # two scalar zonotope generators, canonicalized by abs
    previous_command: float

    def radius(self):
        return float(np.sum(np.abs(self.generators)))

    def trace(self):
        return float(np.sum(np.asarray(self.generators) ** 2))


class PrototypeFailure(RuntimeError):
    """A failed prerequisite or acceptance check; never triggers a fallback controller."""


class IncompleteSLSSupport(PrototypeFailure):
    """A returned SLS iterate needs a tube outside calibrated support."""

    def __init__(self, message, backoffs, violation):
        super().__init__(message)
        self.backoffs = np.asarray(backoffs)
        self.violation = violation


def save(path, data):
    def convert(value):
        if isinstance(value, (np.ndarray, jax.Array)):
            return np.asarray(value).tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(type(value).__name__)

    Path(path).write_text(json.dumps(data, indent=2, default=convert))


def read(path):
    return json.loads(Path(path).read_text())


REGION = Region(low=(-1.5, -1.5, -2.0, -2.0, 0.001, -0.8), high=(1.5, 1.5, 2.0, 2.0, 100.0, 0.8))
