"""Aligned prediction and independent nonsmooth execution at physical mass."""

from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujodico import mjx

DT = 0.02
DELTA = 1e-4  # Aligned contact smoothing distance, in meters.
XML = (Path(__file__).with_name("push_sphere.xml")).read_text()
T = np.eye(6)
T[1, 0] = 1.0
OFFSET = np.array([0, 0.1, 0, 0, 0, 0])
Q = np.linalg.inv(T)


def to_y(z):
    return Q @ (np.asarray(z) - OFFSET)


def to_z(y):
    return T @ np.asarray(y) + OFFSET


def impedance(d, segment):
    if segment == "low":
        return 0.9 + 0.1 * jnp.square(d / 0.001)
    if segment == "negative_mid":
        return 0.95 - 0.1 * jnp.square(1 + d / 0.001)
    if segment == "positive_mid":
        return 0.95 - 0.1 * jnp.square(1 - d / 0.001)
    if segment == "saturated":
        return jnp.asarray(0.95)
    raise ValueError(segment)


def segment_at(d):
    if abs(d) <= 0.0005:
        return "low"
    if abs(d) >= 0.001:
        return "saturated"
    return "negative_mid" if d < 0 else "positive_mid"


def point_step(z, delta=DELTA):
    """Same aligned model; piecewise polynomial impedance avoids sqrt(d*d) at zero."""
    y = jnp.asarray(Q) @ (z - jnp.asarray(OFFSET))
    d = y[1]
    I = jnp.where(
        jnp.abs(d) <= 0.0005,
        0.9 + 0.1 * (d / 0.001) ** 2,
        jnp.where(
            jnp.abs(d) >= 0.001,
            0.95,
            jnp.where(d < 0, 0.95 - 0.1 * (1 + d / 0.001) ** 2, 0.95 - 0.1 * (1 - d / 0.001) ** 2),
        ),
    )
    W = 10 + 1 / y[4]
    D = I / ((1 - I) * W)
    g = (
        -2 / (0.95 * 0.04) * (y[3] - y[2])
        - I * d / (0.95**2 * 0.04**2)
        + 10 * y[3] / y[4]
        + 100 * (y[5] - y[2])
    )
    h = (1 - d / jnp.sqrt(d * d + delta**2)) / 2
    L = D * h
    A = 1 + L * W
    f = L * (g + jnp.sqrt(g * g + A * (delta / DT**2) ** 2)) / (2 * A)
    v = jnp.stack((y[2] / 3 + 2 * y[5] / 3 - DT * f / 0.3, (y[4] * y[3] + DT * f) / (y[4] + 0.2)))
    return jnp.concatenate((z[:2] + DT * v, v))


class CenterModels:
    """Same aligned equations at the current center, with explicit mass AD."""

    def __init__(self, center):
        self.center = float(center)
        if self.center <= 0:
            raise ValueError("Nonpositive mass")
        self.nominal = jax.jit(lambda x, u: point_step(jnp.r_[x, self.center, u], DELTA))
        self.sensitivity = jax.jit(
            lambda x, u: jax.jacfwd(lambda m: point_step(jnp.r_[x, m, u], DELTA))(
                jnp.asarray(self.center)
            )[:, None]
        )

    def augmented(self, x, u, t):
        return jnp.r_[
            self.nominal(x[:4], u) + self.sensitivity(x[:4], u)[:, 0] * (x[4] - self.center), x[4]
        ]


@jax.jit
def sim_step(model, data, z):
    d = mjx.step(model, data.replace(qpos=z[:2], qvel=z[2:4], ctrl=z[5:6]))
    return jnp.r_[d.qpos, d.qvel], d.qfrc_constraint, d.contact.dist


def simulator(z):
    host = mujoco.MjModel.from_xml_string(XML)
    idx = mujoco.mj_name2id(host, mujoco.mjtObj.mjOBJ_BODY, "object")
    host.body_inertia[idx] *= float(z[4]) / host.body_mass[idx]
    host.body_mass[idx] = float(z[4])
    mujoco.mj_setConst(host, mujoco.MjData(host))
    m = mjx.put_model(host, contact_approximation="mujoco", contact_smoothing=0.0)
    return tuple(np.asarray(v) for v in sim_step(m, mjx.make_data(m), jnp.asarray(z)))
