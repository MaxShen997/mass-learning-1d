import math
from functools import lru_cache

import immrax as ir
import jax.numpy as jnp
import mujoco
import numpy as np

from ._branch_bounds import interval_evaluate
from .dynamics import DELTA, DT, impedance

"""Signed scalar interval operations, separate from JAX point dynamics.

Ordinary floating-point endpoints, not directed-rounding certificates.
"""


def checked_interval(lower, upper):
    lower, upper = float(lower), float(upper)
    if not (math.isfinite(lower) and math.isfinite(upper)) or lower > upper:
        raise ValueError("Nonfinite or reversed interval")
    return lower, upper


def interval_divide(nl, nu, dl, du):
    """Four quotient corners; denominator must exclude zero."""
    nl, nu = checked_interval(nl, nu)
    dl, du = checked_interval(dl, du)
    if dl <= 0 <= du:
        raise ValueError("Divisor interval contains zero")
    values = (nl / dl, nl / du, nu / dl, nu / du)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Nonfinite quotient endpoint")
    return min(values), max(values)


def interval_product(al, au, bl, bu):
    al, au = checked_interval(al, au)
    bl, bu = checked_interval(bl, bu)
    values = (al * bl, al * bu, au * bl, au * bu)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Nonfinite product endpoint")
    return min(values), max(values)


def positive_sum(g, c):
    """g + sqrt(g*g+c), rationalized only for negative g; c > 0."""
    g, _ = checked_interval(g, g)
    c, _ = checked_interval(c, c)
    if c <= 0:
        raise ValueError("Smoothing argument c must be positive")
    root = math.hypot(g, math.sqrt(c))
    value = c / (root - g) if g < 0 else g + root
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Nonfinite or underflowed positive sum")
    return value


def positive_sum_interval(gl, gu, cl, cu):
    """S increases in both arguments for every real g and positive c."""
    gl, gu = checked_interval(gl, gu)
    cl, cu = checked_interval(cl, cu)
    return checked_interval(positive_sum(gl, cl), positive_sum(gu, cu))


def object_velocity_interval(ml, mu, vl, vu, fl, fu, dt=0.02):
    """Enclose (m*vo + dt*force)/(m+.2) without a numerator sign assumption."""
    ml, mu = checked_interval(ml, mu)
    fl, fu = checked_interval(fl, fu)
    if ml <= 0 or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Positive mass and timestep required")
    pl, pu = interval_product(ml, mu, vl, vu)
    return interval_divide(pl + dt * fl, pu + dt * fu, ml + 0.2, mu + 0.2)


def four(v):
    return np.concatenate((DT * np.asarray(v), np.asarray(v)), axis=-1)


def mag(l, u):
    return np.maximum(abs(l), abs(u))


def intersect(l, u, a, b):
    l = np.maximum(l, a)
    u = np.minimum(u, b)
    if not np.isfinite(np.r_[l, u]).all() or np.any(l > u):
        raise ArithmeticError("Empty/nonfinite intersection; no endpoint repair")
    return l, u


def collected_g(y, segment):
    I = impedance(y[1], segment)
    a = 2 / (0.95 * 0.04)
    return (a - 100) * y[2] + (-a + 10 / y[4]) * y[3] + 100 * y[5] - I * y[1] / (0.95**2 * 0.04**2)


def velocities(y, force):
    return jnp.stack(
        (y[2] / 3 + 2 * y[5] / 3 - DT * force / 0.3, (y[4] * y[3] + DT * force) / (y[4] + 0.2))
    )


def step_from_velocity(y, v):
    return jnp.concatenate((jnp.stack((y[0], y[0] + 0.1 + y[1])) + DT * v, v))


def affine_interval(offset, coeff, lo, hi, center):
    pos = np.maximum(coeff, 0)
    neg = np.minimum(coeff, 0)
    return offset + pos @ (lo - center) + neg @ (hi - center), offset + pos @ (hi - center) + neg @ (
        lo - center
    )


def product(a, b, c, d):
    v = np.array([a * c, a * d, b * c, b * d])
    return v.min(), v.max()


def force_interval(lo, hi, segment):
    """Explicit monotone endpoint operations; NOT new IMMrax primitive rules."""
    il, iu = interval_evaluate(inactive_ops(segment)[0], lo, hi)
    gl, gu = interval_evaluate(inactive_ops(segment)[1], lo, hi)
    il, iu, gl, gu = map(float, (il, iu, gl, gu))
    if not (
        np.isfinite(np.r_[lo, hi]).all()
        and np.all(lo <= hi)
        and lo[1] >= 0
        and lo[4] > 0
        and 0 < il <= iu < 1
        and DELTA > 0
    ):
        raise ValueError("Invalid inactive interval, mass, impedance, or smoothing domain")
    checked_interval(gl, gu)
    activation = lambda d: DELTA**2 / (2 * np.sqrt(d * d + DELTA**2) * (np.sqrt(d * d + DELTA**2) + d))
    hl, hu = activation(hi[1]), activation(lo[1])
    K = lambda i, h: i * h / (1 - i + i * h)
    A = lambda i, h: 1 + i * h / (1 - i)
    kl, ku = K(il, hl), K(iu, hu)
    al, au = A(il, hl), A(iu, hu)
    wl, wu = 10 + 1 / hi[4], 10 + 1 / lo[4]
    e2 = (DELTA / DT**2) ** 2
    floorlo = wl * (1 - iu) / iu
    if not (wl > 0 and floorlo > float(mujoco.mjMINVAL)):
        raise ValueError("Inactive regularization floor not proved")
    sl, su = positive_sum_interval(gl, gu, al * e2, au * e2)
    fl = kl / (2 * wu) * sl
    fu = ku / (2 * wl) * su
    checked_interval(fl, fu)
    return (
        fl,
        fu,
        dict(
            I=[il, iu],
            h=[hl, hu],
            K=[kl, ku],
            A=[al, au],
            W=[wl, wu],
            g=[gl, gu],
            force=[fl, fu],
            S=[sl, su],
            c=[al * e2, au * e2],
            regularization_floor_lower=wl * (1 - iu) / iu,
        ),
    )


def free_residual_interval(lo, hi, r):
    """Original affine map, including original linear mass coefficient."""
    y0 = np.array(r["transformed_center"])
    J = np.array(r["J_y"])
    F = np.array(r["F0"])
    cp = np.array([0.0, 0.0, 1 / 3, 0.0, 0.0, 2 / 3])
    off = cp @ y0 - F[2]
    lp, up = affine_interval(off, cp - J[2], lo, hi, y0)
    m0 = y0[4]
    vo0 = y0[3]
    a0 = m0 / (m0 + 0.2)
    cv = np.array([0.0, 0.0, 0.0, a0, 0.0, 0.0])
    lv, uv = affine_interval(a0 * vo0 - F[3], cv - J[3], lo, hi, y0)
    # b*(m-m0)/((m+b)*(m0+b)) is increasing in m.
    q = lambda m: 0.2 * (m - m0) / ((m + 0.2) * (m0 + 0.2))
    extra = product(q(lo[4]), q(hi[4]), lo[3], hi[3])
    lv += extra[0]
    uv += extra[1]
    return four([lp, lv]), four([up, uv])


@lru_cache(None)
def inactive_ops(segment):
    return ir.natif(lambda y: impedance(y[1], segment)), ir.natif(lambda y: collected_g(y, segment))


def signed_bounds(r, cells, branches):
    y0 = np.array(r["transformed_center"])
    F = np.array(r["F0"])
    J = np.array(r["J_y"])
    RL = cells["remainder_lower"].copy()
    RU = cells["remainder_upper"].copy()
    ML = cells["mismatch_lower"].copy()
    MU = cells["mismatch_upper"].copy()
    BLo = RL + ML
    BHi = RU + MU
    factors = []
    direct_lo = BLo.copy()
    direct_hi = BHi.copy()
    for i, b in enumerate(branches):
        if b["side"] == "active":
            continue
        lo, hi = cells["lower"][i], cells["upper"][i]
        fl, fu, meta = force_interval(lo, hi, b["segment"])
        meta.update(cell=i, segment=b["segment"])
        factors.append(meta)
        # New separate smooth velocity interval, then subtract ORIGINAL affine.
        vl = np.array([lo[2] / 3 + 2 * lo[5] / 3 - DT * fu / 0.3, 0.0])
        vu = np.array([hi[2] / 3 + 2 * hi[5] / 3 - DT * fl / 0.3, 0.0])
        vl[1], vu[1] = object_velocity_interval(lo[4], hi[4], lo[3], hi[3], fl, fu, DT)
        al, au = affine_interval(F[2:], J[2:], lo, hi, y0)
        newrl, newru = four(vl - au), four(vu - al)
        newml = four([DT * fl / 0.3, -DT * fu / (lo[4] + 0.2)])
        newmu = four([DT * fu / 0.3, -DT * fl / (hi[4] + 0.2)])
        RL[i], RU[i] = intersect(newrl, newru, RL[i], RU[i])
        ML[i], MU[i] = intersect(newml, newmu, ML[i], MU[i])
        direct_lo[i], direct_hi[i] = free_residual_interval(lo, hi, r)
    CLo = RL + ML
    CHi = RU + MU
    DLo = CLo.copy()
    DHi = CHi.copy()
    for i, b in enumerate(branches):
        if b["side"] == "inactive":
            DLo[i], DHi[i] = intersect(CLo[i], CHi[i], direct_lo[i], direct_hi[i])
    return DLo, DHi, RL, RU, ML, MU
