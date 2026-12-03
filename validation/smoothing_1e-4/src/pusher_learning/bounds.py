from functools import lru_cache

import immrax as ir
import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from . import _inactive as inactive
from ._branch_bounds import BREAKS, BoxBounds
from ._config import MEASUREMENT_ERROR
from ._inactive import collected_g
from .dynamics import DELTA, DT, impedance, segment_at


def terms(y, segment):
    I = impedance(y[1], segment)
    W = 10 + 1 / y[4]
    D = I / ((1 - I) * W)
    return I, W, D, collected_g(y, segment)


def force(y, segment, side, tight):
    I, W, D, g = terms(y, segment)
    d = y[1]
    t = jnp.sqrt(jnp.square(d) + DELTA**2)
    if side == "active":
        q = DELTA**2 / (2 * t * (t - d))
        activation = 1 - q
    else:
        activation = DELTA**2 / (2 * t * (t + d))
    L = D * activation
    A = 1 + L * W
    eps = DELTA / DT**2
    root = jnp.sqrt(jnp.square(g) + A * eps**2)
    if side == "active" and tight:
        exact = I * g / W
        return exact - exact * (1 - I) * q / (1 - I * q) + L * eps**2 / (2 * (root + g))
    return L * (g + root) / (2 * A)


def velocity(y, segment, side, tight):
    f = force(y, segment, side, tight)
    return inactive.velocities(y, f)


def mismatch(y, segment, side, tight):
    I, W, D, g = terms(y, segment)
    d = y[1]
    if side == "active" and tight:
        t = jnp.sqrt(jnp.square(d) + DELTA**2)
        q = DELTA**2 / (2 * t * (t - d))
        L = D * (1 - q)
        A = 1 + L * W
        eps = DELTA / DT**2
        df = I * g / W * (1 - I) * q / (1 - I * q) - L * eps**2 / (
            2 * (jnp.sqrt(jnp.square(g) + A * eps**2) + g)
        )
    elif side == "inactive":
        df = -force(y, segment, side, False)
    else:
        df = I * jnp.maximum(g, 0) / W - force(y, segment, side, False)
    return DT * jnp.stack((-df / 0.3, df / (y[4] + 0.2)))


@lru_cache(None)
def proof_operation(segment):
    def f(y):
        I, W, D, g = terms(y, segment)
        return jnp.stack((I, W, D, g))

    nat = ir.natif(f)

    @jax.jit
    def evaluate(lo, hi):
        result = nat(ir.interval(lo, hi))
        return result.lower, result.upper

    return evaluate


def proof(lo, hi, segment, side):
    lo = np.asarray(lo)
    hi = np.asarray(hi)
    if not np.isfinite(np.r_[lo, hi]).all() or np.any(lo > hi) or lo[4] <= 0:
        raise ValueError("Invalid/ nonpositive mass box")
    midpoint = (lo[1] + hi[1]) / 2
    if segment_at(midpoint) != segment or any(lo[1] < v < hi[1] for v in BREAKS):
        raise ValueError("Unpartitioned impedance/contact breakpoint")
    if side == "active" and not (lo[1] < 0 and hi[1] <= 0):
        raise ValueError("Active branch domain not proved")
    if side == "inactive" and lo[1] < 0:
        raise ValueError("Inactive ownership not proved")
    lower, upper = map(np.asarray, proof_operation(segment)(jnp.asarray(lo), jnp.asarray(hi)))
    il, wl, dl, gl = lower
    iu, wu, du, gu = upper
    floor = wl * (1 - iu) / iu
    domain = bool(
        np.isfinite(np.r_[lower, upper]).all()
        and 0 < il <= iu < 1
        and wl > 0
        and dl > 0
        and floor > float(mujoco.mjMINVAL)
    )
    if not domain:
        raise ValueError("Impedance/positive denominator/regularization floor unsupported")
    eligible = side == "active" and gl > 0
    return dict(
        g=[gl, gu],
        impedance=[il, iu],
        W=[wl, wu],
        D=[dl, du],
        mass_positive=True,
        regularization_floor_lower=floor,
        activation_q_upper=0.5 if side == "active" else None,
        one_minus_Iq_lower=1 - iu / 2 if side == "active" else None,
        root_plus_g_lower=2 * gl if eligible else None,
        eligible=bool(eligible),
        active_closed_extension=side == "active" and hi[1] == 0,
        reason="strict collected g lower > 0; all denominators positive"
        if eligible
        else (
            "inactive contact: direct free-minus-affine retained"
            if side == "inactive"
            else ("g nonpositive" if gu <= 0 else "strict g positivity not established")
        ),
    )


@lru_cache(None)
def operations(segment, side, tight):
    v = lambda y: velocity(y, segment, side, tight)
    jac = jax.jacfwd(v)
    vi = ir.natif(v)
    mi = ir.natif(lambda y: mismatch(y, segment, side, tight))
    hh = ir.natif(jax.jacfwd(jac))

    def one(a, b, y0, v0, j0):
        Y = ir.interval(a, b)
        V = vi(Y)
        M = mi(Y)
        H = hh(Y)
        jp = jnp.maximum(j0, 0)
        jn = jnp.minimum(j0, 0)
        linlo = jp @ (a - y0) + jn @ (b - y0)
        linhi = jp @ (b - y0) + jn @ (a - y0)
        return V.lower - v0 - linhi, V.upper - v0 - linlo, M.lower, M.upper, H.lower, H.upper

    return (
        jax.jit(
            jax.vmap(one, in_axes=(0, 0, None, None, None)),
            compiler_options={"xla_disable_hlo_passes": "fusion"},
        ),
        jax.jit(jax.vmap(v)),
        jax.jit(jax.vmap(jac)),
    )


def enclose_cells(original, policy):
    """Exact existing cells; select outside IMMrax and retain global F0/J_y."""
    if policy not in ["parent", "subcell"]:
        raise ValueError(policy)
    cells = original["cells"]
    parents = {}
    decisions = []
    groups = {}
    for d in original["domains"]:
        parents[(d["segment"], d["side"])] = proof(d["lower"], d["upper"], d["segment"], d["side"])
    for i, c in enumerate(cells):
        cp = proof(c["lower"], c["upper"], c["segment"], c["side"])
        pp = parents[(c["segment"], c["side"])]
        tight = (pp if policy == "parent" else cp)["eligible"]
        decisions.append(
            dict(
                cell=i,
                segment=c["segment"],
                side=c["side"],
                cell_proof=cp,
                parent_proof=pp,
                selected="decomposed_force_cancelled_mismatch"
                if tight
                else "general_unilateral"
                if c["side"] == "active"
                else "inactive_signed_direct_full",
                selection_policy=policy,
                reason=(pp if policy == "parent" else cp)["reason"],
            )
        )
        groups.setdefault((c["segment"], c["side"], tight), []).append(i)
    records = [None] * len(cells)
    details = {}
    y0 = np.asarray(original["transformed_center"])
    v0 = np.asarray(original["F0"])[2:]
    j0 = np.asarray(original["J_y"])[2:]
    for (segment, side, tight), ids in groups.items():
        aa = np.array([cells[i]["lower"] for i in ids])
        bb = np.array([cells[i]["upper"] for i in ids])
        c = (aa + bb) / 2
        r = (bb - aa) / 2
        fn, vfn, jfn = operations(segment, side, tight)
        dl, du, ml, mu, hl, hu = map(
            np.asarray,
            fn(jnp.asarray(aa), jnp.asarray(bb), jnp.asarray(y0), jnp.asarray(v0), jnp.asarray(j0)),
        )
        fc = np.asarray(vfn(jnp.asarray(c)))
        jc = np.asarray(jfn(jnp.asarray(c)))
        const = fc - v0 - (c - y0) @ j0.T
        shift = np.einsum("nij,nj->ni", abs(jc - j0), r)
        contributions = 0.5 * np.maximum(abs(hl), abs(hu)) * r[:, None, :, None] * r[:, None, None, :]
        quad = contributions.sum(axis=(2, 3))
        valid = np.isfinite(quad).all(axis=1)
        rl, ru = dl.copy(), du.copy()
        rl[valid] = np.maximum(dl[valid], const[valid] - shift[valid] - quad[valid])
        ru[valid] = np.minimum(du[valid], const[valid] + shift[valid] + quad[valid])
        for k, i in enumerate(ids):
            # Same-model saved interval is an additional valid enclosure. Keep it.
            rlo, rhi = inactive.intersect(
                inactive.four(rl[k]),
                inactive.four(ru[k]),
                cells[i]["remainder_lower"],
                cells[i]["remainder_upper"],
            )
            mlo, mhi = inactive.intersect(
                inactive.four(ml[k]),
                inactive.four(mu[k]),
                cells[i]["mismatch_lower"],
                cells[i]["mismatch_upper"],
            )
            records[i] = dict(
                lower=aa[k],
                upper=bb[k],
                side=side,
                segment=segment,
                remainder_lower=rlo,
                remainder_upper=rhi,
                mismatch_lower=mlo,
                mismatch_upper=mhi,
                direct_lower=inactive.four(dl[k]),
                direct_upper=inactive.four(du[k]),
                constant=const[k],
                shift=shift[k],
                quadratic=quad[k],
                hessian_fallback=not bool(valid[k]),
            )
            details[i] = dict(
                hessian_lower=hl[k],
                hessian_upper=hu[k],
                quadratic_contributions=contributions[k],
                center_prediction=fc[k],
                center_jacobian=jc[k],
            )
    return records, decisions, details


def apply_signed(bounds, cells):
    arrays = {
        key: np.array([c[key] for c in cells])
        for key in (
            "lower",
            "upper",
            "remainder_lower",
            "remainder_upper",
            "mismatch_lower",
            "mismatch_upper",
        )
    }
    low, high, rl, ru, ml, mu = inactive.signed_bounds(bounds, arrays, cells)
    return [
        dict(
            cell,
            full_residual_lower=low[i],
            full_residual_upper=high[i],
            remainder_lower=rl[i],
            remainder_upper=ru[i],
            mismatch_lower=ml[i],
            mismatch_upper=mu[i],
        )
        for i, cell in enumerate(cells)
    ]


class CollectedBounds:
    """Enclose the full residual relative to the requested physical affine map."""

    def __init__(self):
        self.base = BoxBounds()
        self.cache = {}

    def bound_box(self, center, lower, upper, *, cells=64):
        key = tuple(tuple(map(float, v)) for v in (center, lower, upper)) + (cells,)
        if key in self.cache:
            return self.cache[key]
        original = self.base.bound_box(center, lower, upper, cells=cells)
        return self._finish(original, key)

    def bound_transformed(self, center, lower, upper, *, cells=64):
        key = ("clearance", tuple(center), tuple(lower), tuple(upper), cells)
        if key in self.cache:
            return self.cache[key]
        return self._finish(self.base.bound_transformed(center, lower, upper, cells=cells), key)

    def _finish(self, original, key):
        if not original["supported"]:
            return original
        baseline = apply_signed(original, original["cells"])
        records, selections, _ = enclose_cells(dict(original, cells=baseline), "subcell")
        repaired = apply_signed(original, records)
        for c, b in zip(repaired, baseline):
            c["full_residual_lower"], c["full_residual_upper"] = inactive.intersect(
                c["full_residual_lower"],
                c["full_residual_upper"],
                b["full_residual_lower"],
                b["full_residual_upper"],
            )
        result = {key: value for key, value in original.items() if key != "cells"}
        for kind in ("remainder", "mismatch", "full_residual"):
            lo = np.min([c[kind + "_lower"] for c in repaired], axis=0)
            hi = np.max([c[kind + "_upper"] for c in repaired], axis=0)
            result.update(
                {kind + "_lower": lo, kind + "_upper": hi, kind: np.maximum(abs(lo), abs(hi))}
            )
        result["tight_force_cells"] = sum(
            s["selected"] == "decomposed_force_cancelled_mismatch" for s in selections
        )
        result["raw_allowance"] = result["full_residual"] + MEASUREMENT_ERROR
        self.cache[key] = result
        self.base.cache.clear()
        return result
