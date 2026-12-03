import time
from functools import lru_cache

import immrax as ir
import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from .dynamics import DELTA, DT, T, impedance, point_step, segment_at, to_y, to_z

BREAKS = (-0.001, -0.0005, 0.0, 0.0005, 0.001)


def interval_evaluate(interval_fn, lo, hi):
    z = interval_fn(ir.interval(jnp.asarray(lo), jnp.asarray(hi)))
    if isinstance(z, ir.Interval):
        out = (np.asarray(z.lower, float), np.asarray(z.upper, float))
    else:
        v = np.asarray(z, float)
        out = (v, v)
    if not np.isfinite(out[0]).all() or not np.isfinite(out[1]).all() or np.any(out[0] > out[1]):
        raise ArithmeticError("Nonfinite or unordered IMMrax interval")
    return out


class Unsupported(ValueError):
    pass


class BudgetExpired(RuntimeError):
    pass


def terms(y, segment):
    I = impedance(y[1], segment)
    W = 10 + 1 / y[4]
    D = I / ((1 - I) * W)
    g = (
        -2 / (0.95 * 0.04) * (y[3] - y[2])
        - I * y[1] / (0.95**2 * 0.04**2)
        + 10 * y[3] / y[4]
        + 100 * (y[5] - y[2])
    )
    return I, W, D, g


def force(y, delta, segment, side, positive):
    I, W, D, g = terms(y, segment)
    d = y[1]
    t = jnp.sqrt(jnp.square(d) + delta**2)
    if side == "active":
        q = delta**2 / (2 * t * (t - d))
        h = 1 - q
    else:
        h = delta**2 / (2 * t * (t + d))
    L = D * h
    A = 1 + L * W
    eps = delta / DT**2
    root = jnp.sqrt(jnp.square(g) + A * eps**2)
    if side == "active" and positive:
        active = I * g / W
        return active - active * (1 - I) * q / (1 - I * q) + L * eps**2 / (2 * (root + g))
    return L * (g + root) / (2 * A)


def velocity(y, delta, segment, side, positive):
    f = force(y, delta, segment, side, positive)
    return jnp.stack((y[2] / 3 + 2 * y[5] / 3 - DT * f / 0.3, (y[4] * y[3] + DT * f) / (y[4] + 0.2)))


def split_domains(lo, hi):
    cuts = [lo[1]] + [v for v in BREAKS if lo[1] < v < hi[1]] + [hi[1]]
    pieces = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if a == b and len(cuts) > 2:
            continue
        l = lo.copy()
        h = hi.copy()
        l[1] = a
        h[1] = b
        side = "active" if a < 0 and b <= 0 else "inactive"
        pieces.append((l, h, segment_at((a + b) / 2), side))
    # An interval terminating at zero includes actual inactive d=0 separately.
    if hi[1] == 0 and lo[1] < 0:
        l = lo.copy()
        l[1] = 0
        pieces.append((l, hi.copy(), "low", "inactive"))
    return pieces


def partition(lo, hi, count):
    # Exact recursive coverage, retaining the affine-only qp dimension unsplit.
    cells = [(lo.copy(), hi.copy())]
    width = hi - lo
    if not np.any(width[1:] > 0):
        return cells
    while len(cells) < count:
        w = np.divide(cells[0][1] - cells[0][0], width, out=np.zeros(6), where=width > 0)
        w[0] = -1
        j = int(np.argmax(w))
        new = []
        for a, b in cells:
            mid = a[j] + (b[j] - a[j]) / 2
            bb = b.copy()
            bb[j] = mid
            aa = a.copy()
            aa[j] = mid
            new.extend(((a.copy(), bb), (aa, b.copy())))
        cells = new
    return cells


@lru_cache(None)
def operations(segment, side, positive, delta):
    v = lambda y: velocity(y, delta, segment, side, positive)
    jac = jax.jacfwd(v)
    hess = ir.natif(jax.jacfwd(jac))
    vi = ir.natif(v)

    def mismatch(y):
        I, W, D, g = terms(y, segment)
        d = y[1]
        t = jnp.sqrt(d * d + delta**2)
        if side == "active" and positive:
            q = delta**2 / (2 * t * (t - d))
            L = D * (1 - q)
            A = 1 + L * W
            eps = delta / DT**2
            df = I * g / W * (1 - I) * q / (1 - I * q) - L * eps**2 / (
                2 * (jnp.sqrt(g * g + A * eps**2) + g)
            )
        elif side == "inactive":
            df = -force(y, delta, segment, side, positive)
        else:
            df = I * jnp.maximum(g, 0) / W - force(y, delta, segment, side, False)
        dv = DT * jnp.stack((-df / 0.3, df / (y[4] + 0.2)))
        return dv

    mi = ir.natif(mismatch)

    def batch(a, b, y0, v0, j0):
        Y = ir.interval(a, b)
        V = vi(Y)
        M = mi(Y)
        H = hess(Y)
        # interval matmul with the ORIGINAL, potentially off-midpoint affine map
        positive = jnp.maximum(j0, 0)
        negative = jnp.minimum(j0, 0)
        linear_lo = positive @ (a - y0) + negative @ (b - y0)
        linear_hi = positive @ (b - y0) + negative @ (a - y0)
        return V.lower - v0 - linear_hi, V.upper - v0 - linear_lo, M.lower, M.upper, H.lower, H.upper

    return (
        jax.jit(
            jax.vmap(batch, in_axes=(0, 0, None, None, None)),
            compiler_options={"xla_disable_hlo_passes": "fusion"},
        ),
        jax.jit(jax.vmap(v)),
        jax.jit(jax.vmap(jac)),
    )


class BoxBounds:
    def __init__(self, delta=DELTA, deadline=None):
        self.delta = delta
        self.deadline = deadline
        self.cache = {}
        self.calls = []

    def checkpoint(self):
        if self.deadline is not None and time.perf_counter() > self.deadline:
            raise BudgetExpired("30-minute soft wall-clock budget reached at safe checkpoint")

    def bound_box(self, center, lower, upper, *, cells=1):
        z0, lo, hi = map(lambda a: np.asarray(a, float), (center, lower, upper))
        yl = to_y(lo)
        yh = to_y(hi)
        yl[1] = lo[1] - hi[0] - 0.1
        yh[1] = hi[1] - lo[0] - 0.1
        if np.any(lo > z0) or np.any(z0 > hi):
            raise ValueError("Nominal state outside physical request")
        yc = to_y(z0)
        if not yl[1] <= yc[1] <= yh[1]:
            yl[1] = min(yl[1], (lo[1] - 0.1) - hi[0], yc[1])
            yh[1] = max(yh[1], (hi[1] - 0.1) - lo[0], yc[1])
        return self.bound_transformed(yc, yl, yh, cells=cells, physical_request=(z0, lo, hi))

    def bound_transformed(self, y0, lo, hi, *, cells=1, physical_request=None):
        self.checkpoint()
        tic = time.perf_counter()
        y0, lo, hi = map(lambda a: np.asarray(a, float), (y0, lo, hi))
        if cells not in [1, 4, 16, 64]:
            raise ValueError("Complete subdivision budget must be 1,4,16,64 per branch")
        key = (tuple(y0), tuple(lo), tuple(hi), cells, self.delta)
        if key in self.cache:
            self.calls.append(dict(cached=True, seconds=time.perf_counter() - tic))
            return self.cache[key]
        request = dict(
            original_center=y0 if physical_request is None else physical_request[0],
            original_lower=lo if physical_request is None else physical_request[1],
            original_upper=hi if physical_request is None else physical_request[2],
            coordinates="clearance" if physical_request is None else "physical",
            transformed_center=y0,
            transformed_lower=lo,
            transformed_upper=hi,
        )

        def unsupported(reason):
            return dict(supported=False, reason=reason, **request, seconds=time.perf_counter() - tic)

        if (
            lo.shape != (6,)
            or not np.isfinite(np.r_[lo, hi, y0]).all()
            or np.any(lo > hi)
            or np.any(y0 < lo)
            or np.any(y0 > hi)
        ):
            return unsupported("Malformed input or nominal center outside box")
        if lo[4] <= 0 or lo[1] <= -0.1:
            return unsupported("Positive mass or fixed positive ordering not proved")
        if lo[5] < -0.8 or hi[5] > 0.8:
            return unsupported(
                "Aligned-reference command domain [-0.8,0.8] exceeded (physical limit remains 1.5)"
            )
        poslo = np.array([lo[0], lo[0] + 0.1 + lo[1]])
        poshi = np.array([hi[0], hi[0] + 0.1 + hi[1]])
        if np.any(poslo <= -1.8) or np.any(poshi >= 1.8):
            return unsupported("Input joint-interior domain not proved")
        z0 = to_z(y0) if physical_request is None else physical_request[0]
        F = np.asarray(point_step(jnp.asarray(z0), self.delta))
        Jz = np.asarray(jax.jacfwd(point_step)(jnp.asarray(z0), self.delta))
        J = Jz @ T
        v0 = F[2:]
        j0 = J[2:]
        records = []
        domains = []
        for a, b, segment, side in split_domains(lo, hi):
            self.checkpoint()
            gl, gu = interval_evaluate(ir.natif(lambda y: terms(y, segment)[3]), a, b)
            il, iu = interval_evaluate(ir.natif(lambda y: terms(y, segment)[0]), a, b)
            floorlo = (10 + 1 / b[4]) * (1 - iu) / iu
            if not (0 < il <= iu < 1 and floorlo > float(mujoco.mjMINVAL)):
                return unsupported("Impedance or inactive regularization floor not proved")
            positive = bool(gl > 0)
            parts = partition(a, b, cells)
            aa = np.array([q[0] for q in parts])
            bb = np.array([q[1] for q in parts])
            c = (aa + bb) / 2
            r = (bb - aa) / 2
            fn, vfn, jfn = operations(segment, side, positive, self.delta)
            directlo, directhi, ml, mh, hl, hh = map(
                np.asarray,
                fn(jnp.asarray(aa), jnp.asarray(bb), jnp.asarray(y0), jnp.asarray(v0), jnp.asarray(j0)),
            )
            fc = np.asarray(vfn(jnp.asarray(c)))
            jc = np.asarray(jfn(jnp.asarray(c)))
            const = fc - v0 - np.einsum("ij,nj->ni", j0, c - y0)
            shift = np.einsum("nij,nj->ni", abs(jc - j0), r)
            quad = 0.5 * np.einsum("nijk,nj,nk->ni", np.maximum(abs(hl), abs(hh)), r, r)
            good = np.isfinite(quad).all(axis=1)
            rl = directlo.copy()
            rh = directhi.copy()
            singleton_nominal = bool(np.array_equal(lo, hi) and np.array_equal(y0, lo))
            if singleton_nominal:
                # Exact algebraic identity R(y0)=0, not an endpoint repair/cushion.
                rl = np.zeros_like(directlo)
                rh = np.zeros_like(directhi)
            else:
                rl[good] = np.maximum(rl[good], const[good] - shift[good] - quad[good])
                rh[good] = np.minimum(rh[good], const[good] + shift[good] + quad[good])
            if (
                not np.isfinite(np.r_[rl.ravel(), rh.ravel(), ml.ravel(), mh.ravel()]).all()
                or np.any(rl > rh)
                or np.any(ml > mh)
            ):
                raise ArithmeticError("Nonfinite or empty enclosure; no endpoint repair")
            dims = b > a
            volume = sum(np.prod((y - x)[dims]) for x, y in parts)
            expected = np.prod((b - a)[dims])
            assert np.isclose(volume, expected, rtol=1e-12, atol=0)
            domains.append(
                dict(
                    segment=segment,
                    side=side,
                    lower=a,
                    upper=b,
                    g=[gl, gu],
                    impedance=[il, iu],
                    floor_lower=floorlo,
                    cells=len(parts),
                    positive_force_proved=positive,
                    force_case="positive"
                    if positive
                    else ("zero" if gu <= 0 else "unilateral_max_interval"),
                    active_closed_extension=side == "active" and b[1] == 0,
                    local_C2=True,
                    coverage=True,
                    singleton_nominal_identity=singleton_nominal,
                )
            )
            four = lambda v: np.concatenate((DT * v, v), axis=-1)
            for i in range(len(parts)):
                records.append(
                    dict(
                        lower=aa[i],
                        upper=bb[i],
                        remainder_lower=four(rl[i]),
                        remainder_upper=four(rh[i]),
                        mismatch_lower=four(ml[i]),
                        mismatch_upper=four(mh[i]),
                        direct_lower=four(directlo[i]),
                        direct_upper=four(directhi[i]),
                        constant=const[i],
                        shift=shift[i],
                        quadratic=quad[i],
                        hessian_fallback=not bool(good[i]),
                        side=side,
                        segment=segment,
                    )
                )
        hull = lambda k: (
            np.min([v[k + "_lower"] for v in records], axis=0),
            np.max([v[k + "_upper"] for v in records], axis=0),
        )
        rl, rh = hull("remainder")
        ml, mh = hull("mismatch")
        rr = np.maximum(abs(rl), abs(rh))
        mm = np.maximum(abs(ml), abs(mh))
        # Nominal y0 is deliberately not replaced by the transformed midpoint.
        mid = (lo + hi) / 2
        rad = (hi - lo) / 2
        aff = F + J @ (mid - y0)
        aw = abs(J) @ rad
        output_lo = aff - aw + rl
        output_hi = aff + aw + rh
        supported = bool(np.all(output_lo[:2] > -1.8) and np.all(output_hi[:2] < 1.8))
        result = dict(
            supported=supported,
            reason=None if supported else "Output joint-interior domain not proved",
            **request,
            F0=F,
            J_y=J,
            J_z=Jz,
            remainder_lower=rl,
            remainder_upper=rh,
            mismatch_lower=ml,
            mismatch_upper=mh,
            remainder=rr,
            mismatch=mm,
            output_lower=output_lo,
            output_upper=output_hi,
            domains=domains,
            cells=records,
            actual_cells=len(records),
            cells_per_piece=cells,
            seconds=time.perf_counter() - tic,
            qualification="Real branch equations; numerical simulator sample checks only; no uniform solver-error bound or directed rounding",
        )
        self.cache[key] = result
        self.calls.append(dict(cached=False, seconds=result["seconds"]))
        return result
