"""Same-transition task and the physical cost of a measured action."""

import jax.numpy as jnp
import mujoco
import numpy as np

from ._config import SCALES, WEIGHTS, read
from .dynamics import DT, XML

K = H = 8
THRESH = np.array([2e-5, 0.001, 2e-5])
host = mujoco.MjModel.from_xml_string(XML)
spheres = np.flatnonzero(host.geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE))
RADIUS_SUM = float(host.geom_size[spheres, 0].sum())
assert len(spheres) == 2 and RADIUS_SUM == 0.1 and host.opt.timestep == DT


def clearance(x):
    return x[1] - x[0] - RADIUS_SUM


def margins(d, force, dq):
    return jnp.stack((-d, force, dq)) - jnp.asarray(THRESH)


def force_from_object(m, vo, vn):
    # M_eff,o=m+dt*10 and qfrc_passive,o=-10*vo in the supported interior.
    return (m * (vn - vo) + 0.2 * vn) / DT


def nominal(x, u, xn, models):
    v = models.nominal(x[:4], u)[3]
    return margins(clearance(x), force_from_object(models.center, x[3], v), xn[1] - x[1])


def eligible_indices(j, owed):
    return list(range(j, min(K, j + H))) if owed else [None]


def advance_task(first, k, values):
    if first is None and np.all(np.asarray(values) >= 0):
        return k
    return first


def full_objective(physical, weight, information):
    return physical - weight * information


def timing_key(row):
    return row["objective"], row["command"] or 0


def tube_test(xx, uu, solution, belief, folder, local):
    if local is None:
        return dict(passed=True, required=False)
    # Cold SLS audited every stage of the final tube, including this exact box.
    sls = folder / "sls"
    n = len(list(sls.glob("sls_returned_*.npz")))
    req = read(
        sls / "bound_requests" / f"iteration_{n:02d}" / f"stage_{local:02d}" / "request_and_result.json"
    )
    assert req["supported"]
    b = solution["backoffs"]
    from .sls import box_request

    _, lo, hi = box_request(xx, uu, b, local, belief)
    np.testing.assert_array_equal(req["original_lower"], lo)
    np.testing.assert_array_equal(req["original_upper"], hi)
    dmax = hi[1] - lo[0] - RADIUS_SUM
    # Obtain a lower bound on next object velocity both from the returned tube
    # and from the supported one-step affine + signed full-residual enclosure.
    center = np.array(req["original_center"])
    J = np.array(req["J_z"])[3]
    affine_lo = req["F0"][3] + np.maximum(J, 0) @ (lo - center) + np.minimum(J, 0) @ (hi - center)
    vn_box = float(xx[local + 1, 3] - b[local + 1, 7])
    vn_one = float(affine_lo + req["full_residual_lower"][3])
    # The task covers the entire Cartesian input box even when some points
    # cannot arise under the feedback policy. Keep vn_box diagnostic only.
    vn = vn_one
    # Valid for every m in this interval and every compatible force in the tube.
    force_lo = max(0.0, min(force_from_object(m, hi[3], vn) for m in (lo[4], hi[4])))
    inc = DT * vn
    vals = np.asarray(margins(dmax, force_lo, inc))
    return dict(
        required=True,
        passed=bool(np.all(vals >= 0)),
        clearance_upper=float(dmax),
        normal_force_lower=float(force_lo),
        increment_lower=float(inc),
        margins=vals,
        vo_next_tube_lower=vn_box,
        vo_next_one_step_lower=vn_one,
        vo_input_upper=float(hi[3]),
        mass_range=[lo[4], hi[4]],
        segments=[(d["side"], d["segment"]) for d in req["domains"]],
        qualification="force from inverse implicit object balance over supported input and next-velocity enclosures",
    )


def physical_terms(x, u, previous):
    """Exactly Test 6's four dimensionless physical terms; no reaching target."""
    return jnp.array(
        [
            WEIGHTS["position"] * (x[1] / SCALES["position"]) ** 2,
            WEIGHTS["velocity"] * (x[3] / SCALES["velocity"]) ** 2,
            WEIGHTS["command"] * (u[0] / SCALES["command"]) ** 2,
            WEIGHTS["jump"] * ((u[0] - previous) / SCALES["jump"]) ** 2,
        ]
    )
