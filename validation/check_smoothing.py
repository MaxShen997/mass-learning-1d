"""Evaluate two bound fixtures at the installed DELTA without planning an episode."""
import itertools
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from pusher_learning._config import MEASUREMENT_ERROR
from pusher_learning.bounds import CollectedBounds
from pusher_learning.dynamics import DELTA, CenterModels, point_step, simulator, to_y, to_z

sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
from aligned_reference import step as reference_step


def samples(name, center, lo, hi):
    """Choose corners, a seeded interior, and feasible crossing/breakpoint probes."""
    rng = np.random.default_rng(271828)
    corners = np.array(list(itertools.product(*zip(lo, hi))))
    points = np.vstack([center, corners, rng.uniform(lo, hi, (64, 6))])
    if name == "shallow":
        # A clearance endpoint can round outside the box when converted to positions.
        points[1:65, 1] += np.where(corners[:, 1] == lo[1], 1e-15, -1e-15)
        coords = np.array([to_z(y) for y in points])
        native = np.array([to_y(z) for z in coords])
    else:
        probes = []
        for boundary in (-0.001, -0.0005, 0, 0.0005, 0.001):
            for d in (boundary-1e-12, boundary, boundary+1e-12):
                low = max(lo[0], lo[1] - 0.1 - d)
                high = min(hi[0], hi[1] - 0.1 - d)
                for fraction in (0.25, 0.5, 0.75):
                    z = rng.uniform(lo, hi)
                    z[0] = low + fraction*(high-low)
                    z[1] = (z[0] + 0.1) + d
                    probes.append(z)
        coords = native = np.vstack([points, probes])
    assert np.all(native >= lo) and np.all(native <= hi)
    return coords


def check(name):
    fixture = Path(__file__).resolve().parent / "fixtures" / (name + ".json")
    spec = json.loads(fixture.read_text())
    center, lo, hi = (np.array(spec[key]) for key in ("center", "lower", "upper"))
    provider = CollectedBounds()
    assert provider.base.delta == DELTA
    transformed = name == "shallow"
    fn = provider.bound_transformed if transformed else provider.bound_box
    b = fn(center, lo, hi, cells=64)
    assert b["supported"], b["reason"]
    sides = sorted({d["side"] for d in b["domains"]})
    assert sides == (["active"] if transformed else ["active", "inactive"])
    assert b["actual_cells"] == (64 if transformed else 384)
    z0 = to_z(center) if transformed else center
    model = CenterModels(z0[4])
    np.testing.assert_allclose(model.nominal(z0[:4], z0[5:]), b["F0"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(model.sensitivity(z0[:4], z0[5:])[:, 0], b["J_z"][:,4], rtol=0, atol=1e-12)
    np.testing.assert_allclose(jax.jacfwd(point_step)(jnp.array(z0)), b["J_z"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(b["raw_allowance"], b["full_residual"]+MEASUREMENT_ERROR)
    z = samples(name, center, lo, hi)
    smooth = np.asarray(jax.jit(jax.vmap(point_step))(jnp.array(z)))
    reference = np.array([reference_step(row[:4],row[5],row[4],DELTA)[0] for row in z])
    np.testing.assert_allclose(smooth, reference, rtol=0, atol=1e-10)
    nonsmooth = np.array([simulator(row)[0] for row in z])
    affine = b["F0"] + (z-z0) @ b["J_z"].T
    distances = (z[:,1]-z[:,0])-0.1
    counts = [int(np.sum(distances<0)),int(np.sum(distances==0)),int(np.sum(distances>0))]
    if transformed:
        assert counts[0] == len(z)
    else:
        assert min(counts) > 0
    errors = {}
    for kind, values in [("remainder", smooth-affine), ("mismatch", nonsmooth-smooth),
                         ("full_residual", nonsmooth-affine)]:
        lower, upper = b[kind+"_lower"], b[kind+"_upper"]
        assert np.all(np.isfinite([lower,upper])) and np.all(lower <= upper)
        excess = np.maximum(lower-values, values-upper)
        i, j = np.unravel_index(np.argmax(excess),excess.shape)
        assert excess[i,j] <= 1e-10, (name,kind,z[i],j,values[i,j],lower[j],upper[j])
        errors[kind] = float(max(0.0, excess[i,j]))
    return dict(cells=b["actual_cells"], sides=sides, samples=len(z),
                active_touching_separated=counts,
                largest_reference_step_difference=float(np.max(abs(smooth-reference))),
                largest_sampled_excess=errors, raw_allowance=b["raw_allowance"].tolist())


if __name__ == "__main__":
    print(json.dumps(dict(delta_m=DELTA, seed=271828, containment_atol=1e-10,
                          **{name: check(name) for name in ("shallow","stage6")}), indent=2))
