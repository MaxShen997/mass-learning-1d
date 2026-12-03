import json
import sys
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from pusher_learning._config import MEASUREMENT_ERROR, REGION, Belief, Config
from pusher_learning.bounds import velocity
from pusher_learning.dynamics import CenterModels, DELTA, T, point_step, to_z
from pusher_learning.planner import _planner, _validate_nominal
from pusher_learning.task import full_objective

F = Path(__file__).parents[1] / "validation/fixtures"
sys.path.insert(0, str(F))
from aligned_reference import step

sys.path.insert(0, str(F.parent))
from check_smoothing import check


class ReferenceCases(unittest.TestCase):
    def test_bounds(self):
        # Fixed numerical reference values belong to the smoothing distance used to generate them.
        alternate = json.loads((F.parent / "smoothing_1e-4.json").read_text())
        for name in ("shallow", "stage6"):
            checked = check(name)  # Independent model/containment checks at any configured DELTA.
            if DELTA == 1e-5:
                expected = json.loads((F / f"{name}.json").read_text())["expected"]
            elif DELTA == alternate["delta_m"]:
                expected = alternate[name]["raw_allowance"]
            else:
                continue
            np.testing.assert_allclose(checked["raw_allowance"], expected, atol=1e-10, rtol=0)

    def test_model(self):
        r = json.loads((F / "shallow.json").read_text())
        y = jnp.array(r["center"])
        z = to_z(y)
        np.testing.assert_allclose(
            point_step(z), step(z[:4], z[5], z[4], DELTA)[0], atol=2e-8, rtol=0
        )
        a = lambda y: point_step(jnp.asarray(T) @ y + jnp.array([0, 0.1, 0, 0, 0, 0]))[
            2:
        ]
        b = lambda y: velocity(y, "low", "active", True)
        np.testing.assert_allclose(
            jax.jacfwd(a)(y), jax.jacfwd(b)(y), atol=2e-9, rtol=1e-9
        )
        np.testing.assert_allclose(
            jax.hessian(a)(y), jax.hessian(b)(y), atol=1e-5, rtol=1e-8
        )

    def test_root_jacobian(self):
        # Fourth-order central differences of the independent scalar root solve.
        # Perturb only inside a single impedance segment.
        for d in (-0.003, -0.00075, -0.00015, 0.0, 0.002):
            z = np.array([-0.1, d, 0.005, -0.002, 1.05, 0.4])
            ref = lambda zz: step(zz[:4], zz[5], zz[4], DELTA)[0]
            np.testing.assert_allclose(point_step(z), ref(z), atol=2e-8, rtol=0)
            # At touching, activation changes on the configured smoothing scale.
            position_step = min(1e-6, max(abs(d), DELTA) * 1e-3)
            hs = np.array([position_step, position_step, 1e-5, 1e-5, 1e-5, 1e-5])
            cols = []
            for h, direction in zip(hs, np.eye(6)):
                v = h * direction
                cols.append(
                    (ref(z - 2 * v) - 8 * ref(z - v) + 8 * ref(z + v) - ref(z + 2 * v))
                    / (12 * h)
                )
            np.testing.assert_allclose(
                jax.jacfwd(point_step)(z), np.column_stack(cols), atol=2e-8, rtol=1e-8
            )

    def test_objective(self):
        with np.load(F / "objective.npz") as data:
            x, u = data["X"], data["U"]
            params = {
                k: jnp.asarray(data[k]) for k in data.files if k not in ("X", "U")
            }
        b = Belief(x[0, :4], 1.0, x[0, 5:7], 0.0)
        models = CenterModels(1.0)
        for weight in [0.0, 0.03, 0.1]:
            cfg = Config(information_weight=weight)
            solver, *cb, _ = _planner(b, cfg, models, b.trace(), REGION)
            nlp = solver._nlp
            nlp.set_params(params)
            actual = nlp.objective(nlp._pack(x, u))
            v, _, _ = _validate_nominal(
                x, u, params, b, cfg, models, b.trace(), *cb, 0, REGION
            )
            self.assertTrue(v["accepted"])
            self.assertGreater(v["stage_information"], 0.0)
            np.testing.assert_allclose(
                actual,
                full_objective(v["physical_cost"], weight, v["stage_information"]),
                atol=2e-12,
                rtol=0,
            )

    def test_fixed_recovery(self):
        with np.load(F / "recovery.npz") as a:
            np.testing.assert_array_equal(a["commands"], a["accepted"])
            for prefix in ("", "before_"):
                p, f = a[prefix + "planner"], a[prefix + "sls"]
                gap = np.max(
                    abs(p - f) / np.maximum(np.maximum(p, f), MEASUREMENT_ERROR)
                )
                self.assertAlmostEqual(gap, float(a[prefix + "expected_gap"]), 12)
                self.assertEqual(gap <= 0.01, prefix == "")

    def test_exact_command_solve(self):
        from pusher_learning.planner import fixed_ipopt

        with np.load(F / "objective.npz") as data:
            x, u = data["X"], data["U"]
            params = {
                k: jnp.asarray(data[k]) for k in data.files if k not in ("X", "U")
            }
        b = Belief(x[0, :4], 1.0, x[0, 5:7], 0.0)
        cfg = Config(information_weight=0.03)
        models = CenterModels(b.mass)
        solver, *cb, _ = _planner(b, cfg, models, b.trace(), REGION)
        xx, uu, info = fixed_ipopt(solver, params, x, u, u, cfg)
        self.assertIn(info["status"], (0, 1))
        np.testing.assert_array_equal(uu, u)
        v, _, _ = _validate_nominal(
            xx, uu, params, b, cfg, models, b.trace(), *cb, info["status"], REGION
        )
        self.assertTrue(v["accepted"])
