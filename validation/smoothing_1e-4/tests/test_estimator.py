import json
import unittest
from pathlib import Path

import numpy as np

from pusher_learning.estimator import estimate


class Estimator(unittest.TestCase):
    def test_observations(self):
        for k in [6, 7]:
            r = json.loads(
                (Path(__file__).parents[1] / f"validation/fixtures/estimator_{k}.json").read_text()
            )
            m, G, _, _, gate = estimate(
                *[
                    np.asarray(r[key])
                    for key in (
                        "sensitivity",
                        "generators_before",
                        "allowance",
                        "prediction",
                        "observation",
                        "mass_before",
                    )
                ]
            )
            np.testing.assert_allclose(
                [m, *G], [r["mass_after"], *r["generators_after"]], atol=1e-10, rtol=0
            )
            self.assertEqual(gate["posterior_gate"] and gate["contraction_gate"], r["accepted_update"])
