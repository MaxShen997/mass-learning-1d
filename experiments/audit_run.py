"""Audit an episode from the saved accepted plans and measured transitions."""

import argparse
from pathlib import Path
import numpy as np
from pusher_learning._config import (
    Config,
    Belief,
    MEASUREMENT_ERROR,
    X_LO,
    X_HI,
    U_LIMIT,
    read,
    save,
)
from pusher_learning.dynamics import CenterModels
from pusher_learning.estimator import estimate
from pusher_learning.sls import audit_sls
from pusher_learning.task import (
    THRESH,
    clearance,
    force_from_object,
    margins,
    physical_terms,
)


def audit(root):
    cfg = Config(**read(root / "config.json"))
    checkpoint = read(root / "checkpoint.json")
    records = sorted(root.glob("step_*/execution.json"))
    assert len(records) == checkpoint["next_index"]
    x = np.array(cfg.initial_state)
    m = cfg.initial_mass_estimate
    G = np.array(cfg.initial_generators)
    last = cfg.initial_previous_command
    rows = []
    for k, f in enumerate(records):
        r = read(f)
        pin = read(f.parent / "planner_input.json")
        assert r["step"] == k and f.parent.name == f"step_{k:02}"
        for key, value in [
            ("physical", x),
            ("mass", m),
            ("generators", G),
            ("previous_command", last),
        ]:
            np.testing.assert_array_equal(pin[key], value)
        plan = root / r["plan_folder"]
        assert (
            plan.is_relative_to(f.parent) and not Path(r["plan_folder"]).is_absolute()
        )
        d = read(plan / "decision.json")
        assert (
            d["accepted"]
            and d["original_acceptance"]
            and read(plan / "ipopt_validation.json")["accepted"]
        )
        checks = audit_sls(plan / "sls", cfg)
        assert all(checks.values())
        with (
            np.load(plan / "input.npz") as inp,
            np.load(plan / "sls/accepted.npz") as sls,
            np.load(plan / "accepted_plan.npz") as a,
        ):
            P = inp["planner_errors"]
            F = sls["allowance"][:-1, :4]
            disagreement = float(
                np.max(abs(F - P) / np.maximum(np.maximum(F, P), MEASUREMENT_ERROR))
            )
            np.testing.assert_allclose(
                disagreement, d["normalized_schedule_change"], atol=1e-12, rtol=0
            )
            assert disagreement <= cfg.schedule_change_tolerance
            np.testing.assert_array_equal(F, a["final_errors"])
            B = a["backoffs"]
            U = a["commands"]
            X = a["states"]
            u = U[0] + a["feedback"][0, 0] @ np.r_[x - X[0, :4], 0.0]
            np.testing.assert_array_equal(u, [r["command"]])
            pred = CenterModels(m)
            E = pred.sensitivity(x, u)
            nom = pred.nominal(x, u)
            obs = np.array(r["observation"])
            np.testing.assert_array_equal(obs, r["physical_after"])
            truth = cfg.true_mass
            mass, g, L, map_, gates = estimate(E, G, F[0], nom, obs, m)
            np.testing.assert_allclose(
                [mass, *g],
                [r["mass_after"], *r["generators_after"]],
                atol=1e-10,
                rtol=0,
            )
            np.testing.assert_allclose(
                abs(g).sum(), r["radius_after"], atol=1e-10, rtol=0
            )
            np.testing.assert_array_equal(F[0], r["allowance"])
            np.testing.assert_allclose(E, r["sensitivity"], atol=1e-10, rtol=0)
            np.testing.assert_allclose(
                L, a["estimator_gain"][0], atol=cfg.nominal_tolerance, rtol=0
            )
            np.testing.assert_allclose(
                map_,
                a["measurement_map"][0],
                atol=cfg.nominal_tolerance,
                rtol=cfg.nominal_tolerance,
            )
            full = obs - nom - E[:, 0] * (truth - m)
            excess = max(
                float(np.max(abs(full) - F[0])),
                float(np.max(obs - X[1, :4] - B[1, :4])),
                float(np.max(X[1, :4] - B[1, 4:8] - obs)),
                abs(u[0]) - U_LIMIT,
                U[0, 0] - B[0, 9] - u[0],
                u[0] - U[0, 0] - B[0, 8],
                float(np.max(X_LO - obs)),
                float(np.max(obs - X_HI)),
                0.02 - (obs[1] - obs[0]),
            )
            assert (
                excess <= cfg.nominal_tolerance
                and abs(truth - mass) <= abs(g).sum() + cfg.nominal_tolerance
            )
            cert = read(plan / "push_tube.json")
            if cert["required"]:
                s = r["designated"] - 1 - k
                assert 0 <= s < cfg.horizon
                n = len(list((plan / "sls").glob("sls_returned_*.npz")))
                req = read(
                    plan
                    / f"sls/bound_requests/iteration_{n:02}/stage_{s:02}/request_and_result.json"
                )
                lo, hi, c = map(
                    np.asarray,
                    [
                        req["original_lower"],
                        req["original_upper"],
                        req["original_center"],
                    ],
                )
                j = np.array(req["J_z"])[3]
                v = (
                    req["F0"][3]
                    + j @ ((lo + hi) / 2 - c)
                    - abs(j) @ ((hi - lo) / 2)
                    + req["full_residual_lower"][3]
                )
                force = max(
                    0.0,
                    min(
                        ((mm + 0.2) * v - mm * vo) / 0.02
                        for mm in (lo[4], hi[4])
                        for vo in (lo[3], hi[3])
                    ),
                )
                cert_m = np.array([0.1 - hi[1] + lo[0], force, 0.02 * v]) - THRESH
                np.testing.assert_allclose(
                    cert_m, cert["margins"], atol=1e-11, rtol=1e-10
                )
                assert cert["passed"] and min(cert["margins"]) >= 0
            recovered = plan.parent.name == "retained"
            if recovered:
                search = plan.parents[2]
                row = next(
                    row
                    for row in read(search / "timings.json")
                    if row.get("plan") == plan.relative_to(search).as_posix()
                )
                source = search / row["retained"]
                with np.load(source / "sls/accepted.npz") as seed:
                    for trial in plan.parent.glob("outer_*/ipopt_candidate.npz"):
                        with np.load(trial) as arr:
                            np.testing.assert_array_equal(arr["commands"], seed["U"])
                    np.testing.assert_array_equal(U, seed["U"])
        cost = np.asarray(physical_terms(x, u, last)) / cfg.horizon
        np.testing.assert_allclose(
            cost, r["realized_cost_terms"], atol=1e-16, rtol=1e-12
        )
        dq = obs[1] - x[1]
        force = r["normal_force"]
        np.testing.assert_allclose(
            force, force_from_object(truth, x[3], obs[3]), atol=1e-9, rtol=0
        )
        measured = margins(clearance(x), force, dq)
        np.testing.assert_allclose(measured, r["observed_margins"], atol=1e-12, rtol=0)
        pushed = int(np.all(measured >= 0))
        update = int(gates["posterior_gate"] and gates["contraction_gate"])
        assert r["accepted_update"] == update and r["push"] == pushed
        rows.append(
            dict(
                weight=cfg.information_weight,
                command=k + 1,
                applied_m_s=u[0],
                clearance_m=clearance(x),
                force_N=force,
                displacement_m=dq,
                push=pushed,
                update=update,
                mass_kg=mass,
                radius_kg=abs(g).sum(),
                truth_contained=1,
                physical_cost=cost.sum(),
                allowance_disagreement=disagreement,
                recovery=int(recovered),
            )
        )
        x, m, G, last = obs, mass, g, u[0]
    first = next((r["command"] - 1 for r in rows if r["push"]), None)
    assert checkpoint["first_push_index"] == first
    np.testing.assert_array_equal(checkpoint["physical"], x)
    np.testing.assert_allclose(checkpoint["mass"], m, atol=1e-10, rtol=0)
    np.testing.assert_allclose(checkpoint["generators"], G, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(checkpoint["previous_command"], last)
    np.testing.assert_array_equal(checkpoint["weight"], cfg.information_weight)
    np.testing.assert_allclose(
        checkpoint["initial_information_denominator"],
        np.square(cfg.initial_generators).sum(),
        atol=1e-15,
        rtol=0,
    )
    assert checkpoint["absolute_deadline"] == cfg.execution_steps
    if checkpoint["status"] == "complete":
        assert len(rows) == 8 and first is not None
    save(
        root / "audit.json",
        dict(
            status=checkpoint["status"],
            passed=True,
            steps=rows,
            source_hash=read(root / "version.json")["source_hash"],
        ),
    )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    steps = audit(args.run.resolve())
    print("Audited", len(steps), "executed transitions")
