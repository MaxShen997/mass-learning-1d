"""Timing search, fixed-command recovery, execution and atomic checkpoints."""

from __future__ import annotations

import hashlib
import json
import sys
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from ._config import (
    REGION,
    U_LIMIT,
    X_HI,
    X_LO,
    Belief,
    Config,
    PrototypeFailure,
    read,
    save,
)
from .bounds import CollectedBounds
from .dynamics import simulator
from .estimator import estimate, posterior
from .planner import solve_plan
from .sls import StopStudy
from .task import (
    THRESH,
    advance_task,
    clearance,
    eligible_indices,
    force_from_object,
    margins,
    physical_terms,
    timing_key,
)


def recovery_eligible(decision, pushed):
    return bool(
        decision.get("original_acceptance")
        and decision.get("push_pass")
        and decision["sls"]["tube_settled"]
        and decision["sls"]["fixed_plan_ok"]
        and (pushed or decision["final_accepted_stages"])
        and not decision["additional_schedule_stability"]
    )


def choose(belief, previous, cfg, bounds, trace, folder, k, pushed):
    rows = []
    feasible = []

    def write():
        save(folder / "timings.json", rows)

    folder.mkdir(parents=True)
    for absolute in eligible_indices(k, not pushed):
        slot = None if absolute is None else absolute - k
        row = dict(command=None if absolute is None else absolute + 1, status="enumerated")
        rows.append(row)
        if slot == 0 and -clearance(belief.physical) - THRESH[0] < -cfg.nominal_tolerance:
            row.update(status="skipped", reason="incoming clearance")
            write()
            continue
        dest = folder / ("free" if absolute is None else f"slot_{absolute + 1:02}")

        def attempt(name, **kwargs):
            out = dest / name
            ctx = dict(region=REGION, bounds=bounds, belief=belief, planning=out)
            return solve_plan(
                belief,
                None if "fixed_source" in kwargs else previous,
                cfg,
                ctx,
                trace,
                out,
                k,
                slot=slot,
                **kwargs,
            )

        try:
            ranked = attempt("ranking", rank_only=True)
        except (StopStudy, PrototypeFailure) as exc:
            row.update(status="nominal_rejected", reason=str(exc))
            write()
            continue
        row.update(ranked, status="ranked")
        feasible.append((timing_key(row), dest, row, slot))
        write()
    for rank, (_, dest, row, slot) in enumerate(sorted(feasible, key=lambda entry: entry[0]), 1):
        row["rank"] = rank
        if rank > 3:
            row["status"] = "untried_budget"
            continue
        try:
            plan = attempt("ordinary", ranked=dest / "ranking/outer_00")
        except (StopStudy, PrototypeFailure) as exc:
            row["ordinary_stop"] = str(exc)
            choices = [
                f.parent
                for f in sorted((dest / "ordinary").glob("outer_*/decision.json"))
                if recovery_eligible(read(f), pushed)
            ]
            if not choices:
                row["status"] = "rejected"
                write()
                continue
            source = min(choices, key=lambda d: read(d / "decision.json")["normalized_schedule_change"])
            row["retained"] = source.relative_to(folder).as_posix()
            try:
                plan = attempt("retained", fixed_source=source)
            except (StopStudy, PrototypeFailure) as exc:
                row.update(status="rejected", retained_stop=str(exc))
                write()
                continue
            with np.load(source / "sls/accepted.npz") as saved:
                np.testing.assert_array_equal(plan["commands"], saved["U"])
        row.update(status="accepted", plan=Path(plan["folder"]).relative_to(folder).as_posix())
        for item in rows:
            if item["status"] == "ranked":
                item["status"] = "untried_after_acceptance"
        write()
        plan["designated"] = row["command"]
        return plan
    write()
    raise PrototypeFailure(f"No timing accepted at command {k + 1}; see {folder}/timings.json")


def execute_one(belief, plan, cfg, out):
    # New measured state anchors each replan. Use causal policy's first block;
    # no previous-plan feedback disturbance memory is carried across replans.
    dev = np.r_[belief.physical - plan["states"][0, :4], 0.0]
    applied = np.asarray(plan["commands"][0] + plan["feedback"][0, 0] @ dev).reshape(1)
    model = plan["models"]
    E = np.asarray(model.sensitivity(jnp.asarray(belief.physical), jnp.asarray(applied)))
    errors = plan["final_errors"][0]
    pred = np.asarray(model.nominal(jnp.asarray(belief.physical), jnp.asarray(applied)))
    G, L, P, pre = posterior(
        jnp.asarray(E), jnp.asarray(belief.generators)[None, :], jnp.asarray(errors)
    )
    gap = max(
        float(abs(np.asarray(L) - plan["estimator_gain"][0]).max()),
        float(
            (
                abs(np.asarray(P) - plan["measurement_map"][0]) / (1 + abs(plan["measurement_map"][0]))
            ).max()
        ),
    )
    if gap > cfg.nominal_tolerance:
        raise RuntimeError("First-stage estimator does not match accepted SLS")
    if abs(applied[0]) > 0.8:
        raise RuntimeError("Execution command outside aligned domain")
    # True mass appears only here and in checks below, never in bound selection.
    obs, force, dist = simulator(np.r_[belief.physical, cfg.true_mass, applied])
    mass, gen, L, P, gates = estimate(E, belief.generators, errors, pred, obs, belief.mass)
    updated = Belief(obs, mass, gen, float(applied[0]))
    b = plan["backoffs"]
    nom = plan["states"][1, :4]
    residual = obs - pred - E[:, 0] * (cfg.true_mass - belief.mass)
    checks = dict(
        gain_map_gap=gap,
        state_excess=max(
            0.0, float((nom - b[1, 4:8] - obs).max()), float((obs - nom - b[1, :4]).max())
        ),
        command_excess=max(
            0.0,
            float(plan["commands"][0, 0] - b[0, 9] - applied[0]),
            float(applied[0] - plan["commands"][0, 0] - b[0, 8]),
        ),
        physical_excess=max(
            0.0,
            float((obs - X_HI).max()),
            float((X_LO - obs).max()),
            abs(applied[0]) - U_LIMIT,
            0.02 - (obs[1] - obs[0]),
        ),
        residual_excess=float((abs(residual) - errors).max()),
        truth_before=abs(belief.mass - cfg.true_mass) <= belief.radius() + cfg.nominal_tolerance,
        truth_after=abs(mass - cfg.true_mass) <= updated.radius() + cfg.nominal_tolerance,
    )
    checks["passed"] = (
        max(
            checks[k]
            for k in [
                "gain_map_gap",
                "state_excess",
                "command_excess",
                "physical_excess",
                "residual_excess",
            ]
        )
        <= cfg.nominal_tolerance
        and checks["truth_before"]
        and checks["truth_after"]
    )
    row = dict(
        physical_before=belief.physical,
        physical_after=obs,
        mass_before=belief.mass,
        mass_after=mass,
        generators_before=belief.generators,
        generators_after=gen,
        radius_before=belief.radius(),
        radius_after=updated.radius(),
        previous_command=belief.previous_command,
        command=float(applied[0]),
        prediction=pred,
        observation=obs,
        sensitivity=E,
        allowance=errors,
        gain=L,
        measurement_map=P,
        innovation=obs - pred,
        full_residual=residual,
        gates=gates,
        accepted_update=bool(np.max(abs(L)) > 0),
        checks=checks,
        plan_folder=plan["folder"],
        predicted_radius=plan["final_posterior"]["radius"],
        predicted_gate=plan["final_posterior"]["gate"],
        realized_cost_terms=np.asarray(
            physical_terms(belief.physical, applied, belief.previous_command)
        )
        / cfg.horizon,
    )
    measured = np.asarray(margins(dist[0], force[1], obs[1] - belief.physical[1]))
    np.testing.assert_allclose(
        [dist[0], force[1], obs[1] - belief.physical[1]],
        [
            clearance(belief.physical),
            force_from_object(cfg.true_mass, belief.physical[3], obs[3]),
            0.02 * obs[3],
        ],
        atol=1e-9,
        rtol=0,
    )
    row.update(
        input_clearance=float(dist[0]),
        normal_force=float(force[1]),
        increment=obs[1] - belief.physical[1],
        observed_margins=measured,
        push=bool(np.all(measured >= 0)),
        designated=plan["designated"],
    )
    return updated, row


def source_hash():
    h = hashlib.sha256()
    for file in sorted(Path(__file__).parent.glob("*.py")) + [
        Path(__file__).with_name("push_sphere.xml")
    ]:
        h.update(file.name.encode())
        h.update(file.read_bytes())
    return h.hexdigest()


def run_episode(output, weight, resume=False):
    if weight not in (0, 0.03, 0.1):
        raise ValueError("Choose 0, 0.03 or 0.1")
    root = Path(output).resolve()
    cfg = Config(information_weight=weight)
    conf = json.loads(json.dumps(asdict(cfg)))
    digest = source_hash()
    if resume:
        if read(root / "config.json") != conf or read(root / "version.json")["source_hash"] != digest:
            raise ValueError("Incompatible configuration or installed controller")
    else:
        root.mkdir(parents=True, exist_ok=False)
        save(root / "config.json", conf)
        save(root / "version.json", dict(source_hash=digest, python=sys.version))
    belief = Belief(
        np.array(cfg.initial_state),
        cfg.initial_mass_estimate,
        np.array(cfg.initial_generators),
        cfg.initial_previous_command,
    )
    bounds = CollectedBounds()
    assert abs(clearance(belief.physical) - 0.010) < 1e-14
    trace = belief.trace()
    previous = None
    first = None
    rows = []

    def checkpoint(status):
        pending = root / "checkpoint.tmp"
        save(
            pending,
            dict(
                status=status,
                next_index=len(rows),
                absolute_deadline=cfg.execution_steps,
                first_push_index=first,
                weight=weight,
                mass=belief.mass,
                generators=belief.generators,
                physical=belief.physical,
                previous_command=belief.previous_command,
                initial_information_denominator=trace,
            ),
        )
        pending.replace(root / "checkpoint.json")

    for k in range(cfg.execution_steps):
        step = root / f"step_{k:02}"
        if not (step / "execution.json").is_file():
            break
        r = read(step / "execution.json")
        rows.append(r)
        if not r["checks"]["passed"]:
            raise RuntimeError("Prior execution failed containment")
        belief = Belief(
            np.array(r["physical_after"]),
            r["mass_after"],
            np.array(r["generators_after"]),
            r["command"],
        )
        with np.load(root / r["plan_folder"] / "accepted_plan.npz") as a:
            previous = {key: a[key] for key in ("commands", "final_errors", "backoffs")}
        first = advance_task(first, k, r["observed_margins"])
    checkpoint("running")
    try:
        for k in range(len(rows), cfg.execution_steps):
            step = root / f"step_{k:02}"
            step.mkdir(exist_ok=True)
            folder = step / "planning"
            if folder.exists():
                folder = step / f"restart_{datetime.now():%Y%m%d_%H%M%S_%f}"
            save(
                step / "planner_input.json",
                dict(
                    physical=belief.physical,
                    mass=belief.mass,
                    generators=belief.generators,
                    previous_command=belief.previous_command,
                ),
            )
            plan = choose(belief, previous, cfg, bounds, trace, folder, k, first is not None)
            belief, r = execute_one(belief, plan, cfg, step)
            first = advance_task(first, k, r["observed_margins"])
            if r["designated"] == k + 1:
                cert = read(Path(plan["folder"]) / "push_tube.json")
                r["checks"]["task_excess"] = float(
                    np.max(np.array(cert["margins"]) - r["observed_margins"])
                )
                r["checks"]["passed"] &= r["checks"]["task_excess"] <= cfg.nominal_tolerance
            r.update(
                step=k,
                first_push_index=first,
                plan_folder=Path(plan["folder"]).relative_to(root).as_posix(),
            )
            save(step / "execution.tmp", r)
            (step / "execution.tmp").replace(step / "execution.json")
            rows.append(r)
            previous = plan
            checkpoint("running")
            print(
                f"Executed command {k + 1}, mass {belief.mass:.8f} ± {belief.radius():.8f} kg",
                flush=True,
            )
            if not r["checks"]["passed"]:
                raise RuntimeError("Execution containment failed")
        checkpoint("complete")
    except BaseException:
        checkpoint("stopped")
        save(
            root / f"failure_{datetime.now():%Y%m%d_%H%M%S_%f}.json",
            dict(next_index=len(rows), detail=traceback.format_exc()),
        )
        raise
    return root
