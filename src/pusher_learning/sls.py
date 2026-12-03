"""Fixed-plan ADMM and independent acceptance on the returned tube."""

from __future__ import annotations

import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np
from gpu_sls.gpu_admm import ADMMConfig
from gpu_sls.gpu_sls import SLSConfig
from gpu_sls.sqp import compute_search_direction

from ._config import (
    CARRY_KEYS,
    MEASUREMENT_ERROR,
    RESPONSE_KEYS,
    RESULT_NAMES,
    U_LIMIT,
    X_HI,
    X_LO,
    IncompleteSLSSupport,
    read,
    save,
)
from .dynamics import CenterModels


class StopStudy(RuntimeError):
    def __init__(self, category, detail):
        self.category = category
        self.detail = detail
        super().__init__(str(detail))


def _sls_constraints(x, u):
    return jnp.r_[x[:4] - jnp.asarray(X_HI), jnp.asarray(X_LO) - x[:4], u - U_LIMIT, -U_LIMIT - u]


def _physical_planning_violation(states, commands, backoffs):
    physical = np.asarray(states)[:, :4]
    u = np.asarray(commands)[:, 0]
    b = np.asarray(backoffs)
    return max(
        float(np.max(physical + b[:, :4] - X_HI)),
        float(np.max(X_LO - (physical - b[:, 4:8]))),
        float(np.max(abs(u) + np.maximum(b[:-1, 8], b[:-1, 9]) - U_LIMIT)),
    )


def box_request(X, U, backoffs, k, belief):
    c = np.r_[np.asarray(X[k, :4]), belief.mass, float(U[min(k, len(U) - 1), 0])]
    lo = c - np.r_[backoffs[k, 4:8], belief.radius(), backoffs[k, 9]]
    hi = c + np.r_[backoffs[k, :4], belief.radius(), backoffs[k, 8]]
    return c, lo, hi


def allowances(bounds, X, U, backoffs, out, iteration, belief):
    vals = []
    parts = []
    models = CenterModels(belief.mass)
    out.mkdir(parents=True, exist_ok=True)
    for k in range(len(X)):
        c, lo, hi = box_request(X, U, backoffs, k, belief)
        folder = out / f"iteration_{iteration:02d}" / f"stage_{k:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        pending = dict(
            center=c,
            lower=lo,
            upper=hi,
            mass_center=belief.mass,
            generators=belief.generators,
            terminal_auxiliary=k == len(U),
        )
        save(folder / "pending_request.json", pending)
        cached = folder / "request_and_result.json"
        if cached.exists():
            r = read(cached)
            for key, val in [("original_center", c), ("original_lower", lo), ("original_upper", hi)]:
                if not np.array_equal(r[key], val):
                    raise RuntimeError("Resume request differs: " + str(folder))
            # Only this episode, under source-hash checkpoint compatibility.
            r = {
                key: np.asarray(val) if isinstance(val, list) and key not in ["domains"] else val
                for key, val in r.items()
            }
            print("BOUND RESUME", iteration, k, flush=True)
        else:
            try:
                r = bounds.bound_box(c, lo, hi, cells=64)
            except Exception:
                (folder / "exception.txt").write_text(traceback.format_exc())
                raise
            save(folder / "request_and_result.json", r)

        if not r["supported"]:
            raise IncompleteSLSSupport(
                str(r.get("reason")),
                backoffs,
                dict(
                    stage=k,
                    coordinate="provider domain",
                    reason=r.get("reason"),
                    folder=str(folder),
                    lower=lo,
                    upper=hi,
                ),
            )
        A, B = map(
            np.asarray,
            jax.jacfwd(models.augmented, argnums=(0, 1))(jnp.asarray(X[k]), jnp.asarray(c[5:]), k),
        )
        fj = float(np.max(abs(np.asarray(r["J_z"]) - np.column_stack((A[:4], B[:4])))))
        ff = float(
            np.max(
                abs(
                    np.asarray(r["F0"])
                    - np.asarray(models.nominal(jnp.asarray(c[:4]), jnp.asarray(c[5:])))
                )
            )
        )
        save(
            folder / "affine_check.json",
            dict(
                J_error=fj,
                F0_error=ff,
                tolerance=1e-10,
                nominal_dynamics_defect=None if k == len(U) else np.asarray(r["F0"]) - X[k + 1, :4],
            ),
        )
        if max(fj, ff) > 1e-10:
            raise RuntimeError("Bound and SLS derivative mismatch")
        raw = np.asarray(r["raw_allowance"])
        assert np.array_equal(raw, np.asarray(r["full_residual"]) + MEASUREMENT_ERROR)
        vals.append(raw)
        parts.append(r)
    raw = np.array(vals)
    envelope = raw.copy()
    envelope[1:] = np.maximum(raw[:-1], raw[1:])
    np.savez_compressed(
        out / f"allowances_{iteration:02d}.npz",
        raw=raw,
        envelope=envelope,
        full_residual=[r["full_residual"] for r in parts],
        remainder=[r["remainder"] for r in parts],
        mismatch=[r["mismatch"] for r in parts],
        measurement=MEASUREMENT_ERROR,
    )
    return np.c_[envelope, np.zeros(len(envelope))], parts


def fixed_plan(bounds, X, U, cfg, out, belief):
    out.mkdir(exist_ok=True)
    n = len(U)
    models = CenterModels(belief.mass)
    sls = SLSConfig(
        n_x=4,
        n_w=4,
        n_theta=1,
        num_param=1,
        q_max=2,
        adaptive=True,
        enable_fastsls=True,
        enable_linearization_error=True,
        enable_disturbance_variation_error=False,
        enable_information_cost=False,
        max_sls_iterations=1,
    )
    admm = ADMMConfig(eps_abs=cfg.admm_absolute_tolerance, eps_rel=0, max_iterations=cfg.admm_cap)
    XX = jnp.asarray(X)
    UU = jnp.asarray(U)
    Up = jnp.r_[UU, UU[-1:]]

    def constraints(x, u, t):
        return jnp.r_[_sls_constraints(x, u), x - XX[t], XX[t] - x, u - Up[t], Up[t] - u]

    def cost(x, u, t):
        return jnp.sum(jnp.array([1.0, 1.0, 0.1, 0.1, 0.0, 0.01]) * jnp.r_[x - XX[t], u] ** 2)

    disturbance = lambda x: jnp.zeros((x.shape[0], 4, 4), dtype=x.dtype)
    defects = jnp.r_[
        jnp.zeros_like(XX[:1]), jax.vmap(models.augmented)(XX[:-1], UU, jnp.arange(n)) - XX[1:]
    ]
    carry = dict(
        backoffs=jnp.zeros((n + 1, 10)),
        beta=jnp.full((n + 1, n + 1, 10), 1e-10),
        mu=jnp.zeros((n + 1, 22)),
        Phi_x=jnp.zeros((n + 1, n + 1, 5, 5)),
        Phi_u=jnp.zeros((n, n + 1, 1, 5)),
        disturbance=jnp.zeros((n + 1, 5, 12)),
        estimator_gain=jnp.zeros((n, 1, 1)),
        parameter_generators=jnp.zeros((n, 1, 2)),
        measurement_map=jnp.zeros((n, 1, 4)),
        w=jnp.zeros((n + 1, 22)),
        y=jnp.zeros((n + 1, 22)),
        rho=jnp.asarray(admm.initial_rho, dtype=XX.dtype),
    )

    @jax.jit
    def iteration(allow, c):
        def rem(*args):
            return allow

        return compute_search_direction(
            sls,
            admm,
            cost,
            models.augmented,
            None,
            False,
            constraints,
            disturbance,
            rem,
            (4, 4, 4, 4),
            jnp.eye(4),
            jnp.empty((0, 3)),
            XX[0],
            XX,
            UU,
            jnp.zeros_like(XX),
            defects,
            c["w"],
            c["y"],
            c["rho"],
            c["backoffs"],
            c["beta"],
            c["mu"],
            c["Phi_x"],
            c["Phi_u"],
            c["disturbance"],
            c["estimator_gain"],
            c["parameter_generators"],
            jnp.asarray(belief.generators)[None, :],
            c["measurement_map"],
            jnp.array([belief.mass]),
            0.02,
            jnp.broadcast_to(jnp.eye(5), (n, 5, 5)),
            jnp.broadcast_to(jnp.eye(1), (n, 1, 1)),
            jnp.eye(5),
        )

    allowance, parts = allowances(
        bounds, X, U, np.asarray(carry["backoffs"]), out / "bound_requests", 0, belief
    )
    history = []
    for k in range(cfg.tube_cap):
        tic = time.perf_counter()
        saved = out / f"sls_returned_{k:02d}.npz"
        if saved.exists():
            data = np.load(saved)
            assert np.array_equal(data["used_allowance"], allowance)
            result = {name: data[name] for name in RESULT_NAMES}
            print("SLS RESUME RETURN", k, flush=True)
        else:
            result = {
                name: np.asarray(v)
                for name, v in zip(RESULT_NAMES, iteration(jnp.asarray(allowance), carry))
            }
        np.savez_compressed(out / f"sls_returned_{k:02d}.npz", **result, used_allowance=allowance)
        row = dict(
            iteration=k,
            completed=k + 1,
            admm_converged=bool(result["admm_converged"]),
            admm_iterations=int(result["admm_iterations"]),
            admm_primal=float(result["admm_primal_residual"]),
            admm_dual=float(result["admm_dual_residual"]),
            sls_flag=bool(result["sls_converged"]),
            seconds=time.perf_counter() - tic,
        )
        history.append(row)
        save(out / "history.json", history)
        if not all(np.isfinite(result[v]).all() for v in ["backoffs", "dX", "dU", *RESPONSE_KEYS]):
            raise StopStudy("sls_nonfinite", row)

        row.update(
            tube_change=float(np.max(abs(result["backoffs"] - np.asarray(carry["backoffs"])))),
            response_change=max(
                float(np.max(abs(result[v] - np.asarray(carry[v]))))
                / (1 + float(np.max(abs(np.asarray(carry[v])))))
                for v in RESPONSE_KEYS
            ),
            correction=max(float(np.max(abs(result["dX"]))), float(np.max(abs(result["dU"])))),
            physical_violation=_physical_planning_violation(X, U, result["backoffs"]),
            remainder_shortfall=None,
            accepted=False,
        )
        row["separation_violation"] = max(
            0.0,
            float(
                np.max(0.02 - (X[:, 1] - result["backoffs"][:, 5] - X[:, 0] - result["backoffs"][:, 0]))
            ),
        )
        row.update(
            admm_primal_tolerance=float(result["admm_primal_tolerance"]),
            admm_dual_tolerance=float(result["admm_dual_tolerance"]),
        )
        save(out / "history.json", history)
        needed, parts = allowances(
            bounds, X, U, result["backoffs"], out / "bound_requests", k + 1, belief
        )
        row.update(
            tube_change=float(np.max(abs(result["backoffs"] - np.asarray(carry["backoffs"])))),
            response_change=max(
                float(np.max(abs(result[v] - np.asarray(carry[v]))))
                / (1 + float(np.max(abs(np.asarray(carry[v])))))
                for v in RESPONSE_KEYS
            ),
            remainder_shortfall=max(0.0, float(np.max(needed - allowance))),
            correction=max(float(np.max(abs(result["dX"]))), float(np.max(abs(result["dU"])))),
            physical_violation=_physical_planning_violation(X, U, result["backoffs"]),
        )
        row["separation_violation"] = max(
            0.0,
            float(
                np.max(0.02 - (X[:, 1] - result["backoffs"][:, 5] - X[:, 0] - result["backoffs"][:, 0]))
            ),
        )
        row["accepted"] = (
            row["separation_violation"] <= cfg.nominal_tolerance
            and row["admm_converged"]
            and row["tube_change"] <= cfg.tube_tolerance
            and row["response_change"] <= cfg.response_tolerance
            and row["remainder_shortfall"] <= cfg.remainder_tolerance
            and row["correction"] <= cfg.correction_tolerance
            and row["physical_violation"] <= cfg.nominal_tolerance
        )
        save(out / "history.json", history)
        print("SLS", row, flush=True)
        if row["accepted"]:
            np.savez_compressed(
                out / "accepted.npz", **result, allowance=allowance, required=needed, X=X, U=U
            )
            return result, allowance, history
        # A failed ADMM solve is preserved and terminates this initial candidate.
        if not row["admm_converged"]:
            raise StopStudy("admm_nonconvergence", row)
        allowance = np.maximum(allowance, needed)
        carry = {v: jnp.asarray(result[v]) for v in CARRY_KEYS}
    raise StopStudy(
        "tube_iteration_budget",
        dict(completed=10, last=history[-1], interpretation="INCONCLUSIVE, not proof of infeasibility"),
    )


def required_allowances(X, U, backoffs, mass_radius, models, context):
    belief = context["belief"]
    assert models.center == belief.mass and mass_radius == belief.radius()
    out = context["planning"] / "initial_bound_requests"
    F, records = allowances(
        context["bounds"], np.asarray(X), np.asarray(U), np.asarray(backoffs), out, 0, belief
    )
    return F, dict(
        full_residual=np.array([r["full_residual"] for r in records]), measurement=MEASUREMENT_ERROR
    )


def sls_hook(X, U, belief, cfg, models, context, out):
    result, used, history = fixed_plan(
        context["bounds"], np.asarray(X), np.asarray(U), cfg, out / "sls", belief
    )
    row = history[-1]
    # The estimator consumes the RETAINED supplied schedule, not an unused smaller
    # recomputation. Both final insertion indices are independently checked below.
    audit_sls(out / "sls", cfg)
    summary = dict(
        row,
        fixed_plan_ok=True,
        tube_settled=True,
        tube_iterations=len(history),
        wall_seconds=sum(v["seconds"] for v in history),
    )
    parts = dict(full_residual_schedule=used[:, :4] - MEASUREMENT_ERROR, measurement=MEASUREMENT_ERROR)
    return result, used, parts, summary


def audit_sls(out, cfg):
    files = sorted(out.glob("sls_returned_*.npz"))
    rows = []
    previous = None
    retained = None
    for k, f in enumerate(files):
        a = np.load(f)
        s = np.load(out / "bound_requests" / f"allowances_{k:02d}.npz")
        raw = s["full_residual"] + s["measurement"]
        env = raw.copy()
        env[1:] = np.maximum(raw[:-1], raw[1:])
        assert np.array_equal(raw, s["raw"]) and np.array_equal(env, s["envelope"])
        retained = env if retained is None else np.maximum(retained, env)
        assert np.array_equal(a["used_allowance"][:, :4], retained)
        needed = np.load(out / "bound_requests" / f"allowances_{k + 1:02d}.npz")["envelope"]
        prevback = np.zeros_like(a["backoffs"]) if previous is None else previous["backoffs"]
        row = dict(
            iteration=k,
            tube=float(abs(a["backoffs"] - prevback).max()),
            response=max(
                float(abs(a[v] - (np.zeros_like(a[v]) if previous is None else previous[v])).max())
                / (1 + (0 if previous is None else float(abs(previous[v]).max())))
                for v in RESPONSE_KEYS
            ),
            shortfall=max(0.0, float((needed - retained).max())),
            correction=max(float(abs(a["dX"]).max()), float(abs(a["dU"]).max())),
            admm=bool(a["admm_converged"]),
            schedule_exact=True,
        )
        rows.append(row)
        previous = a
    a = np.load(out / "accepted.npz")
    X = a["X"]
    U = a["U"]
    b = a["backoffs"]
    last = rows[-1]
    physical = _physical_planning_violation(X, U, b)
    sep = max(0.0, float(np.max(0.02 - (X[:, 1] - b[:, 5] - X[:, 0] - b[:, 0]))))
    final = out / "bound_requests" / f"iteration_{len(files):02d}"
    requests = [read(final / f"stage_{k:02d}/request_and_result.json") for k in range(len(X))]
    insertion = all(
        all(
            np.all(
                np.array(requests[k]["raw_allowance"])
                <= a["allowance"][j, :4] + cfg.remainder_tolerance
            )
            for j in (k, k + 1)
        )
        for k in range(len(U))
    )
    checks = dict(
        admm=last["admm"],
        tube=last["tube"] <= cfg.tube_tolerance,
        response=last["response"] <= cfg.response_tolerance,
        allowance=last["shortfall"] <= cfg.remainder_tolerance,
        correction=last["correction"] <= cfg.correction_tolerance,
        physical=physical <= cfg.nominal_tolerance,
        separation=sep <= cfg.nominal_tolerance,
        supported=all(r["supported"] for r in requests),
        both_insertion_indices=insertion,
    )
    save(
        out / "independent_acceptance_audit.json",
        dict(checks=checks, passed=all(checks.values()), rows=rows, physical=physical, separation=sep),
    )
    if not all(checks.values()):
        raise RuntimeError("Independent SLS audit failed")
    return checks
