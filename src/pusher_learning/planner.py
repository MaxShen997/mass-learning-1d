"""Nominal optimization, validation and outer allowance exchange."""

from __future__ import annotations

import time
import traceback
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from gpu_sls.gpu_sls import adaptive_posterior_factors, observable_subspace_factorizer
from mujodico import trajopt

from ._config import (
    COMMAND_TRUST,
    MEASUREMENT_ERROR,
    STATE_TRUST,
    U_LIMIT,
    X_HI,
    X_LO,
    Belief,
    Config,
    IncompleteSLSSupport,
    PrototypeFailure,
    Region,
    read,
)
from ._config import save as _json
from .dynamics import CenterModels
from .estimator import planner_posterior, posterior
from .sls import _physical_planning_violation, required_allowances, sls_hook
from .task import clearance, full_objective, margins, nominal, physical_terms, tube_test
from .task import nominal as nominal_push

COORDINATES = ("qp", "qo", "vp", "vo", "command")


def compute_state_feedback_gains(x, u, n, m):
    """Causal triangular solve for K Phi_x = Phi_u, as in Adaptive SLS."""
    t = len(u)
    a = x.swapaxes(1, 2).reshape((t + 1) * n, (t + 1) * n)
    b = u.swapaxes(1, 2).reshape(t * m, (t + 1) * n)
    k = jax.scipy.linalg.solve_triangular(a.T, b.T, lower=False).T
    return k.reshape(t, m, t + 1, n).swapaxes(1, 2) * jnp.tril(jnp.ones((t, t + 1)))[:, :, None, None]


def fixed_ipopt(planner, params, warm, commands, fixed, cfg):
    """Use the same NLP callbacks with equality bounds on each command variable."""
    import cyipopt
    from mujodico.trajopt._src.abstract_nlp_model import _CyIpoptCallbacks

    nlp = planner._nlp
    nlp.set_params(params)
    xl, ul = nlp._unpack(nlp.var_bounds[0])
    xh, uh = nlp._unpack(nlp.var_bounds[1])
    if np.any(fixed < ul) or np.any(fixed > uh):
        raise ValueError("Retained commands outside variable bounds")
    lower, upper = nlp._pack(xl, fixed), nlp._pack(xh, fixed)
    cl, cu = nlp.constraint_bounds
    problem = cyipopt.Problem(
        n=len(lower), m=len(cl), problem_obj=_CyIpoptCallbacks(nlp), lb=lower, ub=upper, cl=cl, cu=cu
    )
    for k, v in dict(max_iter=cfg.ipopt_cap, tol=cfg.ipopt_tolerance, print_level=0).items():
        problem.add_option(k, v)
    vector, info = problem.solve(nlp._pack(warm, commands))
    x, u = nlp._unpack(vector)
    np.testing.assert_array_equal(u, fixed)
    return x, u, info


def _belief_check(belief: Belief):
    x = np.asarray(belief.physical, float)
    G = np.asarray(belief.generators, float)
    if x.shape != (4,) or G.shape != (2,) or not np.isfinite(x).all() or not np.isfinite(G).all():
        raise PrototypeFailure("Belief state or generators are malformed/nonfinite")
    if not np.isfinite(belief.mass) or belief.mass - np.sum(abs(G)) <= 0:
        raise PrototypeFailure("Posterior mass interval is outside the positive-mass domain")
    if not np.isfinite(belief.previous_command) or abs(belief.previous_command) > U_LIMIT:
        raise PrototypeFailure("Invalid previous applied command")


def _commands_guess(cfg: Config, previous_plan, region: Region):
    if previous_plan is not None:
        old = np.asarray(previous_plan["commands"], float)
        if old.shape != (cfg.horizon, 1):
            raise PrototypeFailure("Previous plan command horizon changed")
        commands = np.concatenate((old[1:], old[-1:]))
        source = dict(selection="shifted_previous_accepted_plan")
    else:
        commands = np.full((cfg.horizon, 1), cfg.initial_command_guess, float)
        source = dict(selection="constant", value=cfg.initial_command_guess)
    lo, hi = region.arrays()
    if (
        commands.shape != (cfg.horizon, 1)
        or not np.isfinite(commands).all()
        or np.any(commands < max(-U_LIMIT, lo[5]))
        or np.any(commands > min(U_LIMIT, hi[5]))
    ):
        raise PrototypeFailure(
            f"Selected command seed has wrong shape, nonfinite values, or is outside command/empirical support: {source}"
        )
    return commands, source


def _physical_rollout(belief: Belief, commands, models: CenterModels):
    states = [np.asarray(belief.physical, float)]
    for u in commands:
        states.append(np.asarray(models.nominal(jnp.asarray(states[-1]), jnp.asarray(u))))
    states = np.asarray(states)
    if not np.isfinite(states).all():
        raise PrototypeFailure("Nonfinite nominal warm-start rollout")
    return states


def _support(region: Region, center, radius, label):
    """Reject any planned state, command or mass box outside sampled support."""
    lo, hi = region.arrays()
    c, r = np.asarray(center, float), np.asarray(radius, float)
    if (
        c.ndim != 2
        or c.shape[1] != 6
        or r.shape != c.shape
        or not np.isfinite(c).all()
        or not np.isfinite(r).all()
        or np.any(r < 0)
    ):
        raise PrototypeFailure(f"Invalid {label} support boxes")
    lower, upper = c - r, c + r
    outside = (lower < lo[None, :]) | (upper > hi[None, :])
    if np.any(outside):
        k, coordinate = np.argwhere(outside)[0]
        raise PrototypeFailure(
            f"{label} outside empirical support at stage {k}, coordinate {coordinate}: "
            f"[{lower[k, coordinate]}, {upper[k, coordinate]}] versus "
            f"[{lo[coordinate]}, {hi[coordinate]}]"
        )


def _reference_support_details(belief: Belief, physical, commands, region: Region, margins=None):
    """Margins and first violation for a nominal warm start with tube reserve."""
    lo, hi = region.arrays()
    x = np.asarray(physical, float)
    u = np.r_[np.asarray(commands)[:, 0], np.asarray(commands)[-1, 0]]
    b = np.zeros((len(x), 10)) if margins is None else np.asarray(margins, float)
    if b.shape != (len(x), 10) or not np.isfinite(b).all() or np.any(b < 0):
        raise PrototypeFailure("Invalid warm-start tube margins")
    lower_margin = np.column_stack(
        (
            x - (np.maximum(X_LO, lo[:4]) + b[:, 4:8]),
            np.full(len(x), belief.mass - belief.radius() - lo[4]),
            u - (max(-U_LIMIT, lo[5]) + b[:, 9]),
        )
    )
    upper_margin = np.column_stack(
        (
            (np.minimum(X_HI, hi[:4]) - b[:, :4]) - x,
            np.full(len(x), hi[4] - belief.mass - belief.radius()),
            (min(U_LIMIT, hi[5]) - b[:, 8]) - u,
        )
    )
    bad = np.argwhere(np.minimum(lower_margin, upper_margin) < 0)
    first = None
    if len(bad):
        stage, coordinate = map(int, bad[0])
        first = dict(
            stage=stage,
            coordinate=("qp", "qo", "vp", "vo", "mass", "command")[coordinate],
            side="lower" if lower_margin[stage, coordinate] < 0 else "upper",
            lower_margin=float(lower_margin[stage, coordinate]),
            upper_margin=float(upper_margin[stage, coordinate]),
        )
    return dict(
        minimum_margins=np.min(np.minimum(lower_margin, upper_margin), axis=0), first_violation=first
    )


def _repair_command_tail(
    belief: Belief, commands, physical, models: CenterModels, region: Region, out: Path, margins=None
):
    """Find the smallest common suffix shift in a short, bounded search.

    This repairs only an IPOPT initialization. Every trial uses the current
    estimated-mass smooth model; no mismatch allowance is evaluated here.
    """
    out.mkdir(parents=True, exist_ok=True)
    original = np.asarray(commands, float).copy()
    original_states = np.asarray(physical, float)
    before = _reference_support_details(belief, original_states, original, region, margins)
    np.savez_compressed(
        out / "original.npz",
        commands=original,
        states=original_states,
        support_margins=before["minimum_margins"],
    )
    _json(out / "original.json", before)
    issue = before["first_violation"]
    if issue is None:
        raise PrototypeFailure("Tail repair requested for a supported reference")
    if issue["coordinate"] in ("mass", "command"):
        raise PrototypeFailure(f"Tail commands cannot repair {issue['coordinate']} support: {issue}")
    lo, hi = region.arrays()
    command_lo, command_hi = max(-U_LIMIT, lo[5]), min(U_LIMIT, hi[5])
    # Oppose the first outward state motion. Both signs are tried because
    # contact can couple the pusher and object coordinates.
    preferred = 1.0 if issue["side"] == "lower" else -1.0
    attempts = []
    for count in (1, 2, 4, 8, 16, 24):
        for direction in (preferred, -preferred):
            suffix = original[-count:, 0]
            room = min(command_hi - suffix) if direction > 0 else min(suffix - command_lo)
            if room <= 0:
                continue
            previous_delta, found = 0.0, None
            grid = [min(float(room), 1e-4 * 2**j) for j in range(14)] + [float(room)]
            for delta in sorted(set(grid)):
                trial = original.copy()
                trial[-count:, 0] += direction * delta
                states = _physical_rollout(belief, trial, models)
                detail = _reference_support_details(belief, states, trial, region, margins)
                attempts.append(
                    dict(
                        suffix_length=count,
                        direction=direction,
                        shift=delta,
                        first_violation=detail["first_violation"],
                    )
                )
                if detail["first_violation"] is None:
                    found = (delta, trial, states, detail)
                    break
                previous_delta = delta
            if found is None:
                continue
            upper, trial, states, detail = found
            lower = previous_delta
            for _ in range(12):
                middle = (lower + upper) / 2
                candidate = original.copy()
                candidate[-count:, 0] += direction * middle
                candidate_states = _physical_rollout(belief, candidate, models)
                candidate_detail = _reference_support_details(
                    belief, candidate_states, candidate, region, margins
                )
                if candidate_detail["first_violation"] is None:
                    upper, trial, states, detail = middle, candidate, candidate_states, candidate_detail
                else:
                    lower = middle
            _planning_support(belief, states, trial, region, margins)
            np.savez_compressed(
                out / "repaired.npz",
                commands=trial,
                states=states,
                support_margins=detail["minimum_margins"],
            )
            _json(
                out / "repair.json",
                dict(
                    status="supported_initial_guess",
                    original_first_violation=issue,
                    suffix_length=count,
                    direction=direction,
                    shift=upper,
                    changed_stages=list(range(len(original) - count, len(original))),
                    minimum_margins=detail["minimum_margins"],
                    estimated_mass=belief.mass,
                    trials=attempts,
                    note="Minimum common shift within the first feasible tested suffix; this is not a globally optimal plan",
                ),
            )
            return trial, states
    _json(
        out / "repair.json",
        dict(
            status="failed",
            original_first_violation=issue,
            estimated_mass=belief.mass,
            trials=attempts,
            first_unresolved="No supported nominal rollout in the bounded common-suffix search",
        ),
    )
    raise PrototypeFailure("Warm-start tail repair failed; no supported suffix in bounded search")


def _sequential_posterior(
    belief: Belief, physical, commands, errors, models: CenterModels, episode_trace
):
    G = jnp.asarray(belief.generators)[None, :]
    history = [np.asarray(G[0])]
    gains, maps, gate, margins, sensitivity = [], [], [], [], []
    for k, u in enumerate(commands):
        E = models.sensitivity(jnp.asarray(physical[k]), jnp.asarray(u))
        F = jnp.diag(jnp.asarray(errors[k]))
        _, Pi, W = observable_subspace_factorizer(E, F, jnp.eye(4))
        _, _, ungated, _ = adaptive_posterior_factors(G, Pi, W, enable_posterior_gate=False)
        margin = float(jnp.sum(jnp.abs(G)) - jnp.sum(jnp.abs(ungated)))
        G, L, P, _ = posterior(E, G, jnp.asarray(errors[k]))
        history.append(np.asarray(G[0]))
        gains.append(np.asarray(L))
        maps.append(np.asarray(P))
        gate.append(bool(np.max(abs(np.asarray(L))) > 0))
        margins.append(margin)
        sensitivity.append(np.asarray(E))
    history = np.asarray(history)
    score = (
        (belief.trace() - float(np.sum(history[-1] ** 2))) / episode_trace
        if episode_trace is not None
        else 0.0
    )
    return dict(
        history=history,
        gain=np.asarray(gains),
        measurement_map=np.asarray(maps),
        gate=np.asarray(gate),
        gate_margin=np.asarray(margins),
        sensitivity=np.asarray(sensitivity),
        score=float(score),
        radius=np.sum(abs(history), axis=1),
        trace=np.sum(history**2, axis=1),
    )


def _warm_states(belief: Belief, physical, commands, errors, models: CenterModels, episode_trace):
    post = _sequential_posterior(belief, physical, commands, errors, models, episode_trace)
    return np.column_stack(
        (
            physical,
            np.r_[belief.previous_command, commands[:, 0]],
            post["history"],
            np.arange(len(physical)),
        )
    ), post


def _effective_domains(physical, commands, margins, region: Region):
    """Intersect local trust with physical/calibrated bounds reserved for a tube."""
    x = np.asarray(physical, float)
    u = np.asarray(commands, float).reshape(-1)
    b = np.asarray(margins, float)
    if x.ndim != 2 or x.shape[1] != 4 or u.shape != (len(x) - 1,) or b.shape != (len(x), 10):
        raise PrototypeFailure("Malformed reference trajectory or SLS margins for search domain")
    if (
        not np.isfinite(x).all()
        or not np.isfinite(u).all()
        or not np.isfinite(b).all()
        or np.any(b < 0)
    ):
        raise PrototypeFailure("Nonfinite reference or invalid SLS margins for search domain")
    lo, hi = region.arrays()
    padded_u = np.r_[u, u[-1]]
    physical_lower = np.maximum(X_LO, lo[:4])[None, :] + b[:, 4:8]
    physical_upper = np.minimum(X_HI, hi[:4])[None, :] - b[:, :4]
    trust_lower, trust_upper = x - STATE_TRUST, x + STATE_TRUST
    state_lower = np.maximum(physical_lower, trust_lower)
    state_upper = np.minimum(physical_upper, trust_upper)
    command_physical_lower = max(-U_LIMIT, lo[5]) + b[:, 9]
    command_physical_upper = min(U_LIMIT, hi[5]) - b[:, 8]
    command_lower = np.maximum(command_physical_lower, padded_u - COMMAND_TRUST)
    command_upper = np.minimum(command_physical_upper, padded_u + COMMAND_TRUST)
    bad_state = np.argwhere(state_lower > state_upper)
    if len(bad_state):
        k, j = map(int, bad_state[0])
        raise PrototypeFailure(
            f"Empty search intersection stage {k} {COORDINATES[j]}: "
            f"physical/calibration with lower/upper tube margins "
            f"[{physical_lower[k, j]}, {physical_upper[k, j]}] "
            f"(margins {b[k, j + 4]}, {b[k, j]}), "
            f"trust [{trust_lower[k, j]}, {trust_upper[k, j]}], "
            f"physical [{X_LO[j]}, {X_HI[j]}], calibration [{lo[j]}, {hi[j]}]"
        )
    bad_command = np.flatnonzero(command_lower > command_upper)
    if len(bad_command):
        k = int(bad_command[0])
        raise PrototypeFailure(
            f"Empty search intersection stage {k} command: "
            f"physical/calibration with lower/upper command margins "
            f"[{command_physical_lower[k]}, {command_physical_upper[k]}] "
            f"(margins {b[k, 9]}, {b[k, 8]}), "
            f"trust [{padded_u[k] - COMMAND_TRUST}, {padded_u[k] + COMMAND_TRUST}], "
            f"physical [{-U_LIMIT}, {U_LIMIT}], calibration [{lo[5]}, {hi[5]}]"
        )
    return dict(
        state_lower=state_lower,
        state_upper=state_upper,
        command_lower=command_lower[:, None],
        command_upper=command_upper[:, None],
    )


def _planning_support(belief: Belief, physical, commands, region: Region, margins=None):
    n = len(commands)
    lo, hi = region.arrays()
    if belief.mass - 0.001 < lo[4] or belief.mass + 0.001 > hi[4]:
        raise PrototypeFailure("Mass-sensitivity rebuilds lie outside declared empirical support")
    if belief.mass - belief.radius() < lo[4] or belief.mass + belief.radius() > hi[4]:
        raise PrototypeFailure("Current represented mass interval lies outside empirical support")
    if not np.all(np.asarray(belief.physical) >= lo[:4]) or not np.all(
        np.asarray(belief.physical) <= hi[:4]
    ):
        raise PrototypeFailure("Current measured physical state lies outside empirical support")
    center = np.column_stack(
        (physical, np.full(n + 1, belief.mass), np.r_[commands[:, 0], commands[-1, 0]])
    )
    radius = np.tile(np.r_[np.zeros(4), belief.radius(), 0.0], (n + 1, 1))
    _support(region, center, radius, "IPOPT reference trajectory")
    detail = _reference_support_details(belief, physical, commands, region, margins)
    if detail["first_violation"] is not None:
        raise PrototypeFailure(
            f"IPOPT reference trajectory violates reserved tube bounds: {detail['first_violation']}"
        )


def _initial_tube_margins(previous_plan, horizon):
    """Shift accepted widths; measured stage zero has no carried state/command tube."""
    b = np.zeros((horizon + 1, 10))
    if previous_plan is None:
        return b
    old = np.asarray(previous_plan["backoffs"], float)
    if old.shape != b.shape or not np.isfinite(old).all() or np.any(old < 0):
        raise PrototypeFailure("Previous accepted SLS backoffs are malformed")
    b[1:] = np.concatenate((old[2:], old[-1:]), axis=0)
    return b


def _merge_tube_margins(current, returned):
    """Conservatively retain required widths at each planning stage."""
    old, new = np.asarray(current, float), np.asarray(returned, float)
    if old.shape != new.shape or not np.isfinite(new).all() or np.any(new < 0):
        raise PrototypeFailure("Returned SLS tube margins are malformed")
    merged = np.maximum(old, new)
    merged[0] = 0.0  # the newly measured initial state has zero carried deviation
    return merged


def _outer_progress(
    change, completed, original_ok, stable, state, maximum, stagnation_window, relative_improvement
):
    """Update diagnostic progress; full acceptance takes precedence over stops.

    The first observation starts the no-meaningful-improvement window. The
    historical minimum and last meaningful-improvement reference are separate.
    """
    if not np.isfinite(change) or change < 0:
        raise PrototypeFailure("Invalid normalized allowance schedule change")
    updated = dict(state)
    if updated["best_change"] is None or change < updated["best_change"]:
        updated["best_change"] = float(change)
        updated["best_iteration"] = completed
    reference = updated["meaningful_reference"]
    if reference is None:
        updated["meaningful_reference"] = float(change)
        updated["meaningful_reference_iteration"] = completed
        updated["stagnation_count"] = 1
    elif change < reference and change <= reference * (1 - relative_improvement):
        updated["meaningful_reference"] = float(change)
        updated["meaningful_reference_iteration"] = completed
        updated["stagnation_count"] = 0
    else:
        updated["stagnation_count"] += 1
    if original_ok and stable:
        reason = "accepted"
    elif completed >= maximum:
        reason = "outer_iteration_limit"
    elif updated["stagnation_count"] >= stagnation_window:
        reason = "allowance_schedule_stagnation"
    else:
        reason = "continue"
    updated["termination_reason"] = reason
    return updated


def _planner(belief: Belief, cfg: Config, models: CenterModels, episode_trace, region: Region):
    """IPOPT with stage-indexed errors and original unrestricted posterior gates."""
    n = cfg.horizon
    initial = jnp.r_[
        jnp.asarray(belief.physical), belief.previous_command, jnp.asarray(belief.generators), 0.0
    ]

    def advance(x, u, p, reduction=planner_posterior):
        k = jnp.clip(jnp.rint(x[7]).astype(jnp.int32), 0, n - 1)
        E = models.sensitivity(x[:4], u)
        G, _, _, _ = reduction(E, x[5:7][None, :], p["errors"][k])
        return jnp.r_[models.nominal(x[:4], u), u, G[0], x[7] + 1]

    def stage(x, u, p, reduction=planner_posterior):
        physical = jnp.sum(physical_terms(x, u, x[4])) / n
        if episode_trace is None:
            return physical
        next_state = advance(x, u, p, reduction)
        information = (jnp.sum(x[5:7] ** 2) - jnp.sum(next_state[5:7] ** 2)) / episode_trace
        return physical - cfg.information_weight * information

    def inequalities(x, u, xn, p):
        k = jnp.clip(jnp.rint(x[7]).astype(jnp.int32), 0, n)
        physical = x[:4]
        dx, du = physical - p["states"][k], u - p["commands"][k]
        return jnp.r_[
            p["effective_state_upper"][k] - physical,
            physical - p["effective_state_lower"][k],
            p["effective_command_upper"][k] - u,
            u - p["effective_command_lower"][k],
            jnp.asarray(STATE_TRUST) - dx,
            jnp.asarray(STATE_TRUST) + dx,
            COMMAND_TRUST - du,
            COMMAND_TRUST + du,
            physical[1] - physical[0] - 0.02,
            jax.lax.cond(
                jnp.rint(x[7]).astype(int) == p["push_local"],
                lambda _: nominal(x, u, xn, models) - p["push_width"],
                lambda _: jnp.ones(3),
                None,
            ),
        ]

    def terminal_inequalities(x, p):
        v = inequalities(x, p["commands"][-1], x, p)
        return jnp.r_[v[:8], v[10:18], x[1] - x[0] - 0.02]

    support_lo, support_hi = region.arrays()
    global_state_lo, global_state_hi = (
        np.maximum(X_LO, support_lo[:4]),
        np.minimum(X_HI, support_hi[:4]),
    )
    global_command_lo, global_command_hi = max(-U_LIMIT, support_lo[5]), min(U_LIMIT, support_hi[5])
    if np.any(global_state_lo > global_state_hi) or global_command_lo > global_command_hi:
        raise PrototypeFailure("Physical limits and empirical support have empty global intersection")
    planner = trajopt.IPOptTrajOpt(
        n,
        8,
        1,
        stage_cost=stage,
        terminal_cost=lambda x, p: jnp.asarray(0.0),
        initial_equality_constraint=lambda x, p: x - initial,
        local_equality_constraint=lambda x, u, xn, p: xn - advance(x, u, p),
        local_inequality_constraint=inequalities,
        terminal_inequality_constraint=terminal_inequalities,
        x_bounds=(
            np.r_[global_state_lo, -1.5, -1.0, -1.0, 0.0],
            np.r_[global_state_hi, 1.5, 1.0, 1.0, float(n)],
        ),
        u_bounds=(np.array([global_command_lo]), np.array([global_command_hi])),
        gauss_newton=False,
        params_trace=dict(
            push_local=jnp.asarray(-1),
            push_width=jnp.zeros(3),
            errors=jnp.ones((n, 4)),
            margins=jnp.zeros((n + 1, 10)),
            states=jnp.zeros((n + 1, 4)),
            commands=jnp.zeros((n + 1, 1)),
            effective_state_lower=jnp.zeros((n + 1, 4)),
            effective_state_upper=jnp.zeros((n + 1, 4)),
            effective_command_lower=jnp.zeros((n + 1, 1)),
            effective_command_upper=jnp.zeros((n + 1, 1)),
        ),
    )
    return (
        planner,
        lambda x, u, p: advance(x, u, p, posterior),
        lambda x, u, p: stage(x, u, p, posterior),
        inequalities,
        terminal_inequalities,
        np.asarray(initial),
    )


def _validate_nominal(
    states,
    commands,
    p,
    belief,
    cfg,
    models,
    episode_trace,
    advance,
    stage,
    inequalities,
    terminal_inequalities,
    status,
    region: Region,
):
    n = cfg.horizon
    x, u = np.asarray(states), np.asarray(commands)
    if (
        x.shape != (n + 1, 8)
        or u.shape != (n, 1)
        or not np.isfinite(x).all()
        or not np.isfinite(u).all()
    ):
        raise PrototypeFailure("IPOPT returned invalid state/command arrays")
    defects = np.asarray(
        [np.asarray(advance(jnp.asarray(x[k]), jnp.asarray(u[k]), p)) - x[k + 1] for k in range(n)]
    )
    inequalities_values = np.asarray(
        [
            np.asarray(inequalities(jnp.asarray(x[k]), jnp.asarray(u[k]), jnp.asarray(x[k + 1]), p))
            for k in range(n)
        ]
    )
    terminal_values = np.asarray(terminal_inequalities(jnp.asarray(x[-1]), p))
    initial = np.r_[belief.physical, belief.previous_command, belief.generators, 0.0]
    support_lo, support_hi = region.arrays()
    lower = np.r_[np.maximum(X_LO, support_lo[:4]), -1.5, -1.0, -1.0, 0.0]
    upper = np.r_[np.minimum(X_HI, support_hi[:4]), 1.5, 1.0, 1.0, float(n)]
    bound_excess = max(
        0.0,
        float(np.max(lower - x)),
        float(np.max(x - upper)),
        float(np.max(max(-U_LIMIT, support_lo[5]) - u)),
        float(np.max(u - min(U_LIMIT, support_hi[5]))),
    )
    post = _sequential_posterior(belief, x[:, :4], u, np.asarray(p["errors"]), models, episode_trace)
    propagated_gap = float(np.max(abs(x[:, 5:7] - post["history"])))
    optimized_score = (
        (belief.trace() - float(np.sum(x[-1, 5:7] ** 2))) / episode_trace
        if episode_trace is not None
        else 0.0
    )
    terms = np.asarray([np.asarray(physical_terms(x[k], u[k], x[k, 4])) for k in range(n)])
    stage_costs = np.asarray([float(stage(jnp.asarray(x[k]), jnp.asarray(u[k]), p)) for k in range(n)])
    summary = dict(
        status=int(status),
        accepted=False,
        initial_defect=float(np.max(abs(x[0] - initial))),
        physical_defect=float(np.max(abs(defects[:, :4]))),
        generator_defect=float(np.max(abs(defects[:, 5:7]))),
        other_defect=float(np.max(abs(defects[:, [4, 7]]))),
        worst_stage_coordinate=list(map(int, np.unravel_index(np.argmax(abs(defects)), defects.shape))),
        minimum_stage_inequality=float(inequalities_values.min()),
        minimum_terminal_inequality=float(terminal_values.min()),
        variable_bound_excess=bound_excess,
        propagated_generator_gap=propagated_gap,
        physical_cost=float(np.sum(terms) / n),
        cost_terms=np.sum(terms, axis=0) / n,
        objective=float(stage_costs.sum()),
        optimized_information=optimized_score,
        independently_propagated_information=post["score"],
        information_score_gap=abs(optimized_score - post["score"]),
    )
    tol = cfg.nominal_tolerance
    summary["accepted"] = bool(
        status in (0, 1)
        and max(
            summary[k]
            for k in (
                "initial_defect",
                "physical_defect",
                "generator_defect",
                "other_defect",
                "variable_bound_excess",
                "propagated_generator_gap",
            )
        )
        <= tol
        and summary["minimum_stage_inequality"] >= -tol
        and summary["minimum_terminal_inequality"] >= -tol
        and summary["information_score_gap"] <= 0.01
    )
    arrays = dict(
        defects=defects,
        inequalities=inequalities_values,
        terminal_inequalities=terminal_values,
        physical_terms=terms,
        stage_costs=stage_costs,
        independent_generators=post["history"],
    )
    g = x[:-1, 5:7]
    g_next = x[1:, 5:7] + defects[:, 5:7]
    information = float(np.sum(g**2 - g_next**2) / episode_trace) if episode_trace else 0.0
    np.testing.assert_allclose(
        summary["objective"],
        full_objective(summary["physical_cost"], cfg.information_weight, information),
        atol=2e-12,
        rtol=1e-12,
    )
    summary["stage_information"] = information
    slot = int(p["push_local"])
    if slot >= 0:
        vn = models.nominal(x[slot, :4], u[slot])
        f = (x[slot, 2] / 3 + 2 * u[slot, 0] / 3 - vn[2]) * 0.3 / 0.02
        raw = np.asarray(margins(clearance(x[slot]), f, x[slot + 1, 1] - x[slot, 1]))
        tightened = raw - np.asarray(p["push_width"])
        np.testing.assert_allclose(tightened, inequalities_values[slot, -3:], rtol=1e-9, atol=1e-10)
        summary["accepted"] = bool(summary["accepted"] and np.all(tightened >= -tol))
    return summary, arrays, post


def propose(planner, final, previous, decision, measurement, tolerance):
    """Choose only the next trial schedule; current-plan acceptance is external."""
    closed = (
        decision["original_acceptance"]
        and not decision["planner_accepted_stages"]
        and not decision["final_accepted_stages"]
    )
    current = (decision["outer"], closed, np.array(final, copy=True))
    relative = None
    if closed and previous is not None:
        index, previously_closed, previous_final = previous
        if previously_closed and index + 1 == decision["outer"]:
            scale = np.maximum(np.maximum(abs(final), abs(previous_final)), measurement)
            relative = float(np.max(abs(final - previous_final) / scale))
    direct = relative is not None and relative <= tolerance
    schedule = final.copy() if direct else 0.3 * planner + 0.7 * final
    return (
        schedule,
        current,
        dict(
            direct=direct,
            all_gates_closed_and_original_checks=bool(closed),
            consecutive_SLS_relative_change=relative,
            tolerance=tolerance,
        ),
    )


def solve_plan(
    belief: Belief,
    previous_plan: dict | None,
    cfg: Config,
    mismatch: dict,
    episode_trace: float | None,
    out: Path,
    execution_step: int,
    *,
    slot=None,
    rank_only=False,
    fixed_source=None,
    ranked=None,
):
    """Fresh IPOPT planning and bounded stage-specific allowance exchange.

    Returns only an accepted candidate. Previous plans supply a shifted command
    guess, never old generator states, old feedback histories, or a trajectory.
    """
    planning_start = time.perf_counter()
    _belief_check(belief)
    out.mkdir(parents=True, exist_ok=True)
    models = CenterModels(belief.mass)  # host models rebuilt for this belief center
    width = np.zeros(3)
    retained = None
    if fixed_source is not None:
        retained = np.load(fixed_source / "sls/accepted.npz")
        width = np.array(read(fixed_source / "push_tube.json").get("carried_width", width))
    try:
        commands, seed_source = _commands_guess(cfg, previous_plan, mismatch["region"])
    except Exception as exc:
        setattr(exc, "operation", "initial command-seed validation")
        raise
    if retained is not None:
        commands = retained["U"]
        seed_source = dict(selection="retained_exact", source=fixed_source.name)
    _json(out / "command_seed.json", seed_source)
    try:
        physical = _physical_rollout(belief, commands, models)
    except Exception as exc:
        setattr(exc, "operation", "initial smooth physical rollout")
        raise
    margins = _initial_tube_margins(previous_plan, cfg.horizon)
    if retained is not None:
        margins = _merge_tube_margins(
            np.load(fixed_source / "input.npz")["tube_margins"], retained["backoffs"]
        )
    np.savez_compressed(out / "initial_tube_margins.npz", margins=margins)
    try:
        _planning_support(belief, physical, commands, mismatch["region"], margins)
    except Exception as exc:
        if previous_plan is None or not (
            str(exc).startswith("IPOPT reference trajectory outside empirical support")
            or str(exc).startswith("IPOPT reference trajectory violates reserved tube bounds")
        ):
            setattr(exc, "operation", "initial reference support")
            raise
        try:
            commands, physical = _repair_command_tail(
                belief,
                commands,
                physical,
                models,
                mismatch["region"],
                out / "warm_start_tail_repair",
                margins,
            )
        except Exception as repair_exc:
            setattr(repair_exc, "operation", "warm-start tail repair")
            raise
        _json(out / "command_seed.json", dict(seed_source, repair="warm_start_tail_repair/repair.json"))
    X_seed = jnp.c_[physical, jnp.full((cfg.horizon + 1,), belief.mass)]
    zero_backoffs = np.zeros((cfg.horizon + 1, 10))
    try:
        minimum_errors, _ = (
            (retained["allowance"], {})
            if retained is not None
            else required_allowances(
                X_seed, jnp.asarray(commands), zero_backoffs, belief.radius(), models, mismatch
            )
        )
    except Exception as exc:
        setattr(exc, "operation", "initial allowance support or rewrite")
        raise
    errors = minimum_errors[: cfg.horizon, :4]
    if previous_plan is not None:
        old = np.asarray(previous_plan["final_errors"])
        if old.shape != (cfg.horizon, 4):
            raise PrototypeFailure("Previous final allowance has wrong shape")
        errors = np.maximum(errors, np.concatenate((old[1:], old[-1:])))
    if not np.isfinite(errors).all() or np.any(errors < MEASUREMENT_ERROR):
        raise PrototypeFailure("Initial planner allowance invalid")
    try:
        planner, advance, stage, inequalities, terminal_ineq, _ = _planner(
            belief, cfg, models, episode_trace, mismatch["region"]
        )
    except Exception as exc:
        setattr(exc, "operation", "IPOPT planner construction")
        raise
    history = []
    previous_exchange = None
    prior_schedules = []
    completed = 0
    progress_state = dict(
        best_change=None,
        best_iteration=None,
        meaningful_reference=None,
        meaningful_reference_iteration=None,
        stagnation_count=0,
        termination_reason="not_started",
    )
    while True:
        outer = completed  # folders remain zero-indexed; completed is one-based below
        iteration_start = time.perf_counter()
        folder = out / f"outer_{outer:02d}"
        folder.mkdir(exist_ok=True)
        operation = "search-domain preparation"
        try:
            if (
                _reference_support_details(belief, physical, commands, mismatch["region"], margins)[
                    "first_violation"
                ]
                is not None
            ):
                operation = "tube-aware reference repair"
                commands, physical = _repair_command_tail(
                    belief,
                    commands,
                    physical,
                    models,
                    mismatch["region"],
                    folder / "tube_margin_reference_repair",
                    margins,
                )
                operation = "search-domain preparation"
            np.savez_compressed(
                folder / "input.npz",
                planner_errors=errors,
                source_physical=physical,
                source_commands=commands,
                tube_margins=margins,
                mass_center=belief.mass,
                mass_generators=belief.generators,
            )
            domains = _effective_domains(physical, commands, margins, mismatch["region"])
            np.savez_compressed(
                folder / "search_domain.npz",
                **domains,
                reference_states=physical,
                reference_commands=commands,
                sls_margins=margins,
            )
            _json(
                folder / "search_domain.json",
                dict(
                    state_min_width=float(np.min(domains["state_upper"] - domains["state_lower"])),
                    command_min_width=float(
                        np.min(domains["command_upper"] - domains["command_lower"])
                    ),
                    empirical_support=asdict(mismatch["region"]),
                    note="Physical/calibrated limits reserve asymmetric SLS widths once, then intersect local trust",
                ),
            )
            operation = "warm-start rebuild"
            warm, warm_post = _warm_states(belief, physical, commands, errors, models, episode_trace)
            p = dict(
                errors=jnp.asarray(errors),
                margins=jnp.asarray(margins),
                states=jnp.asarray(physical),
                commands=jnp.asarray(np.r_[commands, commands[-1:]]),
                effective_state_lower=jnp.asarray(domains["state_lower"]),
                effective_state_upper=jnp.asarray(domains["state_upper"]),
                effective_command_lower=jnp.asarray(domains["command_lower"]),
                effective_command_upper=jnp.asarray(domains["command_upper"]),
            )
            p.update(
                push_local=jnp.asarray(-1 if slot is None else slot), push_width=jnp.asarray(width)
            )
            warm_check, warm_arrays, _ = _validate_nominal(
                warm,
                commands,
                dict(p, push_local=-1),
                belief,
                cfg,
                models,
                episode_trace,
                advance,
                stage,
                inequalities,
                terminal_ineq,
                0,
                mismatch["region"],
            )
            _json(folder / "warm_validation.json", warm_check)
            np.savez_compressed(folder / "warm.npz", states=warm, commands=commands, **warm_arrays)
            if not warm_check["accepted"]:
                raise PrototypeFailure("Rebuilt warm start failed independent validation")
            operation = "IPOPT solve"
            tic = time.perf_counter()
            if ranked is not None and outer == 0:
                for name in ("input", "search_domain", "warm"):
                    with (
                        np.load(ranked / (name + ".npz")) as saved,
                        np.load(folder / (name + ".npz")) as actual,
                    ):
                        for field in saved.files:
                            np.testing.assert_array_equal(saved[field], actual[field])
                with np.load(ranked / "ipopt_candidate.npz") as saved:
                    xx, uu = saved["states"], saved["commands"]
                info = read(ranked / "ipopt_validation.json")
                assert info["accepted"]
            elif retained is not None:
                xx, uu, info = fixed_ipopt(planner, p, warm, commands, retained["U"], cfg)
            else:
                xx, uu, info = planner.solve(
                    p, warm, commands, max_iter=cfg.ipopt_cap, tol=cfg.ipopt_tolerance, print_level=0
                )
            elapsed = time.perf_counter() - tic
            operation = "independent IPOPT validation"
            xx, uu = np.asarray(xx), np.asarray(uu)
            nominal, arrays, planner_post = _validate_nominal(
                xx,
                uu,
                p,
                belief,
                cfg,
                models,
                episode_trace,
                advance,
                stage,
                inequalities,
                terminal_ineq,
                int(info["status"]),
                mismatch["region"],
            )
            support_lo, support_hi = mismatch["region"].arrays()
            nominal_support_margin = min(
                float(np.min(xx[:, :4] - support_lo[:4])),
                float(np.min(support_hi[:4] - xx[:, :4])),
                float(np.min(uu[:, 0] - support_lo[5])),
                float(np.min(support_hi[5] - uu[:, 0])),
            )
            nominal.update(
                message=str(info.get("status_msg")),
                solver_time=info.get("total_time"),
                wall_time=elapsed,
                reported_iterations=info.get("iter_count"),
                maximum_nominal_state_change=float(np.max(abs(xx[:, :4] - physical))),
                maximum_command_change=float(np.max(abs(uu - commands))),
                nominal_empirical_support_margin=nominal_support_margin,
            )
            _json(folder / "ipopt_validation.json", nominal)
            np.savez_compressed(folder / "ipopt_candidate.npz", states=xx, commands=uu, **arrays)
            if not nominal["accepted"]:
                decision = dict(
                    outer=outer,
                    accepted=False,
                    first_failure="IPOPT termination or independent nominal validation",
                    ipopt_status=nominal["status"],
                    worst_stage_coordinate=nominal["worst_stage_coordinate"],
                )
                _json(folder / "decision.json", decision)
                history.append(decision)
                _json(out / "outer_history.json", history)
                raise PrototypeFailure("IPOPT candidate unaccepted; SLS and execution were not run")
            if rank_only:
                return dict(
                    physical_cost=nominal["physical_cost"],
                    objective=nominal["objective"],
                    information=nominal["stage_information"],
                )
            operation = "fixed-plan SLS"
            X = jnp.c_[xx[:, :4], jnp.full((cfg.horizon + 1,), belief.mass)]
            U = jnp.asarray(uu)
            try:
                result, required, parts, sls = sls_hook(X, U, belief, cfg, models, mismatch, folder)
            except IncompleteSLSSupport as incomplete:
                updated_margins = _merge_tube_margins(margins, incomplete.backoffs)
                growth = float(np.max(updated_margins - margins))
                completed += 1
                reason = (
                    "outer_iteration_limit"
                    if completed >= cfg.outer_cap
                    else "unsupported_sls_tube_no_margin_progress"
                    if growth <= 0
                    else "replan_with_tighter_tube_margins"
                )
                decision = dict(
                    outer=outer,
                    completed_outer_iterations=completed,
                    accepted=False,
                    original_acceptance=False,
                    additional_schedule_stability=None,
                    status="incomplete_sls_support",
                    termination_reason=reason,
                    first_failure="SLS box outside empirical support before remainder evaluation",
                    violation=incomplete.violation,
                    maximum_margin_growth=growth,
                    current_tube_margin_maximum=np.max(margins, axis=0),
                    updated_tube_margin_maximum=np.max(updated_margins, axis=0),
                    elapsed_planning_seconds=time.perf_counter() - planning_start,
                )
                np.savez_compressed(
                    folder / "updated_tube_margins.npz",
                    previous=margins,
                    returned=incomplete.backoffs,
                    updated=updated_margins,
                )
                _json(folder / "decision.json", decision)
                history.append(decision)
                _json(out / "outer_history.json", history)
                _json(out / "outer_progress.json", decision)
                print(
                    f"exec_step={execution_step} outer_completed={completed} "
                    f"SLS box unsupported at stage {incomplete.violation['stage']} "
                    f"{incomplete.violation['coordinate']}; margin_growth={growth:.6g}; "
                    f"status={reason}",
                    flush=True,
                )
                if completed == cfg.outer_notice and reason == "replan_with_tighter_tube_margins":
                    print(
                        f"exec_step={execution_step}: {completed} outer attempts completed; "
                        f"the acceptance target remains unmet. Continuing toward the "
                        f"{cfg.outer_cap}-iteration backup limit.",
                        flush=True,
                    )
                if reason != "replan_with_tighter_tube_margins":
                    operation = reason
                    raise PrototypeFailure(f"{reason}: {incomplete.violation}") from incomplete
                margins = updated_margins
                physical, commands = xx[:, :4], uu
                continue
            final_tube_support_margin = float(
                np.min(
                    _reference_support_details(
                        belief, xx[:, :4], uu, mismatch["region"], result["backoffs"]
                    )["minimum_margins"]
                )
            )
            final_errors = required[: cfg.horizon, :4]
            operation = "final-allowance posterior"
            final_post = _sequential_posterior(
                belief, xx[:, :4], uu, final_errors, models, episode_trace
            )
            incoming = np.asarray(result["parameter_generators"][:, 0, :])
            incoming_gap = float(np.max(abs(abs(incoming) - final_post["history"][:-1])))
            last_G, _, _, _ = posterior(
                jnp.asarray(final_post["sensitivity"][-1]),
                jnp.asarray(incoming[-1])[None, :],
                jnp.asarray(final_errors[-1]),
            )
            sls_information = (
                (belief.trace() - float(jnp.sum(last_G**2))) / episode_trace
                if episode_trace is not None
                else 0.0
            )
            physical_violation = _physical_planning_violation(xx, uu, result["backoffs"])
            normalized_change = float(
                np.max(
                    abs(final_errors - errors)
                    / np.maximum(np.maximum(abs(final_errors), abs(errors)), MEASUREMENT_ERROR[None, :])
                )
            )
            normalized_matrix = abs(final_errors - errors) / np.maximum(
                np.maximum(abs(final_errors), abs(errors)), MEASUREMENT_ERROR[None, :]
            )
            worst_stage, worst_coordinate = map(
                int, np.unravel_index(np.argmax(normalized_matrix), normalized_matrix.shape)
            )
            information_gap = abs(nominal["optimized_information"] - final_post["score"])
            cert = tube_test(xx, uu, result, belief, folder, slot)
            if slot is not None:
                raw = np.asarray(nominal_push(xx[slot], uu[slot], xx[slot + 1], models))
                cert.update(nominal_margins=raw, carried_width=width.copy())
                width = np.maximum(width, raw - np.asarray(cert["margins"]))
                cert["next_width"] = width
            _json(folder / "push_tube.json", cert)
            original_ok = bool(
                cert["passed"]
                and nominal["accepted"]
                and sls["fixed_plan_ok"]
                and sls["tube_settled"]
                and sls["admm_converged"]
                and sls["tube_change"] <= cfg.tube_tolerance
                and sls["response_change"] <= cfg.response_tolerance
                and sls["remainder_shortfall"] <= cfg.remainder_tolerance
                and sls["correction"] <= cfg.correction_tolerance
                and physical_violation <= cfg.nominal_tolerance
                and information_gap <= cfg.information_gap_tolerance
                and incoming_gap <= cfg.nominal_tolerance
                and abs(sls_information - final_post["score"]) <= cfg.nominal_tolerance
            )
            stable = normalized_change <= cfg.schedule_change_tolerance
            decision = dict(
                outer=outer,
                accepted=bool(original_ok and stable),
                push_pass=cert["passed"],
                original_acceptance=original_ok,
                additional_schedule_stability=stable,
                ipopt_status=nominal["status"],
                planned_information=nominal["optimized_information"],
                independent_planner_information=planner_post["score"],
                final_information=final_post["score"],
                sls_generator_information=sls_information,
                information_gap=information_gap,
                normalized_schedule_change=normalized_change,
                maximum_schedule_change_stage=worst_stage,
                maximum_schedule_change_coordinate=("qp", "qo", "vp", "vo")[worst_coordinate],
                planner_allowance_at_maximum=float(errors[worst_stage, worst_coordinate]),
                final_allowance_at_maximum=float(final_errors[worst_stage, worst_coordinate]),
                maximum_absolute_schedule_change=float(np.max(abs(final_errors - errors))),
                sls_generator_gap=incoming_gap,
                physical_planning_violation=physical_violation,
                physical_cost=nominal["physical_cost"],
                cost_terms=nominal["cost_terms"],
                maximum_nominal_state_change=nominal["maximum_nominal_state_change"],
                maximum_command_change=nominal["maximum_command_change"],
                nominal_empirical_support_margin=nominal_support_margin,
                final_tube_empirical_support_margin=final_tube_support_margin,
                solver_status=nominal["status"],
                planner_accepted_stages=np.flatnonzero(planner_post["gate"]).tolist(),
                final_accepted_stages=np.flatnonzero(final_post["gate"]).tolist(),
                changed_gate_stages=np.flatnonzero(planner_post["gate"] != final_post["gate"]).tolist(),
                sls=sls,
            )
            decision["status"] = (
                "accepted"
                if original_ok and stable
                else "information_consistency_unresolved"
                if information_gap > cfg.information_gap_tolerance
                else "schedule_stability_unresolved"
                if original_ok
                else "sls_or_other_original_acceptance_failed"
            )
            np.savez_compressed(
                folder / "posterior_histories.npz",
                planner_history=planner_post["history"],
                final_history=final_post["history"],
                planner_gain=planner_post["gain"],
                final_gain=final_post["gain"],
                planner_measurement_map=planner_post["measurement_map"],
                final_measurement_map=final_post["measurement_map"],
                planner_gate=planner_post["gate"],
                final_gate=final_post["gate"],
                planner_gate_margin=planner_post["gate_margin"],
                final_gate_margin=final_post["gate_margin"],
                planner_radius=planner_post["radius"],
                final_radius=final_post["radius"],
                planner_trace=planner_post["trace"],
                final_trace=final_post["trace"],
            )
            np.savez_compressed(
                folder / "final_allowances.npz",
                planner_errors=errors,
                final_errors=final_errors,
                **{f"part_{key}": val for key, val in parts.items()},
            )
            operation = "allowance exchange progress"
            completed += 1
            progress_state = _outer_progress(
                normalized_change,
                completed,
                original_ok,
                stable,
                progress_state,
                cfg.outer_cap,
                cfg.outer_stagnation_window,
                cfg.outer_relative_improvement,
            )
            next_errors, previous_exchange, exchange = propose(
                errors,
                final_errors,
                previous_exchange,
                decision,
                MEASUREMENT_ERROR,
                cfg.schedule_change_tolerance,
            )
            _json(folder / "exchange_proposal.json", exchange)
            cycle = any(np.max(abs(next_errors - old)) < 1e-12 for old in prior_schedules)
            reason = progress_state["termination_reason"]
            if not sls["fixed_plan_ok"] or physical_violation > cfg.nominal_tolerance:
                reason = "sls_failure_or_physical_margin"
            elif reason != "accepted" and cycle:
                reason = "allowance_schedule_cycle"
            progress_state["termination_reason"] = reason
            iteration_seconds = time.perf_counter() - iteration_start
            total_planning_seconds = time.perf_counter() - planning_start
            progress = dict(
                progress_state,
                execution_step=execution_step,
                completed_outer_iterations=completed,
                current_schedule_change=normalized_change,
                current_original_acceptance=original_ok,
                current_schedule_stability=stable,
                current_information_gap=information_gap,
                iteration_seconds=iteration_seconds,
                total_planning_seconds=total_planning_seconds,
                outer_cap=cfg.outer_cap,
                progress_notice=cfg.outer_notice,
                stagnation_window=cfg.outer_stagnation_window,
                meaningful_relative_improvement=cfg.outer_relative_improvement,
            )
            decision.update(progress)
            _json(folder / "decision.json", decision)
            history.append(decision)
            _json(out / "outer_history.json", history)
            _json(out / "outer_progress.json", progress)
            print(
                f"exec_step={execution_step} outer_completed={completed} "
                f"original_ok={original_ok} info_gap={information_gap:.6g} "
                f"schedule_change={normalized_change:.6g} "
                f"best={progress_state['best_change']:.6g} "
                f"iteration_s={iteration_seconds:.1f} total_planning_s={total_planning_seconds:.1f}",
                flush=True,
            )
            if completed == cfg.outer_notice and reason == "continue":
                print(
                    f"exec_step={execution_step}: {completed} outer iterations completed; "
                    f"the acceptance target remains unmet. Continuing toward the "
                    f"{cfg.outer_cap}-iteration backup limit.",
                    flush=True,
                )
            if reason == "sls_failure_or_physical_margin":
                operation = reason
                raise PrototypeFailure("Fixed-plan SLS or physical planning margin failed")
            if reason == "accepted":
                feedback = np.asarray(
                    compute_state_feedback_gains(
                        jnp.asarray(result["Phi_x"]), jnp.asarray(result["Phi_u"]), 5, 1
                    )
                )
                np.savez_compressed(
                    folder / "accepted_plan.npz",
                    states=xx,
                    commands=uu,
                    final_errors=final_errors,
                    backoffs=result["backoffs"],
                    feedback=feedback,
                    Phi_x=result["Phi_x"],
                    Phi_u=result["Phi_u"],
                    estimator_gain=result["estimator_gain"],
                    measurement_map=result["measurement_map"],
                    final_generators=final_post["history"],
                )
                return dict(
                    states=xx,
                    commands=uu,
                    final_errors=final_errors,
                    backoffs=result["backoffs"],
                    feedback=feedback,
                    estimator_gain=result["estimator_gain"],
                    measurement_map=result["measurement_map"],
                    final_history=final_post["history"],
                    final_posterior=final_post,
                    models=models,
                    outer=outer,
                    summary=decision,
                    folder=str(folder),
                )
            if reason != "continue":
                operation = reason
                raise PrototypeFailure(
                    f"{reason}: completed={completed}, "
                    f"final_change={normalized_change:.9g}, "
                    f"best_change={progress_state['best_change']:.9g} "
                    f"at iteration {progress_state['best_iteration']}, "
                    f"elapsed_s={total_planning_seconds:.1f}, original_ok={original_ok}. "
                    "This diagnostic stop does not prove convergence is impossible."
                )
            prior_schedules.append(errors.copy())
            errors, physical, commands = next_errors, xx[:, :4], uu
            updated_margins = _merge_tube_margins(margins, result["backoffs"])
            np.savez_compressed(
                folder / "updated_tube_margins.npz",
                previous=margins,
                returned=result["backoffs"],
                updated=updated_margins,
            )
            margins = updated_margins
            operation = "next outer search-domain preparation"
            _planning_support(belief, physical, commands, mismatch["region"])
        except KeyboardInterrupt as exc:
            (folder / "exception.txt").write_text(traceback.format_exc())
            _json(
                folder / "outer_failure.json",
                dict(
                    outer=outer,
                    completed_outer_iterations=completed,
                    operation="interrupted_by_user",
                    error="User interrupted the allowance exchange",
                ),
            )
            if not (folder / "decision.json").exists():
                _json(
                    folder / "decision.json",
                    dict(
                        outer=outer,
                        accepted=False,
                        termination_reason="interrupted_by_user",
                        first_failure=operation,
                    ),
                )
            _json(
                out / "outer_status.json",
                dict(
                    progress_state,
                    completed_outer_iterations=completed,
                    execution_step=execution_step,
                    total_planning_seconds=time.perf_counter() - planning_start,
                    termination_reason="interrupted_by_user",
                    interrupted_operation=operation,
                ),
            )
            setattr(exc, "operation", "interrupted_by_user")
            setattr(exc, "outer", outer)
            raise
        except Exception as exc:
            if "outside empirical support" in str(exc) and operation == "fixed-plan SLS":
                operation = "final SLS tube support"
            (folder / "exception.txt").write_text(traceback.format_exc())
            _json(
                folder / "outer_failure.json",
                dict(outer=outer, operation=operation, error=traceback.format_exc().splitlines()[-1]),
            )
            _json(
                out / "outer_status.json",
                dict(
                    progress_state,
                    completed_outer_iterations=completed,
                    execution_step=execution_step,
                    total_planning_seconds=time.perf_counter() - planning_start,
                    termination_reason=operation,
                    error=traceback.format_exc().splitlines()[-1],
                ),
            )
            if not (folder / "decision.json").exists():
                _json(
                    folder / "decision.json",
                    dict(
                        outer=outer,
                        accepted=False,
                        first_failure=operation,
                        error=traceback.format_exc().splitlines()[-1],
                    ),
                )
            setattr(exc, "operation", operation)
            setattr(exc, "outer", outer)
            raise
