"""Observable-subspace gain, posterior gates and scalar generator reduction."""

import jax.numpy as jnp
import numpy as np
from gpu_sls.gpu_sls import (
    adaptive_posterior_factors,
    girard_reduction_opt,
    observable_subspace_factorizer,
)


def posterior(E, G, errors):
    F = jnp.diag(jnp.asarray(errors))
    P, Pi, W = observable_subspace_factorizer(E, F, jnp.eye(4))
    _, L, pre, _ = adaptive_posterior_factors(G, Pi, W)
    return jnp.abs(girard_reduction_opt(pre, 2)), L, P, pre


def planner_posterior(E, G, errors):
    # Compute both gates and gain from precisely the original implementation.
    _, L, P, pre = posterior(E, G, errors)
    # For feasible G >= 0, (1-L Pi) G is nonnegative. Scalar Pi is
    # either zero or one (up to roundoff), with regularized L Pi < 1.
    # Only the new disturbance columns require absolute values.
    magnitudes = jnp.concatenate((pre[0, :2], jnp.abs(pre[0, 2:])))
    # Reverse stable tie order, as in upstream descending argsort.
    idx = magnitudes.size - 1 - jnp.argmax(magnitudes[::-1])
    tail = jnp.sum(jnp.where(jnp.arange(magnitudes.size) == idx, 0.0, magnitudes))
    return jnp.array([[magnitudes[idx], tail]]), L, P, pre


def gate_diagnostics(E, G, errors):
    P, Pi, W = observable_subspace_factorizer(jnp.asarray(E), jnp.diag(jnp.asarray(errors)), jnp.eye(4))
    G = jnp.asarray(G).reshape(1, 2)
    gg = G @ G.T
    L = gg @ Pi.T @ jnp.linalg.inv(Pi @ gg @ Pi.T + W @ W.T + 1e-7 * jnp.eye(1))
    prior = float(abs(G).sum())
    margin1 = prior - float(abs(G - L @ Pi @ G).sum())
    L = jnp.where(margin1 > 0, L, 0.0)
    pre = jnp.hstack((G - L @ Pi @ G, L @ W))
    margin2 = prior - float(abs(pre).sum())
    return dict(
        contraction_margin=margin1,
        contraction_gate=margin1 > 0,
        posterior_margin=margin2,
        posterior_gate=margin2 > 0,
        proposed_radius=float(abs(pre).sum()),
        mapped_allowance=float(np.sum(abs(np.asarray(P)) * np.asarray(errors))),
    )


def estimate(E, G, errors, pred, obs, mass):
    new, L, P, pre = posterior(jnp.asarray(E), jnp.asarray(G).reshape(1, 2), jnp.asarray(errors))
    center = jnp.array([mass]) + L @ (P @ (jnp.asarray(obs) - jnp.asarray(pred)))
    return (
        float(center[0]),
        np.asarray(new[0]),
        np.asarray(L),
        np.asarray(P),
        gate_diagnostics(E, G, errors),
    )
