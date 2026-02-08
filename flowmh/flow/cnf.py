from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.experimental.ode import odeint

from flowmh.config import CNFConfig, TraceEstimator
from flowmh.flow.vector_field_net import VectorFieldNet


def _divergence_estimate(
    *,
    vf: Callable[[jax.Array, jax.Array], jax.Array],  # (x: [d], t: scalar) -> [d]
    x: jax.Array,
    t: jax.Array,
    key: jax.Array,
    trace_estimator: TraceEstimator,
    hutchinson_samples: int,
) -> jax.Array:
    dim = x.shape[0]
    if trace_estimator == "exact":
        jac = jax.jacfwd(vf)(x, t)  # [d, d]
        return jnp.trace(jac)

    # Hutchinson trace estimator: tr(J) ≈ 1/M sum e^T J e with e ~ N(0,I)
    keys = jax.random.split(key, hutchinson_samples)

    def one(k: jax.Array) -> jax.Array:
        e = jax.random.normal(k, shape=(dim,))
        _, jvp = jax.jvp(lambda x_: vf(x_, t), (x,), (e,))
        return jnp.dot(e, jvp)

    return jax.vmap(one)(keys).mean()


def cnf_forward_and_logdet(
    *,
    model: VectorFieldNet,
    params: Any,
    u0: jax.Array,
    beta: jax.Array,
    key: jax.Array,
    cfg: CNFConfig,
) -> tuple[jax.Array, jax.Array]:
    """Forward CNF transform x = phi_1(u0) and log|det J_phi(u0)|.

    For the flow ODE dx/dt = v(x,t), the Jacobian log-det obeys:
      d/dt log|det J_phi_t(u0)| = div_x v(x(t), t).
    """
    ts = jnp.linspace(0.0, 1.0, cfg.num_time_steps)

    def vf(x: jax.Array, t: jax.Array) -> jax.Array:
        out = model.apply(params, x, t, beta)
        return cast(jax.Array, out)

    def aug(state: tuple[jax.Array, jax.Array], t: jax.Array) -> tuple[jax.Array, jax.Array]:
        x, _ldj = state
        v = vf(x, t)
        div = _divergence_estimate(
            vf=vf,
            x=x,
            t=t,
            key=key,
            trace_estimator=cfg.trace_estimator,
            hutchinson_samples=cfg.hutchinson_samples,
        )
        return v, div

    xs, ldjs = odeint(
        aug,
        (u0, jnp.zeros((), dtype=u0.dtype)),
        ts,
        rtol=cfg.rtol,
        atol=cfg.atol,
        mxstep=cfg.mxstep,
    )
    return xs[-1], ldjs[-1]


def cnf_inverse_and_logdet(
    *,
    model: VectorFieldNet,
    params: Any,
    x1: jax.Array,
    beta: jax.Array,
    key: jax.Array,
    cfg: CNFConfig,
) -> tuple[jax.Array, jax.Array]:
    """Inverse CNF transform u = phi_1^{-1}(x1) and log|det J_phi^{-1}(x1)|.

    We integrate a backward-time ODE in forward time using the change of variables t' = 1 - t:
      du/dt = -v(u, 1-t)
      d/dt log|det J_phi^{-1}| = -div_x v(u, 1-t)
    """
    ts = jnp.linspace(0.0, 1.0, cfg.num_time_steps)

    def vf(x: jax.Array, t: jax.Array) -> jax.Array:
        out = model.apply(params, x, t, beta)
        return cast(jax.Array, out)

    def aug(state: tuple[jax.Array, jax.Array], t: jax.Array) -> tuple[jax.Array, jax.Array]:
        x, _ldj = state
        # Integrate backward by transforming time: dx/dt = -v(x, 1-t)
        t_ = 1.0 - t
        v = -vf(x, t_)
        div = _divergence_estimate(
            vf=vf,
            x=x,
            t=t_,
            key=key,
            trace_estimator=cfg.trace_estimator,
            hutchinson_samples=cfg.hutchinson_samples,
        )
        return v, -div

    us, ldjs = odeint(
        aug,
        (x1, jnp.zeros((), dtype=x1.dtype)),
        ts,
        rtol=cfg.rtol,
        atol=cfg.atol,
        mxstep=cfg.mxstep,
    )
    return us[-1], ldjs[-1]
