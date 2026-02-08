from __future__ import annotations

from collections.abc import Callable

import flax.linen as nn
import jax
import jax.numpy as jnp

from flowmh.config import VectorFieldNetConfig


def _get_act(name: str) -> Callable[[jax.Array], jax.Array]:
    acts: dict[str, Callable[[jax.Array], jax.Array]] = {
        "relu": jax.nn.relu,
        "tanh": jax.nn.tanh,
        "elu": jax.nn.elu,
        "gelu": jax.nn.gelu,
        "swish": jax.nn.swish,
    }
    if name not in acts:
        raise ValueError(f"Unknown activation: {name}")
    return acts[name]


class VectorFieldNet(nn.Module):
    """Vector field network as in the paper (Eq. 18 style).

    v_theta(x, t, beta) = NN(x,t) + NN(t) * grad_x log pi_beta(x)
    """

    fourier_random: jax.Array
    grad_log_prob_beta: Callable[[jax.Array, jax.Array], jax.Array]
    cfg: VectorFieldNetConfig

    @nn.compact
    def __call__(self, x: jax.Array, t: jax.Array, beta: jax.Array) -> jax.Array:
        act = _get_act(self.cfg.nonlinearity)
        dim = x.shape[0]

        # Fourier features for time in [0,1]
        degt = 2.0 * jnp.pi * self.fourier_random * t
        ff = jnp.concatenate([jnp.cos(degt), jnp.sin(degt)], axis=0)

        # time tower
        signal_t = ff
        for h in self.cfg.hidden_t:
            signal_t = act(nn.Dense(h)(signal_t))

        # x tower
        signal_x = x
        for h in self.cfg.hidden_x:
            signal_x = act(nn.Dense(h)(signal_x))

        # time-dependent scalar-to-vector gate on the gradient term
        nn_t = nn.Dense(dim, kernel_init=nn.initializers.zeros_init())(signal_t)

        # joint tower
        joint = jnp.concatenate([signal_x, signal_t], axis=0)
        for h in self.cfg.hidden_xt:
            joint = act(nn.Dense(h)(joint))
        nn_xt = nn.Dense(dim, kernel_init=nn.initializers.zeros_init())(joint)

        grad = self.grad_log_prob_beta(x, beta)
        if self.cfg.grad_clip is not None:
            grad = jnp.clip(grad, -self.cfg.grad_clip, self.cfg.grad_clip)

        return nn_xt + nn_t * grad
