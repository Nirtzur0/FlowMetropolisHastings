from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from flowmh import MALAConfig, RunConfig, run_mala
from flowmh.targets.transformed import TransformedTarget
from flowmh.transforms.stick_breaking import StickBreakingTransform

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def test_simplex_target__mala_run__produces_valid_simplex_samples() -> None:
    # Arrange
    alpha = jnp.array([2.0, 3.0, 4.0], dtype=jnp.float32)
    tr = StickBreakingTransform(n_categories=3)

    def log_prob_x(x: jax.Array) -> jax.Array:
        if x.shape != (3,):
            raise ValueError(f"Expected shape (3,), got {x.shape}")
        return jnp.sum((alpha - 1.0) * jnp.log(x))

    tgt = TransformedTarget(transform=tr, log_prob_x=log_prob_x)

    def log_prob_batch(batch: jax.Array) -> jax.Array:
        return jax.vmap(tgt.log_prob_u)(batch)

    cfg = RunConfig(n_steps=40, n_chains=16, mala=MALAConfig(step_size=0.15))
    init = jnp.zeros((cfg.n_chains, 2), dtype=jnp.float32)

    # Act
    out = run_mala(
        key=jax.random.PRNGKey(0),
        init_positions=init,
        log_prob_fn=log_prob_batch,
        cfg=cfg,
    )

    flat = out.samples.reshape((-1, 2))
    simplex_samples = jax.vmap(tr.forward)(flat)
    simplex_sums = jnp.sum(simplex_samples, axis=-1)
    simplex_mean = jnp.mean(simplex_samples, axis=0)
    target_mean = alpha / jnp.sum(alpha)

    # Assert
    assert out.samples.shape == (cfg.n_steps, cfg.n_chains, 2)
    assert bool(jnp.isfinite(out.samples).all())
    assert bool(jnp.isfinite(out.acceptance_rate))
    assert float(out.acceptance_rate) > 0.0
    assert float(out.acceptance_rate) < 1.0

    assert bool(jnp.all(simplex_samples > 0.0))
    assert bool(jnp.allclose(simplex_sums, 1.0, atol=1e-6, rtol=1e-6))
    assert bool(jnp.all(jnp.abs(simplex_mean - target_mean) < 0.2)), (
        simplex_mean,
        target_mean,
    )
