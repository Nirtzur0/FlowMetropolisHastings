import jax
import jax.numpy as jnp
import pytest

from flowmh.kernels.mala import MALAState, mala_step

pytestmark = pytest.mark.unit


def test_mala_step__step_size_non_positive__raises() -> None:
    state = MALAState(
        position=jnp.zeros((2,)),
        log_prob=jnp.array(0.0),
        grad_log_prob=jnp.zeros((2,)),
    )
    with pytest.raises(ValueError, match=r"step_size must be > 0"):
        _ = mala_step(jax.random.PRNGKey(0), state, lambda x: -jnp.dot(x, x), step_size=0.0)


def test_mala_step__gaussian_target__returns_finite_info_and_shapes() -> None:
    dim = 2
    x0 = jnp.zeros((dim,))

    def log_prob(x: jax.Array) -> jax.Array:
        return -0.5 * jnp.dot(x, x)

    logp0, grad0 = jax.value_and_grad(log_prob)(x0)
    state0 = MALAState(position=x0, log_prob=logp0, grad_log_prob=grad0)

    state1, info = mala_step(jax.random.PRNGKey(0), state0, log_prob, step_size=0.1)

    assert state1.position.shape == (dim,)
    assert info.proposed_position.shape == (dim,)
    assert jnp.isfinite(info.log_alpha)
    assert info.is_accepted.shape == ()


def test_mala_step__pytree_position__preserves_structure() -> None:
    # Propose in flattened space but return the same PyTree structure.
    x0 = (jnp.array([0.0]), jnp.array([1.0]))

    def log_prob(pos: tuple[jax.Array, jax.Array]) -> jax.Array:
        x, y = pos
        return -0.5 * (jnp.dot(x, x) + jnp.dot(y, y))

    logp0, grad0 = jax.value_and_grad(log_prob)(x0)
    state0 = MALAState(position=x0, log_prob=logp0, grad_log_prob=grad0)

    state1, info = mala_step(jax.random.PRNGKey(0), state0, log_prob, step_size=0.05)

    assert isinstance(state1.position, tuple)
    assert isinstance(info.proposed_position, tuple)
    assert state1.position[0].shape == (1,)
    assert state1.position[1].shape == (1,)
