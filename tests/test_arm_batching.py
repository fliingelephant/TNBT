"""Mixed trajectory support in square-root return cuts."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tnbt import bt
from tnbt.tn import arm


@pytest.mark.parametrize('weighted', (False, True))
def test_nested_anchored_cuts_keep_each_lanes_objective_and_trace(weighted):
    rng = np.random.default_rng(871)
    x = rng.normal(size=(2,3,8,12)) + 1j*rng.normal(size=(2,3,8,12))
    t = np.broadcast_to(np.eye(1,12)[0], (2,3,12)).copy()
    t[0,0] = 0.                       # Free cut
    x[0,1,:,0] = 0.                   # Live covector, exactly dark action
    w = rng.normal(size=(2,3,4,12)) + 1j*rng.normal(size=(2,3,4,12))
    w[1,0,1:] = 0.                    # Null part of the observable subspace
    w[1,1] = 0.
    def cut(state, row, obs):
        l, q, _ = bt._cut_anchored(state, row, 3, weight=obs if weighted else None, active=True)
        return l @ q
    result = np.asarray(jax.jit(jax.vmap(jax.vmap(cut)))(x,t,w))
    scalar = jax.jit(cut)
    for i, j in np.ndindex(2,3):
        reference = np.asarray(scalar(x[i,j],t[i,j],w[i,j]))
        np.testing.assert_allclose(result[i,j] @ t[i,j], x[i,j] @ t[i,j], atol=3e-12)
        residual = result[i,j] - reference
        # With unresolved null-space ties only the measured action is prescribed.
        np.testing.assert_allclose(residual @ w[i,j].conj().T if weighted else residual, 0., atol=5e-11)


def test_weighted_arm_return_batch_preserves_reconstructed_tensor():
    rng = np.random.default_rng(84)
    n, d, a, b = 3, 4, 2, 2
    centers = tuple(jnp.asarray(rng.normal(size=(b,a,a)) + 1j*rng.normal(size=(b,a,a))) for _ in range(4))
    chain = jnp.asarray(rng.normal(size=(b,n,a,d,a)) + 1j*rng.normal(size=(b,n,a,d,a)))
    gates = jnp.broadcast_to(jnp.eye(d,dtype=complex), (n,4,d,d)).at[:,1,0,1].set(.45j)
    bundle = jnp.asarray(rng.normal(size=(n,3,d,3)))
    heads = jnp.broadcast_to(jnp.eye(3), (n,3,3))
    def step(centers, chain):
        c, cores, _, _ = arm.advance_gaussian_arm(centers, chain, gates, (0,1,2,3), a,
                                                   bundle=bundle, heads=heads, exact='e0', hermitian=False)
        return jnp.einsum('qia,apb,brc,cs->qiprs',jnp.stack(c),cores[0],cores[1],cores[2,:,:,0])
    batched = jax.jit(jax.vmap(step))(centers, chain)
    scalar = jax.jit(step)
    expected = np.stack([scalar(tuple(c[i] for c in centers),chain[i]) for i in range(b)])
    np.testing.assert_allclose(batched,expected,atol=5e-11,rtol=3e-12)
