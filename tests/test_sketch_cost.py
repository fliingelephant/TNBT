"""Numerical and arithmetic contracts for square-root guide fitting."""
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from tnbt import bt


def test_skinny_guide_uses_rank_sized_svd_and_physical_head():
    rng = np.random.default_rng(219)
    m, n, rank = 136, 120, 8
    left, _ = np.linalg.qr(rng.normal(size=(m, 24)) + 1j * rng.normal(size=(m, 24)))
    right, _ = np.linalg.qr(rng.normal(size=(n, 24)) + 1j * rng.normal(size=(n, 24)))
    singular = np.geomspace(1., 1e-11, 24)
    x = (left * singular) @ right.conj().T
    tail = jnp.asarray(x.reshape(34, 4, n))
    identity = jnp.broadcast_to(jnp.eye(4), (34, 4, 4))
    opts = dict(left_factor=identity, key=jax.random.key(1), cap=rank)
    with patch.object(bt, '_thin_right_svd', wraps=bt._thin_right_svd) as svd:
        basis, head, _ = bt.sketch_basis(tail, None, **opts)
    assert max(min(a.args[0].shape) for a in svd.call_args_list) <= rank + bt._OVERSAMPLE
    v = np.asarray(basis).conj().T
    y = x @ v
    np.testing.assert_allclose(head.conj().T @ head, y.conj().T @ y, atol=8e-15)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(rank), atol=5e-15)
    assert np.linalg.norm(x - y @ v.conj().T) <= 1.01 * np.linalg.norm(singular[rank:])
    # The same seeded right sketch represents the same covariance after a row permutation.
    for rows, scale in [(rng.permutation(m), 1e-180), (np.arange(m), 1e180)]:
        z = jnp.asarray((scale*x[rows]).reshape(34, 4, n))
        v2, h2, _ = bt.sketch_basis(z, None, **opts)
        np.testing.assert_allclose(v @ v.conj().T, v2.conj().T @ v2, atol=3e-12)
        np.testing.assert_allclose(np.abs(h2.diagonal())/scale, np.abs(head.diagonal()), atol=6e-15)


def test_explicit_narrow_probe_completes_the_requested_frame():
    x = jnp.asarray(np.random.default_rng(7).standard_normal((4, 12, 60)))
    g = jnp.broadcast_to(jnp.eye(12), (4, 12, 12))
    v, head, overlap = bt.sketch_basis(x, g, 8, test=jnp.eye(60, 3), exact=False)
    assert v.shape == (8, 60)
    np.testing.assert_allclose(v @ v.T, np.eye(8), atol=1e-14)
    b = overlap.reshape(48, 8)
    np.testing.assert_allclose(head.T @ head, b.T @ b, atol=1e-12)
