"""Numerical support and trace constraints of the implicit online cut."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tnbt import bt


@pytest.mark.parametrize('complex_input', [False, True])
def test_wide_state_split_keeps_zero_and_independently_scaled_source_rows(complex_input):
    rng = np.random.default_rng(16)
    directions = rng.standard_normal((49, 4))
    if complex_input:
        directions = directions + 1j * rng.standard_normal(directions.shape)
    v = np.linalg.qr(directions)[0].T
    # A tiny row has a real component along the leading direction even though
    # its ratio to the largest row cannot be represented in float64.
    shapes = np.stack([v[0], v[0] + .2 * v[2], v[1], np.zeros_like(v[0]), v[3]])
    scales = np.array([1e200, 1e-200, 2e199, 1., 1.])
    m = shapes * scales[:, None]
    left, q = jax.jit(lambda a: bt.svd_right(a, 3))(jnp.asarray(m))
    left, q = np.asarray(left), np.asarray(q)
    np.testing.assert_array_equal(left[3], 0)
    np.testing.assert_allclose(q @ q.conj().T, np.eye(3), atol=2e-14)
    np.testing.assert_allclose(left / scales[:, None], shapes @ q.conj().T, atol=2e-14)


@pytest.mark.parametrize('weighted', [False, True])
def test_strided_trace_matches_dense_anchored_cut(weighted):
    rng = np.random.default_rng(160)
    x = rng.normal(size=(4, 9, 35)) + 1j * rng.normal(size=(4, 9, 35))
    short = rng.normal(size=(4, 7)) + 1j * rng.normal(size=(4, 7))
    short[1] = 0
    x[2, :, ::5] = 0
    x[3, -4:] = 0
    full = np.zeros((4, 35), dtype=complex)
    full[:, ::5] = short
    weight = jnp.asarray(rng.normal(size=(6, 35))) if weighted else None
    def projected(a, t, step):
        l, q, scale = bt._cut_anchored(a, t, 4, weight=weight, active=True, trace_stride=step)
        return l @ q, q[:, ::step] @ t, scale
    dense = jax.jit(jax.vmap(lambda a, t: projected(a, t, 1)))(x, full)
    sparse = jax.jit(jax.vmap(lambda a, t: projected(a, t, 5)))(x, short)
    np.testing.assert_allclose(sparse[0], dense[0], atol=2e-13)
    np.testing.assert_allclose(sparse[0] @ full[..., None], x @ full[..., None], atol=1e-13)
    np.testing.assert_allclose(sparse[1][:, 0], sparse[2], atol=2e-14)
    np.testing.assert_allclose(sparse[1][:, 1:], 0, atol=2e-14)
