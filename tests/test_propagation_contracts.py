"""Small dense controls for conservation, optical coordinates, and physical scales."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tnbt import LocalMetric, linear_absorption, solve_2des, solve_manybody
from tnbt.evolve import tdvp
from tnbt.tn import comb_multi, comb_pauli

jax.config.update('jax_enable_x64', True)


@pytest.mark.parametrize('scale', [1e-200, 1e200])
def test_krylov_homogeneity(scale):
    x = jnp.array([scale, 0.])
    swap = lambda v: v[::-1]
    np.testing.assert_allclose(tdvp.lanczos_hermitian_expm(swap, x, .4, 2) / scale,
                               [np.cos(.4), -1j*np.sin(.4)], atol=1e-14)
    for conserve in (False, True):
        np.testing.assert_allclose(tdvp.arnoldi_expm(swap, x, .4, 2, conserve=conserve) / scale,
                                   [np.cosh(.4), np.sinh(.4)], atol=1e-14)


def test_nonunital_pauli_trace_at_one_krylov_vector():
    ops = [comb_pauli.build_superradiance_mpo(1, .4, adjoint=adj) for adj in (False, True)]
    _, (trace, _, occupation, _), _ = solve_manybody(*ops, comb_pauli.all_excited_roots(1), 1., 1.,
        observe=comb_pauli.observe_superradiance, observability='trace_only', krylov_dim=1)
    np.testing.assert_allclose(trace, 1., atol=1e-14)
    np.testing.assert_allclose(occupation[-1], np.exp(-.4), atol=1e-14)


def test_optical_overlap_keeps_physical_scale_and_invalid_arms():
    roots = comb_multi.vacuum_network(2)
    vec = lambda x: jnp.asarray(x, dtype=jnp.complex128).reshape(1, 1, -1, 1)
    bra = (vec([1, 0]),) * 2
    for start, expected in ((1e-200, 1.), (0., 0.), (np.nan, np.nan)):
        ket = (vec([start, 1.]), vec([1, 0]))
        scales = (1000., 200*np.log(10.)-1000.)
        value = comb_multi.comb_inner(roots, bra, roots, ket, log_scales=scales)
        detector = comb_multi.prepare_bra_batch([(roots, bra)], log_scales=scales)
        batch = comb_multi.stack_states([(roots, ket)] * 2)
        np.testing.assert_allclose(value, expected, rtol=2e-13)
        np.testing.assert_allclose(comb_multi.detector_inner(detector, *batch, batched=True), expected, rtol=2e-13)


def test_native_optical_dagger_independent_of_metric_factor():
    h = np.array([[100.]])
    b = dict(freq=[250.], rate=[0.], hr=[.35], temp=[293.])
    mu = np.ones(1)
    u = jnp.diag(jnp.exp(1j*jnp.array([0., np.pi/2, .61, -.9, .77, 2.])))
    metric = LocalMetric(u, u.conj().T)
    cfg = dict(degree=2, arm_rank=6, back_rank=4, k_exp=0, observability='trace_only')
    _, a, _ = linear_absorption(h, b, mu, 2, 8., **cfg)
    _, am, _ = linear_absorption(h, b, mu, 2, 8., custom_metric=metric, **cfg)
    np.testing.assert_allclose(a, am, atol=1e-13)
    out = solve_2des(h, b, mu, 2, 2, 2, 8., **cfg)[3]
    actual = solve_2des(h, b, mu, 2, 2, 2, 8., custom_metric=metric, **cfg)[3]
    for key in out:
        np.testing.assert_allclose(out[key], actual[key], atol=2e-13)
