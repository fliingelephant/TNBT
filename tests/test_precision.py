"""Precision and physical reduced-state witnesses at the solver boundary."""
import jax
import numpy as np

from tnbt import solve
from tnbt.tn import comb_1ex


def test_single_precision_gaussian_dynamics_and_readout():
    """Explicit float32 inputs retain complex64 states, including fractional readouts."""
    real = np.float32
    h = np.array([[24., 67.], [67., 112.]], dtype=real)
    rho = np.array([[.62, .12j], [-.12j, .38]], dtype=np.complex64)
    bath = {key: np.array([value], dtype=real)
            for key, value in dict(freq=170., rate=25., hr=.07, temp=85.).items()}
    case = dict(hamiltonian=h, rho0=rho, bath=bath, dt_out=1., t_max=4.)
    target = np.diag(np.array([1., -1.], dtype=real))
    options = dict(step_fs=2., degree=2, arm_rank=3, back_rank=4, max_lags=1,
                   dual_arm_rank=3, dual_back_rank=4, bundle_rank=3, stop_tol=0.)
    reference = solve(dict(case, hamiltonian=h.astype(float), rho0=rho.astype(complex),
                           bath={k: v.astype(float) for k, v in bath.items()}),
                      observables=[target.astype(float)], **options)[1]
    states = []
    solve(case, emit=lambda _, state: states.append(np.asarray(state)),
          observables=[target], **options)
    states = np.stack(states)
    assert states.dtype == np.complex64
    tol = 128 * np.finfo(real).eps
    np.testing.assert_allclose(states, reference, rtol=0, atol=tol)
    np.testing.assert_allclose(states, states.conj().swapaxes(-1, -2), rtol=0, atol=tol)
    eigenvalues = np.linalg.eigvalsh(states)
    assert eigenvalues.min() >= -tol
    assert np.maximum(-eigenvalues, 0).sum(axis=-1).max() <= tol
    np.testing.assert_allclose(eigenvalues.sum(axis=-1), 1., rtol=0, atol=tol)

    for root in comb_1ex.canonicalize(comb_1ex.matrix_network(rho)):
        assert all(x.real.dtype == real for x in jax.tree.leaves(root))


def test_hermitian_krylov_uses_a_common_complex_frame():
    import jax.numpy as jnp
    from tnbt.evolve import tdvp

    state = (jnp.ones(1, dtype=jnp.float32), jnp.asarray([1j], dtype=jnp.complex128))
    evolved = tdvp.lanczos_hermitian_expm(lambda x: (x[0], 2 * x[1]), state, .25, 2)
    assert all(x.dtype == jnp.complex128 for x in evolved)
    np.testing.assert_allclose(np.concatenate(evolved), np.exp(-.25j * np.array([1., 2.])) * [1., 1j],
                               atol=8 * np.finfo(float).eps, rtol=0.)
