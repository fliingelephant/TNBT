"""Physical Pauli moments under finite-rank evolution and passive re-encoding."""
import numpy as np
import pytest

from tnbt import solve_manybody
from tnbt.tn import comb_pauli


def _moments(frame, storage_scale):
    scale = np.array([1., storage_scale, storage_scale, storage_scale])
    return np.einsum('ipa,aqj->pq', *frame) / np.outer(scale, scale)


def test_gamma_selects_the_reweighted_pauli_svd(monkeypatch):
    # rho = (I + .2 IZ + .4 XX)/4. After pinning the trace, a rank-two
    # cut compares the singular values .2*gamma and .4*gamma**2.
    a = .25
    monkeypatch.setattr(comb_pauli, 'pauli_alpha', lambda n: a)
    left = np.zeros((1, 4, 1, 2))
    right = np.zeros((2, 4, 1, 1))
    left[0, 0, 0, 0], left[0, 1, 0, 1] = 1., a
    right[0, 0, 0, 0], right[0, 3, 0, 0], right[1, 1, 0, 0] = 1., .2 * a, .4 * a
    mpo = comb_pauli.build_ising_mpo(2, 0., 0.)
    for mode, kwargs, retained in [
        ('none', {'gamma': .3}, [.2, .4]),
        ('trace_only', {'gamma': .3}, [.2, 0.]),
        ('trace_only', {'gamma': 1.}, [0., .4]),
        ('trace_only', {}, [0., .4]),
    ]:
        _, trajectory, info = solve_manybody(
            mpo, mpo, (left, right), 0., 1., back_rank=2, observability=mode,
            observe=lambda frame: _moments(frame, a), **kwargs,
        )
        assert info['gamma'] == kwargs.get('gamma', 1 / np.sqrt(2))
        np.testing.assert_allclose(trajectory[0, (0, 1), (3, 1)], retained,
                                   rtol=0., atol=16 * np.finfo(float).eps)


@pytest.mark.parametrize(('mode', 'coupled'), [
    ('none', False), ('trace_only', False), ('full', False), ('full', True),
])
def test_passive_pauli_reencoding_at_fixed_gamma(monkeypatch, mode, coupled):
    gamma = .625
    local_states = np.array([[[.7, .16 - .2j], [.16 + .2j, .3]],
                             [[.3, .21 + .11j], [.21 - .11j, .7]]])
    bath = (dict(omega=[[1.]], gamma=[[.2]], c=[.3], nfs=[2], eig_vals=(-1., 1.))
            if coupled else dict(freq=[300.], rate=[15.], hr=[.25], temp=[90.]))
    adjoint = comb_pauli.build_ising_mpo(2, .7, .85, h_z=[.3, -.2], adjoint=True)
    targets = [comb_pauli.sum_sz_roots(2), comb_pauli.nn_sz_sz_roots(2)]
    trajectories = []
    for a in (gamma, .43):
        monkeypatch.setattr(comb_pauli, 'pauli_alpha', lambda n: a)
        _, trajectory, _ = solve_manybody(
            comb_pauli.build_ising_mpo(2, .7, .85, h_z=[.3, -.2]), adjoint,
            comb_pauli.product_state_roots(local_states), 1., .5,
            gamma=gamma, observe=lambda frame: _moments(frame, a), bath=bath,
            degree=2, back_rank=2, arm_rank=2, observability=mode,
            observables=targets if mode == 'full' else None, dual_iters=1,
            max_lags=2, stop_tol=0., dual_back_rank=4, dual_arm_rank=4,
            bundle_rank=4, backbone_bundle_rank=4,
        )
        trajectories.append(trajectory)
    assert np.max(np.abs(trajectories[0][-1] - trajectories[0][0])) > .01
    np.testing.assert_allclose(*trajectories, rtol=0., atol=1024 * np.finfo(float).eps)


@pytest.mark.parametrize('gamma', [0., -.5, np.nan, np.inf])
def test_gamma_must_be_positive_and_finite(gamma):
    mpo = comb_pauli.build_ising_mpo(2, 0., 0.)
    with pytest.raises(ValueError, match='gamma'):
        solve_manybody(mpo, mpo, comb_pauli.all_excited_roots(2), 0., 1.,
                       gamma=gamma, observability='none')
