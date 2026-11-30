"""Physical pilot measures and sector-local reachability/observability exchange."""
import json
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import pytest

from tnbt import linear_absorption, solve, solve_2des, solve_manybody
from tnbt.observability import lag_measure
from tnbt.tn import comb, comb_1ex, comb_multi, comb_pauli


def test_diagonal_detector_has_constant_bond_width():
    diagonal = np.arange(9, dtype=np.float64) ** 2
    roots = comb_1ex.matrix_network(diagonal)
    assert max(max(block.shape) for site in roots for block in site.values()) == 1
    actual = comb_1ex.contract_matrix(comb_1ex.output_frame(roots))
    np.testing.assert_array_equal(actual, np.diag(diagonal))


def test_nonuniform_time_quadrature_and_measured_covariance():
    measure = lag_measure(11., 1., times_fs=[0., 2., 10.])
    np.testing.assert_allclose(list(measure.values()), [.1, .5, .4])
    with pytest.raises(ValueError, match='grid'):
        lag_measure(10., 2., times_fs=[0., 3.])

    roots = [jnp.ones((1, 1, 1, 1))] * 2
    chain = jnp.ones((1, 1, 1, 1))
    sample = (roots, (chain, chain)), (jnp.ones((1, 1)),) * 2
    captured = []
    def arm_fit(chains, grams, cap, **options):
        np.testing.assert_allclose(np.ravel(grams), list(measure.values()))
        return chain, jnp.ones((1, 1)), jnp.ones((len(chains), 1, 1))
    def backbone(centers, overlaps):
        captured.extend(float((site[0] * site[1]).item()) for site in zip(*centers))
        return None
    comb.fit_samples([(*sample, w) for w in measure.values()], 2, 1, backbone,
                     arm_bt=True, backbone_bt=True, compress_arm=arm_fit)
    np.testing.assert_allclose(np.square(captured), list(measure.values()))


def test_density_pilots_report_the_same_physical_measure():
    case = dict(hamiltonian=np.diag([0., 100.]), rho0=np.diag([1., 0.]),
                bath=None, dt_out=2., t_max=8.)
    options = dict(dual_iters=1, guide_times_fs=[0., 2., 8.], guide_weights=[2., 0., 3.],
                   k_exp=0, back_rank=2, dual_back_rank=2)
    *_, fmo = solve(case, step_fs=2., observables=[np.array([1., -1.])], **options)
    mpo = comb_pauli.build_superradiance_mpo(2, .01)
    adj = comb_pauli.build_superradiance_mpo(2, .01, adjoint=True)
    *_, qd = solve_manybody(mpo, adj, comb_pauli.all_excited_roots(2), 8., 2.,
                            observables=[comb_pauli.excitation_number_roots(2)], **options)
    for info in (fmo, qd):
        assert [p['direction'] for p in info['passes']] == ['primal', 'adjoint']
        for p in info['passes']:
            assert p['times_fs'] == [0., 8.]
            assert p['weights'] == [2., 3.] and p['stop_reason'] == 'horizon'
        assert info['guide_source'] == 'trained'
        json.dumps(info)


def test_undamped_revival_default_uses_the_finite_horizon():
    # At half-period intervals the conditional displaced oscillator returns to
    # vacuum at every second sample, although coherence revives on the next.
    from tnbt import bath
    from tnbt.tn import comb_pauli as pauli
    step = np.pi / (200. * bath.CM_TO_RAD_FS)
    zero = pauli.build_ising_mpo(1, 0., 0.)
    state = pauli.all_polarized_roots(1, axis='x')
    obs = list(pauli.all_polarized_roots(1, axis='x'))
    kw = dict(bath=dict(freq=[200.], rate=[0.], hr=[.01], temp=[0.]), observables=[obs],
              degree=2, arm_rank=3, dual_arm_rank=3, k_exp=0)
    *_, info = solve_manybody(zero, zero, state, 6 * step, step, **kw)
    np.testing.assert_allclose(info['times_fs'], step * np.arange(7))
    assert info['stop_reason'] == 'horizon'


def test_optical_guides_reach_each_corresponding_segment():
    h = np.array([[0., 50.], [50., 100.]])
    mu = np.array([1., .4])
    b = dict(freq=[150.], rate=[0.], hr=[.1], temp=[293.])
    options = dict(dual_iters=2, return_info=True, degree=2, arm_rank=2, back_rank=3,
                   bundle_rank=2, k_exp=0, q_samples=2)
    *_, lin = linear_absorption(h, b, mu, 2, 3., **options)
    assert [p['direction'] for p in lin['passes']] == ['primal', 'adjoint'] * 2

    original = comb_multi.stream_state
    guided = set()
    def record(roots, arms, prep, steps, step_fs, **opts):
        if opts.get('fut') is not None:
            sector = next(iter(roots[-1]))[1]
            guided.add((opts.get('adjoint', False), sector, steps))
        return original(roots, arms, prep, steps, step_fs, **opts)
    with patch.object(comb_multi, 'stream_state', side_effect=record):
        *_, info = solve_2des(h, b, mu, 1, 2, 3, 3., pathways=('R1', 'R3'),
                              t2_pilot_samples=2, t3_pilot_samples=1, **options)
    for adjoint in (True, False):
        for sector, duration in (((1, 0), 1), ((1, 1), 2), ((1, 0), 3), ((2, 1), 3)):
            assert (adjoint, sector, duration) in guided
    assert len(info['passes']) == 4
    for i, p in enumerate(info['passes']):
        segments = p['segments']
        assert {'pump_1_0', 'wait_1_1'} <= segments.keys()
        if i < 3:
            assert {'detection_1_0', 'detection_2_1'} <= segments.keys()
        for s in segments.values():
            assert len(s['times_fs']) == len(s['weights']) == len(s['pathways'])
            assert np.min(s['weights']) > 0
    json.dumps(info)


def test_optical_output_tiles_share_the_full_guide_measure():
    h = np.array([[15., 38.], [38., -24.]])
    mu = np.array([.6, .9])
    bath = dict(freq=[145.], rate=[0.], hr=[.1], temp=[293.])
    kwargs = dict(dual_iters=1, q_samples=2, degree=2, arm_rank=2, back_rank=3,
                  bundle_rank=2, k_exp=0, basis='wh', return_info=True,
                  t2_guide=[0, 1, 2], t1_batch_size=1)
    args = (h, [bath, bath], mu, 2, 2, 2, 3.)
    *_, all_r, _, full = solve_2des(*args, **kwargs)
    p, w, d = [1, 2], [1], [0, 2]
    t1, t2, t3, tile, _, info = solve_2des(*args, t1_save=p, t2_save=w, t3_save=d, **kwargs)
    np.testing.assert_array_equal(t1, np.array(p) * 3.)
    np.testing.assert_array_equal(t2, np.array(w) * 3.)
    np.testing.assert_array_equal(t3, np.array(d) * 3.)
    assert info['passes'] == full['passes']
    for path, response in tile.items():
        np.testing.assert_allclose(response, all_r[path][np.ix_(p, w, d)], atol=2e-12)
