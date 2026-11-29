"""Reference selection, calibration, interval scoring and public solver entry points."""
import json

import numpy as np
import pytest

from benchmarks.fmo7 import models as fmo
from benchmarks.fmo7 import run as fmo_run
from benchmarks.qd_superradiance import models as qd
from benchmarks.qd_superradiance import reference, run as qd_run


@pytest.mark.parametrize('shape', [(3, 9, 5), (3, 5, 9)])
@pytest.mark.parametrize('left', [False, True])
@pytest.mark.parametrize('dtype', [np.float64, np.complex128])
def test_operation_model_prices_packed_reflectors_and_partial_q(shape, left, dtype):
    import jax
    import jax.numpy as jnp
    from benchmarks.runtime import _program_costs

    a = jax.ShapeDtypeStruct(shape, dtype)
    b, m, n = shape
    k = min(m, n)
    # LAPACK stores only the first k reflector columns in the applied panel.
    c = jax.ShapeDtypeStruct((b, m, 2) if left else (b, 2, m), dtype)
    def apply(matrix, target):
        raw, taus = jnp.linalg.qr(matrix, mode='raw')
        return jax.lax.linalg.ormqr(raw.mT[..., :k], taus, target, left=left)
    work, dots, unknown = _program_costs({jax.make_jaxpr(apply)(a, c): 1})
    factor = 4 if dtype == np.complex128 else 1
    geqrf = 2 * max(m, n) * k**2 - 2 * k**3 / 3
    ormqr = 4 * 2 * (k * m - k * (k - 1) / 2)
    assert work == pytest.approx(b * factor * (geqrf + ormqr))
    assert dots == unknown == 0


def test_fmo_inputs_and_traceless_density_objective():
    basis = np.asarray(fmo.density_observables())
    assert basis.shape == (48, 7, 7)
    np.testing.assert_allclose(basis, basis.conj().transpose(0, 2, 1))
    np.testing.assert_allclose(basis.trace(axis1=1, axis2=2), 0., atol=2e-16)
    np.testing.assert_allclose(basis.reshape(48, 49).conj() @ basis.reshape(48, 49).T,
                               np.eye(48), atol=5e-16)
    for temp, variant in fmo.TRAJECTORIES:
        case, u, ts, ref = fmo.load_case(temp, variant)
        np.testing.assert_allclose(case['rho0'], ref[0] / ref[0].trace(), atol=5e-16)
        assert (u[np.argmax(np.abs(u), axis=0), np.arange(7)] > 0).all()
        assert len(case['bath']['freq']) == (31 if temp == 77 else 33)
        if temp == 300:
            np.testing.assert_allclose(case['bath']['freq'][:2], [-110., -52.5])
            np.testing.assert_allclose(case['bath']['temp'][:2], 0.)
        density = np.stack([case['rho0'], ref[1], ref[2]])
        scores = fmo.score(ts[:3], density, ts, ref, u)
        assert scores['n_scored'] == 2 and scores['max_complex_error'] == 0
        assert scores['initial_max_error'] < 1e-14
    with pytest.raises(ValueError, match='No deposited'):
        fmo.load_case(300, 's4')


def test_qd_continuum_and_long_delay_quadrature():
    archive = np.loadtxt(reference.DATA / 'gaas_4K_bath_checks.tsv', skiprows=1)
    corr, ibm, info = qd.exact_gaas_bcf(np.r_[archive[:, 0], 999.9])
    np.testing.assert_allclose(corr[:-1], archive[:, 1] + 1j * archive[:, 2], atol=2e-9)
    np.testing.assert_allclose(ibm[:-1], archive[:, 3], atol=2e-9)
    assert abs(corr[-1]) < 1e-10
    assert abs(ibm[-1] - .9124273375) < 1e-8
    assert abs(info['lam_rad_ps'] - .1095163736) < 1e-9
    bath, checks = qd.discretize_gaas_midpoint(25., w_max_rad_ps=10.)
    assert len(bath['freq']) == checks['n_modes'] and checks['verified_through_ps'] == 25.
    assert np.all(bath['freq'] > 0) and np.all(bath['rate'] == 0)
    assert checks['t_rec_ps'] == 2 * checks['sign_reversal_ps']
    assert checks['max_bcf_err_rel'] < 2e-6 and checks['max_ibm_err'] < 2e-6


def test_qd_signed_native_interval_and_reference_domains():
    refs = reference.load_reference(4, 500., True)
    start, end, n0, n1, interval = refs['ace'][:10].T
    # Analytic equality to the tabulated intervals to the precision of the exported Nexc.
    t = np.r_[start[0], end][::2]
    nex = np.r_[n0[0], n1][::2]
    s = reference.score(t, nex, np.full_like(t, 4.), 4, 500., True, refs)
    assert s['ace_occupation_per_dot']['max_abs'] == 0
    assert s['ace_interval_over_Ngamma']['n_intervals'] == 5
    assert s['ace_interval_over_Ngamma']['max_abs'] < 1e-6
    assert 'inset_ratio_error' not in s
    assert not len(reference.load_reference(8, 50., True)['figure'])
    assert not len(reference.load_reference(8, 500., True, temp_k=7.)['ace'])
    analytic = reference.load_reference(2, 500., False)
    time = np.linspace(0., 50., 6)
    pop, intensity = qd.exact_dicke_reference(2, 500., time)
    expected = (1 + 2*time/500) * np.exp(-2*time/500)
    np.testing.assert_allclose(intensity * 500 / 2, expected, atol=1e-13)
    scores = reference.score(time, pop, intensity * 500, 2, 500., False, analytic)
    assert scores['dicke_intensity_over_Ngamma']['max_abs'] == 0


def test_public_density_runs_write_scored_traces(tmp_path):
    x = tmp_path / 'fmo.npz'
    fmo_run.main(['--temp','77','--t-max-fs','1','--dt-fs','1','--degree','2',
                  '--arm-rank','4','--back-rank','7','--save',str(x)])
    with np.load(x) as a:
        meta = json.loads(a['meta'].item())
        assert meta['complete'] and meta['modes_per_site'] == 31
        assert meta['scores']['max_complex_error'] < 2e-5
        assert a['rho'].shape == (2, 7, 7)
    y = tmp_path / 'qd.npz'
    qd_run.main(['--n-sites','2','--t-max-ps','0.2','--dt-ps','0.1','--no-phonons',
                 '--gamma','1','--observability','full','--guide-samples','2','--save',str(y)])
    with np.load(y) as a:
        meta = json.loads(a['meta'].item())
        assert meta['complete'] and meta['gamma'] == 1.
        assert meta['scores']['dicke_intensity_over_Ngamma']['max_abs'] < 1e-8
        np.testing.assert_allclose(a['intensity_per_ps'], a['strength'] / 500.)


def test_benchmark_cost_counts_actual_dispatches_and_scan_trips(monkeypatch):
    import jax
    import jax.numpy as jnp
    from benchmarks.runtime import measure

    x = jnp.ones((2, 3, 3))
    f = jax.jit(lambda a: jax.lax.scan(lambda c, _: (c @ a, None), a, None, length=4)[0])
    monkeypatch.setenv('TNBT_COUNT_FLOPS', '1')
    with measure() as result:
        jax.block_until_ready(f(f(x)))
    assert result['priced_dispatches'] == 2
    assert result['contraction_flops'] == 2 * 4 * (2 * 2 * 3**3)
