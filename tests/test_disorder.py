import numpy as np
import pytest

from tnbt import bath as bath_mod
from tnbt import isotropic_2des, linear_absorption, solve_2des, spectroscopy, spectrum_2des
from tnbt.tn import comb_multi


@pytest.mark.parametrize(('observability', 'dual_iters'), [('none', 0), ('full', 0), ('full', 1)])
def test_disordered_pathways_match_independent_draws(observability, dual_iters):
    h = np.array([[20., 90.], [90., 160.]])
    shifts = np.array([[0., 0.], [85., -42.]])
    pulses = np.array([[1., .23j], [.65-.2j, -.9], [.67, .3+.1j], [1., .4-.7j]])
    bath = dict(freq=[180., 130.], rate=[32., 12.], hr=[.18, .24], temp=[300., 270.])
    options = dict(degree=2, arm_rank=2, back_rank=2, bundle_rank=2, q_samples=2,
                   t2_pilot_samples=2, observability=observability, dual_iters=dual_iters,
                   t1_batch_size=2)
    t1, _, t3, result, frame = solve_2des(
        h, bath, pulses, 2, 1, 1, 5., site_energy_shifts=shifts, **options)
    assert frame == 90.
    spectrum = spectrum_2des(t1, t3, result, frame)[2]
    tol = 256 * np.finfo(h.dtype).eps
    for i, draw in enumerate(shifts):
        _, _, _, reference, _ = solve_2des(h + np.diag(draw), bath, pulses, 2, 1, 1, 5.,
                                           frame_freq=frame, **options)
        for name, response in result.items():
            np.testing.assert_allclose(response[i], reference[name], atol=tol, rtol=tol)
        np.testing.assert_allclose(spectrum[i], spectrum_2des(t1, t3, reference, frame)[2],
                                   atol=tol * np.abs(spectrum[i]).max(), rtol=tol)


def test_disorder_frame_and_isotropic_phase():
    h = np.array([[125.]])
    shifts = np.array([[40.], [-17.], [0.]])
    dipole = np.array([[1., .75, -.5]])
    times, _, probe_times, result, frame = isotropic_2des(
        h, None, dipole, 2, 0, 1, 2., degree=2, observability='trace_only',
        polarization='magic_angle', site_energy_shifts=shifts)
    assert frame == h[0, 0]
    rate = shifts[:, 0, None, None] * bath_mod.CM_TO_RAD_FS
    pump, probe = times[:, None], probe_times[None, :]
    fourth_moment = (np.vdot(dipole, dipole) / 3) ** 2
    for name in ('R1', 'R2', 'R4', 'R5'):
        delay = probe - pump if name in ('R1', 'R2') else probe + pump
        np.testing.assert_allclose(result[name][:, :, 0, :], fourth_moment * np.exp(-1j * rate * delay),
                                   atol=64 * np.finfo(h.dtype).eps)
    for name in ('R3', 'R6'):
        np.testing.assert_array_equal(result[name], np.zeros_like(result[name]))


def test_six_complex_pulse_products_at_time_zero():
    rng = np.random.default_rng(31)
    pulses = rng.normal(size=(4, 3)) + 1j * rng.normal(size=(4, 3))
    a, b, c, d = pulses
    i, j = np.triu_indices(3, k=1)

    def pair(x, y):
        return x[i] * y[j] + x[j] * y[i]

    expected = dict(R1=np.vdot(a, c) * np.vdot(d, b), R2=np.vdot(a, b) * np.vdot(d, c),
                    R3=-np.vdot(pair(d, a), pair(c, b)), R4=np.vdot(b, c) * np.vdot(d, a),
                    R5=np.vdot(b, a) * np.vdot(d, c), R6=-np.vdot(pair(d, b), pair(c, a)))
    _, _, _, result, _ = solve_2des(np.eye(3), None, pulses, 0, 0, 0, 1., observability='none')
    tol = 64 * np.finfo(pulses.real.dtype).eps
    for name, product in expected.items():
        np.testing.assert_allclose(result[name][0, 0, 0], product, atol=tol, rtol=tol)


def test_crossed_polarization_fourth_moment():
    from tnbt import polarization_plan
    names, sources = polarization_plan('cross')
    tensor = sum(r.weights[0, 0] * np.einsum('i,j,k,l->ijkl', source.first, source.second, r.third, r.fourth)
                 for source in sources for r in source.readouts)
    eye = np.eye(3)
    expected = (4 * np.einsum('ij,kl->ijkl', eye, eye) - np.einsum('ik,jl->ijkl', eye, eye)
                - np.einsum('il,jk->ijkl', eye, eye)) / 30
    assert names == ('cross',) and len(sources) == 6
    np.testing.assert_allclose(tensor, expected, atol=np.finfo(tensor.dtype).eps, rtol=0)


def test_single_precision_optical_state_and_readout():
    h = np.array([[35., 74.], [74., 120.]], dtype=np.float32)
    mu = np.array([1., .3j], dtype=np.complex64)
    bath = {k: np.array([v], dtype=np.float32) for k, v in
            dict(freq=112., rate=21., hr=.09, temp=275.).items()}
    prep = comb_multi.prepare_propagator(h, bath, 2., degree=2)
    assert prep['boundaries'][0][0].dtype == np.complex64
    assert prep['mpo'][0][0, 3].dtype == np.float32
    t, corr, _ = linear_absorption(h, bath, mu, 1, 2., degree=2, observability='trace_only')
    shifts = np.zeros((1, 2), dtype=h.dtype)
    options = dict(degree=2, arm_rank=2, back_rank=2, pathways=('R2',))
    _, _, _, result, _ = solve_2des(h, bath, mu, 1, 0, 1, 2., site_energy_shifts=shifts, **options)
    _, _, _, reference, _ = solve_2des(h.astype(float), {k: v.astype(float) for k, v in bath.items()},
                                       mu.astype(complex), 1, 0, 1, 2., **options)
    assert t.dtype == np.float32 and corr.dtype == result['R2'].dtype == np.complex64
    np.testing.assert_allclose(corr[0], np.vdot(mu, mu), atol=8 * np.finfo(h.dtype).eps)
    np.testing.assert_allclose(result['R2'][0], reference['R2'], atol=128 * np.finfo(h.dtype).eps, rtol=0)


@pytest.mark.parametrize('basis', ['wh', 'fock'])
def test_empty_bath_preserves_optical_precision(basis):
    h = np.array([[12000.]], dtype=np.float32)
    mu = np.ones(1, dtype=np.float32)
    settings = dict(basis=basis, degree=2, observability='trace_only', frame_freq=0.)
    _, corr, _ = linear_absorption(h, None, mu, 0, 2., **settings)
    assert corr.dtype == np.complex64
    single = solve_2des(h, None, mu, 0, 0, 0, 2., **settings)[3]['R1']
    assert single.dtype == np.complex64

    shifts = np.array([[3.7]], dtype=np.float64)
    batch = solve_2des(h, None, mu, 2, 0, 1, 4., site_energy_shifts=shifts, **settings)[3]
    scalar = solve_2des(h + np.diag(shifts[0]), None, mu, 2, 0, 1, 4., **settings)[3]
    for name in scalar:
        assert batch[name].dtype == np.complex128
        np.testing.assert_allclose(batch[name][0], scalar[name], atol=32 * np.finfo(float).eps, rtol=0.)


@pytest.mark.parametrize(('n_sites', 'k_exp', 'arm_rank', 'back_rank', 'bundle_rank', 'seed'), [
    (3, 0, 3, 4, 6, 7),
    (4, 2, 2, 2, 4, 11),
])
def test_disordered_multidraw_parity_with_full_observability_and_cbe(
        n_sites, k_exp, arm_rank, back_rank, bundle_rank, seed):
    """Multi-draw batched 2DES matches single-draw evolution across dust-prone (2,1) and CBE regimes."""
    rng = np.random.default_rng(seed)
    h = np.diag(12000. + np.linspace(-80., 80., n_sites))
    for i in range(n_sites - 1):
        h[i, i + 1] = h[i + 1, i] = 55. + 10. * i
    h[0, -1] = h[-1, 0] = -18.
    baths = [
        dict(freq=np.array([150., 260.]), rate=np.array([25., 35.]),
             hr=np.array([0.12, 0.08]), temp=np.array([293., 293.]))
        for _ in range(n_sites)
    ]
    pulses = rng.normal(size=(4, n_sites))
    shifts = rng.normal(0., 60., size=(3, n_sites))
    options = dict(degree=3, arm_rank=arm_rank, back_rank=back_rank, bundle_rank=bundle_rank,
                   k_exp=k_exp, observability='full', dual_iters=1, frame_freq=12000.,
                   q_samples=4, t2_pilot_samples=2, t3_pilot_samples=1, t1_batch_size=4)
    _, _, _, single, _ = solve_2des(h + np.diag(shifts[0]), baths, pulses, 6, 2, 6, 4., **options)
    _, _, _, batched, _ = solve_2des(h, baths, pulses, 6, 2, 6, 4., site_energy_shifts=shifts, **options)
    for name in ('R1', 'R2', 'R3', 'R4', 'R5', 'R6'):
        scale = max(1., float(np.max(np.abs(single[name]))))
        np.testing.assert_allclose(batched[name][0], single[name], atol=1e-12 * scale, rtol=1e-12)
