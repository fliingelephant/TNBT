"""Independent Gaussian influence and deposited FMO controls for rational optical baths."""

from pathlib import Path

import numpy as np
import pytest

from tnbt import bath, spectroscopy
from tnbt.basis import LocalMetric, dual_map
from tnbt.tn import comb_multi

# Analytical 7-site FMO Drude-Lorentz benchmark parameters (T = 77 K, lambda = 35 cm^-1, gamma = 53.088376681854974 cm^-1).
_FMO_DRUDE_LAM_CM = 35.0
_FMO_DRUDE_GAMMA_CM = 53.088376681854974
_FMO_DRUDE_TEMP_K = 77.0


def _drude_model(pade_order, *, quadrature_bins=0, cutoff_cm=16000.0):
    h = np.diag([12410.0, 12530.0, 12210.0, 12320.0, 12480.0, 12630.0, 12440.0]) + np.eye(7) * _FMO_DRUDE_LAM_CM
    if quadrature_bins:
        nu_edges = np.linspace(0.0, cutoff_cm, quadrature_bins + 1)
        lam, gamma = _FMO_DRUDE_LAM_CM, _FMO_DRUDE_GAMMA_CM
        cell_lambda = (2 * lam / np.pi) * np.diff(np.arctan(nu_edges / gamma))
        cell_area = (lam * gamma / np.pi) * np.diff(np.log1p((nu_edges / gamma) ** 2))
        w = cell_area / cell_lambda
        sites = dict(freq=w, rate=np.zeros_like(w), hr=cell_area / w**2, temp=np.full_like(w, _FMO_DRUDE_TEMP_K))
    else:
        sites = bath.RationalBath.brownian_pade(
            _FMO_DRUDE_TEMP_K, pade_order, drude=[(_FMO_DRUDE_LAM_CM, _FMO_DRUDE_GAMMA_CM)]
        )
    return h, sites


def _gaussian_influence(exponents, ket_residues, bra_residues, history):
    """Integrate the Gaussian influence for piecewise-constant ket/bra occupations."""
    memory = np.zeros_like(ket_residues, dtype=complex)
    exponent = 0j
    for q, t in history:
        ket, bra = divmod(q, 2)
        first = np.expm1(exponents * t) / exponents
        drive = ket_residues * ket - bra_residues * bra
        exponent -= (ket - bra) * np.sum(first * memory + (first - t) / exponents * drive)
        memory = np.exp(exponents * t) * memory + first * drive
    return np.exp(exponent)


def test_exact_pole_realization_keeps_distinct_decays_and_asymmetric_complex_residues():
    poles = np.array([-0.01, -0.01001, -0.01, -0.03 + 0.11j, -0.03 - 0.11j, -0.03 + 0.11001j, -0.2 + 1e-12j])
    residues = np.array([0.1 - 0.01j, -0.2, -0.02, 0.31 + 0.05j, 0.09 + 0.11j, -0.02j, 0.15])
    for order in (np.arange(len(poles)), np.arange(len(poles))[::-1]):
        modes = bath.pair_complex_poles(poles[order], residues[order])
        t = np.arange(301) / 1.37
        actual = sum(
            np.exp(-g * t / 2) * ((a + 1j * d) * np.cos(w * t) + (b - 1j * c) * np.sin(w * t))
            for w, g, a, b, c, d in modes
        )
        np.testing.assert_allclose(actual, np.exp(t[:, None] * poles) @ residues, atol=2e-16)
        assert len(modes) == 5
    # Check the ket and bra drives as well as the fitted two-point function.
    c = residues * 1e-2
    prep = comb_multi.prepare_propagator(np.eye(2), bath.RationalBath(poles, c), 0.25, degree=6)
    gates = np.asarray(prep['gates_fwd'][0])
    state = np.zeros((len(gates), gates.shape[-1]), complex)
    state[:, 0] = 1
    history = ((2, 1), (3, 2), (1, 1), (2, 1))
    for q, t in history:
        state = np.einsum('mij,mj->mi', np.linalg.matrix_power(gates[:, q], 4 * t), state)
    zero = np.zeros_like(c)
    oracle = _gaussian_influence(np.r_[poles, poles.conj()], np.r_[c, zero], np.r_[zero, c.conj()], history)
    np.testing.assert_allclose(np.prod(state[:, 0]), oracle, rtol=0, atol=2e-13)
    with pytest.raises(ValueError, match='exponents'):
        bath.pair_complex_poles([0.01], [1.0])


@pytest.mark.parametrize('order', [0, 1, 2, 5])
def test_pade_spectrum_and_convergence(order):
    # Independently evaluate the diagonal Padé approximant by its continued fraction.
    # coth(x/2) = 2/x + (x/2)/(3+(x/2)^2/(5+...)).
    kt = bath.KB_CM_PER_K * 293.0
    w = np.array([-200.0, -100.0, -50.0, 50.0, 100.0, 200.0, 800.0])
    x = w / (2 * kt)
    part = np.zeros_like(x)
    for n in reversed(range(1, 2 * order + 1)):
        part = x * x / (2 * n + 1 + part)
    bose = (1 + (1 + part) / x) / 2
    drude = [(40.0, 106.0)]
    brownian = [(70.0, 110.0, 10.0), (110.0, 50.0, 120.0)]  # underdamped and overdamped
    model = bath.RationalBath.brownian_pade(293.0, order, drude=drude, brownian=brownian)
    spec = np.sum(model.residues / (-model.exponents - 1j * bath.CM_TO_RAD_FS * w[:, None]), axis=1).real
    J = 80 * 106 * w / (w * w + 106**2)
    for lam, omega, gamma in brownian:
        J += 2 * lam * omega**2 * gamma * w / ((omega**2 - w * w) ** 2 + (gamma * w) ** 2)
    np.testing.assert_allclose(spec, bath.CM_TO_RAD_FS * J * bose, rtol=2e-12, atol=2e-15)
    if order == 5:
        np.testing.assert_allclose(bose, 1 / -np.expm1(-w / kt), rtol=2e-12)
    assert np.all(model.exponents.real < 0)


def test_rational_free_gates_metric_residual_and_mixed_site_classes():
    h = np.diag([10.0, 20.0, 30.0])
    r = bath.RationalBath([-0.01, -0.01001], [0.001 + 0.0002j, -0.0005], residual=0.003)
    thermal = dict(freq=[180.0], rate=[5.0], hr=[0.03], temp=[293.0])
    lm = LocalMetric(np.diag([1.0, 2.0, 0.8, 0.7]), np.diag([1.0, 0.5, 1.25, 1 / 0.7]))
    prep = comb_multi.prepare_propagator(
        h, [r, thermal, r], 4.0, degree=3, custom_metric=[lm, LocalMetric(), lm]
    )
    assert prep['site_dims'] == ((4, 4), (10,), (4, 4))
    assert prep['gates_fwd'][0] is prep['gates_fwd'][2]
    assert prep['gates_bwd'][0] is prep['gates_bwd'][2]
    for i, (g, dual, m) in enumerate(zip(prep['gates_fwd'], prep['gates_bwd'], prep['leg_metrics'])):
        np.testing.assert_allclose(dual, dual_map(g, m), atol=3e-15)
        np.testing.assert_allclose(prep['free_gates'](4.0)[i], g[:, 0], atol=3e-15)
        np.testing.assert_allclose(prep['free_gates'](4.0, adjoint=True)[i], dual[:, 0], atol=3e-15)
    bare = comb_multi.prepare_propagator(h, bath.RationalBath(r.exponents, r.residues), 4.0, degree=3)
    raw = np.asarray(bare['gates_fwd'][0]).copy()
    raw[0, 1:3] *= np.exp(-4 * 0.003)
    np.testing.assert_allclose(prep['gates_fwd'][0], raw, atol=2e-15)
    markov = comb_multi.prepare_propagator(h, bath.RationalBath([], [], residual=0.003), 4.0, degree=3)
    np.testing.assert_allclose(markov['gates_fwd'][0].reshape(-1), [1.0, np.exp(-0.012), np.exp(-0.012), 1.0])
    assert markov['free_gates'](4000.0)[0].item() == 1
    with pytest.raises(ValueError, match='requires the Bargmann'):
        comb_multi.prepare_propagator(h, r, 4.0, degree=4, basis='wh')


@pytest.mark.parametrize('order', [1, 2])
def test_ren_bath_optical_histories_through_four_ps(order):
    h, model = _drude_model(order)
    prep = comb_multi.prepare_propagator(h, model, 4.0, degree=8)
    g = np.asarray(prep['gates_fwd'][0])
    assert g.shape == (order + 1, 4, 9, 9)
    zero = np.eye(9)[0]
    np.testing.assert_array_equal(g[:, (0, 3), 0, :], np.broadcast_to(zero, (len(g), 2, 9)))
    np.testing.assert_array_equal(prep['gates_bwd'][0], g.conj().swapaxes(-1, -2))
    # Piecewise constant occupation history of each electronic branch. Integrate
    # y' = −νy + c n_k − c* n_b and log F' = −(n_k−n_b)y on each interval.
    c = np.asarray(model.residues)
    for wait in (0, 500, 2000, 4000):
        for pop in (0, 3):
            for detection in (1, 2):
                history = ((2, 40), (pop, wait), (detection, 40))
                state = np.tile(zero, (len(c), 1)).astype(complex)
                for q, t in history:
                    state = np.einsum('mij,mj->mi', np.linalg.matrix_power(g[:, q], t // 4), state)
                oracle = _gaussian_influence(model.exponents, c, c.conj(), history)
                np.testing.assert_allclose(np.prod(state[:, 0]), oracle, atol=2e-9, rtol=0.0)


def test_pade_drude_influence_converges_to_independent_positive_thermal_quadrature():
    # At detection after an excited-state wait, phase correlations probe both
    # imaginary and real parts of C. Bins sample the continuum directly.
    history = ((2, 40), (3, 4000), (1, 40))
    refs = []
    for n, cutoff in [(16384, 32000.0), (32768, 64000.0)]:
        _, modes = _drude_model(2, quadrature_bins=n, cutoff_cm=cutoff)
        w = modes['freq']
        beta_w = w / (bath.KB_CM_PER_K * 77)
        occupation = np.exp(-beta_w) / -np.expm1(-beta_w)
        area = modes['hr'] * (bath.CM_TO_RAD_FS * w) ** 2
        rates = 1j * bath.CM_TO_RAD_FS * np.r_[-w, w]
        a, b = area * (1 + occupation), area * occupation
        refs.append(_gaussian_influence(rates, np.r_[a, b], np.r_[b, a], history))
    assert abs(refs[0] - refs[1]) < 2e-5
    errors = []
    for order in (1, 2, 6):
        model = bath.RationalBath.brownian_pade(77.0, order, drude=[(35.0, 53.088376681854974)])
        value = _gaussian_influence(model.exponents, model.residues, model.residues.conj(), history)
        errors.append(abs(value - refs[1]))
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 3e-5


def test_all_six_rational_pathways_match_native_physical_bath_with_nonzero_wait():
    h = np.array([[20.0, 55.0], [55.0, -14.0]])
    mu = np.array([[1.0, 0.13j], [0.6 + 0.2j, 0.3], [0.45, 1.0], [0.9j, 0.22]])
    w, rate, S, T = 160.0, 14.0, 0.09, 210.0
    kt = bath.KB_CM_PER_K * T
    cm = bath.CM_TO_RAD_FS
    nb = 1 / np.expm1(w / kt)
    r = bath.RationalBath(
        cm * np.array([-rate / 2 - 1j * w, -rate / 2 + 1j * w]), cm**2 * S * w**2 * np.array([nb + 1, nb])
    )
    p = dict(freq=[w], rate=[rate], hr=[S], temp=[T])
    opts = dict(
        degree=4,
        arm_rank=6,
        back_rank=6,
        k_exp=2,
        krylov_dim=6,
        observability='full',
        bundle_rank=6,
        q_samples=2,
        t2_pilot_samples=2,
        t3_pilot_samples=1,
    )

    def run(model, basis):
        return spectroscopy.solve_2des(h, model, mu, 1, 2, 1, 3.0, basis=basis, **opts)[3]

    y = run(r, 'bargmann')
    for basis, tol in [('bargmann', 5e-10), ('wh', 3e-7)]:
        ref = run(p, basis)
        for k in ref:
            np.testing.assert_allclose(y[k], ref[k], rtol=0.0, atol=tol)


def test_ren_clean_source_and_rotational_pairings():
    ctrl = Path(__file__).resolve().parents[1] / 'benchmarks' / 'fmo7_2des' / 'reference_data' / 'ren_clean_time_controls.npz'
    if not ctrl.is_file():
        pytest.skip('Optional third-party fmo7_2des control archive not bundled in public release.')
    from benchmarks.fmo7_2des.ren import ren_model
    h, mu, _, frame, label = ren_model(2)
    with np.load(ctrl) as data:
        raw = data['response_' + label][:, :, :, 0, 0, 0]
    # Independent t=0 contraction of the ground, single, and hard-core pair
    # dipole matrices. Mixed projector order matters for the weak DC channel.
    diag = np.sum(mu * mu, axis=1)
    total = np.sum(diag)
    paired = np.linalg.norm(mu.T @ mu) ** 2
    np.testing.assert_allclose(raw[:, 0, 0], [paired, total**2, paired], rtol=1.5e-7)
    np.testing.assert_allclose(raw[:, 1, 0], [paired, paired, total**2], rtol=1.5e-7)
    assert len(h) == 7 and frame == 12300.0
