"""GaAs continuum, positive oscillator quadratures, and the collective Dicke ladder."""
import math

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq

from tnbt.bath import CM_TO_RAD_FS, KB_CM_PER_K

# Physical constants (CODATA)
_HBAR_SI = 1.054571817e-34      # J s
_EV_TO_J = 1.602176634e-19      # J / eV
_PS_TO_FS = 1000.0

# Exact GaAs QD parameters from CCTEMPO arXiv:2610.10259 Sec. S4 / Krummheuer PRB 2005
GAAS_PARAMS = dict(
    a_e_m=4.0e-9,
    a_h_m=4.0e-9 / 1.15,
    rho_m=5370.0,       # kg / m^3
    c_s=5110.0,         # m / s
    D_e_eV=7.0,
    D_h_eV=-3.5,
    temp_k=4.0,
)


def j_gaas_rad_ps(w_rad_ps, params=GAAS_PARAMS):
    """Exact GaAs super-Ohmic spectral density J(w) in rad/ps as a function of w in rad/ps.

    Matches CCTEMPO Eq. (S2):
        J(w) = [w^3 / (4 pi^2 rho_m hbar c_s^5)] * (D_e exp(-w^2 a_e^2/(4 c_s^2)) - D_h exp(-w^2 a_h^2/(4 c_s^2)))^2
    with H_I = |e><e| sum_k hbar g_k (b_k + b_k^dag) and J(w) = sum_k |g_k|^2 delta(w - w_k).
    """
    w_s = np.asarray(w_rad_ps, dtype=np.float64) * 1e12  # rad / s
    a_e, a_h = params['a_e_m'], params['a_h_m']
    rho_m, c_s = params['rho_m'], params['c_s']
    d_e = params['D_e_eV'] * _EV_TO_J
    d_h = params['D_h_eV'] * _EV_TO_J
    pref = 1.0 / (4.0 * math.pi**2 * rho_m * _HBAR_SI * (c_s ** 5))
    form = d_e * np.exp(-w_s**2 * a_e**2 / (4.0 * c_s**2)) - d_h * np.exp(-w_s**2 * a_h**2 / (4.0 * c_s**2))
    j_rad_s = pref * (w_s ** 3) * (form ** 2)
    return j_rad_s * 1e-12  # rad / ps


def _bath_response(times, w, weights, temp_k):
    """Discrete C(t) and independent-boson coherence for positive weights g²."""
    coth = (1. / np.tanh(w / (2 * _PS_TO_FS * CM_TO_RAD_FS * KB_CM_PER_K * temp_k))
            if temp_k else np.ones_like(w))
    thermal = weights * coth
    displacement = thermal / w**2
    times = np.asarray(times, dtype=float)
    corr = np.empty(len(times), dtype=complex)
    coherence = np.empty(len(times))
    # Bound the temporary Fourier grid independently of the observation horizon.
    block = max(1, 262144 // len(w))
    for start in range(0, len(times), block):
        indices = slice(start, start + block)
        phase = times[indices, None] * w
        cosine = np.cos(phase)
        corr[indices] = (cosine * thermal).sum(1) - 1j * (np.sin(phase) * weights).sum(1)
        coherence[indices] = np.exp(-((1. - cosine) * displacement).sum(1))
    return corr, coherence, dict(lam_rad_ps=float(np.sum(weights / w)),
                                 zpl_weight=float(np.exp(-displacement.sum())))


def exact_gaas_bcf(t_ps, temp_k=4.0, params=GAAS_PARAMS, w_max_rad_ps=25.0, n_quad=None):
    """Continuum quadrature in ps. Resolve the fastest frequency oscillations at the last time."""
    times = np.asarray(t_ps, dtype=float)
    if n_quad is None:
        n_quad = max(2048, math.ceil(w_max_rad_ps * (max(abs(times), default=0.) + 20.) / np.pi))
    dw = w_max_rad_ps / n_quad
    w = (np.arange(n_quad) + .5) * dw
    return _bath_response(times, w, j_gaas_rad_ps(w, params) * dw, temp_k)


def gaas_midpoint_bath(t_max_ps, temp_k=4.0, w_max_rad_ps=10.5, margin_ps=8.0,
                       params=GAAS_PARAMS, *, n_modes=None):
    """Positive thermal oscillator grid for the specified observation window."""
    if n_modes is None:
        n_modes = max(16, math.ceil((t_max_ps + margin_ps) * w_max_rad_ps / (2 * np.pi)))
    if n_modes < 1 or w_max_rad_ps <= 0 or temp_k < 0 or t_max_ps <= 0:
        raise ValueError('The bath needs positive duration, bandwidth and size, and T ≥ 0.')
    dw = w_max_rad_ps / n_modes
    w = (np.arange(n_modes) + .5) * dw
    weights = j_gaas_rad_ps(w, params) * dw
    freq = w / (_PS_TO_FS * CM_TO_RAD_FS)
    return dict(freq=freq, rate=np.zeros(n_modes), hr=weights / w**2, temp=np.full_like(freq, temp_k))


def discretize_gaas_midpoint(t_max_ps, temp_k=4.0, w_max_rad_ps=10.5, margin_ps=8.0,
                             params=GAAS_PARAMS, *, n_modes=None):
    """Build the positive oscillator grid and verify its response against the continuum."""
    bath = gaas_midpoint_bath(t_max_ps, temp_k, w_max_rad_ps, margin_ps, params, n_modes=n_modes)
    n_modes = len(bath['freq'])
    dw = w_max_rad_ps / n_modes
    w = bath['freq'] * (_PS_TO_FS * CM_TO_RAD_FS)
    weights = bath['hr'] * w**2
    # Sample the finite-band correlation at least twice per shortest period.
    ts = np.linspace(0., t_max_ps, max(2, math.ceil(t_max_ps * w_max_rad_ps / np.pi) + 1))
    ts = np.union1d(ts, [25.]) if t_max_ps >= 25. else ts
    corr, coh, quadrature = _bath_response(ts, w, weights, temp_k)
    ref, ref_coh, continuum = exact_gaas_bcf(ts, temp_k=temp_k, params=params)
    diag = dict(n_modes=int(n_modes), w_max_rad_ps=w_max_rad_ps, verified_through_ps=t_max_ps,
                sign_reversal_ps=2 * np.pi / dw, t_rec_ps=4 * np.pi / dw,
                c0_per_ps2=float(corr[0].real), max_bcf_err_rel=float(np.abs(corr-ref).max() / abs(ref[0])),
                max_ibm_err=float(np.abs(coh-ref_coh).max()), ibm_end_fit=float(coh[-1]),
                ibm_end_exact=float(ref_coh[-1]), lam_exact_rad_ps=continuum['lam_rad_ps'],
                lam_fit_rad_ps=quadrature['lam_rad_ps'], zpl_exact=continuum['zpl_weight'],
                residual_gamma_phi_inv_ps=0.)
    if t_max_ps >= 25.:
        diag['coherence_25ps'] = float(coh[np.searchsorted(ts, 25.)])
    return bath, diag


def _dicke_generator(n_sites):
    k = np.arange(n_sites + 1, dtype=float)
    rates = k * (n_sites - k + 1)
    return np.diag(-rates) + np.diag(rates[1:], 1), k, rates


def exact_dicke_reference(n_sites, gamma_inv_ps, times_ps):
    """Exact occupation and intensity in ps⁻¹ on the requested time grid."""
    g, k, rates = _dicke_generator(n_sites)
    ts = np.asarray(times_ps, dtype=float) / gamma_inv_ps
    populations = np.empty((len(ts), len(k)))
    if len(ts):
        populations[0] = expm(g * ts[0])[:, -1]
    if len(ts) > 1 and np.allclose(np.diff(ts), ts[1] - ts[0], atol=1e-14, rtol=1e-12):
        step = expm(g * (ts[1] - ts[0]))
        for i in range(1, len(ts)):
            populations[i] = step @ populations[i-1]
    else:
        for i in range(1, len(ts)):
            populations[i] = expm(g * ts[i])[:, -1]
    return populations @ k, (populations @ rates) / gamma_inv_ps


def dicke_peak(n_sites):
    """Global normalized peak I/(NΓ) and its dimensionless delay Γt."""
    if n_sites <= 2:
        return 1., 0.
    g, _, rates = _dicke_generator(n_sites)
    slope = rates @ g
    def derivative(t):
        return slope @ expm(g * t)[:, -1]
    right = 1. / n_sites
    while derivative(right) > 0:
        right *= 2
    t = brentq(derivative, 0., right)
    return float(rates @ expm(g*t)[:, -1] / n_sites), float(t)
