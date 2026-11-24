"""Exact Python port of Graham Fleming's HybridRates_V30.m (Modified Redfield + Generalized Forster).

Matches RateMatrixGeneration/{HybridRates_V30,ModifiedRedfield_VIJt_V20,CalculateG_Aki_V20,
SpectralDensity_Generalized,SpectralDensity_GenVibration,eigDom}.m verbatim so we have an
exact 1-to-1 apples-to-apples Modified Redfield + Generalized Forster baseline on the exact
37-site PSII Core Hamiltonian and bath (both B777-only and B777 + 48 Chl-a vibrations).
"""
import math
import numpy as np
from scipy.linalg import expm

from benchmarks.psii.models import HBAR_CM_FS, KB_CM_PER_K, load_psii_core_raw

KB_FLEMING = 0.6949948  # exact constant in Fleming MATLAB


def _x_sd_renger(w_rad, s1, s2, w1_cm, w2_cm, s0):
    w1 = w1_cm / HBAR_CM_FS
    w2 = w2_cm / HBAR_CM_FS
    f7 = 2.0 * math.factorial(7)
    j = s0 / (s1 + s2) * (
        s1 / (f7 * w1**4) * (w_rad**3) * np.exp(-np.sqrt(w_rad / w1))
        + s2 / (f7 * w2**4) * (w_rad**3) * np.exp(-np.sqrt(w_rad / w2))
    )
    return (np.pi * HBAR_CM_FS) * (w_rad**2) * j


def _x_sd_vib_udbo(w_rad, vib_freq_cm, vib_s, vib_gamma_rad):
    """Exact port of SpectralDensity_GenVibration.m ('UDBrownO' branch)."""
    out = np.zeros_like(w_rad)
    for wj_cm, sj, gj in zip(vib_freq_cm, vib_s, vib_gamma_rad):
        wj = wj_cm / HBAR_CM_FS
        # Novoderezhkin UDBO: X''(w) = 2 * hbar * (sj * wj) * wj^2 * w * gj / ((wj^2 - w^2)^2 + w^2 * gj^2)
        lam_j = sj * wj  # rad/fs
        if gj <= 0.0:
            gj = 1e-4
        out += 2.0 * HBAR_CM_FS * lam_j * (wj**2) * (w_rad * gj) / ((wj**2 - w_rad**2)**2 + (w_rad * gj)**2)
    return out


def _lineshape_g(x_sd, w_rad, t_fs, temp_k):
    """Exact port of CalculateG_Aki_V20.m -> (g, gd, gdd, lam_cm)."""
    coth = 1.0 / np.tanh(HBAR_CM_FS * w_rad / (2.0 * KB_FLEMING * temp_k))
    pref = x_sd / (HBAR_CM_FS * np.pi * (w_rad**2))
    wt = w_rad[:, None] * t_fs[None, :]
    cos_wt, sin_wt = np.cos(wt), np.sin(wt)
    g_s = np.trapezoid((pref * coth)[:, None] * (1.0 - cos_wt), w_rad, axis=0)
    g_x = 1j * np.trapezoid(pref[:, None] * (sin_wt - wt), w_rad, axis=0)
    gd_s = np.trapezoid((pref * coth * w_rad)[:, None] * sin_wt, w_rad, axis=0)
    gd_x = 1j * np.trapezoid((pref * w_rad)[:, None] * (cos_wt - 1.0), w_rad, axis=0)
    gdd_s = np.trapezoid((pref * coth * w_rad**2)[:, None] * cos_wt, w_rad, axis=0)
    gdd_x = -1j * np.trapezoid((pref * w_rad**2)[:, None] * sin_wt, w_rad, axis=0)
    lam_cm = float(HBAR_CM_FS * np.trapezoid(x_sd / (HBAR_CM_FS * np.pi * w_rad), w_rad))
    return g_s + g_x, gd_s + gd_x, gdd_s + gdd_x, lam_cm


def compute_fleming_hybrid_rates(h_site, flags, doms, temp_k=300.0, *, include_vib48=False, vib48=None, j_weak=15.0):
    """Compute exact Fleming Modified Redfield + Generalized Forster exciton rate matrix K_exc (ps^-1)."""
    n = h_site.shape[0]
    w_cm = np.arange(0.1, 2000.05, 0.25)  # 0.25 cm^-1 fine grid (identical to 0.1 cm^-1 to <1e-4)
    w_rad = w_cm / HBAR_CM_FS
    t_fs = np.arange(0.0, 2000.05, 0.5)

    # Site-type lineshapes: type A (RC, s0=0.65) and type B (CP47/CP43, s0=0.50)
    x_vib = np.zeros_like(w_rad)
    if include_vib48:
        if vib48 is None:
            _, _, _, _, _, vib48 = load_psii_core_raw()
        x_vib = _x_sd_vib_udbo(w_rad, vib48[:, 0], vib48[:, 1], vib48[:, 2])

    g_rc, gd_rc, gdd_rc, lam_rc = _lineshape_g(_x_sd_renger(w_rad, 0.8, 0.5, 0.5323, 1.9357, 0.65) + x_vib, w_rad, t_fs, temp_k)
    g_ant, gd_ant, gdd_ant, lam_ant = _lineshape_g(_x_sd_renger(w_rad, 0.8, 0.5, 0.5323, 1.9357, 0.50) + x_vib, w_rad, t_fs, temp_k)

    is_rc = np.isin(flags, [1, 2])
    g_site = np.where(is_rc[:, None], g_rc[None, :], g_ant[None, :])
    gd_site = np.where(is_rc[:, None], gd_rc[None, :], gd_ant[None, :])
    gdd_site = np.where(is_rc[:, None], gdd_rc[None, :], gdd_ant[None, :])
    lam_site = np.where(is_rc, lam_rc, lam_ant)

    # Domain diagonalization (exact eigDom.m: drop couplings with |V| < j_weak inside domain diag!)
    h_strong = h_site.copy()
    off = np.abs(h_strong) < j_weak
    np.fill_diagonal(off, False)
    h_strong[off] = 0.0

    u_exc = np.zeros((n, n), dtype=np.float64)
    e_exc = np.zeros(n, dtype=np.float64)
    dom_exc = np.zeros(n, dtype=int)
    pos = 0
    for d in np.unique(doms):
        idx = np.where(doms == d)[0]
        ev, ec = np.linalg.eigh(h_strong[np.ix_(idx, idx)])
        u_exc[np.ix_(idx, np.arange(pos, pos + len(idx)))] = ec
        e_exc[pos:pos + len(idx)] = ev
        dom_exc[pos:pos + len(idx)] = int(d)
        pos += len(idx)

    # Excitonic lineshapes g_I(t) = sum_m U_{mI}^4 g_m(t)
    u4 = u_exc**4
    g_exc = u4.T @ g_site
    lam_exc = u4.T @ lam_site

    e_ref = float(np.mean(e_exc))
    a_t = np.exp(-1j * ((e_exc - e_ref) / HBAR_CM_FS)[:, None] * t_fs[None, :] - g_exc)
    f_t = np.exp(-1j * ((e_exc - e_ref - 2.0 * lam_exc) / HBAR_CM_FS)[:, None] * t_fs[None, :] - np.conj(g_exc))

    v_site = h_site - np.diag(np.diag(h_site))
    v_ij = np.abs(u_exc.T @ v_site @ u_exc)**2
    lam_rad = lam_site / HBAR_CM_FS

    k_fs = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if dom_exc[i] == dom_exc[j]:
                # Exact Modified Redfield (ModifiedRedfield_VIJt_V20.m, I=final, J=initial)
                ui, uj = u_exc[:, i], u_exc[:, j]
                u_jjii = (uj**2) * (ui**2)
                u_jjji = (uj**3) * ui
                u_jiii = uj * (ui**3)
                l_jjii = float(np.sum(u_jjii * lam_rad))
                l_jjji = float(np.sum(u_jjji * lam_rad))
                g_jjii = u_jjii @ g_site
                gdd_jjii = u_jjii @ gdd_site
                gd_jjji = u_jjji @ gd_site
                gd_jiii = u_jiii @ gd_site
                v_ijt = np.exp(2.0 * g_jjii + 2j * l_jjii * t_fs) * (
                    gdd_jjii - (gd_jjji - gd_jiii + 2j * l_jjji)**2
                )
                k_fs[i, j] = float(2.0 * np.real(np.trapezoid(a_t[i] * np.conj(f_t[j]) * v_ijt, t_fs)))
            else:
                # Exact Generalized Forster
                k_fs[i, j] = float(2.0 * np.real(np.trapezoid(a_t[i] * np.conj(f_t[j]) * (v_ij[i, j] / HBAR_CM_FS**2), t_fs)))

    k_fs = np.maximum(k_fs, 0.0)
    np.fill_diagonal(k_fs, 0.0)
    np.fill_diagonal(k_fs, -np.sum(k_fs, axis=0))
    return dict(k_ps=k_fs * 1000.0, u_exc=u_exc, e_exc=e_exc, lam_exc=lam_exc, dom_exc=dom_exc)


def propagate_hybrid_rates(rate_res, rho0_site, times_fs):
    """Propagate initial site density matrix under Fleming's exciton rate matrix -> site populations (T, N)."""
    u = rate_res['u_exc']
    # Project initial site state onto exciton populations p_I(0) = (U^T rho0 U)_{II}
    p0 = np.real(np.einsum('mi,mn,ni->i', u, rho0_site, u))
    k_fs = rate_res['k_ps'] / 1000.0
    u2 = u**2  # site population from exciton population: p_m(t) = sum_I U_{mI}^2 p_I(t)
    pops = np.zeros((len(times_fs), len(p0)), dtype=np.float64)
    for idx, t in enumerate(times_fs):
        pt = expm(k_fs * float(t)) @ p0
        pops[idx] = u2 @ pt
    return pops
