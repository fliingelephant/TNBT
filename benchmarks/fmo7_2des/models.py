"""Canonical 2DES benchmark models (Lieberherr 2025 / Hein 2012 / Lorenzoni 2025 FMO7)."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

CM_TO_RAD_FS = 1.8836515661233488e-4
KB_CM_PER_K = 0.6950348

# Exact 7-site FMO Hamiltonian (Adolphs & Renger 2006 / Hein 2012 / Lieberherr 2025 Eq. 13)
# Diagonal offset +12210 cm^-1 (relative to 0 = 12210 cm^-1)
FMO7_H = np.array([
    [200.0, -87.7,   5.5,  -5.9,   6.7, -13.7,  -9.9],
    [-87.7, 320.0,  30.8,   8.2,   0.7,  11.8,   4.3],
    [  5.5,  30.8,   0.0, -53.5,  -2.2,  -9.6,   6.0],
    [ -5.9,   8.2, -53.5, 110.0, -70.7, -17.0, -63.3],
    [  6.7,   0.7,  -2.2, -70.7, 270.0,  81.1,  -1.3],
    [-13.7,  11.8,  -9.6, -17.0,  81.1, 420.0,  39.7],
    [ -9.9,   4.3,   6.0, -63.3,  -1.3,  39.7, 230.0],
], dtype=np.float64) + 12210.0 * np.eye(7)

# Exact 7-site FMO transition dipole unit vectors (Hein 2012 / Lieberherr 2025 Eqs. 14-20)
FMO7_DIPOLES = np.array([
    [-0.7410, -0.5606, -0.3696],
    [-0.8571,  0.5038, -0.1073],
    [-0.1971,  0.9574, -0.2110],
    [-0.7992, -0.5336, -0.2766],
    [-0.7396,  0.6558,  0.1641],
    [-0.1350, -0.8792,  0.4569],
    [-0.4951, -0.7083, -0.5031],
], dtype=np.float64)

# Exact 2-site biexciton model (Lieberherr 2025 SI Sec. S4.A)
BIEXCITON_H = np.array([[-50.0, 100.0], [100.0, 50.0]], dtype=np.float64)
BIEXCITON_MU = np.array([1.0, -0.2], dtype=np.float64)

# Exact 31-Lorentzian 77 K FMO full structured bath (Lorenzoni et al. 2025, Zenodo 16894519)
FMO7_BATH_77K_31L = dict(
    freq=np.array([
        37.6, 66.9, 112.1, 188.9, 245.4, 286.2, 327.1, 369.0, 416.6, 480.6,
        546.9, 579.1, 637.5, 676.6, 724.2, 767.3, 812.0, 855.1, 898.0, 941.2,
        979.9, 1047.1, 1124.2, 1174.8, 1216.2, 1289.5, 1350.1, 1383.5, 1430.9, 1503.2, 1544.9,
    ], dtype=np.float64),
    rate=np.array([
        3.9, 13.0, 38.9, 46.4, 8.4, 21.8, 12.0, 22.4, 48.9, 1.0,
        12.0, 24.2, 24.0, 18.0, 18.0, 21.2, 23.9, 15.8, 18.0, 19.4,
        26.8, 26.1, 27.6, 21.8, 11.0, 10.8, 12.6, 12.6, 10.0, 10.0, 9.6,
    ], dtype=np.float64),
    hr=np.array([
        0.072428328, 0.058345042, 0.0522087531, 0.0840973364, 0.012071388,
        0.0242433709, 0.0026557054, 0.0091943739, 0.0084600311, 0.0011467819,
        0.0040841529, 0.0145862605, 0.011518116, 0.0046575439, 0.0223320678,
        0.0364354728, 0.0093553257, 0.0069511076, 0.0075647365, 0.0030983229,
        0.005995456, 0.0038427252, 0.0080375325, 0.0300678156, 0.0053013512,
        0.0056232549, 0.0080978894, 0.0049492691, 0.0019113031, 0.0029685555, 0.0029333473,
    ], dtype=np.float64),
    temp=np.array([80.5, 69.0, 63.0, 58.0] + [0.0] * 27, dtype=np.float64),
)

# Exact 1-mode thermal Brownian FMO bath for zero-fit-error 1-to-1 HEOM vs TNBT proof
FMO7_BATH_1MODE_300K = dict(
    freq=np.array([106.0], dtype=np.float64),
    rate=np.array([150.0], dtype=np.float64),
    hr=np.array([0.35], dtype=np.float64),
    temp=np.array([300.0], dtype=np.float64),
)


def fit_debye_cptp(lam, wc, temp_k=300.0, *, uv_cut=2000.0, n_grid=60, t_max=600.0, alpha_cap=1.3):
    """Strictly CPTP T=0 +/-omega sinh-grid NNLS fit to regularized Debye bath.

    Spectral density: J(w) = 2 * lam_eff * w * wc / (w^2 + wc^2) * uv_cut^2 / (w^2 + uv_cut^2),
    with lam_eff = lam * (uv_cut + wc) / uv_cut so (1/pi) int_0^inf J(w)/w dw = lam exactly.
    """
    kT = KB_CM_PER_K * temp_k
    lam_eff = lam * (uv_cut + wc) / uv_cut
    ws = np.linspace(-3000.0, 20000.0, 50001)
    x = ws / kT
    jw = 2.0 * lam_eff * ws * wc / (ws**2 + wc**2) * (uv_cut**2 / (ws**2 + uv_cut**2))
    sw = np.where(
        np.abs(x) < 1e-6,
        (2.0 * lam_eff / wc) * kT / np.pi,
        (jw / np.pi) / np.where(np.abs(x) < 1e-6, 1.0, 1.0 - np.exp(-x)),
    )
    ts = np.unique(np.concatenate([
        np.linspace(0.0, 10.0, 41),
        np.linspace(10.0, 80.0, 71),
        np.linspace(80.0, t_max, 91),
    ]))
    t_rad = ts * CM_TO_RAD_FS
    c_ex = np.trapezoid(sw[:, None] * np.exp(-1j * ws[:, None] * t_rad[None, :]), ws, axis=0)

    u = np.linspace(-3.0, 5.1, n_grid)
    wg = 75.0 * np.sinh(u)
    gg = np.maximum(35.0, 1.05 * np.gradient(wg))
    phi = np.exp((-0.5 * gg[None, :] - 1j * wg[None, :]) * t_rad[:, None])
    wt = 1.0 + 2.0 * (ts / t_max)
    lam_row = wg / (wg**2 + (0.5 * gg)**2)
    c2, _ = nnls(
        np.vstack([
            phi.real * wt[:, None] / abs(c_ex[0]),
            phi.imag * wt[:, None] / abs(c_ex[0]),
            2.0 * lam_row[None, :] / lam,
        ]),
        np.concatenate([c_ex.real * wt / abs(c_ex[0]), c_ex.imag * wt / abs(c_ex[0]), [2.0]]),
    )
    nz = c2 > 1e-3 * np.max(c2)
    wf, gf, c2f = wg[nz], gg[nz], c2[nz]

    c_fit = np.sum(c2f[:, None] * np.exp((-0.5 * gf[:, None] - 1j * wf[:, None]) * t_rad[None, :]), axis=0)
    diag = dict(
        lam_fit=float(np.sum(c2f * wf / (wf**2 + (0.5 * gf)**2))),
        err_rel=float(np.max(np.abs(c_fit - c_ex)) / abs(c_ex[0])),
        l2_rel=float(np.linalg.norm(c_fit - c_ex) / np.linalg.norm(c_ex)),
    )

    # Split high-displacement modes so Bargmann degree D=6 is exact!
    w_s, g_s, c_s = [], [], []
    for wk, gk, ck2 in zip(wf, gf, c2f):
        ck = np.sqrt(ck2)
        alpha = np.sqrt(2.0) * ck / np.hypot(wk, 0.5 * gk)
        k = max(1, int(np.ceil((alpha / alpha_cap) ** 2)))
        w_safe = wk if abs(wk) >= 1.0 else (1.0 if wk >= 0.0 else -1.0)
        for _ in range(k):
            w_s.append(w_safe)
            g_s.append(gk)
            c_s.append(ck / np.sqrt(k))
    w_s, g_s, c_s = np.asarray(w_s), np.asarray(g_s), np.asarray(c_s)
    diag['n_modes'] = int(len(w_s))
    return dict(freq=w_s, rate=g_s, hr=(c_s / w_s) ** 2, temp=np.zeros_like(w_s)), diag


# Exact 8-site C. tepidum WT Reduced FMO Hamiltonian used by Higgins et al. PNAS 2021
# (BBA-Bioenergetics 2018; extracted directly from Dryad FMO_hamiltonian_redfield_191217_maps_manualchange.m)
_FMO8_OFF = np.array([
    [0.0, -87.0,   4.2,  -5.2,   5.5, -14.0,  -6.1, 21.0],
    [0.0,   0.0,  28.0,   6.9,   1.5,   8.7,   4.5,  4.2],
    [0.0,   0.0,   0.0, -54.0,  -0.2,  -7.6,   1.2,  0.6],
    [0.0,   0.0,   0.0,   0.0, -62.0, -16.0, -51.0, -1.3],
    [0.0,   0.0,   0.0,   0.0,   0.0,  60.0,   1.7,  3.3],
    [0.0,   0.0,   0.0,   0.0,   0.0,   0.0,  29.0, -7.9],
    [0.0,   0.0,   0.0,   0.0,   0.0,   0.0,   0.0, -9.3],
    [0.0,   0.0,   0.0,   0.0,   0.0,   0.0,   0.0,  0.0],
], dtype=np.float64)
FMO8_HIGGINS_H = (
    np.diag([12461.0, 12486.0, 12151.0, 12316.0, 12458.0, 12614.0, 12368.0, 12460.0])
    + _FMO8_OFF + _FMO8_OFF.T
)

# Exact 8-site C. tepidum Qy transition dipole unit vectors from PDB 3ENI (NB -> ND).
# BChl 8 (residue 378) is mapped via crystallographic SMTRY op 5 into the biological
# monomer (dist(BChl 1, BChl 8) = 12.65 A; matches all 7 dipole-dipole coupling signs in FMO8_HIGGINS_H).
FMO8_HIGGINS_DIPOLES = np.vstack([
    FMO7_DIPOLES,
    np.array([[-0.5533, -0.1384, 0.8214]], dtype=np.float64),
])

# Higgins et al. PNAS 2021 experimental static disorder (FWHM = 75 cm^-1 on site 3, 125 cm^-1 on others)
FMO7_HIGGINS_SIGMA = np.array([125.0, 125.0, 75.0, 125.0, 125.0, 125.0, 125.0], dtype=np.float64) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
FMO8_HIGGINS_SIGMA = np.array([125.0, 125.0, 75.0, 125.0, 125.0, 125.0, 125.0, 125.0], dtype=np.float64) / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def fit_higgins_lognormal_cptp(
    S=0.4, vc=45.0, sigma=0.85, temp_k=77.0, *,
    S_vib=0.014, vib_freq=260.0, vib_fwhm=20.0, t_max=600.0, alpha_cap=1.0,
):
    """Strictly CPTP T=0 +/-omega NNLS fit to verbatim Higgins et al. PNAS 2021 spectral density.

    Directly reproduces `jfun1` (site 3: vc=38, sigma=0.7) and `jfun_high` (other sites: vc=45, sigma=0.85)
    from Dryad `FMO_hamiltonian_redfield_191217_maps_manualchange.m`:
        J(w) = pi * w^2 * S * [lognormal(w; vc, sigma) + S_vib * exp(-(w - vib_freq)^2 / (2*vib_sd^2))].
    """
    kT = KB_CM_PER_K * temp_k
    vib_sd = vib_fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    ws = np.linspace(-1500.0, 2500.0, 40001)
    wa = np.abs(ws)
    safe_wa = np.where(wa > 1e-6, wa, 1.0)
    ln_part = np.where(
        wa > 1e-6,
        (1.0 / (sigma * safe_wa * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * (np.log(safe_wa / vc) / sigma) ** 2),
        0.0,
    )
    vb_part = np.where(wa > 1e-6, S_vib * np.exp(-0.5 * ((wa - vib_freq) / vib_sd) ** 2), 0.0)
    jfun_abs = S * (ln_part + vb_part)
    jw_over_pi = np.sign(ws) * (ws ** 2) * jfun_abs
    x = ws / kT
    sw = np.where(
        np.abs(x) < 1e-5,
        0.0,
        jw_over_pi / np.where(np.abs(x) < 1e-5, 1.0, 1.0 - np.exp(-np.clip(x, -500.0, 500.0))),
    )
    lam_ex = float(np.trapezoid(ws[ws > 0] * jfun_abs[ws > 0], ws[ws > 0]))

    ts = np.unique(np.concatenate([
        np.linspace(0.0, 20.0, 41),
        np.linspace(20.0, 150.0, 66),
        np.linspace(150.0, t_max, 91),
    ]))
    t_rad = ts * CM_TO_RAD_FS
    c_ex = np.trapezoid(sw[:, None] * np.exp(-1j * ws[:, None] * t_rad[None, :]), ws, axis=0)

    wg1 = np.unique(np.concatenate([-np.geomspace(6.0, 350.0, 30)[::-1], np.geomspace(6.0, 1000.0, 60)]))
    gg1 = np.maximum(14.0, 1.15 * np.gradient(wg1))
    wg2 = np.concatenate([
        np.linspace(vib_freq - 32.0, vib_freq + 32.0, 17),
        np.linspace(-vib_freq - 24.0, -vib_freq + 24.0, 7),
    ])
    gg2 = np.zeros_like(wg2)
    wg3 = np.unique(np.concatenate([-np.geomspace(15.0, 180.0, 16)[::-1], np.geomspace(15.0, 300.0, 24)]))
    gg3 = np.maximum(25.0, 2.0 * np.gradient(wg3))
    wg = np.concatenate([wg1, wg2, wg3])
    gg = np.concatenate([gg1, gg2, gg3])

    phi = np.exp((-0.5 * gg[None, :] - 1j * wg[None, :]) * t_rad[:, None])
    wt = 1.0 + 1.5 * (ts / t_max)
    lam_row = wg / (wg ** 2 + (0.5 * gg) ** 2)
    c2, _ = nnls(
        np.vstack([
            phi.real * wt[:, None] / abs(c_ex[0]),
            phi.imag * wt[:, None] / abs(c_ex[0]),
            2.0 * lam_row[None, :] / lam_ex,
        ]),
        np.concatenate([c_ex.real * wt / abs(c_ex[0]), c_ex.imag * wt / abs(c_ex[0]), [2.0]]),
    )
    nz = c2 > 5e-4 * np.max(c2)
    wf, gf, c2f = wg[nz], gg[nz], c2[nz]
    c_fit = np.sum(c2f[:, None] * np.exp((-0.5 * gf[:, None] - 1j * wf[:, None]) * t_rad[None, :]), axis=0)
    diag = dict(
        lam_ex=lam_ex,
        lam_fit=float(np.sum(c2f * wf / (wf ** 2 + (0.5 * gf) ** 2))),
        err_rel=float(np.max(np.abs(c_fit - c_ex)) / abs(c_ex[0])),
        l2_rel=float(np.linalg.norm(c_fit - c_ex) / np.linalg.norm(c_ex)),
    )
    w_s, g_s, c_s = [], [], []
    for wk, gk, ck2 in zip(wf, gf, c2f):
        ck = np.sqrt(ck2)
        alpha = np.sqrt(2.0) * ck / np.hypot(wk, 0.5 * gk)
        k = max(1, int(np.ceil((alpha / alpha_cap) ** 2)))
        w_safe = wk if abs(wk) >= 1.0 else (1.0 if wk >= 0.0 else -1.0)
        for _ in range(k):
            w_s.append(w_safe)
            g_s.append(gk)
            c_s.append(ck / np.sqrt(k))
    w_s, g_s, c_s = np.asarray(w_s), np.asarray(g_s), np.asarray(c_s)
    diag['n_modes'] = int(len(w_s))
    diag['alpha_max'] = float(np.max(np.sqrt(2.0) * c_s / np.hypot(w_s, 0.5 * g_s)))
    return dict(freq=w_s, rate=g_s, hr=(c_s / w_s) ** 2, temp=np.zeros_like(w_s)), diag


def fmo8_higgins_verbatim_baths(temp_k=77.0, t_max=600.0):
    """Exact 8-site heterogeneous baths from Higgins PNAS 2021 (site 3 distinct from other 7 sites)."""
    b_s3, d_s3 = fit_higgins_lognormal_cptp(S=0.4, vc=38.0, sigma=0.7, temp_k=temp_k, t_max=t_max)
    b_ot, d_ot = fit_higgins_lognormal_cptp(S=0.4, vc=45.0, sigma=0.85, temp_k=temp_k, t_max=t_max)
    baths = [b_s3 if s == 2 else b_ot for s in range(8)]
    return baths, dict(site3=d_s3, other=d_ot)


def disorder_hamiltonian(h_base, sigma_cm=35.0, seed=0):
    """Add i.i.d. Gaussian static site-energy disorder to diagonal (scalar or per-site array)."""
    if seed < 0:
        return h_base.copy()
    sig = np.asarray(sigma_cm, dtype=np.float64)
    if np.all(sig <= 0.0):
        return h_base.copy()
    rng = np.random.default_rng(int(seed))
    h = np.array(h_base, dtype=np.float64, copy=True)
    h[np.diag_indices_from(h)] += rng.normal(0.0, sig, size=h.shape[0])
    return h


def spectrum_metrics(w1, w3, s_abs, s_ref, window=None):
    """Normalized 2DES spectrum RMSE matching Lieberherr 2025 (normalized by max|S(t2=0)|)."""
    if window is not None:
        lo, hi = window
        m1 = (w1 >= lo) & (w1 <= hi)
        m3 = (w3 >= lo) & (w3 <= hi)
        s_abs = s_abs[np.ix_(m1, np.arange(s_abs.shape[1]), m3)]
        s_ref = s_ref[np.ix_(m1, np.arange(s_ref.shape[1]), m3)]
    scale = float(np.max(np.abs(s_ref[:, 0, :])))
    diff = (s_abs - s_ref) / scale
    return dict(
        rmse=float(np.sqrt(np.mean(diff ** 2))),
        max_abs=float(np.max(np.abs(diff))),
        per_t2_rmse=[float(np.sqrt(np.mean(diff[:, j, :] ** 2))) for j in range(diff.shape[1])],
    )
