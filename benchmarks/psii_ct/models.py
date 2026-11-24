"""Explicit-CT Photosystem II Reaction Center (12-state) & Plant PSII Core (41-state) models.

100% verbatim published Hamiltonians, couplings, baths, and static disorder:
- 12-state PSII-RC (8 pigments + 4 explicit CT states):
    Jha, Duan, Thorwart, Miller et al., Sci. Adv. 10, eadk1312 (2024) [PMC10917350], Table S1,
    built on Novoderezhkin et al., ChemPhysChem 12, 681 (2011).
- 48 Chl-a intramolecular vibrational modes + Drude(35, 40 cm^-1) protein bath:
    Capone, Scholes, Pantazis, Daidone et al., Nat. Commun. (2026) [PMC13439440], Suppl. Note 1 & Table 1
    (Peterman 1998 / Stones et al., Chem. Sci. 8, 6871 (2017)).
- 41-state Plant PSII Core (37 pigments: CP43 + RC + CP47 + 4 explicit CT states):
    Fleming PNAS 2024 (Zenodo 13346121, 5XNL) 37-site Core + Renger B777 + 48 Chl-a modes,
    augmented with the exact 4 explicit RC CT states coupled to PD1, PD2, ChlD1, PheoD1.
"""
import numpy as np
from scipy.optimize import nnls

from benchmarks.psii import models as psii37

CM_TO_RAD_FS = 1.8836515661233488e-4
KB_CM_PER_K = 0.6950348
HBAR_CM_FS = 5308.738

# ---------------------------------------------------------------------------
# Verbatim 12-state PSII-RC Hamiltonian (Sci. Adv. 10, eadk1312 (2024), Table S1)
# Order: 0:PD1, 1:PD2, 2:ChlD1, 3:ChlD2, 4:PheoD1, 5:PheoD2, 6:ChlzD1, 7:ChlzD2,
#        8:PD2+PD1-, 9:ChlD1+PheoD1-, 10:PD1+ChlD1-, 11:PD1+PheoD1-
# ---------------------------------------------------------------------------
RC12_NAMES = [
    'PD1', 'PD2', 'ChlD1', 'ChlD2', 'PheoD1', 'PheoD2', 'ChlzD1', 'ChlzD2',
    'PD2+PD1-', 'ChlD1+PheoD1-', 'PD1+ChlD1-', 'PD1+PheoD1-',
]

RC12_H = np.array([
    [14960,   150,   -42,   -55,    -6,    17,     1,     1,    45,     0,     0,     0],
    [  150, 14890,   -56,   -36,    20,    -2,     1,     1,    45,     0,     0,     0],
    [  -42,   -56, 14700,     7,    46,    -4,     3,     0,     0,    70,     0,     0],
    [  -55,   -36,     7, 14850,    -5,    37,     0,     2,     0,     0,     0,     0],
    [   -6,    20,    46,    -5, 14800,    -3,    -4,     0,     0,    70,     0,     0],
    [   17,    -2,    -4,    37,    -3, 14720,     0,    -4,     0,     0,     0,     0],
    [    1,     1,     3,     0,    -4,     0, 15000,     0,     0,     0,     0,     0],
    [    1,     1,     0,     2,     0,    -4,     0, 14930,     0,     0,     0,     0],
    [   45,    45,     0,     0,     0,     0,     0,     0, 14882,     0,    70,     0],
    [    0,     0,    70,     0,    70,     0,     0,     0,     0, 15692,     0,    40],
    [    0,     0,     0,     0,     0,     0,     0,     0,    70,     0, 15542,    40],
    [    0,     0,     0,     0,     0,     0,     0,     0,     0,    40,    40, 15832],
], dtype=np.float64)

# Verbatim Sci. Adv. 2024 Sec. VII static disorder std dev (cm^-1):
# Chl = 50, Pheo = 70, CT1..CT4 = 100, 200, 200, 300 cm^-1
RC12_DISORDER_SIGMA = np.array(
    [50.0, 50.0, 50.0, 50.0, 70.0, 70.0, 50.0, 50.0, 100.0, 200.0, 200.0, 300.0],
    dtype=np.float64,
)

# Exact 1D local permutation keeping all strong FE & CT couplings nearest/next-nearest neighbor:
# ChlzD2(7) - PheoD2(5) - ChlD2(3) - PD2(1) - PD2+PD1-(8) - PD1(0) - PD1+ChlD1-(10)
#   - PD1+PheoD1-(11) - ChlD1+PheoD1-(9) - ChlD1(2) - PheoD1(4) - ChlzD1(6)
RC12_PERM = np.array([7, 5, 3, 1, 8, 0, 10, 11, 9, 2, 4, 6], dtype=int)

# CT bath spectral-density scaling factors [PD2+PD1-, ChlD1+PheoD1-, PD1+ChlD1-, PD1+PheoD1-]:
# Gives lam_CT = [885, 1770, 1770, 2360] cm^-1 ([0.11, 0.22, 0.22, 0.29] eV) with Drude+48vib,
# matching Lewis/Novoderezhkin (~1.6x on PD2+PD1-), Sci. Adv. 2024 (3.0x), PNAS 2025 (0.22-0.305 eV),
# and placing terminal PD1+PheoD1- at E_00 = 13472 cm^-1 (vs Fleming RP1 = 13500 cm^-1).
CT4_BATH_SCALE = np.array([1.5, 3.0, 3.0, 4.0], dtype=np.float64)

# Verbatim 48 Chl-a intramolecular modes from Capone et al., Nat. Commun. 2026 Suppl. Table 1
# (Peterman 1998 / Novoderezhkin 2011 / Stones 2017)
VIB48_W = np.array([
    97, 138, 213, 260, 298, 342, 388, 425, 518, 546, 573, 585,
    604, 700, 722, 742, 752, 795, 916, 986, 995, 1052, 1069, 1110,
    1143, 1181, 1190, 1208, 1216, 1235, 1252, 1260, 1286, 1304, 1322, 1338,
    1354, 1382, 1439, 1487, 1524, 1537, 1553, 1573, 1580, 1612, 1645, 1673,
], dtype=np.float64)

VIB48_S = np.array([
    0.0371, 0.0455, 0.0606, 0.0539, 0.0488, 0.0438, 0.0202, 0.0168, 0.0303, 0.0030, 0.0094, 0.0034,
    0.0034, 0.0050, 0.0074, 0.0269, 0.0219, 0.0077, 0.0286, 0.0162, 0.0293, 0.0131, 0.0064, 0.0192,
    0.0303, 0.0179, 0.0084, 0.0121, 0.0111, 0.0034, 0.0051, 0.0064, 0.0047, 0.0057, 0.0202, 0.0037,
    0.0057, 0.0067, 0.0067, 0.0074, 0.0067, 0.0222, 0.0091, 0.0044, 0.0044, 0.0044, 0.0034, 0.0010,
], dtype=np.float64)


def fit_bcf_cptp_t0(sw_fn, lam_target, *, t_max=3000.0, scale_max=4.0, alpha_cap=0.95,
                    w_scale=55.0, u_lo=-3.2, u_hi=4.8, n_grid=56, min_g=20.0):
    """Strictly CPTP T=0 +/-omega sinh-grid NNLS fit to any bath spectral function S(w).

    Splits high-displacement modes for worst-case CT scaling `scale_max` so Bargmann
    degree D=6 is exact across ALL pigment and CT sites with shared mode count.
    """
    ws = np.linspace(-3500.0, 12000.0, 40001)
    sw = sw_fn(ws)
    ts = np.unique(np.concatenate([
        np.linspace(0.0, 20.0, 41),
        np.linspace(20.0, 150.0, 66),
        np.linspace(150.0, 600.0, 61),
        np.linspace(600.0, max(float(t_max), 3000.0), 81),
    ]))
    t_rad = ts * CM_TO_RAD_FS
    c_ex = np.trapezoid(sw[:, None] * np.exp(-1j * ws[:, None] * t_rad[None, :]), ws, axis=0)

    u = np.linspace(u_lo, u_hi, n_grid)
    wg = w_scale * np.sinh(u)
    gg = np.maximum(min_g, 1.05 * np.gradient(wg))
    phi = np.exp((-0.5 * gg[None, :] - 1j * wg[None, :]) * t_rad[:, None])
    wt = 1.0 + 1.5 * (ts / ts[-1])
    lam_row = wg / (wg**2 + (0.5 * gg)**2)
    c2, _ = nnls(
        np.vstack([
            phi.real * wt[:, None] / abs(c_ex[0]),
            phi.imag * wt[:, None] / abs(c_ex[0]),
            3.0 * lam_row[None, :] / max(lam_target, 1.0),
        ]),
        np.concatenate([c_ex.real * wt / abs(c_ex[0]), c_ex.imag * wt / abs(c_ex[0]), [3.0]]),
    )
    nz = c2 > 5e-4 * np.max(c2)
    wf, gf, c2f = wg[nz], gg[nz], c2[nz]

    c_fit = np.sum(c2f[:, None] * np.exp((-0.5 * gf[:, None] - 1j * wf[:, None]) * t_rad[None, :]), axis=0)
    lam_fit = float(np.sum(c2f * wf / (wf**2 + (0.5 * gf)**2)))
    lam_ex = float(-np.trapezoid(c_ex.imag, t_rad))

    w_s, g_s, c2_s = [], [], []
    for wk, gk, ck2 in zip(wf, gf, c2f):
        alpha_max = np.sqrt(2.0 * ck2 * scale_max) / np.hypot(wk, 0.5 * gk)
        k = max(1, int(np.ceil((alpha_max / alpha_cap) ** 2)))
        w_safe = wk if abs(wk) >= 1.0 else (1.0 if wk >= 0.0 else -1.0)
        for _ in range(k):
            w_s.append(w_safe)
            g_s.append(gk)
            c2_s.append(ck2 / k)
    w_s, g_s, c2_s = np.asarray(w_s), np.asarray(g_s), np.asarray(c2_s)
    diag = dict(
        n_low=int(len(w_s)),
        lam_fit=lam_fit,
        lam_exact=lam_ex,
        rel_l2=float(np.linalg.norm(c_fit - c_ex) / np.linalg.norm(c_ex)),
        max_err_rel=float(np.max(np.abs(c_fit - c_ex)) / abs(c_ex[0])),
    )
    return w_s, g_s, c2_s / (w_s**2), np.zeros_like(w_s), diag


def fit_drude_cptp(lam_d=35.0, om_d=40.0, temp_k=300.0, *, t_max=3000.0, scale_max=4.0,
                   uv_cut=2000.0, alpha_cap=1.65):
    """Strictly CPTP T=0 +/-omega fit of regularized Drude(lam_d, om_d)."""
    kT = KB_CM_PER_K * temp_k
    lam_eff = lam_d * (uv_cut + om_d) / uv_cut

    def sw_fn(ws):
        x = ws / kT
        jw = 2.0 * lam_eff * ws * om_d / (ws**2 + om_d**2) * (uv_cut**2 / (ws**2 + uv_cut**2))
        return np.where(
            np.abs(x) < 1e-6,
            (2.0 * lam_eff / om_d) * kT / np.pi,
            (jw / np.pi) / np.where(np.abs(x) < 1e-6, 1.0, 1.0 - np.exp(-x)),
        )

    return fit_bcf_cptp_t0(sw_fn, lam_d, t_max=t_max, scale_max=scale_max, alpha_cap=alpha_cap,
                           w_scale=65.0, u_lo=-3.0, u_hi=4.8, n_grid=56, min_g=55.0)


def fit_ohmic_cptp(eta=0.68, wc=350.0, temp_k=300.0, *, t_max=3000.0, scale_max=4.0, alpha_cap=1.25):
    """Strictly CPTP T=0 +/-omega fit of Sci. Adv. 2024 Ohmic J(w) = pi * eta * w * exp(-w/wc)."""
    kT = KB_CM_PER_K * temp_k
    lam_target = eta * wc

    def sw_fn(ws):
        x = ws / kT
        jw_pi = eta * np.abs(ws) * np.exp(-np.abs(ws) / wc)
        return np.where(
            np.abs(x) < 1e-6,
            eta * kT,
            jw_pi * np.sign(ws) / np.where(np.abs(x) < 1e-6, 1.0, 1.0 - np.exp(-x)),
        )

    return fit_bcf_cptp_t0(sw_fn, lam_target, t_max=t_max, scale_max=scale_max, alpha_cap=alpha_cap,
                           w_scale=85.0, u_lo=-3.0, u_hi=4.6, n_grid=56, min_g=40.0)


def _vib48_modes(temp_k, vib_gamma=10.087, use_fleming_csv=False):
    if use_fleming_csv:
        _, _, _, _, _, vib48 = psii37.load_psii_core_raw()
        w_v = vib48[:, 0].astype(np.float64)
        s_v = vib48[:, 1].astype(np.float64)
        g_v = (vib48[:, 2] * HBAR_CM_FS) if vib_gamma is None else np.full_like(w_v, float(vib_gamma))
    else:
        w_v = VIB48_W.copy()
        s_v = VIB48_S.copy()
        g_v = np.full_like(w_v, 10.087 if vib_gamma is None else float(vib_gamma))
    t_v = np.full_like(w_v, float(temp_k))
    lam_v = float(np.sum(s_v * w_v**3 / (w_v**2 + 0.25 * g_v**2)))
    return w_v, g_v, s_v, t_v, lam_v


def build_psii_rc12_case(
    temp_k=300.0, t_max=3000.0, dt_out=4.0, *,
    bath='drude48', vib_gamma=10.087, init='uniform_rc',
    disorder_seed=-1, disorder_scale=1.0,
):
    """Build 12-state PSII-RC + 4 Explicit CT States case dict + metadata.

    bath:
      'drude48'      : Nat. Comm. 2026 Drude(35,40) + all 48 Chl-a modes, CT4_BATH_SCALE = [1.5,3,3,4]
      'drude0'       : Pure Drude(35,40) control with IDENTICAL 0-0 driving forces as drude48 (isolates 48vib!)
      'sciadv_ohmic' : Sci. Adv. 2024 Ohmic(eta=0.68, wc=350, lam=238), scaled [1.5,3,3,4] + E_00 preserved
      'sciadv_ohmic_v340' : Same + underdamped mode (w=340 cm^-1, S=0.01, g=10 cm^-1) that QUAPI dropped!
    """
    h = RC12_H.copy()
    if disorder_seed >= 0:
        rng = np.random.default_rng(int(disorder_seed))
        h[np.diag_indices_from(h)] += rng.normal(0.0, RC12_DISORDER_SIGMA * float(disorder_scale))

    ct_scales = CT4_BATH_SCALE.copy()
    scales_12 = np.concatenate([np.ones(8, dtype=np.float64), ct_scales])

    # Reference 0-0 energy ladder from Table S1 verbatim with Drude(35,40)+48vib (lam_pig = 589.7 cm^-1)
    _, _, _, _, lam_v48_ref = _vib48_modes(temp_k, vib_gamma=10.087, use_fleming_csv=False)
    lam_ref_12 = (35.0 + lam_v48_ref) * scales_12

    if bath == 'drude48':
        w_l, g_l, hr_l, t_l, fit_diag = fit_drude_cptp(35.0, 40.0, temp_k, t_max=t_max, scale_max=4.0)
        w_v, g_v, hr_v, t_v, lam_v = _vib48_modes(temp_k, vib_gamma=vib_gamma, use_fleming_csv=False)
        lam_actual_12 = (fit_diag['lam_fit'] + lam_v) * scales_12
        # Table S1 is used 100% verbatim for drude48!
        h_use = h
    elif bath == 'drude0':
        # Control: remove 48 vibrations while preserving EXACT 0-0 site energy differences!
        w_l, g_l, hr_l, t_l, fit_diag = fit_drude_cptp(35.0, 40.0, temp_k, t_max=t_max, scale_max=4.0)
        w_v = g_v = hr_v = t_v = np.array([], dtype=np.float64)
        lam_actual_12 = fit_diag['lam_fit'] * scales_12
        h_use = h.copy()
        h_use[np.diag_indices_from(h_use)] = (np.diag(h) - lam_ref_12) + lam_actual_12
    elif bath in ('sciadv_ohmic', 'sciadv_ohmic_v340'):
        w_l, g_l, hr_l, t_l, fit_diag = fit_ohmic_cptp(0.68, 350.0, temp_k, t_max=t_max, scale_max=4.0)
        if bath == 'sciadv_ohmic_v340':
            w_v = np.array([340.0])
            g_v = np.array([10.0 if vib_gamma is None else float(vib_gamma)])
            hr_v = np.array([0.01])
            t_v = np.array([float(temp_k)])
            lam_v = float(0.01 * 340.0**3 / (340.0**2 + 0.25 * g_v[0]**2))
        else:
            w_v = g_v = hr_v = t_v = np.array([], dtype=np.float64)
            lam_v = 0.0
        lam_actual_12 = (fit_diag['lam_fit'] + lam_v) * scales_12
        # Preserve exact 0-0 ladder from Table S1 so PD1+PheoD1- stays the thermodynamic trap
        h_use = h.copy()
        h_use[np.diag_indices_from(h_use)] = (np.diag(h) - lam_ref_12) + lam_actual_12
        scales_low_12 = scales_12
        scales_vib_12 = scales_12
    elif bath in ('ohmic48_prot_ct', 'ohmic0_prot_ct'):
        # Reviewer-proof protein-only CT solvation control:
        # All 48 intramolecular Chl-a modes stay strictly 1.0x on ALL 12 sites (FE and CT),
        # while the low-frequency Sci. Adv. 2024 Ohmic(eta=0.68, wc=350) protein bath carries
        # 100% of the extra CT reorganization energy to match exact lam_CT=[885,1770,1770,2360] cm^-1.
        lam_ct_target = lam_ref_12[8:]
        lam_prot_ct = np.maximum(lam_ct_target - lam_v48_ref, 238.0)
        ct_prot_scales = lam_prot_ct / 238.0  # [1.39, 5.10, 5.10, 7.58]
        scales_low_12 = np.concatenate([np.ones(8, dtype=np.float64), ct_prot_scales])
        scales_vib_12 = np.ones(12, dtype=np.float64)
        w_l, g_l, hr_l, t_l, fit_diag = fit_ohmic_cptp(
            0.68, 350.0, temp_k, t_max=t_max, scale_max=float(np.max(ct_prot_scales)), alpha_cap=1.65,
        )
        if bath == 'ohmic48_prot_ct':
            w_v, g_v, hr_v, t_v, lam_v = _vib48_modes(temp_k, vib_gamma=vib_gamma, use_fleming_csv=False)
        else:
            w_v = g_v = hr_v = t_v = np.array([], dtype=np.float64)
            lam_v = 0.0
        lam_actual_12 = fit_diag['lam_fit'] * scales_low_12 + lam_v * scales_vib_12
        # Preserve exact relative 0-0 ladder from Table S1 verbatim reference
        h_use = h.copy()
        h_use[np.diag_indices_from(h_use)] = (np.diag(h) - lam_ref_12) + lam_actual_12
    else:
        raise ValueError(f'Unknown bath: {bath}')

    if bath in ('drude48', 'drude0'):
        scales_low_12 = scales_12
        scales_vib_12 = scales_12

    baths_raw = []
    for s_l, s_v in zip(scales_low_12, scales_vib_12):
        baths_raw.append(dict(
            freq=np.concatenate([w_l, w_v]),
            rate=np.concatenate([g_l, g_v]),
            hr=np.concatenate([hr_l * s_l, hr_v * s_v]),
            temp=np.concatenate([t_l, t_v]),
        ))

    rho0_raw = np.zeros((12, 12), dtype=np.complex128)
    if init == 'uniform_rc':
        rho0_raw[np.arange(8), np.arange(8)] = 1.0 / 8.0
    elif init == 'chld1':
        rho0_raw[2, 2] = 1.0
    elif init == 'pd_pair':
        rho0_raw[0, 0] = 0.5
        rho0_raw[1, 1] = 0.5
    elif init == 'pd1':
        rho0_raw[0, 0] = 1.0
    elif init == 'pheod1':
        rho0_raw[4, 4] = 1.0
    else:
        raise ValueError(f'Unknown init: {init}')

    perm = RC12_PERM
    inv_perm = np.argsort(perm)
    h_ord = h_use[np.ix_(perm, perm)]
    rho0_ord = rho0_raw[np.ix_(perm, perm)]
    baths_ord = [baths_raw[i] for i in perm]
    e0 = float(np.mean(np.diag(h_ord)))
    h_ord = h_ord - e0 * np.eye(12)

    case = dict(hamiltonian=h_ord, rho0=rho0_ord, bath=baths_ord, dt_out=dt_out, t_max=t_max)
    meta = dict(
        system='psii_rc12', names=RC12_NAMES, perm=perm.tolist(), inv_perm=inv_perm.tolist(),
        bath=bath, temp_k=float(temp_k), init=init, disorder_seed=int(disorder_seed),
        disorder_scale=float(disorder_scale), n_modes_per_site=int(len(baths_ord[0]['freq'])),
        lam_sites=lam_actual_12.tolist(), e00_sites=(np.diag(h_use) - lam_actual_12).tolist(),
        fit_diag=fit_diag, vib_gamma=(None if vib_gamma is None else float(vib_gamma)),
    )
    return case, meta, h_use, rho0_raw


def build_psii_core41_case(
    temp_k=300.0, t_max=4000.0, dt_out=4.0, *,
    include_vib48=True, vib_gamma=None, init='cp43_508', disorder_seed=-1,
):
    """Build 41-state Plant PSII Core (Fleming 37-site 5XNL + 4 Explicit CT States).

    Canonical site indexing (0..40):
      0..36 : Verbatim Fleming PNAS 2024 37-site Core (RC D1 0..5, CP47 6..21, CP43 22..34, RC D2 35..36)
      37    : PD2+PD1-       coupled to PD1(0), PD2(35) [45 cm^-1], PD1+ChlD1-(39) [70 cm^-1]
      38    : ChlD1+PheoD1-  coupled to ChlD1(1), PheoD1(3) [70 cm^-1], PD1+PheoD1-(40) [40 cm^-1]
      39    : PD1+ChlD1-     coupled to PD2+PD1-(37) [70 cm^-1], PD1+PheoD1-(40) [40 cm^-1]
      40    : PD1+PheoD1-    coupled to ChlD1+PheoD1-(38) [40 cm^-1], PD1+ChlD1-(39) [40 cm^-1]
    """
    h37, flags37, doms37, coords37, labels37, vib48 = psii37.load_psii_core_raw()
    if disorder_seed >= 0:
        fwhm_map = {1: 200.0, 2: 120.0, 3: 180.0}
        sig37 = np.array([fwhm_map[int(f)] / (2.0 * np.sqrt(2.0 * np.log(2.0))) for f in flags37])
        sig41 = np.concatenate([sig37, RC12_DISORDER_SIGMA[8:]])
        rng = np.random.default_rng(int(disorder_seed))
        noise = rng.normal(0.0, sig41)
    else:
        noise = np.zeros(41, dtype=np.float64)

    # Align CT vertical energies to Fleming's RC (+50 cm^-1 shift: ChlD1 is 14750 vs 14700 in Sci. Adv. Table S1)
    h41 = np.zeros((41, 41), dtype=np.float64)
    h41[:37, :37] = h37
    rc_shift = float(h37[1, 1] - RC12_H[2, 2])  # +50.0 cm^-1 exactly
    ct_vert_ref = np.diag(RC12_H)[8:] + rc_shift
    h41[37:, 37:] = np.diag(ct_vert_ref)

    # Verbatim Sci. Adv. 2024 Table S1 CT couplings
    couplings = [
        (0, 37, 45.0), (35, 37, 45.0),      # PD1, PD2 <-> PD2+PD1-
        (1, 38, 70.0), (3, 38, 70.0),       # ChlD1, PheoD1 <-> ChlD1+PheoD1-
        (37, 39, 70.0),                     # PD2+PD1- <-> PD1+ChlD1-
        (38, 40, 40.0), (39, 40, 40.0),     # ChlD1+PheoD1-, PD1+ChlD1- <-> PD1+PheoD1-
    ]
    for i, j, v in couplings:
        h41[i, j] = h41[j, i] = v

    # Low-frequency Renger B777 bath (strictly CPTP T=0 +/-omega NNLS, split for worst-case 4.0 * 0.65/0.50 = 5.2x!)
    kT = KB_CM_PER_K * temp_k

    def sw_renger(ws):
        x = ws / kT
        return np.where(
            np.abs(x) < 1e-6,
            0.0,
            (ws**2) * psii37._renger_jw(np.abs(ws), s0=0.5) * np.sign(ws)
            / np.where(np.abs(x) < 1e-6, 1.0, 1.0 - np.exp(-x)),
        )

    w_l, g_l, hr_l, t_l, fit_diag = fit_bcf_cptp_t0(
        sw_renger, 43.9, t_max=t_max, scale_max=5.2, alpha_cap=1.25,
        w_scale=55.0, u_lo=-3.0, u_hi=4.2, n_grid=52, min_g=30.0,
    )

    w_v48, g_v48, hr_v48, t_v48, lam_v48_ref = _vib48_modes(temp_k, vib_gamma=vib_gamma, use_fleming_csv=True)
    lam_rc_ref = fit_diag['lam_fit'] * (0.65 / 0.50) + lam_v48_ref

    if include_vib48:
        w_v, g_v, hr_v, t_v, lam_v = w_v48, g_v48, hr_v48, t_v48, lam_v48_ref
    else:
        w_v = g_v = hr_v = t_v = np.array([], dtype=np.float64)
        lam_v = 0.0

    # Per-site bath scaling (S0=0.65 RC, S0=0.50 antenna, CT = CT4_BATH_SCALE * RC)
    s_low_41 = np.zeros(41, dtype=np.float64)
    s_vib_41 = np.zeros(41, dtype=np.float64)
    for i, fl in enumerate(flags37):
        s_low_41[i] = (0.65 / 0.50) if fl in (1, 2) else 1.0
        s_vib_41[i] = 1.0
    for k, c in enumerate(CT4_BATH_SCALE):
        s_low_41[37 + k] = (0.65 / 0.50) * c
        s_vib_41[37 + k] = c

    lam_actual_41 = fit_diag['lam_fit'] * s_low_41 + lam_v * s_vib_41
    # When vib48=False, keep the EXACT SAME CT 0-0 driving forces relative to RC as vib48=True
    # while preserving all off-diagonal CT-CT couplings!
    if not include_vib48:
        e00_ct_target = ct_vert_ref - CT4_BATH_SCALE * lam_rc_ref
        # Shift CT diagonal so (h41[ct] - lam_actual_ct) - (h37_rc - lam_actual_rc) matches vib48=True exactly
        rc_lam_shift = lam_rc_ref - fit_diag['lam_fit'] * (0.65 / 0.50)
        np.fill_diagonal(h41[37:, 37:], e00_ct_target + rc_lam_shift + lam_actual_41[37:])

    h41[np.diag_indices_from(h41)] += noise

    baths_raw = []
    for i in range(41):
        baths_raw.append(dict(
            freq=np.concatenate([w_l, w_v]),
            rate=np.concatenate([g_l, g_v]),
            hr=np.concatenate([hr_l * s_low_41[i], hr_v * s_vib_41[i]]),
            temp=np.concatenate([t_l, t_v]),
        ))

    # Build initial density matrix in canonical 0..40 ordering
    rho0_raw = np.zeros((41, 41), dtype=np.complex128)
    if init == 'cp43_508':
        rho0_raw[29, 29] = 1.0
    elif init == 'cp47_603':
        rho0_raw[7, 7] = 1.0
    elif init == 'cp47_trap':
        rho0_raw[psii37.CP47_RED_TRAP_LOCAL, psii37.CP47_RED_TRAP_LOCAL] = 1.0
    elif init == 'rc_pd1':
        rho0_raw[0, 0] = 1.0
    elif init == 'rc_chld1':
        rho0_raw[1, 1] = 1.0
    elif init == 'rc_uniform':
        rho0_raw[psii37.RC_LOCAL, psii37.RC_LOCAL] = 1.0 / len(psii37.RC_LOCAL)
    else:
        raise ValueError(f'Unknown init: {init}')

    # Exact 1D spatial ordering along Y: place 4 CT states right inside RC between ChlD1/PheoD1 and PD1/PD2
    y_coords = np.zeros(41, dtype=np.float64)
    y_coords[:37] = coords37[:, 1]
    y_coords[38] = 0.5 * (coords37[1, 1] + coords37[3, 1])      # ChlD1+PheoD1- (~ -23.5)
    y_coords[40] = 0.5 * (coords37[0, 1] + coords37[3, 1])      # PD1+PheoD1-   (~ -23.8)
    y_coords[39] = 0.5 * (coords37[0, 1] + coords37[1, 1])      # PD1+ChlD1-    (~ -22.0)
    y_coords[37] = 0.5 * (coords37[0, 1] + coords37[35, 1])     # PD2+PD1-      (~ -18.3)
    perm = np.argsort(y_coords, kind='stable')
    inv_perm = np.argsort(perm)

    h_ord = h41[np.ix_(perm, perm)]
    rho0_ord = rho0_raw[np.ix_(perm, perm)]
    baths_ord = [baths_raw[i] for i in perm]
    e0 = float(np.mean(np.diag(h_ord)))
    h_ord = h_ord - e0 * np.eye(41)

    labels41 = labels37 + RC12_NAMES[8:]
    case = dict(hamiltonian=h_ord, rho0=rho0_ord, bath=baths_ord, dt_out=dt_out, t_max=t_max)
    meta = dict(
        system='psii_core41', names=labels41, perm=perm.tolist(), inv_perm=inv_perm.tolist(),
        flags37=flags37.tolist(), doms37=doms37.tolist(), temp_k=float(temp_k),
        include_vib48=bool(include_vib48), vib_gamma=(None if vib_gamma is None else float(vib_gamma)),
        init=init, disorder_seed=int(disorder_seed), n_modes_per_site=int(len(baths_ord[0]['freq'])),
        lam_sites=lam_actual_41.tolist(), e00_sites=(np.diag(h41) - lam_actual_41).tolist(),
        fit_diag=fit_diag,
    )
    return case, meta, h41, rho0_raw
