"""Exact 37-site Plant PSII Core (CP43 + RC + CP47) model from Graham Fleming Zenodo 13346121 & 14853026.

Loads verbatim:
- 37x37 Core submatrix H[53:90, 53:90] of Hamiltonian_example.csv (8 RC + 16 CP47 + 13 CP43)
- Exact 13-domain partition CalculatedDomains.csv[53:90] and ChlFlagFile.csv[53:90]
- Exact 5XNL Mg coordinates (for exact unitary 1D spatial ordering CP43 -> RC -> CP47)
- Exact Renger B777 bath (SpectralDenParam_gen.csv: s1=0.8, s2=0.5, w1=0.5323, w2=1.9357 cm^-1;
  S0=0.65 on 8 RC sites, S0=0.50 on 29 CP47/CP43 sites) fitted with strictly CPTP thermal modes
- Exact 48 Chl-a intramolecular vibrations (LHCII_chla.csv: 97..1673 cm^-1, exact S_j, Fleming gamma=0.0019 rad/fs = 10.087 cm^-1 or undamped gamma=0)
"""
import math
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

CM_TO_RAD_FS = 1.8836515661233488e-4
HBAR_CM_FS = 5308.738  # matches Fleming MATLAB exact constant
KB_CM_PER_K = 0.6950348

DATA_DIR = Path(__file__).resolve().parent.parent / 'external_data' / 'psii'
FLEMING_ZIP = DATA_DIR / 'fleming_13346121_Code.zip'
MG_XLSX = DATA_DIR / '5XNL_v3_Mg_Position.xlsx'
DOM_XLSX = DATA_DIR / 'MasterDomainList_5XNL_v3.xlsx'

# Core sites in monomer 1 are contiguous indices 53..89 (37 sites):
#   local 0..5   (global 53..58): RC D1 (P_D1=405, Chl_D1=406, Chl_D2=407, Pheo_D1=408, Pheo_D2=409, ChlZ_D1=410)
#   local 6..21  (global 59..74): CP47 (602..617; local 21 = Chl 617 red trap @ 14530 cm^-1)
#   local 22..34 (global 75..87): CP43 (501..513)
#   local 35..36 (global 88..89): RC D2 (P_D2=402, ChlZ_D2=403)
CORE_SLICE = slice(53, 90)
RC_LOCAL = np.array([0, 1, 2, 3, 4, 5, 35, 36], dtype=int)
RC6_LOCAL = np.array([0, 1, 2, 3, 4, 35], dtype=int)
CP47_LOCAL = np.arange(6, 22, dtype=int)
CP43_LOCAL = np.arange(22, 35, dtype=int)
CP47_RED_TRAP_LOCAL = 21  # CP47 Chl 617 @ 14530 cm^-1


def _read_xlsx_rows(xlsx_path):
    """Dependency-free stdlib reader for simple .xlsx sheets."""
    ns = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    with zipfile.ZipFile(xlsx_path) as z:
        shared = []
        if 'xl/sharedStrings.xml' in z.namelist():
            root = ET.fromstring(z.read('xl/sharedStrings.xml'))
            shared = [''.join(t.text or '' for t in si.iter(ns + 't')) for si in root.iter(ns + 'si')]
        sheet = ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
        out = []
        for row in sheet.iter(ns + 'row'):
            vals = []
            for c in row.iter(ns + 'c'):
                t = c.attrib.get('t')
                v = c.find(ns + 'v')
                if v is None:
                    vals.append(None)
                elif t == 's':
                    vals.append(shared[int(v.text)])
                else:
                    vals.append(v.text)
            out.append(vals)
    return out


def load_psii_core_raw():
    """Return verbatim (H_37, flags_37, doms_37, coords_37, labels_37, vib48) from Fleming Zenodo."""
    with zipfile.ZipFile(FLEMING_ZIP) as z:
        h_full = np.loadtxt(z.open('RateMatrixGeneration/Data/Hamiltonian_example.csv'), delimiter=',')
        flags_full = np.loadtxt(z.open('RateMatrixGeneration/Data/ChlFlagFile.csv'), dtype=int)
        doms_full = np.loadtxt(z.open('RateMatrixGeneration/Data/CalculatedDomains.csv'), delimiter=',', dtype=int)
        vib48 = np.loadtxt(z.open('RateMatrixGeneration/Data/LHCII_chla.csv'), delimiter=',')
    h = np.asarray(h_full[CORE_SLICE, CORE_SLICE], dtype=np.float64)
    flags = np.asarray(flags_full[CORE_SLICE], dtype=int)
    doms = np.asarray(doms_full[CORE_SLICE], dtype=int)

    rows = _read_xlsx_rows(MG_XLSX)[1:]  # skip header
    coords = np.array([[float(r[5]), float(r[6]), float(r[7])] for r in rows[CORE_SLICE]], dtype=np.float64)
    labels = [f'{r[1]}_{r[3]}{r[4]}' for r in rows[CORE_SLICE]]
    return h, flags, doms, coords, labels, vib48


def spatial_order_37(coords):
    """Exact unitary permutation ordering PSII Core spatially along Y (CP43 -> RC -> CP47)."""
    # Y runs monotonically from -64 (CP43) through -41..+4 (RC) to +6..+33 (CP47)
    return np.argsort(coords[:, 1], kind='stable')


def _renger_jw(w, s0=0.5, s1=0.8, s2=0.5, w1=0.5323, w2=1.9357):
    """Fleming/Renger PSII Core B777 spectral density J(w) (cm^-1 -> dimensionless*cm)."""
    f7 = 2.0 * math.factorial(7)
    t1 = s1 / (f7 * w1**4) * (w**3) * np.exp(-np.sqrt(w / w1))
    t2 = s2 / (f7 * w2**4) * (w**3) * np.exp(-np.sqrt(w / w2))
    return s0 / (s1 + s2) * (t1 + t2)


def fit_renger_thermal(temp_k=300.0, s0=0.5, t_max=4000.0, alpha_cap=1.0):
    """Strictly CPTP positive-frequency thermal NNLS fit of Fleming/Renger B777 BCF (T = temp_k)."""
    ws = np.linspace(-2000.0, 2000.0, 40001)
    kT = KB_CM_PER_K * temp_k
    x = ws / kT
    # Note: Fleming X''(w) = pi * hbar * w^2 * J(w), so S(w) = (1/pi) X''(w) / (1 - e^{-w/kT})
    # = w^2 * J(|w|) * sign(w) / (1 - e^{-w/kT}), identical to LHCII B777 convention.
    sw = np.where(
        np.abs(x) < 1e-6,
        0.0,
        (ws**2) * _renger_jw(np.abs(ws), s0=s0) * np.sign(ws) / np.where(np.abs(x) < 1e-6, 1.0, 1.0 - np.exp(-x)),
    )
    t_fit = max(float(t_max), 4000.0)
    ts = np.unique(np.concatenate([
        np.linspace(0.0, 200.0, 101),
        np.linspace(200.0, 1000.0, 161),
        np.linspace(1000.0, t_fit, 201),
    ]))
    t_rad = ts * CM_TO_RAD_FS
    c_ex = np.trapezoid(sw[:, None] * np.exp(-1j * ws[:, None] * t_rad[None, :]), ws, axis=0)

    u = np.linspace(0.05, 4.0, 60)
    wg = 25.0 * np.sinh(u)
    gg = np.maximum(8.0, 1.3 * np.gradient(wg))
    coth = 1.0 / np.tanh(wg / (2.0 * kT))
    phi = np.exp(-0.5 * gg[None, :] * t_rad[:, None]) * (
        coth[None, :] * np.cos(wg[None, :] * t_rad[:, None]) - 1j * np.sin(wg[None, :] * t_rad[:, None])
    )
    wt = 1.0 + 0.5 * (ts / t_fit)
    a_fit, _ = nnls(
        np.vstack([phi.real * wt[:, None], phi.imag * wt[:, None]]) / abs(c_ex[0]),
        np.concatenate([c_ex.real * wt, c_ex.imag * wt]) / abs(c_ex[0]),
    )
    nz = a_fit > 0.5
    wf, gf, af = wg[nz], gg[nz], a_fit[nz]

    # Split using S0=0.65 (worst-case RC site) so ALL 37 sites share the exact same mode count!
    scale_max = 0.65 / s0
    w_s, g_s, hr_s = [], [], []
    for wk, gk, ak in zip(wf, gf, af):
        hrk = ak / (wk * wk)
        nth = 1.0 / np.expm1(wk / kT)
        pa = np.sqrt(2.0 * hrk * scale_max * (nth + 1.0)) * wk / np.hypot(wk, 0.5 * gk)
        k = max(1, int(np.ceil((pa / alpha_cap) ** 2)))
        for _ in range(k):
            w_s.append(wk)
            g_s.append(gk)
            hr_s.append(hrk / k)
    w_s, g_s, hr_s = np.asarray(w_s), np.asarray(g_s), np.asarray(hr_s)

    c_fit = np.sum(
        (w_s[:, None] ** 2 * hr_s[:, None])
        * np.exp(-0.5 * g_s[:, None] * t_rad[None, :])
        * ((1.0 / np.tanh(w_s[:, None] / (2.0 * kT))) * np.cos(w_s[:, None] * t_rad[None, :])
           - 1j * np.sin(w_s[:, None] * t_rad[None, :])),
        axis=0,
    )
    diag = dict(
        n_b777=int(len(w_s)),
        max_err_rel=float(np.max(np.abs(c_fit - c_ex)) / abs(c_ex[0])),
        rel_l2=float(np.linalg.norm(c_fit - c_ex) / np.linalg.norm(c_ex)),
        lam_fit=float(-np.trapezoid(c_fit.imag, t_rad)),
        lam_exact=float(-np.trapezoid(c_ex.imag, t_rad)),
    )
    return w_s, g_s, hr_s, np.full_like(w_s, temp_k), diag


def build_psii_core_case(
    temp_k=300.0, t_max=4000.0, dt_out=4.0, *,
    include_vib48=False, vib_gamma=None, init='cp43_508',
    disorder_seed=-1, use_spatial_order=True,
):
    """Build 37-site PSII Core case dict + metadata + spatial permutation.

    Parameters
    ----------
    include_vib48 : bool
        False -> exact Fleming PNAS 2024 Core bath (Renger B777 only: S0=0.65 RC, S0=0.50 CP47/CP43).
        True  -> adds all 48 Chl-a intramolecular modes from Fleming LHCII_chla.csv.
    vib_gamma : float or None
        None -> uses Fleming's exact LHCII_chla.csv damping (0.0019 rad/fs = 10.087 cm^-1).
        0.0  -> strictly undamped intramolecular vibrations.
    init : str
        'cp43_bright' (localized on CP43 lowest domain-26/507 site or uniform CP43),
        'cp43_501' (site 22 = CP43 Chl 501, 14940 cm^-1),
        'cp47_603' (site 7 = CP47 Chl 603, 15060 cm^-1),
        'cp47_trap' (site 21 = CP47 Chl 617 red trap @ 14530 cm^-1),
        'rc_pd1' (site 0 = RC P_D1 @ 15015 cm^-1).
    """
    h, flags, doms, coords, labels, vib48 = load_psii_core_raw()
    if disorder_seed >= 0:
        # Fleming RateMatrixGeneration.m exact static disorder FWHM: [200, 120, 180] for flags 1, 2, 3
        fwhm_map = {1: 200.0, 2: 120.0, 3: 180.0}
        sig = np.array([fwhm_map[int(f)] / (2.0 * np.sqrt(2.0 * np.log(2.0))) for f in flags])
        rng = np.random.default_rng(int(disorder_seed))
        h = h.copy()
        h[np.diag_indices_from(h)] += rng.normal(0.0, sig)

    w_low, g_low, hr_low, t_low, fit_diag = fit_renger_thermal(temp_k=temp_k, s0=0.5, t_max=t_max)

    if include_vib48:
        w_v = vib48[:, 0].astype(np.float64)
        hr_v = vib48[:, 1].astype(np.float64)
        if vib_gamma is None:
            g_v = vib48[:, 2].astype(np.float64) * HBAR_CM_FS  # 0.0019 rad/fs -> 10.087 cm^-1
        else:
            g_v = np.full_like(w_v, float(vib_gamma))
        t_v = np.full_like(w_v, float(temp_k))
    else:
        w_v = g_v = hr_v = t_v = np.array([], dtype=np.float64)

    # Build per-site baths (exact S0=0.65 for RC flags 1,2 and S0=0.50 for CP47/CP43 flag 3)
    baths_raw = []
    lam_sites = np.zeros(len(flags), dtype=np.float64)
    lam_vib = float(np.sum(hr_v * w_v**3 / (w_v**2 + 0.25 * g_v**2))) if len(w_v) else 0.0
    for i, fl in enumerate(flags):
        s_scale = (0.65 / 0.50) if fl in (1, 2) else 1.0
        freq = np.concatenate([w_low, w_v])
        rate = np.concatenate([g_low, g_v])
        hr = np.concatenate([hr_low * s_scale, hr_v])
        temp = np.concatenate([t_low, t_v])
        baths_raw.append(dict(freq=freq, rate=rate, hr=hr, temp=temp))
        lam_sites[i] = fit_diag['lam_fit'] * s_scale + lam_vib

    # Fleming Hamiltonian_example.csv site energies are vertical (with E - lambda reorganization in HybridRates),
    # matching tnbt's direct Hamiltonian convention (no extra counterterm needed for population dynamics!).
    # Build initial density matrix in original 0..36 ordering
    rho0_raw = np.zeros((37, 37), dtype=np.complex128)
    if init == 'cp43_uniform':
        rho0_raw[CP43_LOCAL, CP43_LOCAL] = 1.0 / len(CP43_LOCAL)
    elif init == 'cp47_uniform':
        rho0_raw[CP47_LOCAL, CP47_LOCAL] = 1.0 / len(CP47_LOCAL)
    elif init == 'cp43_501':
        rho0_raw[22, 22] = 1.0
    elif init == 'cp43_508':
        rho0_raw[29, 29] = 1.0  # CP43 Chl 508 (closest domain-26 site to RC)
    elif init == 'cp47_603':
        rho0_raw[7, 7] = 1.0
    elif init == 'cp47_trap':
        rho0_raw[CP47_RED_TRAP_LOCAL, CP47_RED_TRAP_LOCAL] = 1.0
    elif init == 'rc_pd1':
        rho0_raw[0, 0] = 1.0
    else:
        raise ValueError(f'Unknown init: {init}')

    perm = spatial_order_37(coords) if use_spatial_order else np.arange(37, dtype=int)
    inv_perm = np.argsort(perm)
    h_ord = h[np.ix_(perm, perm)]
    rho0_ord = rho0_raw[np.ix_(perm, perm)]
    baths_ord = [baths_raw[i] for i in perm]

    # Shift diagonal by mean energy (exact unitary phase cancellation, better numerical conditioning)
    e0 = float(np.mean(np.diag(h_ord)))
    h_ord = h_ord - e0 * np.eye(37)

    case = dict(hamiltonian=h_ord, rho0=rho0_ord, bath=baths_ord, dt_out=dt_out, t_max=t_max)
    meta = dict(
        perm=perm.tolist(), inv_perm=inv_perm.tolist(), flags=flags.tolist(), doms=doms.tolist(),
        labels=labels, e0_shift=e0, lam_sites=lam_sites.tolist(), fit_diag=fit_diag,
        n_modes_per_site=int(len(baths_ord[0]['freq'])), include_vib48=bool(include_vib48),
        vib_gamma=(None if vib_gamma is None else float(vib_gamma)), init=init, temp_k=float(temp_k),
    )
    return case, meta, h, rho0_raw
