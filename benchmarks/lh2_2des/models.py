"""27-site Rps. acidophila LH2 (PDB 1NKZ: 18 B850 + 9 B800) model for 2DES vs JPCL 2026 data.

Extracts exact atomic Mg positions and Qy (NB -> ND) transition dipole unit vectors
from the 2.0 A crystal structure 1NKZ.pdb, builds the canonical 27x27 Frenkel-exciton
Hamiltonian (Krueger-Scholes-Fleming / Tretiak / Cupellini), and fits strictly CPTP
per-site (B850 vs B800) structured Ohmic + intramolecular vibrational baths at 80 K & 293 K.
"""
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

CM_TO_RAD_FS = 1.8836515661233488e-4
KB_CM_PER_K = 0.6950348
DATA_DIR = Path(__file__).resolve().parent.parent / 'external_data'
PDB_PATH = DATA_DIR / '1NKZ.pdb'
EXP_ZIP = DATA_DIR / 'LH2_raw_data.zip'
RUNESON_ZIP = Path(__file__).resolve().parent.parent / 'lh2_24' / 'data' / 'runeson_code.zip'


def load_1nkz_geometry(pdb_path=PDB_PATH):
    """Return (coords (27,3), dipoles (27,3), labels) ordered as 18 B850 + 9 B800."""
    bcls = defaultdict(dict)
    ops, cur = [], []
    with open(pdb_path) as f:
        for line in f:
            if line.startswith('HETATM') and line[17:20].strip() == 'BCL':
                atom = line[12:16].strip()
                key = (line[21], int(line[22:26]))
                bcls[key][atom] = np.array(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64,
                )
            elif line.startswith('REMARK 350   BIOMT') and len(ops) < 3:
                cur.append([float(x) for x in line.split()[4:8]])
                if len(cur) == 3:
                    ops.append(np.array(cur, dtype=np.float64))
                    cur = []

    pts = []
    for op_id, mat in enumerate(ops):
        rot, trans = mat[:, :3], mat[:, 3]
        for key, atoms in sorted(bcls.items()):
            mg = rot @ atoms['MG'] + trans
            mu = rot @ (atoms['NB'] - atoms['ND'])
            mu = mu / np.linalg.norm(mu)
            pts.append((mg, mu, f'{op_id}:{key[0]}{key[1]}'))

    b850 = sorted([p for p in pts if p[0][2] < 25.0], key=lambda p: np.arctan2(p[0][1], p[0][0]) % (2 * np.pi))
    b800 = sorted([p for p in pts if p[0][2] >= 25.0], key=lambda p: np.arctan2(p[0][1], p[0][0]) % (2 * np.pi))
    assert len(b850) == 18 and len(b800) == 9
    ordered = b850 + b800
    coords = np.array([p[0] for p in ordered], dtype=np.float64)
    dipoles = np.array([p[1] for p in ordered], dtype=np.float64)
    labels = [p[2] for p in ordered]
    return coords, dipoles, labels


def build_lh2_hamiltonian(
    coords, dipoles, *,
    e_alpha=12310.0, e_beta=12130.0, e_b800=12465.0,
    v_intra=320.0, v_inter=255.0, c_dd=135000.0,
):
    """Canonical 27x27 Rps. acidophila LH2 Hamiltonian (cm^-1).

    Uses exact 1NKZ transition dipole-dipole couplings for all non-nearest-neighbor pairs
    and QM/MM nearest-neighbor B850 couplings (v_intra for alpha-beta at 9.45 A, v_inter
    for beta-alpha at 9.00 A, sign aligned with NB->ND dipoles so bright k=+-1 sits at B850).
    """
    n = len(coords)
    h = np.zeros((n, n), dtype=np.float64)
    # In sorted azimuthal order of b850: even indices are beta (B302/D304/F306), odd are alpha (C303/E305/A301)
    for i in range(18):
        h[i, i] = e_beta if (i % 2 == 0) else e_alpha
    for i in range(18, 27):
        h[i, i] = e_b800

    for i in range(n):
        for j in range(i + 1, n):
            dr = coords[j] - coords[i]
            dist = float(np.linalg.norm(dr))
            rhat = dr / dist
            kap = float(np.dot(dipoles[i], dipoles[j]) - 3.0 * np.dot(dipoles[i], rhat) * np.dot(dipoles[j], rhat))
            v = c_dd * kap / (dist ** 3)
            h[i, j] = h[j, i] = v

    # Replace B850 nearest-neighbor couplings with QM/MM values (preserving sign of kap > 0)
    for i in range(18):
        j = (i + 1) % 18
        dist = float(np.linalg.norm(coords[j] - coords[i]))
        val = v_intra if dist > 9.2 else v_inter
        sgn = 1.0 if h[i, j] >= 0.0 else -1.0
        h[i, j] = h[j, i] = sgn * val
    return h


def fit_ohmic_cptp(xi, wc, temp_k, *, t_max=500.0, n_modes=14, alpha_cap=1.8):
    """Compact strictly CPTP T=0 +/-w LSQ fit to Ohmic J(w) = 2*pi*xi*w*exp(-w/wc)."""
    lam_target = 2.0 * xi * wc
    kT = KB_CM_PER_K * temp_k
    ws = np.linspace(-3000.0, 5000.0, 32001)
    x = ws / kT
    sw = np.where(
        np.abs(x) < 1e-6,
        2.0 * xi * kT,
        2.0 * xi * ws * np.exp(-np.abs(ws) / wc) / np.where(np.abs(x) < 1e-6, 1.0, 1.0 - np.exp(-x)),
    )
    ts = np.unique(np.concatenate([
        np.linspace(0.0, 40.0, 41),
        np.linspace(40.0, 200.0, 61),
        np.linspace(200.0, t_max, 61),
    ]))
    t_rad = ts * CM_TO_RAD_FS
    c_ex = np.trapezoid(sw[:, None] * np.exp(-1j * ws[:, None] * t_rad[None, :]), ws, axis=0)
    wt = 1.0 + 1.5 * (ts / t_max)

    def resid(p):
        w = p[:n_modes]
        g = np.exp(p[n_modes:2 * n_modes])
        c2 = np.exp(2.0 * p[2 * n_modes:])
        cf = np.sum(c2[:, None] * np.exp((-0.5 * g[:, None] - 1j * w[:, None]) * t_rad[None, :]), axis=0)
        lam_f = np.sum(c2 * w / (w ** 2 + 0.25 * g ** 2))
        return np.concatenate([
            (cf.real - c_ex.real) * wt / abs(c_ex[0]),
            (cf.imag - c_ex.imag) * wt / abs(c_ex[0]),
            [3.0 * (lam_f - lam_target) / max(lam_target, 1e-12)],
        ])

    w0 = np.linspace(-350.0 if temp_k > 150.0 else -150.0, 1100.0, n_modes)
    g0 = np.full(n_modes, 100.0)
    c0 = np.full(n_modes, np.sqrt(abs(c_ex[0]) / n_modes))
    lb = np.concatenate([np.full(n_modes, -1500.0), np.log(np.full(n_modes, 15.0)), np.log(np.full(n_modes, 0.05))])
    ub = np.concatenate([np.full(n_modes, 2500.0), np.log(np.full(n_modes, 1200.0)), np.log(np.full(n_modes, 1500.0))])
    res = least_squares(resid, np.concatenate([w0, np.log(g0), np.log(c0)]), bounds=(lb, ub), max_nfev=3000)
    wf = res.x[:n_modes]
    gf = np.exp(res.x[n_modes:2 * n_modes])
    c2f = np.exp(2.0 * res.x[2 * n_modes:])

    c_fit = np.sum(c2f[:, None] * np.exp((-0.5 * gf[:, None] - 1j * wf[:, None]) * t_rad[None, :]), axis=0)
    diag = dict(
        lam_target=float(lam_target),
        lam_fit=float(np.sum(c2f * wf / (wf ** 2 + 0.25 * gf ** 2))),
        l2_rel=float(np.linalg.norm(c_fit - c_ex) / np.linalg.norm(c_ex)),
        err_rel=float(np.max(np.abs(c_fit - c_ex)) / abs(c_ex[0])),
    )

    w_s, g_s, c_s = [], [], []
    for wk, gk, ck2 in zip(wf, gf, c2f):
        ck = np.sqrt(ck2)
        pole = -0.5 * gk + 1j * wk
        im = np.max(np.abs(np.expm1(pole * t_rad) / pole))
        k = max(1, int(np.ceil((np.sqrt(2.0) * ck * im / alpha_cap) ** 2)))
        w_safe = wk if abs(wk) >= 1.0 else (1.0 if wk >= 0.0 else -1.0)
        for _ in range(k):
            w_s.append(w_safe)
            g_s.append(gk)
            c_s.append(ck / np.sqrt(k))
    w_s, g_s, c_s = np.asarray(w_s), np.asarray(g_s), np.asarray(c_s)
    diag['n_modes'] = int(len(w_s))
    return dict(freq=w_s, rate=g_s, hr=(c_s / w_s) ** 2, temp=np.zeros_like(w_s)), diag


def build_lh2_bath(temp_k=293.0, *, xi_b850=0.40, xi_b800=0.12, wc=200.0, top_vib=50, vib_gamma=0.0, t_max=500.0):
    """Per-site (18 B850 + 9 B800) CPTP bath with all 50 undamped intramolecular modes by default."""
    b_850, d_850 = fit_ohmic_cptp(xi_b850, wc, temp_k, t_max=t_max)
    ratio = xi_b800 / xi_b850
    b_800 = dict(freq=b_850['freq'].copy(), rate=b_850['rate'].copy(), hr=b_850['hr'] * ratio, temp=b_850['temp'].copy())
    d_800 = dict(d_850, lam_target=d_850['lam_target'] * ratio, lam_fit=d_850['lam_fit'] * ratio)

    # Full 50 intramolecular BChl-a vibrational modes from Kundu-Makri / Runeson LH2-specden.dat (undamped by default)
    vib_w, vib_hr = np.array([]), np.array([])
    if top_vib > 0 and RUNESON_ZIP.exists():
        with zipfile.ZipFile(RUNESON_ZIP) as zf:
            sd = np.loadtxt(zf.open('code/input/LH2-specden.dat'), dtype=np.float64)
        # Rank by reorganization energy S_k * w_k
        order = np.argsort(-(sd[:, 0] * sd[:, 1]))[:top_vib]
        order = np.sort(order)
        vib_w = sd[order, 0]
        vib_hr = sd[order, 1] / 1000.0

    def _merge(base):
        if len(vib_w) == 0:
            return base
        return dict(
            freq=np.concatenate([base['freq'], vib_w]),
            rate=np.concatenate([base['rate'], np.full_like(vib_w, vib_gamma)]),
            hr=np.concatenate([base['hr'], vib_hr]),
            temp=np.concatenate([base['temp'], np.full_like(vib_w, temp_k)]),
        )

    m_850 = _merge(b_850)
    m_800 = _merge(b_800)
    lam_vib = float(np.sum(vib_hr * vib_w**3 / (vib_w**2 + 0.25 * vib_gamma**2))) if len(vib_w) else 0.0
    lam_850 = d_850['lam_fit'] + lam_vib
    lam_800 = d_800['lam_fit'] + lam_vib
    site_baths = [m_850] * 18 + [m_800] * 9
    lam_sites = np.array([lam_850] * 18 + [lam_800] * 9, dtype=np.float64)
    return site_baths, lam_sites, dict(b850=d_850, b800=d_800, n_vib=int(len(vib_w)), vib_gamma=float(vib_gamma), lam_850=lam_850, lam_800=lam_800)


def lh2_hamiltonian_for_temp(temp_k=293.0, *, add_reorg=True, sigma_b850=0.0, sigma_b800=0.0, seed=-1, **bath_kw):
    """Build 27-site Rps. acidophila LH2 (H, dipoles, baths, diag) using canonical literature parameters.

    Uses the single temperature-independent published Rps. acidophila LH2 Hamiltonian
    (Novoderezhkin et al. Biophys. J. 2006 / Strumpfer & Schulten JCP 2009 & JCTC 2012:
    E_alpha=12415, E_beta=12215, E_B800=12500, V_intra=363, V_inter=320 cm^-1) on exact
    PDB 1NKZ geometry with zero temperature-specific or JPCL-2026-specific energy tuning.
    """
    coords, dipoles, labels = load_1nkz_geometry()
    baths, lam_sites, diag = build_lh2_bath(temp_k=temp_k, **bath_kw)
    h = build_lh2_hamiltonian(
        coords, dipoles, e_alpha=12415.0, e_beta=12215.0, e_b800=12500.0,
        v_intra=363.0, v_inter=320.0,
    )
    if add_reorg:
        # Exact bath reorganization counterterm converting published 0-0 site energies to vertical H_S
        h = h + np.diag(lam_sites)
    if seed >= 0 and (sigma_b850 > 0.0 or sigma_b800 > 0.0):
        rng = np.random.default_rng(int(seed))
        sig = np.array([sigma_b850] * 18 + [sigma_b800] * 9, dtype=np.float64)
        h = h + np.diag(rng.normal(0.0, sig))
    return h, dipoles, baths, diag


def load_lh2_exp_2des(temp_k=293, pol='MA', t2_list=(0, 100, 200, 500, 1000), zip_path=EXP_ZIP):
    """Load phased experimental 2DES maps (w1=pump, t2, w3=probe) from LH2_raw_data.zip."""
    t_str = f'{int(temp_k)} K'
    with zipfile.ZipFile(zip_path) as z:
        prefix = None
        for n in z.namelist():
            if f'2DES/{t_str}/' in n and f'_{pol}' in n and '2D_Total_Real_0 fs.txt' in n:
                prefix = n.rsplit('/', 1)[0]
                break
        if prefix is None:
            raise FileNotFoundError(f'No {t_str} {pol} 2DES folder in {zip_path}')
        maps = []
        w1 = w3 = None
        loaded_t2 = []
        for t2 in t2_list:
            fn = f'{prefix}/2D_Total_Real_{int(t2)} fs.txt'
            if fn not in z.namelist():
                continue
            mat = np.loadtxt(z.open(fn))
            ax_col = mat[0, 1:] * 1000.0  # excitation / pump w1 (cm^-1)
            ax_row = mat[1:, 0] * 1000.0  # detection / probe w3 (cm^-1)
            data = mat[1:, 1:].T          # transpose to (w1, w3) matching TNBT!
            w1, w3 = ax_col, ax_row
            maps.append(data)
            loaded_t2.append(float(t2))
    return dict(w1=w1, w3=w3, t2=np.array(loaded_t2), s_real=np.stack(maps, axis=1), folder=prefix)
