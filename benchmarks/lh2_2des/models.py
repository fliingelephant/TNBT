"""Deposited Cupellini inputs and the historical 1NKZ sensitivity model (cm⁻¹, fs)."""
import csv
import hashlib
import io
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from tnbt.bath import RationalBath, pair_complex_poles

CM_TO_RAD_FS = 1.8836515661233488e-4
KB_CM_PER_K = 0.6950348
DATA_DIR = Path(__file__).resolve().parent / 'data'
PDB_PATH = DATA_DIR / '1NKZ_BChl.pdb'
EXP_ZIP = DATA_DIR.parents[1] / 'external_data' / 'LH2_raw_data.zip'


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
    """Historical 27x27 Rps. acidophila LH2 Hamiltonian (cm^-1).

    Uses point dipoles on the 1NKZ geometry for non-nearest neighbors and prescribed B850
    nearest-neighbor magnitudes (v_intra at 9.45 A and v_inter at 9.00 A).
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


def build_lh2_bath(temp_k=293.0, *, xi_b850=0.40, xi_b800=0.12, wc=200.0, top_vib=50, vib_gamma=0.0, t_max=500.0, frozen=False):
    """Per-site (18 B850 + 9 B800) CPTP bath with all 50 undamped intramolecular modes by default."""
    vib_w = vib_hr = np.empty(0)
    if top_vib:
        sd = np.loadtxt(DATA_DIR / 'legacy_50_modes.csv', delimiter=',', skiprows=1, ndmin=2)
        if not 0 < top_vib <= len(sd):
            raise ValueError(f'Requested {top_vib} vibrons. The legacy table contains {len(sd)} modes.')
        order = np.sort(np.argsort(-(sd[:, 0] * sd[:, 1]))[:top_vib])
        vib_w, vib_hr = sd[order].T
    if frozen:
        if (temp_k, xi_b850, wc, t_max) != (293, 0.40, 200, 500):
            raise ValueError("The frozen continuum belongs to the 293 K legacy benchmark.")
        f, rate, hr = np.loadtxt(DATA_DIR / 'legacy_ohmic_293K.csv', delimiter=',', skiprows=1).T
        b_850 = dict(freq=f, rate=rate, hr=hr, temp=np.zeros_like(f))
        # The archived runner computed the counterterm before rounding near-zero poles.
        d_850 = dict(n_modes=len(f), lam_target=160., lam_fit=159.9992284431999,
                     source='frozen 293 K HPC2 audit realization; saved legacy counterterm')
    else:
        b_850, d_850 = fit_ohmic_cptp(xi_b850, wc, temp_k, t_max=t_max)
    ratio = xi_b800 / xi_b850
    b_800 = dict(freq=b_850['freq'].copy(), rate=b_850['rate'].copy(), hr=b_850['hr'] * ratio, temp=b_850['temp'].copy())
    d_800 = dict(d_850, lam_target=d_850['lam_target'] * ratio, lam_fit=d_850['lam_fit'] * ratio)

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
    """Build the legacy temperature-independent electronic model on the 1NKZ geometry."""
    coords, dipoles, labels = load_1nkz_geometry()
    baths, lam_sites, diag = build_lh2_bath(temp_k=temp_k, **bath_kw)
    h = build_lh2_hamiltonian(
        coords, dipoles, e_alpha=12415.0, e_beta=12215.0, e_b800=12500.0,
        v_intra=363.0, v_inter=320.0,
    )
    if add_reorg:
        # The legacy model interprets its input energies as relaxed energies.
        h = h + np.diag(lam_sites)
    if seed >= 0 and (sigma_b850 > 0.0 or sigma_b800 > 0.0):
        rng = np.random.default_rng(int(seed))
        sig = np.array([sigma_b850] * 18 + [sigma_b800] * 9, dtype=np.float64)
        h = h + np.diag(rng.normal(0.0, sig))
    return h, dipoles, baths, diag


def cupellini(temp_k, bins=128, *, compact_modes=None):
    """Use moment-preserving native bins or the deposited Brownian–Padé fit of the same q=J/π."""
    if temp_k not in (293, 80):
        raise ValueError('The Cupellini reference temperatures are 293 K and 80 K.')
    tab = np.loadtxt(DATA_DIR / f'bath_q_{temp_k}K.csv', delimiter=',', skiprows=1)
    nu, q = tab[:, 0], tab[:, 1:]
    width = np.diff(nu)[:, None]
    slope = np.diff(q, axis=0) / width
    lam = slope * width
    lam[1:] += (q[1:-1] - nu[1:-1, None] * slope[1:]) * np.log1p(width[1:] / nu[1:-1, None])
    classes = ('B850_alpha', 'B850_beta', 'B800')
    info = dict(lambda_cm=dict(zip(classes, lam.sum(axis=0).tolist())), bandwidth_cm=float(nu[-1]))
    baths = {}
    if compact_modes is None:
        if not 1 <= bins < len(nu):
            raise ValueError(f'bath bins must be in 1..{len(nu) - 1}.')
        area = width * (q[:-1] + q[1:]) / 2
        edges = np.linspace(0, len(area), bins + 1, dtype=int)[:-1]
        g2 = np.add.reduceat(area, edges, axis=0)
        lam_bins = np.add.reduceat(lam, edges, axis=0)
        for cls, weight, shift in zip(classes, g2.T, lam_bins.T):
            keep = weight > 0
            f = weight[keep] / shift[keep]
            baths[cls] = dict(freq=f, rate=np.zeros_like(f), hr=weight[keep] / f**2, temp=np.full_like(f, temp_k))
        info.update(representation='native_bins', bins=bins)
    else:
        if compact_modes not in (72, 96):
            raise ValueError('The deposited compact bath budgets are 72 and 96 modes per site.')
        coefficients = DATA_DIR / 'bath_brownian_pade.csv'
        contents = coefficients.read_bytes()
        rows = [r for r in csv.DictReader(io.StringIO(contents.decode('ascii')))
                if int(r['temperature_K']) == temp_k and int(r['mode_budget']) == compact_modes]
        order, = {int(r['pade_order']) for r in rows}
        for cls in classes:
            oscillators = [[float(r[k]) for k in ('lambda_cm', 'omega0_cm', 'gamma_cm')]
                           for r in rows if r['pigment'] == cls]
            baths[cls] = RationalBath.brownian_pade(temp_k, order, brownian=oscillators)
        info.update(representation='brownian_pade', compact_modes=compact_modes, pade_order=order,
                    coefficient_file=coefficients.name, coefficient_sha256=hashlib.sha256(contents).hexdigest(),
                    packed_modes={cls: len(pair_complex_poles(b.exponents, b.residues)) for cls, b in baths.items()})
    sites = np.genfromtxt(DATA_DIR / 'sites.csv', delimiter=',', names=True, dtype=None, encoding='utf-8')
    h = np.loadtxt(DATA_DIR / f'H_vertical_{temp_k}K.csv', delimiter=',', skiprows=1)[:, 1:]
    mu = np.column_stack([sites[f'dipole_{axis}_source_units'] for axis in 'xyz'])
    return (
        h,
        mu,
        [baths[name] for name in sites['pigment']],
        sites[f'sigma_{temp_k}_cm1'],
        info,
    )


def instance(preset, temp_k, draw, *, bins=128, compact_modes=None, top_vib=50, vib_gamma=0.0, legacy_sigmas=(135.0, 80.0)):
    """One frozen disorder realization, drawn in original source order before folding the ring."""
    units = np.array([0, 8, 1, 7, 2, 6, 3, 5, 4])
    if preset == 'cupellini':
        h, mu, baths, sigma, info = cupellini(temp_k, bins, compact_modes=compact_modes)
        order = (3 * units[:, None] + np.arange(3)).ravel()
        frame = float(np.trace(h) / len(h))
    elif preset == 'legacy_50':
        h, mu, baths, info = lh2_hamiltonian_for_temp(
            temp_k, top_vib=top_vib, vib_gamma=vib_gamma, frozen=temp_k == 293
        )
        sigma = np.repeat(legacy_sigmas, [18, 9])
        order = np.column_stack((2 * units, 2 * units + 1, 18 + units)).ravel()
        frame = 12050.0
    else:
        raise ValueError(f'Unknown LH2 preset {preset!r}.')
    shift = np.zeros(len(h)) if draw == 'clean' else np.random.default_rng(int(draw)).normal(0.0, sigma)
    # A common frame for all realizations keeps material spectra on identical axes.
    return (
        (h + np.diag(shift))[np.ix_(order, order)],
        mu[order],
        [baths[i] for i in order],
        frame,
        dict(**info, site_order=order.tolist(), shift_cm=shift.tolist()),
    )


def load_lh2_exp_2des(temp_k=293, pol='MA', t2_list=None, zip_path=EXP_ZIP):
    """Read native phased maps as (pump, waiting, probe), with exact waiting-time matching."""
    with zipfile.ZipFile(zip_path) as archive:
        pattern = re.compile(
            rf'(?:^|/)2DES/{int(temp_k)} K/([^/]*_{pol}(?:_phased)?)/2D_Total_Real_(-?\d+(?:\.\d+)?) fs\.txt$'
        )
        files = {}
        for name in archive.namelist():
            match = pattern.search(name)
            if match:
                delay = float(match[2])
                if delay in files:
                    raise ValueError(f'Ambiguous {temp_k} K {pol} archive map at {delay} fs.')
                files[delay] = name
        if not files:
            raise FileNotFoundError(f'No {temp_k} K {pol} 2DES maps in {zip_path}.')
        t2 = np.array(sorted(files) if t2_list is None else t2_list, dtype=float)
        maps = []
        w1 = w3 = None
        if not len(t2):
            raise ValueError('Select at least one experimental delay.')
        for t in t2:
            if t not in files:
                raise KeyError(f'Missing {temp_k} K {pol} map at exactly {t} fs.')
            with archive.open(files[t]) as src:
                data = np.loadtxt(src)
            a, b = data[0, 1:] * 1000, data[1:, 0] * 1000
            if maps and not (np.array_equal(a, w1) and np.array_equal(b, w3)):
                raise ValueError(f'Native frequency grids differ at {t} fs.')
            w1, w3 = a, b
            maps.append(data[1:, 1:].T)
    return dict(w1=w1, w3=w3, t2=t2, s_real=np.stack(maps, axis=1), folder=files[t2[0]].rsplit('/', 1)[0])


def cupellini_correlation(temp_k, bins, times, *, compact_modes=None):
    """Compare each finite-bath C(t) to Gauss integration of the original linear table."""
    times = np.asarray(times, dtype=float)
    _, _, baths, _, _ = cupellini(temp_k, bins, compact_modes=compact_modes)
    tab = np.loadtxt(DATA_DIR / f'bath_q_{temp_k}K.csv', delimiter=',', skiprows=1)
    nodes, weights = np.polynomial.legendre.leggauss(4)
    frac = 0.5 * (1 + nodes)
    dw = np.diff(tab[:, 0])
    w = (tab[:-1, 0, None] + dw[:, None] * frac).ravel()
    q = tab[:-1, None, 1:] + np.diff(tab[:, 1:], axis=0)[:, None, :] * frac[None, :, None]
    areas = (q * (0.5 * dw[:, None] * weights)[..., None]).reshape(-1, 3)
    thermal = areas / np.tanh(w[:, None] / (2 * KB_CM_PER_K * temp_k))
    exact = np.empty((len(times), 3), complex)
    approx = np.empty_like(exact)
    for start in range(0, len(times), 128):
        sl = slice(start, start + 128)
        phases = np.outer(CM_TO_RAD_FS * times[sl], w)
        exact[sl] = np.cos(phases) @ thermal - 1j * np.sin(phases) @ areas
    for c, b in enumerate((baths[0], baths[2], baths[1])):
        if isinstance(b, RationalBath):
            approx[:, c] = (np.exp(np.outer(times, b.exponents)) @ b.residues) / CM_TO_RAD_FS**2
            continue
        freq = b['freq']
        g2 = b['hr'] * freq**2
        phases = np.outer(times * CM_TO_RAD_FS, freq)
        approx[:, c] = (
            np.cos(phases) @ (g2 / np.tanh(freq / (2 * KB_CM_PER_K * temp_k))) - 1j * np.sin(phases) @ g2
        )
    return exact, approx
