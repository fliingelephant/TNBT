"""1D Damped Holstein Organic Semiconductor Carrier Mobility via TNBT Kubo C_jj(t).

Computes finite-temperature correlated equilibrium rho_eq, real-time current-current
correlation C_jj(t) = Tr[j G(t)(j rho_eq)], time-dependent diffusion constant
D(t) = int_0^t Re C_jj(tau) dtau, and dynamical/DC mobility mu(w) using:
  1. Strictly CPTP sinh-grid NNLS pseudomode representation of the exact quantum
     finite-T Brownian-oscillator bath J_BO(w) = 2 * lam_r * g * w0^2 * w / ((w0^2-w^2)^2 + g^2 w^2).
  2. Real-time KMS thermalization from uniform (1/N) I_e (x) rho_vac -> correlated polaron rho_eq.
  3. Exact nearest-neighbor MPO application rho_eq -> j rho_eq and exact backward
     current observability O(t) = G^dagger(t)(j) for full-tree Balanced Truncation.
"""
import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm
from scipy.optimize import nnls

from tnbt import gaussian, multi

jax.config.update('jax_enable_x64', True)

# Exact dimensionless-to-TNBT unit bridge: J_dimless = 1.0 <-> 1.0 fs = 1.0 (hbar / J)
J_TO_CM = 1.0 / gaussian.CM_TO_RAD_FS
KB_CM_PER_K = 0.6950348


def holstein_hamiltonian(n_sites, j_hop=1.0, periodic=False):
    """1D tight-binding Hamiltonian H_e = -J sum (|n><n+1| + h.c.) in cm^-1."""
    h = np.zeros((n_sites, n_sites), dtype=np.float64)
    for s in range(n_sites - 1):
        h[s, s + 1] = -j_hop * J_TO_CM
        h[s + 1, s] = -j_hop * J_TO_CM
    if periodic and n_sites > 2:
        h[0, n_sites - 1] = -j_hop * J_TO_CM
        h[n_sites - 1, 0] = -j_hop * J_TO_CM
    return h


def nn_operator_network(n_sites, c_plus, c_minus, periodic=False):
    """Exact (1, 1) comb root network for A = sum_s (c_plus |s+1><s| + c_minus |s><s+1|)."""
    # For current operator j = -i J sum (|s+1><s| - |s><s+1|): c_plus = -1j*J, c_minus = +1j*J.
    # For kinetic energy H_e = -J sum (|s+1><s| + |s><s+1|): c_plus = -J, c_minus = -J.
    one = jnp.ones((1, 1, 1), dtype=jnp.complex128)
    roots = []
    for s in range(n_sites):
        r = {}
        if s < n_sites - 1:
            r[(0, 0), (0, 0)] = one
        if s > 0:
            r[(1, 1), (1, 1)] = one
        if not periodic or n_sites <= 2:
            if s < n_sites - 1:
                r[(0, 0), (0, 1)] = jnp.asarray([[[c_plus]]], dtype=jnp.complex128)
                r[(0, 0), (1, 0)] = jnp.asarray([[[c_minus]]], dtype=jnp.complex128)
            if s > 0:
                r[(0, 1), (1, 1)] = one
                r[(1, 0), (1, 1)] = one
        else:
            # Channel 0: adjacent hop (s -> s+1); Channel 1: periodic wrap-around (0 <-> N-1)
            # |0><N-1| has coeff c_plus (ket at 0, bra at N-1) -> (0,0)->(1,0) ch1 at s=0, (1,0)->(1,1) ch1 at N-1
            # |N-1><0| has coeff c_minus (bra at 0, ket at N-1) -> (0,0)->(0,1) ch1 at s=0, (0,1)->(1,1) ch1 at N-1
            if s == 0:
                r[(0, 0), (0, 1)] = jnp.asarray([[[c_plus, c_minus]]], dtype=jnp.complex128)
                r[(0, 0), (1, 0)] = jnp.asarray([[[c_minus, c_plus]]], dtype=jnp.complex128)
            elif s < n_sites - 1:
                r[(0, 0), (0, 1)] = jnp.asarray([[[c_plus, 0.0]]], dtype=jnp.complex128)
                r[(0, 0), (1, 0)] = jnp.asarray([[[c_minus, 0.0]]], dtype=jnp.complex128)
                r[(0, 1), (1, 1)] = jnp.asarray([[[1.0]], [[0.0]]], dtype=jnp.complex128)
                r[(1, 0), (1, 1)] = jnp.asarray([[[1.0]], [[0.0]]], dtype=jnp.complex128)
                e11 = jnp.zeros((2, 1, 2), dtype=jnp.complex128).at[1, 0, 1].set(1.0)
                r[(0, 1), (0, 1)] = e11
                r[(1, 0), (1, 0)] = e11
            else:
                r[(0, 1), (1, 1)] = jnp.asarray([[[1.0]], [[1.0]]], dtype=jnp.complex128)
                r[(1, 0), (1, 1)] = jnp.asarray([[[1.0]], [[1.0]]], dtype=jnp.complex128)
        roots.append(r)
    return roots


def apply_nn_ket(roots, c_plus, c_minus, periodic=False):
    """Exact ket left-multiplication X -> A @ X for A = sum_s (c_plus |s+1><s| + c_minus |s><s+1|)."""
    n = len(roots)
    n_k = max(r[0] for _, r in roots[-1])
    old_bonds = [{(0, 0): 1}]
    for s in range(n):
        bd = {}
        for (_, r), val in roots[s].items():
            bd[r] = val.shape[2]
        old_bonds.append(bd)

    # Automaton states u:
    #   0: pre-hop (dn_k = 0)
    #   1: ket annihilated at s-1, will create at s (dn_k = -1, coeff c_plus -> |s><s-1|)
    #   2: ket created at s-1, will annihilate at s (dn_k = +1, coeff c_minus -> |s-1><s|)
    #   3: post-hop (dn_k = 0)
    # Periodic wrap-around:
    #   4: ket created at 0, will annihilate at N-1 (dn_k = +1, coeff c_plus -> |0><N-1|)
    #   5: ket annihilated at 0, will create at N-1 (dn_k = -1, coeff c_minus -> |N-1><0|)
    dnk_of = {0: 0, 1: -1, 2: +1, 3: 0, 4: +1, 5: -1}
    bond_map, bond_dim = [], []
    for s in range(n + 1):
        if s == 0:
            u_vals = (0,)
        elif s == n:
            u_vals = (3,)
        else:
            u_vals = (0, 1, 2, 3, 4, 5) if (periodic and n > 2) else (0, 1, 2, 3)
        offsets, cur = {}, {}
        for u in u_vals:
            du = dnk_of[u]
            for q_old, dim in sorted(old_bonds[s].items()):
                nk_new = q_old[0] + du
                if 0 <= nk_new <= n_k:
                    q_new = (nk_new, q_old[1])
                    off = cur.get(q_new, 0)
                    offsets[u, q_old] = (q_new, off, dim)
                    cur[q_new] = off + dim
        bond_map.append(offsets)
        bond_dim.append(cur)

    new_roots = []
    for s in range(n):
        bm_l, bm_r = bond_map[s], bond_map[s + 1]
        bd_l, bd_r = bond_dim[s], bond_dim[s + 1]
        b_arm = next(iter(roots[s].values())).shape[1]
        acc = {}

        def _add(ul, ur, l, r, coeff, val):
            if (ul, l) not in bm_l or (ur, r) not in bm_r:
                return
            ql, ol, dl = bm_l[ul, l]
            qr, or_, dr = bm_r[ur, r]
            dk_out = qr[0] - ql[0]
            if dk_out not in (0, 1):
                return
            key = (ql, qr)
            if key not in acc:
                acc[key] = jnp.zeros((bd_l[ql], b_arm, bd_r[qr]), dtype=jnp.complex128)
            acc[key] = acc[key].at[ol:ol + dl, :, or_:or_ + dr].add(coeff * val)

        for (l, r), val in roots[s].items():
            dk_in = r[0] - l[0]
            # Identity pass-through in u=0, 3 (and wrap carry u=4, 5 in interior)
            _add(0, 0, l, r, 1.0, val)
            _add(3, 3, l, r, 1.0, val)
            if periodic and n > 2 and 0 < s < n - 1:
                _add(4, 4, l, r, 1.0, val)
                _add(5, 5, l, r, 1.0, val)
            # Adjacent hop transitions
            if dk_in == 1:
                _add(0, 1, l, r, c_plus, val)   # annihilate ket at s -> create at s+1 (|s+1><s|)
                _add(2, 3, l, r, 1.0, val)      # annihilate ket at s after create at s-1 (|s-1><s|)
            else:
                _add(1, 3, l, r, 1.0, val)      # create ket at s after annihilate at s-1 (|s><s-1|)
                _add(0, 2, l, r, c_minus, val)  # create ket at s -> annihilate at s+1 (|s><s+1|)
            # Periodic wrap-around transitions
            if periodic and n > 2:
                if s == 0:
                    if dk_in == 0:
                        _add(0, 4, l, r, c_plus, val)   # create ket at 0 -> annihilate at N-1 (|0><N-1|)
                    else:
                        _add(0, 5, l, r, c_minus, val)  # annihilate ket at 0 -> create at N-1 (|N-1><0|)
                elif s == n - 1:
                    if dk_in == 1:
                        _add(4, 3, l, r, 1.0, val)
                    else:
                        _add(5, 3, l, r, 1.0, val)
        new_roots.append(acc)
    return new_roots


def fit_brownian_cptp(
    w0, lam_h, gamma_over_w0, temp, *, j_hop=1.0,
    t_max=20.0, n_grid=84, alpha_cap=1.8, match_disorder_variance=False,
):
    """Strictly CPTP T=0 +/-w sinh-grid NNLS pseudomode fit to quantum Brownian-oscillator BCF.

    Dimensionless units (J=1, hbar=1, kB=1):
      lam_reorg = g0^2 / w0 = 2 * lam_h * j_hop,
      gamma = 2 * gamma_0 = 2 * gamma_over_w0 * w0,
      J_BO(w) = 2 * lam_reorg * gamma * w0^2 * w / ((w0^2 - w^2)^2 + gamma^2 * w^2).

    If `match_disorder_variance=True`, rescales J_BO so C_BO(0) matches the single-mode
    static disorder variance g0^2 coth(w0 / (2 T)) (matching Mitric et al. PRB 2026 Eq. 5).
    """
    lam_reorg = 2.0 * lam_h * j_hop
    g0_sq = lam_reorg * w0
    gamma = 2.0 * gamma_over_w0 * w0
    disc = w0 ** 2 - (0.5 * gamma) ** 2
    g_slow = (2.0 * (0.5 * gamma - np.sqrt(-disc))) if disc < 0.0 else gamma

    w_hi = max(14.0 * w0, 14.0 * temp, 10.0 * gamma, 14.0)
    w_lo = -max(10.0 * w0, 14.0 * temp, 8.0 * gamma, 12.0)
    u_int = np.linspace(-6.0, 6.5, 32001)
    ws = 0.2 * w0 * np.sinh(u_int)
    ws = ws[(ws >= w_lo) & (ws <= w_hi)]
    jw = 2.0 * lam_reorg * gamma * (w0 ** 2) * ws / ((w0 ** 2 - ws ** 2) ** 2 + (gamma * ws) ** 2)
    x = ws / temp
    sw = np.where(
        np.abs(x) < 1e-6,
        (2.0 * lam_reorg * gamma / (w0 ** 2)) * temp / np.pi,
        (jw / np.pi) / np.where(np.abs(x) < 1e-6, 1.0, 1.0 - np.exp(-x)),
    )
    c0_bo = float(np.trapezoid(sw, ws))
    scale = (float(g0_sq / np.tanh(0.5 * w0 / temp)) / c0_bo) if match_disorder_variance else 1.0
    sw *= scale
    lam_reorg *= scale

    ts = np.unique(np.concatenate([
        np.linspace(0.0, 2.0, 41),
        np.linspace(2.0, 10.0, 81),
        np.linspace(10.0, t_max, 101),
    ]))
    c_ex = np.trapezoid(sw[:, None] * np.exp(-1j * ws[:, None] * ts[None, :]), ws, axis=0)

    u = np.linspace(-3.8, 4.2, max(n_grid, 96))
    wg = 0.12 * w0 * np.sinh(u)
    gg = np.maximum(0.15 * min(w0, g_slow), 0.9 * np.gradient(wg))
    ew, eg = [0.0, 0.0], [g_slow, 0.4 * g_slow]
    if disc > 0.0:
        we = np.sqrt(disc)
        ew += [we, -we, w0, -w0]
        eg += [gamma, gamma, 0.5 * gamma, 0.5 * gamma]
    wg = np.concatenate([ew, wg])
    gg = np.concatenate([eg, gg])

    # Joint time-domain C(t) + frequency-domain S(w) NNLS to enforce KMS detailed balance across the band!
    wf_g = np.concatenate([np.linspace(-3.5, -0.6, 20), np.linspace(-0.5, 0.5, 31), np.linspace(0.6, 3.5, 20)])
    sw_t = np.interp(wf_g, ws, sw)
    l_mat = (0.5 * gg[None, :]) / ((wf_g[:, None] - wg[None, :]) ** 2 + (0.5 * gg[None, :]) ** 2) / np.pi
    sw_sc = np.maximum(sw_t, 5e-3 * float(np.max(sw)))

    phi = np.exp((-0.5 * gg[None, :] - 1j * wg[None, :]) * ts[:, None])
    wt = 1.0 + 1.5 * (ts / t_max)
    lam_row = wg / (wg ** 2 + 0.25 * gg ** 2)
    c2, _ = nnls(
        np.vstack([
            phi.real * wt[:, None] / abs(c_ex[0]),
            phi.imag * wt[:, None] / abs(c_ex[0]),
            0.15 * l_mat / sw_sc[:, None],
            2.0 * lam_row[None, :] / max(lam_reorg, 1e-12),
        ]),
        np.concatenate([
            c_ex.real * wt / abs(c_ex[0]),
            c_ex.imag * wt / abs(c_ex[0]),
            0.15 * sw_t / sw_sc,
            [2.0],
        ]),
    )
    nz = c2 > 1e-3 * np.max(c2)
    wf, gf, c2f = wg[nz], gg[nz], c2[nz]

    c_fit = np.sum(c2f[:, None] * np.exp((-0.5 * gf[:, None] - 1j * wf[:, None]) * ts[None, :]), axis=0)
    diag = dict(
        lam_target=float(lam_reorg),
        lam_fit=float(np.sum(c2f * wf / (wf ** 2 + 0.25 * gf ** 2))),
        c0_target=float(c_ex[0].real),
        c0_fit=float(c_fit[0].real),
        err_rel=float(np.max(np.abs(c_fit - c_ex)) / abs(c_ex[0])),
        l2_rel=float(np.linalg.norm(c_fit - c_ex) / np.linalg.norm(c_ex)),
        scale=float(scale),
    )

    # Split high-displacement modes using exact population-sector displacement sqrt(2)*c*|int|
    w_s, g_s, c_s = [], [], []
    for wk, gk, ck2 in zip(wf, gf, c2f):
        ck = np.sqrt(ck2)
        pole = -0.5 * gk + 1j * wk
        im = np.max(np.abs(np.expm1(pole * ts) / pole))
        k = max(1, int(np.ceil((np.sqrt(2.0) * ck * im / alpha_cap) ** 2)))
        w_safe = wk if abs(wk) >= 1e-3 else (1e-3 if wk >= 0.0 else -1e-3)
        for _ in range(k):
            w_s.append(w_safe)
            g_s.append(gk)
            c_s.append(ck / np.sqrt(k))
    w_s = np.asarray(w_s, dtype=np.float64) * J_TO_CM
    g_s = np.asarray(g_s, dtype=np.float64) * J_TO_CM
    c_s = np.asarray(c_s, dtype=np.float64) * J_TO_CM
    diag['n_modes'] = int(len(w_s))
    return dict(freq=w_s, rate=g_s, hr=(c_s / w_s) ** 2, temp=np.zeros_like(w_s)), diag


def build_thermal_star_bath(ws, gs, temp, *, t_max=16.0, alpha_cap=2.4, rate=0.0):
    """Build exact positive-frequency thermal bath (exact KMS, ZERO 1/w^2 tail) with mode splitting."""
    ws = np.asarray(ws, dtype=np.float64)
    gs = np.asarray(gs, dtype=np.float64)
    ts = np.linspace(0.0, t_max, max(81, int(round(t_max * 10)) + 1))
    temp_k = float(temp) * J_TO_CM / KB_CM_PER_K
    w_s, g_s, c_s = [], [], []
    for wk, ck in zip(ws, gs):
        width = np.sqrt(1.0 / np.tanh(0.5 * wk / temp))
        pole = -0.5 * rate + 1j * wk
        im = float(np.max(np.abs(np.expm1(pole * ts) / pole)))
        k = max(1, int(np.ceil((np.sqrt(2.0) * ck * width * im / alpha_cap) ** 2)))
        for _ in range(k):
            w_s.append(wk)
            g_s.append(rate)
            c_s.append(ck / np.sqrt(k))
    w_s = np.asarray(w_s, dtype=np.float64) * J_TO_CM
    g_s = np.asarray(g_s, dtype=np.float64) * J_TO_CM
    c_s = np.asarray(c_s, dtype=np.float64) * J_TO_CM
    c0_ex = float(np.sum((gs ** 2) / np.tanh(0.5 * ws / temp)))
    lam_ex = float(np.sum((gs ** 2) / ws))
    diag = dict(
        bath_type='thermal_star',
        n_base=int(len(ws)),
        n_modes=int(len(w_s)),
        lam_target=lam_ex,
        lam_fit=lam_ex,
        c0_target=c0_ex,
        c0_fit=c0_ex,
        err_rel=0.0,
        l2_rel=0.0,
        scale=1.0,
    )
    return dict(freq=w_s, rate=g_s, hr=(c_s / w_s) ** 2, temp=np.full_like(w_s, temp_k)), diag


def load_mitric_fig1_bath(gamma_over_w0, temp=1.0, *, t_max=16.0, alpha_cap=2.4, zip_path=None):
    """Load exact 11-mode thermal bath from Mitric PRB 2026 Zenodo Fig 1 (exact 1-to-1 match)."""
    import zipfile
    from pathlib import Path
    if zip_path is None:
        zip_path = Path(__file__).resolve().parent.parent / 'external_data' / 'organic_transport_2026.zip'
    g_map = {0.05: '0.05', 0.15: '0.15', 0.25: '0.25', 0.50: '0.5', 0.80: '0.8', 1.70: '1.7'}
    g_key = min(g_map, key=lambda x: abs(x - gamma_over_w0))
    if abs(g_key - gamma_over_w0) > 1e-3:
        raise ValueError(f'No Mitric Fig 1 file for gamma/w0={gamma_over_w0}')
    g_str = g_map[g_key]
    with zipfile.ZipFile(zip_path) as z:
        gxi = np.loadtxt(z.open(f'Zenodo_data/Fig_1/Fig1_gxis_gamma_over_omega0_{g_str}.txt'))
    ws = gxi[:, 0] / 3.0
    gs = gxi[:, 1]
    return build_thermal_star_bath(ws, gs, temp, t_max=t_max, alpha_cap=alpha_cap, rate=0.0)


def fit_brownian_thermal_star(
    w0, lam_h, gamma_over_w0, temp, *, j_hop=1.0,
    n_base=20, t_max=16.0, alpha_cap=2.4, match_disorder_variance=False,
):
    """Discretize continuous J_BO(w) directly into positive-frequency thermal modes (exact KMS!)."""
    lam_reorg = 2.0 * lam_h * j_hop
    g0_sq = lam_reorg * w0
    gamma = 2.0 * gamma_over_w0 * w0
    w_min = max(0.05 * w0, 0.03)
    w_max = max(3.5 * w0, w0 + 4.0 * gamma)
    edges = np.linspace(w_min, w_max, n_base + 1)
    ws = 0.5 * (edges[:-1] + edges[1:])
    dw = np.diff(edges)
    jw = 2.0 * lam_reorg * gamma * (w0 ** 2) * ws / ((w0 ** 2 - ws ** 2) ** 2 + (gamma * ws) ** 2)
    g2 = (jw / np.pi) * dw
    if match_disorder_variance:
        c0_target = float(g0_sq / np.tanh(0.5 * w0 / temp))
        c0_cur = float(np.sum(g2 / np.tanh(0.5 * ws / temp)))
        g2 *= c0_target / c0_cur
    else:
        lam_cur = float(np.sum(g2 / ws))
        g2 *= lam_reorg / lam_cur
    return build_thermal_star_bath(ws, np.sqrt(g2), temp, t_max=t_max, alpha_cap=alpha_cap, rate=0.0)


def matrix_to_root_network(mat, tol=1e-13):
    """Exact SVD-compressed (1, 1) comb root network for any NxN electronic matrix M = sum M_mn |m><n|."""
    mat = np.asarray(mat, dtype=np.complex128)
    n = mat.shape[0]
    cutoff = tol * max(float(np.linalg.norm(mat)), 1e-30)
    one = jnp.ones((1, 1, 1), dtype=jnp.complex128)
    # Upper (m < n -> ket before bra -> sector (1,0)) and lower (n < m -> bra before ket -> sector (0,1))
    tail_u = np.zeros((0, n), dtype=np.complex128)
    tail_l = np.zeros((0, n), dtype=np.complex128)
    roots = []
    for s in range(n):
        r = {}
        if s < n - 1:
            r[(0, 0), (0, 0)] = one
        if s > 0:
            r[(1, 1), (1, 1)] = one
        if abs(mat[s, s]) > cutoff:
            r[(0, 0), (1, 1)] = jnp.asarray([[[mat[s, s]]]], dtype=jnp.complex128)
        # Close incoming (1,0) and (0,1) chains at site s
        if tail_u.shape[0] > 0:
            r[(1, 0), (1, 1)] = jnp.asarray(tail_u[:, 0][:, None, None], dtype=jnp.complex128)
        if tail_l.shape[0] > 0:
            r[(0, 1), (1, 1)] = jnp.asarray(tail_l[:, 0][:, None, None], dtype=jnp.complex128)
        if s < n - 1:
            # Upper: ket placed <= s, bra placed > s -> rows [tail_u[:,1:], mat[s, s+1:]]
            bu = np.vstack((tail_u[:, 1:], mat[s:s + 1, s + 1:]))
            uu, su, vhu = np.linalg.svd(bu, full_matrices=False)
            ku = int(np.sum(su > cutoff))
            if ku > 0:
                uu, su, vhu = uu[:, :ku], su[:ku], vhu[:ku, :]
                r[(0, 0), (1, 0)] = jnp.asarray(uu[-1:, :][:, None, :], dtype=jnp.complex128)
                if tail_u.shape[0] > 0:
                    r[(1, 0), (1, 0)] = jnp.asarray(uu[:-1, :][:, None, :], dtype=jnp.complex128)
                tail_u = su[:, None] * vhu
            else:
                tail_u = np.zeros((0, n - s - 1), dtype=np.complex128)
            # Lower: bra placed <= s, ket placed > s -> M[ket, bra] = mat[s+1:, s]
            bl = np.vstack((tail_l[:, 1:], mat[s + 1:, s:s + 1].T))
            ul, sl, vhl = np.linalg.svd(bl, full_matrices=False)
            kl = int(np.sum(sl > cutoff))
            if kl > 0:
                ul, sl, vhl = ul[:, :kl], sl[:kl], vhl[:kl, :]
                r[(0, 0), (0, 1)] = jnp.asarray(ul[-1:, :][:, None, :], dtype=jnp.complex128)
                if tail_l.shape[0] > 0:
                    r[(0, 1), (0, 1)] = jnp.asarray(ul[:-1, :][:, None, :], dtype=jnp.complex128)
                tail_l = sl[:, None] * vhl
            else:
                tail_l = np.zeros((0, n - s - 1), dtype=np.complex128)
        roots.append(r)
    return roots


def zipper_ring_perm(n_sites):
    """Fold a 1D periodic ring into zipper order [0, N-1, 1, N-2, ...] so all hops have distance <= 2!"""
    perm = []
    lo, hi = 0, n_sites - 1
    while lo <= hi:
        perm.append(lo)
        if lo != hi:
            perm.append(hi)
        lo += 1
        hi -= 1
    return np.array(perm, dtype=np.int64)


def apply_ket_hermitian(roots, mat):
    """Exact ket left-multiplication X -> M @ X for any NxN Hermitian matrix M (arbitrary ordering!)."""
    n = len(roots)
    n_k = max(r[0] for _, r in roots[-1])
    w_mpo = multi.build_mpo(np.asarray(mat, dtype=np.complex128) / gaussian.CM_TO_RAD_FS)

    old_bonds = [{(0, 0): 1}]
    for s in range(n):
        bd = {}
        for (_, r), val in roots[s].items():
            bd[r] = val.shape[2]
        old_bonds.append(bd)

    # Determine MPO virtual dimensions per bond s in 0..n and state m in (0,1,2,3)
    mpo_dims = [{0: 1}]
    for s in range(n):
        md = {}
        for (_, mr), arr in w_mpo[s].items():
            md[mr] = arr.shape[1]
        mpo_dims.append(md)
    mpo_dims[-1] = {3: 1}

    dnk_of = {0: 0, 1: -1, 2: +1, 3: 0}
    bond_map, bond_dim = [], []
    for s in range(n + 1):
        offsets, cur = {}, {}
        for m, dm in sorted(mpo_dims[s].items()):
            du = dnk_of[m]
            for q_old, dq in sorted(old_bonds[s].items()):
                nk_new = q_old[0] + du
                if 0 <= nk_new <= n_k:
                    q_new = (nk_new, q_old[1])
                    off = cur.get(q_new, 0)
                    offsets[m, q_old] = (q_new, off, dm, dq)
                    cur[q_new] = off + dm * dq
        bond_map.append(offsets)
        bond_dim.append(cur)

    new_roots = []
    for s in range(n):
        bm_l, bm_r = bond_map[s], bond_map[s + 1]
        bd_l, bd_r = bond_dim[s], bond_dim[s + 1]
        b_arm = next(iter(roots[s].values())).shape[1]
        w_s = w_mpo[s]
        acc = {}
        for (l, r), val in roots[s].items():
            dn_in = r[0] - l[0]
            for dn_out in (0, 1):
                for ml, mr in multi._LOCAL_MPO_TRANS[dn_out, dn_in]:
                    if (ml, mr) not in w_s or (ml, l) not in bm_l or (mr, r) not in bm_r:
                        continue
                    ql, ol, dml, dql = bm_l[ml, l]
                    qr, or_, dmr, dqr = bm_r[mr, r]
                    if qr[0] - ql[0] != dn_out:
                        continue
                    # Contract MPO block w_s[ml, mr] (dml, dmr) x val (dql, b_arm, dqr) -> (dml*dql, b_arm, dmr*dqr)
                    blk = jnp.einsum('ab,xiy->axiby', w_s[ml, mr], val).reshape(dml * dql, b_arm, dmr * dqr)
                    key = (ql, qr)
                    if key not in acc:
                        acc[key] = jnp.zeros((bd_l[ql], b_arm, bd_r[qr]), dtype=jnp.complex128)
                    acc[key] = acc[key].at[ol:ol + dml * dql, :, or_:or_ + dmr * dqr].add(blk)
        new_roots.append(acc)
    return new_roots


def local_controllability_metric(prep, n_steps, reg=1e-4):
    """Exact 1-mode controllability Gramian P_loc (O(1) ms) to pre-whiten adjoint combs.

    Eliminates non-normal Bargmann growth in backward Heisenberg evolutions G^dagger(t)(O)
    by balancing every mode against its exact single-mode forward trajectory G_m(t)|0>.
    """
    n_sites = len(prep['gates_fwd'])
    stride = max(1, n_steps // 60)
    wh, inv = [], []
    if prep['shared']:
        gf = np.asarray(prep['gates_fwd'][0])
        m_cnt, _, dim, _ = gf.shape
        p_gram = np.zeros((m_cnt, dim, dim), dtype=np.complex128)
        vf = np.zeros((m_cnt, 4, dim), dtype=np.complex128)
        vf[:, :, 0] = 1.0
        cnt = 0
        for step in range(1, n_steps + 1):
            vf = np.einsum('msij,msj->msi', gf, vf)
            if step % stride == 0 or step == n_steps:
                p_gram += np.einsum('msi,msj->mij', vf[:, 1:, :], vf[:, 1:, :].conj())
                cnt += 3
        w0, wi0 = multi._whiten_metric_complex(jnp.asarray(p_gram / max(cnt, 1)), reg=reg)
        wh = [w0] * n_sites
        inv = [wi0] * n_sites
    else:
        for gf_j in prep['gates_fwd']:
            gf = np.asarray(gf_j)
            m_cnt, _, dim, _ = gf.shape
            p_gram = np.zeros((m_cnt, dim, dim), dtype=np.complex128)
            vf = np.zeros((m_cnt, 4, dim), dtype=np.complex128)
            vf[:, :, 0] = 1.0
            cnt = 0
            for step in range(1, n_steps + 1):
                vf = np.einsum('msij,msj->msi', gf, vf)
                if step % stride == 0 or step == n_steps:
                    p_gram += np.einsum('msi,msj->mij', vf[:, 1:, :], vf[:, 1:, :].conj())
                    cnt += 3
            w_s, wi_s = multi._whiten_metric_complex(jnp.asarray(p_gram / max(cnt, 1)), reg=reg)
            wh.append(w_s)
            inv.append(wi_s)
    return dict(whitening=wh, inverse=inv, bundles=None, back_bundle=None, bundle_rank=None)


def compute_kubo_cjj(
    n_sites, bath, *, temp=1.0, j_hop=1.0, periodic=True,
    t_eq=12.0, t_max=20.0, dt=0.1, degree=6,
    arm_rank=8, back_rank=12, bundle_rank=12,
    metric='full', backbone_bt=True, q_samples=24,
    k_exp=2, krylov_dim=6, eq_arm_rank=None, eq_back_rank=None,
    init_gibbs=True, basis='bargmann',
):
    """Compute correlated equilibrium <H_e> and Kubo C_jj(t), D(t), mu(w) via TNBT."""
    h_raw = holstein_hamiltonian(n_sites, j_hop=j_hop, periodic=periodic)
    j_raw = np.zeros((n_sites, n_sites), dtype=np.complex128)
    for s in range(n_sites - 1):
        j_raw[s + 1, s] = -1j * j_hop
        j_raw[s, s + 1] = +1j * j_hop
    if periodic and n_sites > 2:
        j_raw[0, n_sites - 1] = -1j * j_hop
        j_raw[n_sites - 1, 0] = +1j * j_hop

    # Fold periodic ring in zipper order [0, N-1, 1, N-2, ...] so every bond has distance <= 2!
    perm = zipper_ring_perm(n_sites) if (periodic and n_sites > 3) else np.arange(n_sites)
    h = h_raw[np.ix_(perm, perm)]
    h_dimless = h / J_TO_CM
    j_mat = j_raw[np.ix_(perm, perm)]

    is_wh = (basis == 'wh')
    prep = multi.prepare_propagator(h, bath, dt, degree=degree, basis=basis)
    vac_a = multi.initial_arms(prep['site_dims'])
    tr_a = multi.initial_arms(prep['site_dims'], init_vec=prep['trace_vec']) if is_wh else vac_a

    # Exact (1, 1) operator networks in the folded basis
    id_r = multi.identity_network(n_sites, 1)
    h_op_r = matrix_to_root_network(h_dimless)
    j_op_r = matrix_to_root_network(j_mat)

    def _select_contractive(saved_dict, idx_list, pad_b, guard_ratio=2.0):
        """Russo-Dye unital contractivity filter: drop snapshots after any non-normal regrowth."""
        kept = []
        av0 = None
        for k in idx_list:
            r_k, a_k = saved_dict[k]
            _, av = multi._root_grams(r_k, pad_b)
            av_sum = sum(float(x) for x in av)
            if av0 is None:
                av0 = av_sum
            elif len(kept) >= 3 and av0 > 0.0 and av_sum > guard_ratio * av0:
                break
            kept.append(k)
        return kept

    # 1. Backward current observability O(t) = G^dagger(t)(j)
    # In WH basis: orthonormal & globally well-conditioned (skip_whitening=True, no P_loc needed!);
    # in Bargmann basis: pre-whiten by exact 1-mode P_loc!
    n_steps = int(round(t_max / dt))
    n_eq = int(round(t_eq / dt))
    fut_ploc = (None if is_wh else local_controllability_metric(prep, max(n_steps, n_eq))) if metric != 'plain' else None
    fut_kubo = None
    if metric != 'plain':
        bwd_idx = sorted(set(int(i) for i in np.linspace(1, n_steps, min(q_samples, n_steps))))
        bwd_saved, inv_p = multi.evolve_state(
            j_op_r, tr_a, h, bath, bwd_idx[-1], dt,
            degree=degree, arm_rank=arm_rank, back_rank=back_rank,
            k_exp=k_exp, krylov_dim=krylov_dim, adjoint=True,
            fut=fut_ploc, save_steps=bwd_idx, prebuilt=prep, basis=basis,
        )
        bwd_use = bwd_idx if is_wh else _select_contractive(bwd_saved, bwd_idx, arm_rank)
        fut_kubo = multi.build_metric_from_states(
            [bwd_saved[k] for k in bwd_use],
            prep['mode_counts'], metric=metric, bundle_rank=bundle_rank,
            backbone_bt=backbone_bt, backbone_bundle_rank=bundle_rank,
            guide_inv=inv_p, skip_whitening=is_wh,
        )

    # 2. Thermalize from bare electronic Gibbs state exp(-H_e/T)/Z (x) rho_vac -> correlated polaron rho_eq!
    eq_save = sorted(set(int(i) for i in np.linspace(0, n_eq, min(21, n_eq + 1))))
    if init_gibbs and temp is not None and temp > 0.0:
        rho_e0 = expm(-h_dimless / float(temp))
        rho_e0 = rho_e0 / np.trace(rho_e0)
        rho0_r = matrix_to_root_network(rho_e0)
    else:
        rho0_r = [{k: (v / n_sites if s == 0 else v) for k, v in r.items()} for s, r in enumerate(id_r)]
    # Trace + kinetic-energy observability for thermalization (or plain if metric=='plain')
    fut_eq = None
    if metric != 'plain' and n_eq > 0:
        eq_bwd_idx = sorted(set(int(i) for i in np.linspace(1, max(1, n_eq // 2), min(12, max(1, n_eq // 2)))))
        eq_bwd, inv_peq = multi.evolve_state(
            h_op_r, tr_a, h, bath, eq_bwd_idx[-1], dt,
            degree=degree, arm_rank=min(arm_rank, 8), back_rank=min(back_rank, 10),
            k_exp=k_exp, krylov_dim=krylov_dim, adjoint=True,
            fut=fut_ploc, save_steps=eq_bwd_idx, prebuilt=prep, basis=basis,
        )
        eq_use = eq_bwd_idx if is_wh else _select_contractive(eq_bwd, eq_bwd_idx, min(arm_rank, 8))
        fut_eq = multi.build_metric_from_states(
            [(id_r, tr_a)] + [eq_bwd[k] for k in eq_use],
            prep['mode_counts'], metric=metric, bundle_rank=bundle_rank,
            backbone_bt=backbone_bt, backbone_bundle_rank=bundle_rank,
            guide_inv=inv_peq, skip_whitening=is_wh,
        )
    eq_saved, inv_eq = multi.evolve_state(
        rho0_r, vac_a, h, bath, n_eq, dt,
        degree=degree,
        arm_rank=(arm_rank if eq_arm_rank is None else eq_arm_rank),
        back_rank=(back_rank if eq_back_rank is None else eq_back_rank),
        k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False,
        fut=fut_eq, save_steps=eq_save, prebuilt=prep, basis=basis,
    )
    eq_times = np.asarray(eq_save, dtype=np.float64) * dt
    eq_he = np.array([
        float(np.real(multi.comb_inner(h_op_r, tr_a, *eq_saved[k], ket_inv=inv_eq)))
        for k in eq_save
    ], dtype=np.float64)
    eq_tr = np.array([
        float(np.real(multi.comb_inner(id_r, tr_a, *eq_saved[k], ket_inv=inv_eq)))
        for k in eq_save
    ], dtype=np.float64)

    # Pull rho_eq back to unwhitened coordinates and apply exact folded current operator j on ket!
    r_eq, a_eq_w = eq_saved[n_eq]
    a_eq = (
        tuple(jnp.einsum('mpq,mlqr->mlpr', inv_eq[s], a_eq_w[s]) for s in range(n_sites))
        if inv_eq is not None else a_eq_w
    )
    r_j0 = apply_ket_hermitian(r_eq, j_mat)

    # 3. Evolve rho_j(t) = G(t)(j rho_eq) forward with exact current-observability BT!
    fwd_steps = list(range(n_steps + 1))
    j_saved, inv_j = multi.evolve_state(
        r_j0, a_eq, h, bath, n_steps, dt,
        degree=degree, arm_rank=arm_rank, back_rank=back_rank,
        k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False,
        fut=fut_kubo, save_steps=fwd_steps, prebuilt=prep, basis=basis,
    )
    c_jj = np.array([
        complex(multi.comb_inner(j_op_r, tr_a, *j_saved[k], ket_inv=inv_j))
        for k in fwd_steps
    ], dtype=np.complex128)
    times = np.asarray(fwd_steps, dtype=np.float64) * dt
    # Cumulative trapezoidal D(t) = int_0^t Re C_jj(tau) dtau
    dt_arr = np.diff(times)
    d_t = np.concatenate([[0.0], np.cumsum(0.5 * (c_jj.real[:-1] + c_jj.real[1:]) * dt_arr)])
    return dict(
        times=times, c_jj=c_jj, d_t=d_t,
        eq_times=eq_times, eq_he=eq_he, eq_tr=eq_tr,
    )


def dynamical_mobility(times, c_jj, temp, w_grid=None):
    """Kubo dynamical mobility mu(w) = (2 tanh(w/(2T)) / w) int_0^inf cos(w t) Re C_jj(t) dt."""
    if w_grid is None:
        w_grid = np.linspace(0.0, 4.0, 401)
    dt = float(times[1] - times[0])
    wt = np.ones_like(times)
    wt[0] = 0.5
    wt[-1] = 0.5
    # Integrate cos(w t) Re C_jj(t)
    re_c = c_jj.real * wt * dt
    integ = np.cos(w_grid[:, None] * times[None, :]) @ re_c
    pref = np.where(w_grid < 1e-9, 1.0 / temp, 2.0 * np.tanh(0.5 * w_grid / temp) / np.where(w_grid < 1e-9, 1.0, w_grid))
    return w_grid, pref * integ
