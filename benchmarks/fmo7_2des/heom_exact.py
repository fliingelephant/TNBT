"""Standalone exact JAX HEOM solver for Frenkel-exciton linear & 2DES spectroscopy.

Completely independent of `tnbt` (standard Tanimura-Ishizaki hierarchy on the
0-, 1-, and 2-exciton manifolds) for exact cross-verification of all 6 2DES
pathways (R1..R6), biexciton ESA, dipoles, and 10-polarization isotropic averages.

Supports any site-local exponential bath correlation function
    C(t) = sum_{k=0}^{K-1} c_k * exp(-gamma_k * t),   C(t)^* = sum_k cbar_k * exp(-gamma_k * t),
including both Debye/Matsubara real poles and complex-conjugate thermal Lorentzian pairs.
"""
from functools import partial
from itertools import combinations

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update('jax_enable_x64', True)

CM_TO_RAD_FS = 1.8836515661233488e-4
KB_CM_PER_K = 0.6950348


def debye_poles(lam, wc, temp_k, n_matsubara=0, terminator=True):
    """Exact Debye-Drude J(w) = 2*lam*w*wc/(w^2 + wc^2) poles (c, cbar, gamma, delta_term)."""
    kT = KB_CM_PER_K * temp_k
    beta = 1.0 / kT
    if n_matsubara == 0 and not terminator:
        c = np.array([2.0 * lam * kT - 1j * lam * wc], dtype=np.complex128)
        gamma = np.array([wc], dtype=np.complex128)
        return c, c.conj(), gamma, 0.0
    cot_val = 1.0 / np.tan(0.5 * beta * wc)
    c_list = [lam * wc * (cot_val - 1j)]
    g_list = [wc]
    sum_mats = 0.0
    for k in range(1, n_matsubara + 1):
        nu = 2.0 * np.pi * k / beta
        ck = (4.0 * lam * wc / beta) * (nu / (nu**2 - wc**2))
        c_list.append(ck)
        g_list.append(nu)
        sum_mats += ck / nu
    c = np.asarray(c_list, dtype=np.complex128)
    gamma = np.asarray(g_list, dtype=np.complex128)
    delta = (2.0 * lam / (beta * wc) - lam * cot_val) - sum_mats if terminator else 0.0
    return c, c.conj(), gamma, float(max(0.0, delta))


def lorentzian_poles(freq, rate, hr, temp_k):
    """Exact 2-pole BCF of a thermal damped pseudomode (matches tnbt.gaussian exactly)."""
    c_list, cbar_list, g_list = [], [], []
    for w, g, s, T in zip(np.atleast_1d(freq), np.atleast_1d(rate), np.atleast_1d(hr), np.atleast_1d(temp_k)):
        w, g, s, T = float(w), float(g), float(s), float(T)
        g2 = (w ** 2) * s
        if T > 0.0 and w / (KB_CM_PER_K * T) < 700.0:
            nth = 1.0 / np.expm1(w / (KB_CM_PER_K * T))
            ap = g2 * (nth + 1.0)
            am = g2 * nth
            c_list.extend([ap, am])
            cbar_list.extend([am, ap])
            g_list.extend([0.5 * g + 1j * w, 0.5 * g - 1j * w])
        else:
            c_list.extend([g2, 0.0])
            cbar_list.extend([0.0, g2])
            g_list.extend([0.5 * g + 1j * w, 0.5 * g - 1j * w])
    return (
        np.asarray(c_list, dtype=np.complex128),
        np.asarray(cbar_list, dtype=np.complex128),
        np.asarray(g_list, dtype=np.complex128),
        0.0,
    )


def build_exciton_manifolds(h_site, mu):
    """Build exact 0-, 1-, 2-exciton Hamiltonians, site projectors Q_s, and dipole matrices."""
    h = np.asarray(h_site, dtype=np.float64)
    n = h.shape[0]
    mu = np.asarray(mu, dtype=np.complex128)
    pairs = list(combinations(range(n), 2))
    d0, d1, d2 = 1, n, len(pairs)
    pair_idx = {p: i for i, p in enumerate(pairs)}

    H0 = np.zeros((d0, d0), dtype=np.complex128)
    H1 = h.astype(np.complex128)
    H2 = np.zeros((d2, d2), dtype=np.complex128)
    for idx, (i, j) in enumerate(pairs):
        H2[idx, idx] = h[i, i] + h[j, j]
        for k in range(n):
            if k != i and k != j:
                p1 = (min(k, j), max(k, j))
                p2 = (min(i, k), max(i, k))
                H2[idx, pair_idx[p1]] += h[i, k]
                H2[idx, pair_idx[p2]] += h[j, k]

    Q0 = np.zeros((n, d0), dtype=np.float64)
    Q1 = np.eye(n, dtype=np.float64)
    Q2 = np.zeros((n, d2), dtype=np.float64)
    for idx, (i, j) in enumerate(pairs):
        Q2[i, idx] = 1.0
        Q2[j, idx] = 1.0

    mu10 = mu.reshape(d1, d0)
    mu21 = np.zeros((d2, d1), dtype=np.complex128)
    for idx, (i, j) in enumerate(pairs):
        mu21[idx, j] = mu[i]
        mu21[idx, i] = mu[j]

    return dict(H=(H0, H1, H2), Q=(Q0, Q1, Q2), mu10=mu10, mu21=mu21)


def _build_hierarchy(n_sites, n_poles, depth):
    """Enumerate all multi-indices sum_{s,k} n_{s,k} <= depth and +/-1 adjacency tables."""
    m = n_sites * n_poles
    indices = []

    def gen(pos, rem, cur):
        if pos == m:
            indices.append(tuple(cur))
            return
        for val in range(rem + 1):
            cur.append(val)
            gen(pos + 1, rem - val, cur)
            cur.pop()

    gen(0, depth, [])
    n_ado = len(indices)
    idx_map = {t: i for i, t in enumerate(indices)}
    n_arr = np.asarray(indices, dtype=np.int32)

    up_idx = np.full((n_ado, m), n_ado, dtype=np.int32)
    dn_idx = np.full((n_ado, m), n_ado, dtype=np.int32)
    for i, t in enumerate(indices):
        for a in range(m):
            if t[a] > 0:
                t_dn = t[:a] + (t[a] - 1,) + t[a + 1:]
                dn_idx[i, a] = idx_map[t_dn]
            t_up = t[:a] + (t[a] + 1,) + t[a + 1:]
            if t_up in idx_map:
                up_idx[i, a] = idx_map[t_up]
    return n_arr, up_idx, dn_idx


def _make_rhs(H_k, H_b, Q_k, Q_b, c, cbar, gamma, delta, n_arr, up_idx, dn_idx, adjoint=False):
    n_sites = Q_k.shape[0]
    n_poles = len(c)
    n_ado = n_arr.shape[0]

    Hk = jnp.asarray(H_k * CM_TO_RAD_FS, dtype=jnp.complex128)
    Hb = jnp.asarray(H_b * CM_TO_RAD_FS, dtype=jnp.complex128)
    Qk = jnp.asarray(Q_k, dtype=jnp.float64)
    Qb = jnp.asarray(Q_b, dtype=jnp.float64)
    g_m = jnp.asarray(np.tile(gamma, n_sites) * CM_TO_RAD_FS, dtype=jnp.complex128)
    del_rad = float(delta * CM_TO_RAD_FS)

    decay = jnp.asarray(n_arr, dtype=jnp.float64) @ g_m
    Q_diff = Qk[:, :, None] - Qb[:, None, :]
    term_mat = -del_rad * jnp.sum(Q_diff ** 2, axis=0)

    up_sk = jnp.asarray(up_idx.reshape(n_ado, n_sites, n_poles).transpose(1, 2, 0))
    dn_sk = jnp.asarray(dn_idx.reshape(n_ado, n_sites, n_poles).transpose(1, 2, 0))
    n_sk = jnp.asarray(n_arr.reshape(n_ado, n_sites, n_poles).transpose(1, 2, 0), dtype=jnp.float64)
    c_k = jnp.asarray(c * (CM_TO_RAD_FS ** 2), dtype=jnp.complex128)
    cb_k = jnp.asarray(cbar * (CM_TO_RAD_FS ** 2), dtype=jnp.complex128)
    dk, db = H_k.shape[0], H_b.shape[0]
    zero_pad = jnp.zeros((1, dk, db), dtype=jnp.complex128)

    if not adjoint:
        def rhs(y):
            out = -1j * (jnp.einsum('ij,ajk->aik', Hk, y) - jnp.einsum('aij,jk->aik', y, Hb))
            out = out - decay[:, None, None] * y + term_mat[None, :, :] * y
            y_pad = jnp.concatenate([y, zero_pad], axis=0)
            y_up_sum = jnp.sum(y_pad[up_sk], axis=1)
            out = out - 1j * jnp.einsum('sij,saij->aij', Q_diff, y_up_sum)
            y_dn = y_pad[dn_sk] * n_sk[:, :, :, None, None]
            dn_k = jnp.einsum('k,skaij->saij', c_k, y_dn)
            dn_b = jnp.einsum('k,skaij->saij', cb_k, y_dn)
            out = out - 1j * (
                jnp.einsum('si,saij->aij', Qk, dn_k) - jnp.einsum('sj,saij->aij', Qb, dn_b)
            )
            return out
    else:
        def rhs(y):
            out = 1j * (jnp.einsum('ij,ajk->aik', Hk, y) - jnp.einsum('aij,jk->aik', y, Hb))
            out = out - decay.conj()[:, None, None] * y + term_mat[None, :, :] * y
            y_pad = jnp.concatenate([y, zero_pad], axis=0)
            y_dn_sum = jnp.sum(y_pad[dn_sk], axis=1)
            out = out + 1j * jnp.einsum('sij,saij->aij', Q_diff, y_dn_sum)
            y_up = y_pad[up_sk] * (n_sk + 1.0)[:, :, :, None, None]
            up_k = jnp.einsum('k,skaij->saij', c_k.conj(), y_up)
            up_b = jnp.einsum('k,skaij->saij', cb_k.conj(), y_up)
            out = out + 1j * (
                jnp.einsum('si,saij->aij', Qk, up_k) - jnp.einsum('sj,saij->aij', Qb, up_b)
            )
            return out

    return rhs


def _make_propagator(rhs, step_fs, n_sub):
    h = float(step_fs) / int(n_sub)

    def one_step(y):
        def body(_, cur):
            k1 = rhs(cur)
            k2 = rhs(cur + 0.5 * h * k1)
            k3 = rhs(cur + 0.5 * h * k2)
            k4 = rhs(cur + h * k3)
            return cur + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return jax.lax.fori_loop(0, int(n_sub), body, y)

    @partial(jax.jit, static_argnames=('n_steps',))
    def scan_traj(y0, n_steps):
        if n_steps == 0:
            return y0[None, ...]
        def body(cur, _):
            nxt = one_step(cur)
            return nxt, nxt
        _, rest = jax.lax.scan(body, y0, None, length=n_steps)
        return jnp.concatenate([y0[None, ...], rest], axis=0)

    @partial(jax.jit, static_argnames=('n_steps',))
    def advance_batch(y_batch, n_steps):
        """Advance a batch of (B, n_ado, dk, db) states by `n_steps` steps in one fused XLA scan."""
        if n_steps == 0:
            return y_batch
        step_v = jax.vmap(one_step)
        return jax.lax.fori_loop(0, n_steps, lambda _, cur: step_v(cur), y_batch)

    return scan_traj, advance_batch


def prepare_heom_system(hamiltonian, poles, step_fs, *, depth=5, n_sub=2, frame_freq=None):
    """Precompile HEOM propagators ONCE (reusable across all 10 polarizations!)."""
    h = np.asarray(hamiltonian, dtype=np.float64)
    n_sites = h.shape[0]
    if frame_freq is None:
        frame_freq = float(np.trace(h) / n_sites)
    h_rot = h - frame_freq * np.eye(n_sites)

    c, cbar, gamma, delta = poles
    n_poles = len(c)
    n_arr, up_idx, dn_idx = _build_hierarchy(n_sites, n_poles, depth)
    n_ado = n_arr.shape[0]

    dummy = build_exciton_manifolds(h_rot, np.ones(n_sites))
    H0, H1, H2 = dummy['H']
    Q0, Q1, Q2 = dummy['Q']

    # Automatic RK4 stability guard: ensure h * (max_decay + max_H + term) <= 1.5
    max_decay = float(np.max(np.abs(n_arr @ np.tile(gamma, n_sites)))) * CM_TO_RAD_FS
    max_term = float(delta * n_sites * CM_TO_RAD_FS)
    max_h = float(np.linalg.norm(H2, 2) if H2.size else np.linalg.norm(H1, 2)) * CM_TO_RAD_FS
    n_sub_eff = max(int(n_sub), int(np.ceil(step_fs * (max_decay + max_term + max_h + 0.05) / 1.4)))

    scan_10_f, _ = _make_propagator(
        _make_rhs(H1, H0, Q1, Q0, c, cbar, gamma, delta, n_arr, up_idx, dn_idx, False), step_fs, n_sub_eff
    )
    scan_01_f, _ = _make_propagator(
        _make_rhs(H0, H1, Q0, Q1, c, cbar, gamma, delta, n_arr, up_idx, dn_idx, False), step_fs, n_sub_eff
    )
    scan_10_b, _ = _make_propagator(
        _make_rhs(H1, H0, Q1, Q0, c, cbar, gamma, delta, n_arr, up_idx, dn_idx, True), step_fs, n_sub_eff
    )
    scan_21_b, _ = _make_propagator(
        _make_rhs(H2, H1, Q2, Q1, c, cbar, gamma, delta, n_arr, up_idx, dn_idx, True), step_fs, n_sub_eff
    )
    _, adv_11_batch = _make_propagator(
        _make_rhs(H1, H1, Q1, Q1, c, cbar, gamma, delta, n_arr, up_idx, dn_idx, False), step_fs, n_sub_eff
    )
    g_m = jnp.asarray(np.tile(gamma, n_sites) * CM_TO_RAD_FS, dtype=jnp.complex128)
    decay_00 = jnp.asarray(n_arr, dtype=jnp.float64) @ g_m
    return dict(
        h_rot=h_rot, frame_freq=frame_freq, n_sites=n_sites, n_ado=n_ado, d2=H2.shape[0],
        step_fs=float(step_fs), n_sub=n_sub_eff, decay_00=decay_00,
        scan_10_f=scan_10_f, scan_01_f=scan_01_f, scan_10_b=scan_10_b,
        scan_21_b=scan_21_b, adv_11_batch=adv_11_batch,
    )


def response_2des_heom(
    hamiltonian, poles, dipoles, n1, n2, n3, step_fs, *,
    depth=5, n_sub=2, frame_freq=None, t2_save=None,
    pathways=('R1', 'R2', 'R3', 'R4', 'R5', 'R6'), prebuilt=None,
):
    """Exact vectorized HEOM 2DES response functions R_a(t1, t2, t3)."""
    sys = prebuilt if prebuilt is not None else prepare_heom_system(
        hamiltonian, poles, step_fs, depth=depth, n_sub=n_sub, frame_freq=frame_freq,
    )
    n_sites, n_ado, d2 = sys['n_sites'], sys['n_ado'], sys['d2']
    h_rot = sys['h_rot']

    if isinstance(dipoles, (tuple, list)) and len(dipoles) == 4 and np.ndim(dipoles[0]) == 1:
        mu1, mu2, mu3, mu4 = [np.asarray(m, dtype=np.complex128) for m in dipoles]
    else:
        m = np.asarray(dipoles, dtype=np.complex128)
        mu1 = mu2 = mu3 = mu4 = m

    m1 = build_exciton_manifolds(h_rot, mu1)
    m2 = build_exciton_manifolds(h_rot, mu2)
    m3 = build_exciton_manifolds(h_rot, mu3)
    m4 = build_exciton_manifolds(h_rot, mu4)
    mu2_10 = jnp.asarray(m2['mu10'])
    mu2_01 = jnp.asarray(m2['mu10'].conj().T)
    mu3_10 = jnp.asarray(m3['mu10'])
    mu3_21 = jnp.asarray(m3['mu21'])

    t2_steps = list(range(n2 + 1)) if t2_save is None else sorted(set(int(i) for i in t2_save))
    p_set = set(pathways)

    # 1. Backward t3 trajectories in ONE fused scan each
    o_eg0 = jnp.zeros((n_ado, n_sites, 1), dtype=jnp.complex128).at[0].set(m4['mu10'])
    bwd_eg = sys['scan_10_b'](o_eg0, n3)  # (n3+1, n_ado, N, 1)
    bwd_fe = None
    if p_set & {'R3', 'R6'}:
        o_fe0 = jnp.zeros((n_ado, d2, n_sites), dtype=jnp.complex128).at[0].set(m4['mu21'])
        bwd_fe = sys['scan_21_b'](o_fe0, n3)  # (n3+1, n_ado, d2, N)

    # 2. Forward t1 trajectories in ONE fused scan each
    a_nr0 = jnp.zeros((n_ado, n_sites, 1), dtype=jnp.complex128).at[0].set(m1['mu10'])
    a_re0 = jnp.zeros((n_ado, 1, n_sites), dtype=jnp.complex128).at[0].set(m1['mu10'].conj().T)
    a_nr = sys['scan_10_f'](a_nr0, n1)  # (n1+1, n_ado, N, 1)
    a_re = sys['scan_01_f'](a_re0, n1)  # (n1+1, n_ado, 1, N)

    out = {k: np.zeros((n1 + 1, len(t2_steps), n3 + 1), dtype=np.complex128) for k in pathways}

    # 3. Exact local GSB (R2, R5): vectorized across ALL (n1+1) and (n3+1) at once!
    if 'R2' in p_set:
        y2_0 = jnp.einsum('baij,jk->baik', a_re, mu2_10)  # (n1+1, n_ado, 1, 1)
        for j2, s2 in enumerate(t2_steps):
            y2 = y2_0 * jnp.exp(-sys['decay_00'] * (s2 * step_fs))[None, :, None, None]
            z = jnp.einsum('ij,bajk->baik', mu3_10, y2)
            out['R2'][:, j2, :] = np.asarray(jnp.einsum('taij,baij->bt', bwd_eg.conj(), z))
    if 'R5' in p_set:
        y5_0 = jnp.einsum('ij,bajk->baik', mu2_01, a_nr)
        for j2, s2 in enumerate(t2_steps):
            y5 = y5_0 * jnp.exp(-sys['decay_00'] * (s2 * step_fs))[None, :, None, None]
            z = jnp.einsum('ij,bajk->baik', mu3_10, y5)
            out['R5'][:, j2, :] = np.asarray(jnp.einsum('taij,baij->bt', bwd_eg.conj(), z))

    # 4. Vectorized (1,1) evolution across ALL (n1+1) snapshots simultaneously!
    def eval_11_branch(y_init, k_se, k_esa):
        y = y_init
        prev_s2 = 0
        for j2, s2 in enumerate(t2_steps):
            if s2 > prev_s2:
                y = sys['adv_11_batch'](y, s2 - prev_s2)
                prev_s2 = s2
            if k_se in p_set:
                z_se = jnp.einsum('baij,jk->baik', y, mu3_10)
                out[k_se][:, j2, :] = np.asarray(jnp.einsum('taij,baij->bt', bwd_eg.conj(), z_se))
            if k_esa in p_set:
                z_esa = jnp.einsum('ij,bajk->baik', mu3_21, y)
                out[k_esa][:, j2, :] = -np.asarray(jnp.einsum('taij,baij->bt', bwd_fe.conj(), z_esa))

    if p_set & {'R1', 'R3'}:
        eval_11_branch(jnp.einsum('ij,bajk->baik', mu2_10, a_re), 'R1', 'R3')
    if p_set & {'R4', 'R6'}:
        eval_11_branch(jnp.einsum('baij,jk->baik', a_nr, mu2_01), 'R4', 'R6')

    t1 = np.arange(n1 + 1, dtype=np.float64) * step_fs
    t2 = np.asarray(t2_steps, dtype=np.float64) * step_fs
    t3 = np.arange(n3 + 1, dtype=np.float64) * step_fs
    return t1, t2, t3, out, sys['frame_freq']
