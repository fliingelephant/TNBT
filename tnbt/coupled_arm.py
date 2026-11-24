"""Coupled-bath Liouville MPO, JIT-fused trace-exact Arnoldi 2-site TDVP, and Full BT.

Evolves an m-mode coupled strictly-CPTP Lindblad bath (Omega, Gamma, c) in ANY
unitary gauge (raw, lanczos, local_diss, natural, natural_hs, balanced_u, star)
with variable per-mode Fock cutoffs (nf_0, ..., nf_{m-1}):
  1. Exact SVD-compressed real Hermitian-basis Liouville MPOs for charges (0,1,2,3)
     and their exact Hermitian adjoints.
  2. Single-kernel JIT-fused Arnoldi 2-site TDVP + trace-exact right-orthonormal
     BT compression (`cut_trace`), aligning root trace to `e_0` to ~1e-14.
  3. Exact variable-dim coupled-arm BT observability bundle (`compress_coupled_bundle`
     + `coupled_bundle_heads`), compatible with both single-exciton (`comb.py` /
     `tdvp.py`) and 2^N many-body (`manybody.py`) backbones.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.linalg import expm as jax_expm

from tnbt import comb

jax.config.update('jax_enable_x64', True)


def fock_hermitian_basis(nf):
    """Real orthonormal Hermitian basis E_0..E_{d-1} of C^{nf x nf} with E_0 = I/sqrt(nf)."""
    basis = [np.eye(nf, dtype=np.complex128) / np.sqrt(nf)]
    for k in range(1, nf):
        diag = np.zeros(nf, dtype=np.complex128)
        diag[:k] = 1.0
        diag[k] = -float(k)
        diag /= np.sqrt(k * (k + 1.0))
        basis.append(np.diag(diag))
    s2 = 1.0 / np.sqrt(2.0)
    for i in range(nf):
        for j in range(i + 1, nf):
            er = np.zeros((nf, nf), dtype=np.complex128)
            er[i, j] = er[j, i] = s2
            ei = np.zeros((nf, nf), dtype=np.complex128)
            ei[i, j] = 1j * s2
            ei[j, i] = -1j * s2
            basis.extend((er, ei))
    return np.stack([b.reshape(-1) for b in basis], axis=1)


def fock_mode_ops(nf):
    """Elementary single-mode superoperators in the real Hermitian basis of size nf^2."""
    u = fock_hermitian_basis(nf)
    uh = u.conj().T
    b = np.diag(np.sqrt(np.arange(1, nf, dtype=np.float64)), 1).astype(np.complex128)
    bd = b.T
    eye = np.eye(nf, dtype=np.complex128)
    b_l = uh @ np.kron(b, eye) @ u
    bd_l = uh @ np.kron(bd, eye) @ u
    b_r = uh @ np.kron(eye, b.T) @ u
    bd_r = uh @ np.kron(eye, bd.T) @ u
    num_l = uh @ np.kron(bd @ b, eye) @ u
    num_r = uh @ np.kron(eye, (bd @ b).T) @ u
    d_dn = (b_l @ bd_r - 0.5 * (num_l + num_r)).real
    num_up_l = uh @ np.kron(b @ bd, eye) @ u
    num_up_r = uh @ np.kron(eye, (b @ bd).T) @ u
    d_up = (bd_l @ b_r - 0.5 * (num_up_l + num_up_r)).real
    k_num = (-1j * (num_l - num_r)).real
    rho0 = np.zeros((nf, nf), dtype=np.complex128)
    rho0[0, 0] = 1.0
    v_vac = (uh @ rho0.reshape(-1)).real
    t_vec = np.zeros(nf * nf, dtype=np.float64)
    t_vec[0] = np.sqrt(nf)
    e_id = np.zeros(nf * nf, dtype=np.float64)
    e_id[0] = 1.0
    site_ops = np.stack([b_l.real, b_l.imag, bd_l.real, bd_l.imag], axis=0)
    coeffs = dict(
        bl=np.array([1.0, 1j, 0.0, 0.0], dtype=np.complex128),
        bdr=np.array([1.0, -1j, 0.0, 0.0], dtype=np.complex128),
        bdl=np.array([0.0, 0.0, 1.0, 1j], dtype=np.complex128),
        br=np.array([0.0, 0.0, 1.0, -1j], dtype=np.complex128),
    )
    return dict(
        nf=nf, d=nf * nf, eye=np.eye(nf * nf, dtype=np.float64),
        b_l=b_l, bd_l=bd_l, b_r=b_r, bd_r=bd_r,
        k_num=k_num, d_dn=d_dn, d_up=d_up,
        site_ops=site_ops, coeffs=coeffs,
        v_vac=v_vac, t_vec=t_vec, e_id=e_id,
        adj_t_vec=np.sqrt(nf) * v_vac,
        scale=float(np.sqrt(nf)),
    )


def wh_mode_ops(degree, n_bar=0.0):
    """Exact unified thermal Hilbert-Schmidt Wigner-Hermite superoperators for even `degree`.

    At even degree D, the derivative operators d_u, d_v satisfy t^T d_u == t^T d_v == 0
    identically on the finite-dimensional space of size (D+1)(D+2)/2, so commutator-factored
    Lindblad terms preserve trace to machine precision for any n_bar >= 0 and any coupling.
    """
    deg = int(degree)
    if deg % 2 != 0:
        raise ValueError(f'Wigner-Hermite coupled basis requires even degree for exact trace; got {deg}.')
    states = tuple((m, tot - m) for tot in range(deg + 1) for m in range(tot + 1))
    pos = {s: i for i, s in enumerate(states)}
    d = len(states)
    au = np.zeros((d, d), dtype=np.float64)
    av = np.zeros((d, d), dtype=np.float64)
    for i, (m_idx, n_idx) in enumerate(states):
        if m_idx > 0:
            au[pos[(m_idx - 1, n_idx)], i] = np.sqrt(m_idx)
        if n_idx > 0:
            av[pos[(m_idx, n_idx - 1)], i] = np.sqrt(n_idx)
    adu, adv = au.T, av.T
    s2 = np.sqrt(2.0)
    u_op = (au + adu) / s2
    v_op = (av + adv) / s2
    du_op = (au - adu) / s2
    dv_op = (av - adv) / s2
    sig = float(np.sqrt(max(float(n_bar), 0.0) + 0.5))
    c_pos = sig / s2
    c_der = 0.5 / (sig * s2)
    coeffs = dict(
        bl=np.array([c_pos, 1j * c_pos, c_der, 1j * c_der], dtype=np.complex128),
        br=np.array([c_pos, 1j * c_pos, -c_der, -1j * c_der], dtype=np.complex128),
        bdl=np.array([c_pos, -1j * c_pos, -c_der, 1j * c_der], dtype=np.complex128),
        bdr=np.array([c_pos, -1j * c_pos, c_der, -1j * c_der], dtype=np.complex128),
    )
    site_ops = np.stack([u_op, v_op, du_op, dv_op], axis=0)
    b_l = np.tensordot(coeffs['bl'], site_ops, axes=1)
    b_r = np.tensordot(coeffs['br'], site_ops, axes=1)
    bd_l = np.tensordot(coeffs['bdl'], site_ops, axes=1)
    bd_r = np.tensordot(coeffs['bdr'], site_ops, axes=1)
    k_num = (-1j * (bd_l @ b_l - b_r @ bd_r)).real
    d_dn = (0.5 * (b_l - b_r) @ bd_r + 0.5 * (bd_r - bd_l) @ b_l).real
    d_up = (0.5 * (bd_l - bd_r) @ b_r + 0.5 * (b_r - b_l) @ bd_l).real

    t1 = np.zeros(deg + 1, dtype=np.float64)
    t1[0] = 1.0
    for k in range(2, deg + 1, 2):
        t1[k] = np.sqrt((k - 1.0) / k) * t1[k - 2]
    t_vec = np.array([t1[m_idx] * t1[n_idx] for m_idx, n_idx in states], dtype=np.float64)
    scale = float(np.linalg.norm(t_vec))
    e_id = t_vec / scale
    v_vac = np.zeros(d, dtype=np.float64)
    v_vac[0] = 1.0
    return dict(
        nf=deg, d=d, eye=np.eye(d, dtype=np.float64),
        b_l=b_l, bd_l=bd_l, b_r=b_r, bd_r=bd_r,
        k_num=k_num, d_dn=d_dn, d_up=d_up,
        site_ops=site_ops, coeffs=coeffs,
        v_vac=v_vac, t_vec=t_vec, e_id=e_id,
        adj_t_vec=scale * v_vac,
        scale=scale,
    )


def build_coupled_mpos(omega, gamma, c, nfs, eig_vals=(0.0, 1.0), tol=1e-13,
                       gamma_up=None, basis='fock', n_bars=None):
    """Build exact SVD-compressed conditional Liouville MPOs for charges (0, 1, 2, 3).

    Supports both zero-T (`gamma_up=None`) and unified finite-T (`gamma_up != None`)
    coupled Gaussian Lindblad baths in either `'fock'` (Hermitian Fock) or `'wh'`
    (unified thermal Hilbert-Schmidt Wigner-Hermite) mode basis.
    """
    omega = np.asarray(omega, dtype=np.complex128)
    gamma = np.asarray(gamma, dtype=np.complex128)
    gamma_up = np.zeros_like(gamma) if gamma_up is None else np.asarray(gamma_up, dtype=np.complex128)
    c = np.asarray(c, dtype=np.complex128).reshape(-1)
    m = len(c)
    nfs = [int(nfs)] * m if isinstance(nfs, (int, np.integer)) else [int(x) for x in nfs]
    if basis == 'fock':
        ops = [fock_mode_ops(nf) for nf in nfs]
    elif basis == 'wh':
        nb_arr = np.zeros(m, dtype=np.float64) if n_bars is None else np.asarray(n_bars, dtype=np.float64)
        ops = [wh_mode_ops(deg, nb) for deg, nb in zip(nfs, nb_arr)]
    else:
        raise ValueError(f'Unknown coupled-arm basis: {basis!r}')
    s0, s1 = float(eig_vals[0]), float(eig_vals[1])

    site_basis = [op['site_ops'] for op in ops]
    c_blocks = np.zeros((m, m, 4, 4), dtype=np.float64)
    for j in range(m):
        cj = ops[j]['coeffs']
        j_diff_bd = cj['bdl'] - cj['bdr']
        j_sum_bd = cj['bdl'] + cj['bdr']
        j_diff_b = cj['bl'] - cj['br']
        j_sum_b = cj['bl'] + cj['br']
        for k in range(j + 1, m):
            ck = ops[k]['coeffs']
            k_diff_bd = ck['bdl'] - ck['bdr']
            k_sum_bd = ck['bdl'] + ck['bdr']
            k_diff_b = ck['bl'] - ck['br']
            k_sum_b = ck['bl'] + ck['br']
            # Exact commutator-factored cross block summing (j, k) and (k, j) -> strictly real & trace-zero!
            blk = (
                -0.5j * omega[j, k] * (np.outer(j_diff_bd, k_sum_b) + np.outer(j_sum_bd, k_diff_b))
                - 0.5j * omega[k, j] * (np.outer(j_sum_b, k_diff_bd) + np.outer(j_diff_b, k_sum_bd))
                + 0.5 * gamma[j, k] * (np.outer(cj['bdr'], k_diff_b) + np.outer(-j_diff_bd, ck['bl']))
                + 0.5 * gamma[k, j] * (np.outer(j_diff_b, ck['bdr']) + np.outer(cj['bl'], -k_diff_bd))
                + 0.5 * gamma_up[j, k] * (np.outer(j_diff_bd, ck['br']) + np.outer(cj['bdl'], -k_diff_b))
                + 0.5 * gamma_up[k, j] * (np.outer(cj['br'], k_diff_bd) + np.outer(-j_diff_b, ck['bdl']))
            )
            c_blocks[j, k] = blk.real

    l_loc = []
    for j in range(m):
        op = ops[j]
        mat = omega[j, j].real * op['k_num'] + gamma[j, j].real * op['d_dn'] + gamma_up[j, j].real * op['d_up']
        l_loc.append(mat.real)

    l_sb = {0: [], 1: [], 2: [], 3: []}
    for j in range(m):
        op = ops[j]
        x_l = np.conj(c[j]) * op['b_l'] + c[j] * op['bd_l']
        x_r = np.conj(c[j]) * op['b_r'] + c[j] * op['bd_r']
        for q, (sk, sb) in [(0, (s0, s0)), (1, (s0, s1)), (2, (s1, s0)), (3, (s1, s1))]:
            term = -1j * (sk * x_l - sb * x_r)
            l_sb[q].append(term.real if q in (0, 3) else term)

    cutoff = tol * max(float(np.linalg.norm(c_blocks)), 1e-30)
    tail = np.zeros((0, 4 * m), dtype=np.float64)
    transitions = []
    for j in range(m):
        r_prev = tail.shape[0]
        finish = tail[:, :4] if r_prev > 0 else np.zeros((0, 4), dtype=np.float64)
        if j < m - 1:
            row_j = c_blocks[j, j + 1:, :, :].transpose(1, 0, 2).reshape(4, 4 * (m - j - 1))
            block = np.vstack((tail[:, 4:], row_j)) if r_prev > 0 else row_j
            u, sv, vh = np.linalg.svd(block, full_matrices=False)
            keep = int(np.sum(sv > cutoff))
            if keep > 0:
                u, sv, vh = u[:, :keep], sv[:keep], vh[:keep, :]
                passed = u[:r_prev, :] if r_prev > 0 else np.zeros((0, keep), dtype=np.float64)
                start = u[r_prev:, :]
                tail = sv[:, None] * vh
            else:
                passed = np.zeros((r_prev, 0), dtype=np.float64)
                start = np.zeros((4, 0), dtype=np.float64)
                tail = np.zeros((0, 4 * (m - j - 1)), dtype=np.float64)
            r_next = tail.shape[0]
        else:
            passed = np.zeros((r_prev, 0), dtype=np.float64)
            start = np.zeros((4, 0), dtype=np.float64)
            r_next = 0
        transitions.append((r_prev, r_next, start, passed, finish))

    mpos, adj_mpos = {}, {}
    for q in (0, 1, 2, 3):
        dtype = np.float64 if q in (0, 3) else np.complex128
        cores, adj_cores = [], []
        for j in range(m):
            r_prev, r_next, start, passed, finish = transitions[j]
            d = ops[j]['d']
            wl = 1 if j == 0 else (r_prev + 2)
            wr = 1 if j == m - 1 else (r_next + 2)
            w = np.zeros((wl, d, d, wr), dtype=dtype)
            end_r, end_l = wr - 1, wl - 1
            w[0, :, :, end_r] = l_loc[j] + l_sb[q][j]
            if j < m - 1:
                w[0, :, :, 0] = ops[j]['eye']
                if r_next > 0:
                    w[0, :, :, 1:1 + r_next] = np.einsum('ak,apq->pqk', start, site_basis[j])
            if j > 0:
                w[end_l, :, :, end_r] = ops[j]['eye']
                if r_prev > 0:
                    w[1:1 + r_prev, :, :, end_r] = np.einsum('la,apq->lpq', finish, site_basis[j])
            if 0 < j < m - 1 and r_prev > 0 and r_next > 0:
                w[1:1 + r_prev, :, :, 1:1 + r_next] = np.einsum('lk,pq->lpqk', passed, ops[j]['eye'])
            cores.append(jnp.asarray(w))
            adj_cores.append(jnp.asarray(w.transpose(0, 2, 1, 3).conj()))
        mpos[q] = tuple(cores)
        adj_mpos[q] = tuple(adj_cores)

    return dict(
        mpos=mpos,
        adj_mpos=adj_mpos,
        v_vac=tuple(jnp.asarray(op['v_vac']) for op in ops),
        t_vecs=tuple(jnp.asarray(op['t_vec']) for op in ops),
        e_ids=tuple(jnp.asarray(op['e_id']) for op in ops),
        adj_t_vecs=tuple(jnp.asarray(op['adj_t_vec']) for op in ops),
        scales=tuple(op['scale'] for op in ops),
        dims=tuple(op['d'] for op in ops),
        nfs=tuple(nfs),
        mpo_bonds=tuple(c.shape[-1] for c in mpos[0][:-1]),
    )


def _arnoldi_expm(matvec, x0, dt, krylov_dim=10):
    """Non-Hermitian Arnoldi matrix exponential exp(dt * A) x0 in pure JAX."""
    norm0 = jnp.linalg.norm(x0)
    safe_n0 = jnp.where(norm0 > 0.0, norm0, 1.0)
    v0 = jnp.where(norm0 > 0.0, x0 / safe_n0, jnp.zeros_like(x0))
    k_max = min(int(krylov_dim), int(x0.size))
    basis = jnp.zeros((k_max,) + x0.shape, dtype=x0.dtype).at[0].set(v0)
    hess = jnp.zeros((k_max, k_max), dtype=x0.dtype)

    def step(carry, j):
        v_cur, basis_buf, h_buf = carry
        w = matvec(v_cur)
        mask = jnp.arange(k_max) <= j
        h1 = jnp.tensordot(basis_buf.conj(), w, axes=x0.ndim) * mask
        w = w - jnp.tensordot(h1, basis_buf, axes=1)
        h2 = jnp.tensordot(basis_buf.conj(), w, axes=x0.ndim) * mask
        w = w - jnp.tensordot(h2, basis_buf, axes=1)
        h_buf = h_buf.at[:, j].set(h1 + h2)
        beta = jnp.linalg.norm(w)
        active = (beta > 1e-13) & (j + 1 < k_max)
        safe_b = jnp.where(active, beta, 1.0)
        v_next = jnp.where(active, w / safe_b, jnp.zeros_like(w))
        h_buf = lax.cond(
            j + 1 < k_max,
            lambda hb: hb.at[j + 1, j].set(jnp.where(active, beta, 0.0)),
            lambda hb: hb,
            h_buf,
        )
        basis_buf = lax.cond(
            j + 1 < k_max,
            lambda bb: bb.at[j + 1].set(v_next),
            lambda bb: bb,
            basis_buf,
        )
        return (v_next, basis_buf, h_buf), None

    (_, basis, hess), _ = lax.scan(step, (v0, basis, hess), jnp.arange(k_max))
    coeffs = jax_expm(dt * hess)[:, 0]
    return norm0 * jnp.tensordot(coeffs, basis, axes=1)


@jax.jit
def _env_left_step(el, core_l, w_site):
    t1 = comb.contract('awb,bpc->awpc', el, core_l)
    t2 = comb.contract('awpc,wqpv->aqcv', t1, w_site)
    return comb.contract('aqd,aqcv->dvc', core_l.conj(), t2)


@jax.jit
def _env_right_step(er, core_r, w_site):
    t1 = comb.contract('apb,cwb->apcw', core_r, er)
    t2 = comb.contract('apcw,vqpw->avqc', t1, w_site)
    return comb.contract('dqc,avqc->dva', core_r.conj(), t2)


@partial(jax.jit, static_argnames=('krylov_dim',))
def _evolve_two_site(theta, el, w_l, w_r, er, dt, krylov_dim=10):
    def matvec(x):
        t1 = comb.contract('awb,bpqr->awpqr', el, x)
        t2 = comb.contract('awpqr,wupv->auvqr', t1, w_l)
        t3 = comb.contract('auvqr,vyqz->auyrz', t2, w_r)
        return comb.contract('auyrz,dzr->auyd', t3, er)

    return _arnoldi_expm(matvec, theta, dt, krylov_dim=krylov_dim)


@partial(jax.jit, static_argnames=('krylov_dim',))
def _evolve_one_site(core, el, w_site, er, dt, krylov_dim=10):
    def matvec(x):
        t1 = comb.contract('awb,bpr->awpr', el, x)
        t2 = comb.contract('awpr,wupv->auvr', t1, w_site)
        return comb.contract('auvr,dvr->aud', t2, er)

    return _arnoldi_expm(matvec, core, dt, krylov_dim=krylov_dim)


@partial(jax.jit, static_argnames=('cap',))
def _split_lr_trace(theta, trace_vec_l, t_left, trace_vec_r, t_right, cap):
    """Left-isometric split pinning trace covector in col(U_L) so TDVP preserves trace to 1e-15."""
    al, p1, p2, ar = theta.shape
    if t_left is not None:
        t_row = jnp.outer(t_left, trace_vec_l.astype(theta.dtype)).reshape(-1)
        us_t, vh_t = comb.cut_covector(theta.reshape(al * p1, p2 * ar).T.conj(), t_row.conj(), cap=cap)
        u_l, sv_r = vh_t.T.conj(), us_t.T.conj()
        next_t_l = u_l.T @ t_row
        return u_l.reshape(al, p1, u_l.shape[1]), sv_r.reshape(sv_r.shape[0], p2, ar), next_t_l
    # Multi-row root (r_q > 1): pin single right trace vector t_right so EVERY row's trace is exact!
    t_col = jnp.outer(trace_vec_r.astype(theta.dtype), t_right).reshape(-1)
    left, right = comb.cut_covector(theta.reshape(al * p1, p2 * ar), t_col, cap=cap)
    q_l, r_l = comb.qr(left)
    sv_r = r_l @ right
    return q_l.reshape(al, p1, q_l.shape[1]), sv_r.reshape(sv_r.shape[0], p2, ar), None


@partial(jax.jit, static_argnames=('cap',))
def _split_rl_trace(theta, trace_vec, t_right, cap, b_tensor=None, head=None, transfer=None, b_scale=1.0):
    """Right-isometric split pinning trace covector AND optional BT observability weight."""
    al, p1, p2, ar = theta.shape
    t_col = jnp.outer(trace_vec.astype(theta.dtype), t_right).reshape(-1)
    if b_tensor is not None:
        reading = jnp.einsum('lpk,kr->lpr', (b_scale * b_tensor).astype(theta.dtype), transfer)
        weight = head.astype(theta.dtype) @ reading.reshape(reading.shape[0], p2 * ar)
    else:
        reading, weight = None, None
    us, vh = comb.cut_covector(theta.reshape(al * p1, p2 * ar), t_col, cap=cap, weight=weight)
    core_r = vh.reshape(vh.shape[0], p2, ar)
    next_tr = jnp.einsum('lpr,spr->ls', reading, core_r.conj()) if b_tensor is not None else None
    return us.reshape(al, p1, us.shape[1]), core_r, vh @ t_col, next_tr


@jax.jit
def _left_qr_step(core_j, core_next):
    a_l, p, a_r = core_j.shape
    q_mat, r_mat = comb.qr(core_j.reshape(a_l * p, a_r))
    return q_mat.reshape(a_l, p, q_mat.shape[1]), comb.contract('ab,bpc->apc', r_mat, core_next)


@partial(jax.jit, static_argnames=('charges', 'cap'))
def _compress_site_step(br_j_tuple, cur_centers, trace_vec, t_right, charges, cap,
                        b_tensor=None, head=None, transfer=None, b_scale=1.0):
    weighted = b_tensor is not None
    hermitian_half = (1 in charges) and (2 not in charges)
    sqrt2 = jnp.sqrt(jnp.asarray(2.0, dtype=jnp.float64))
    inv_sqrt2 = jnp.reciprocal(sqrt2)

    theta = tuple(comb.contract('apb,br->apr', br, ce) for br, ce in zip(br_j_tuple, cur_centers))
    is_cplx = tuple(jnp.iscomplexobj(v) for v in theta)
    phys, new_r = theta[0].shape[1:]
    cols = phys * new_r
    rows = sum((2 if cpx else 1) * v.shape[0] for cpx, v in zip(is_cplx, theta))
    t_col = jnp.outer(trace_vec, t_right).reshape(-1)
    reading = jnp.einsum('lpk,kr->lpr', b_scale * b_tensor, transfer) if weighted else None

    if cols <= min(cap, rows):
        tensor = jnp.eye(cols, dtype=jnp.float64).reshape(cols, phys, new_r)
        next_centers = tuple(v.reshape(v.shape[0], cols) for v in theta)
        next_t = t_col
    else:
        pieces = []
        for idx, v in enumerate(theta):
            mat = v.reshape(v.shape[0], -1)
            if is_cplx[idx]:
                sc = sqrt2 if (hermitian_half and charges[idx] == 1) else 1.0
                pieces.extend((sc * mat.real, sc * mat.imag))
            else:
                pieces.append(mat)
        weight = head @ reading.reshape(reading.shape[0], cols) if weighted else None
        left, right = comb.cut_covector(jnp.concatenate(pieces, axis=0), t_col, cap, weight)
        following = [None] * len(charges)
        offset = 0
        for idx, v in enumerate(theta):
            nr = v.shape[0]
            val = left[offset:offset + nr]
            offset += nr
            if is_cplx[idx]:
                im = left[offset:offset + nr]
                offset += nr
                inv_sc = inv_sqrt2 if (hermitian_half and charges[idx] == 1) else 1.0
                val = lax.complex(val * inv_sc, im * inv_sc)
            following[idx] = val
        next_centers = tuple(following)
        tensor = right.reshape(right.shape[0], phys, new_r)
        next_t = right @ t_col
    next_transfer = jnp.einsum('lpr,spr->ls', reading, tensor) if weighted else None
    return next_centers, tensor, next_t, next_transfer


@jax.jit
def _align_root_trace(cur_centers, arm0, t_root, transfer=None):
    alpha = jnp.linalg.norm(t_root)
    safe_a = jnp.where(alpha > 1e-30, alpha, 1.0)
    e0 = jnp.zeros_like(t_root).at[0].set(1.0)
    sign = jnp.where(t_root[0] >= 0.0, 1.0, -1.0)
    u = t_root + sign * alpha * e0
    u_n2 = jnp.dot(u, u)
    eye = jnp.eye(t_root.shape[0], dtype=jnp.float64)
    hh = -sign * (eye - jnp.where(u_n2 > 1e-30, 2.0 / jnp.where(u_n2 > 1e-30, u_n2, 1.0), 0.0)
                  * jnp.outer(u, u))
    root_arm = comb.contract('ab,bdr->adr', hh, arm0)
    arm0_out = root_arm.at[0].set(root_arm[0] / safe_a)
    centers_out = tuple(comb.contract('ra,ba->rb', c, hh) for c in cur_centers)
    centers_out = tuple(c.at[:, 0].set(c[:, 0] * safe_a) for c in centers_out)
    if transfer is not None:
        transfer = comb.contract('la,ba->lb', transfer, hh)
        transfer = transfer.at[:, 0].set(transfer[:, 0] / safe_a)
    return centers_out, arm0_out, transfer


def _tdvp2_branch(psi, mpo, trace_vecs, dt, cap=16, krylov_dim=10,
                  bundle=None, heads=None, bundle_scales=None, lr_expand=0,
                  t_left_init=None):
    """Symmetric 2nd-order 2-site TDVP on one charge branch with trace-exact + BT-weighted R->L cuts."""
    m = len(psi)
    psi = list(psi)
    if m == 1:
        g = jax_expm(dt * mpo[0][0, :, :, 0])
        psi[0] = comb.contract('apb,qp->aqb', psi[0], g)
        return psi

    half_dt = jnp.asarray(0.5 * dt, dtype=jnp.float64)
    er = [None] * m
    er[m - 1] = jnp.ones((1, 1, 1), dtype=psi[0].dtype)
    t_rights = [None] * m
    t_rights[m - 1] = jnp.ones((1,), dtype=psi[0].dtype)
    for j in range(m - 1, 0, -1):
        er[j - 1] = _env_right_step(er[j], psi[j], mpo[j])
        t_rights[j - 1] = jnp.einsum('apb,p,b->a', psi[j], trace_vecs[j].astype(psi[0].dtype), t_rights[j])

    r_q = psi[0].shape[0]
    el = [None] * m
    el[0] = jnp.eye(r_q, dtype=psi[0].dtype)[:, None, :]
    if t_left_init is not None:
        t_left = t_left_init.astype(psi[0].dtype)
    else:
        t_left = jnp.ones((1,), dtype=psi[0].dtype) if r_q == 1 else None
    weighted = bundle is not None
    lr_cap = (cap + lr_expand) if weighted else cap

    for j in range(m - 1):
        theta = comb.contract('apb,bqc->apqc', psi[j], psi[j + 1])
        theta = _evolve_two_site(theta, el[j], mpo[j], mpo[j + 1], er[j + 1], half_dt, krylov_dim)
        psi[j], psi[j + 1], t_left = _split_lr_trace(
            theta, trace_vecs[j], t_left, trace_vecs[j + 1], t_rights[j + 1], lr_cap,
        )
        el[j + 1] = _env_left_step(el[j], psi[j], mpo[j])
        if j < m - 2:
            psi[j + 1] = _evolve_one_site(psi[j + 1], el[j + 1], mpo[j + 1], er[j + 1], -half_dt, krylov_dim)

    t_right = jnp.ones((1,), dtype=psi[0].dtype)
    transfer = jnp.ones((bundle[-1].shape[-1], 1), dtype=psi[0].dtype) if weighted else None
    for j in range(m - 2, -1, -1):
        theta = comb.contract('apb,bqc->apqc', psi[j], psi[j + 1])
        theta = _evolve_two_site(theta, el[j], mpo[j], mpo[j + 1], er[j + 1], half_dt, krylov_dim)
        b_sc = 1.0 if (not weighted or bundle_scales is None) else bundle_scales[j + 1]
        psi[j], psi[j + 1], t_right, transfer = _split_rl_trace(
            theta, trace_vecs[j + 1], t_right, cap,
            b_tensor=(bundle[j + 1] if weighted else None),
            head=(heads[j + 1] if weighted else None),
            transfer=transfer,
            b_scale=b_sc,
        )
        er[j] = _env_right_step(er[j + 1], psi[j + 1], mpo[j + 1])
        if j > 0:
            psi[j] = _evolve_one_site(psi[j], el[j], mpo[j], er[j], -half_dt, krylov_dim)

    return psi


def advance_coupled_arm(centers, arm, mpos, trace_vecs, charges, dt, cap=16,
                        tdvp_cap=16, krylov_dim=10, bundle=None, heads=None,
                        bundle_scales=None, root_t_lefts=None):
    """Per-kernel-JIT coupled-arm TDVP2 + trace-exact BT compression (fast O(1) compile)."""
    m = len(arm)
    branch_mps = []
    for idx, (center, q) in enumerate(zip(centers, charges)):
        c0 = comb.contract('ra,apb->rpb', center, arm[0])
        psi_q = [c0] + [a.astype(c0.dtype) for a in arm[1:]]
        tl_init = None if root_t_lefts is None else root_t_lefts[idx]
        psi_q = _tdvp2_branch(
            psi_q, mpos[q], trace_vecs, dt, cap=tdvp_cap, krylov_dim=krylov_dim,
            bundle=bundle, heads=heads, bundle_scales=bundle_scales,
            t_left_init=tl_init,
        )
        for j in range(m - 1):
            psi_q[j], psi_q[j + 1] = _left_qr_step(psi_q[j], psi_q[j + 1])
        branch_mps.append(psi_q)

    weighted = bundle is not None
    cur_centers = tuple(jnp.ones((psi[-1].shape[-1], 1), dtype=psi[-1].dtype) for psi in branch_mps)
    updated = [None] * m
    t_right = jnp.ones((1,), dtype=jnp.float64)
    transfer = jnp.ones((bundle[-1].shape[-1], 1), dtype=jnp.float64) if weighted else None

    for j in range(m - 1, -1, -1):
        br_j = tuple(psi[j] for psi in branch_mps)
        b_sc = 1.0 if (not weighted or bundle_scales is None) else bundle_scales[j]
        cur_centers, updated[j], t_right, transfer = _compress_site_step(
            br_j, cur_centers, trace_vecs[j], t_right, charges, cap,
            b_tensor=(bundle[j] if weighted else None),
            head=(heads[j] if weighted else None),
            transfer=transfer,
            b_scale=b_sc,
        )

    cur_centers, updated[0], transfer = _align_root_trace(cur_centers, updated[0], t_right, transfer)
    return cur_centers, tuple(updated), transfer


def update_coupled_arm(root, arm, mpos, trace_vecs, dt, cap=16, tdvp_cap=None,
                       krylov_dim=10, bundle=None, heads=None, bundle_scales=None):
    """Advance one single-exciton comb site's coupled-bath arm."""
    charges = tuple(sorted({right - left for left, right in root} - {2}))
    factors, centers = comb.enter_arm(root)
    t_cap = cap if tdvp_cap is None else tdvp_cap
    centers, updated, transfer = advance_coupled_arm(
        centers, arm, mpos, trace_vecs, charges, dt, cap=cap,
        tdvp_cap=t_cap, krylov_dim=krylov_dim, bundle=bundle, heads=heads,
        bundle_scales=bundle_scales,
    )
    return comb.leave_arm(root, factors, centers), updated, transfer


def compress_coupled_bundle(arm_terms, gram_terms, cap, adj_t_vecs):
    """Exact variable-dim BT arm bundle compression + head factors for coupled arms.

    arm_terms  : list of T tuples, each tuple has m cores (a_l, d_j, a_r)
    gram_terms : list of T root Gram matrices (b_0, b_0)
    adj_t_vecs : tuple of m vectors sqrt(nf_j) * v_vac[j] for head contraction
    """
    n_terms = len(arm_terms)
    m = len(arm_terms[0])
    # Determine max virtual bond dim at each cut 0..m across all terms
    max_b = [1] * (m + 1)
    for arm in arm_terms:
        for j in range(m):
            max_b[j] = max(max_b[j], arm[j].shape[0])
            max_b[j + 1] = max(max_b[j + 1], arm[j].shape[2])

    # Pad arms per mode j: shape (terms, max_b[j], d_j, max_b[j+1])
    padded = []
    for j in range(m):
        bl, br = max_b[j], max_b[j + 1]
        arr = jnp.stack([
            jnp.pad(arm[j], ((0, bl - arm[j].shape[0]), (0, 0), (0, br - arm[j].shape[2])))
            for arm in arm_terms
        ], axis=0)
        padded.append(arr)

    b0 = max_b[0]
    grams = jnp.stack([
        jnp.pad(g, ((0, b0 - g.shape[0]), (0, b0 - g.shape[1])))
        for g in gram_terms
    ], axis=0)
    # Zero out vacuum-projected index 0 so bundle scores pure bath-memory observability!
    grams = grams.at[:, 0, :].set(0.0).at[:, :, 0].set(0.0)

    # Left Gram scan: lefts[j] has shape (terms, max_b[j], max_b[j])
    lefts = [grams]
    g_cur = grams
    for j in range(m - 1):
        moved = jnp.einsum('tij,tjps->tips', g_cur, padded[j])
        g_cur = jnp.einsum('tipr,tips->trs', padded[j], moved)
        lefts.append(g_cur)

    # Exact deterministic right-to-left compression
    overlap = jnp.ones((n_terms, 1, 1), dtype=jnp.float64)
    tensors = [None] * m
    for j in range(m - 1, -1, -1):
        t_j = padded[j]  # (terms, bl, d_j, br)
        d_j = t_j.shape[2]
        cap_r = overlap.shape[2]
        tails = jnp.einsum('tipr,trk->tipk', t_j, overlap).reshape(n_terms, max_b[j], d_j * cap_r)
        cols = d_j * cap_r
        rank = min(cap, cols)
        gram_l = lefts[j]
        # Exact core matrix C[c1, c2] = sum_{t,i,j} tails[t,i,c1] gram_l[t,i,j] tails[t,j,c2]
        weighted = jnp.einsum('tij,tjc->tic', gram_l, tails)
        core = jnp.einsum('tic,tid->cd', tails, weighted)
        core = 0.5 * (core + core.T)
        _, vecs = jnp.linalg.eigh(core)
        top = vecs[:, ::-1][:, :rank]  # (cols, rank)
        tensors[j] = top.T.reshape(rank, d_j, cap_r)
        overlap = jnp.einsum('tic,ck->tik', tails, top)

    weight = jnp.einsum('tik,til->kl', overlap, jnp.einsum('tij,tjl->til', grams, overlap))
    weight = 0.5 * (weight + weight.T)

    # Exact Hilbert-Schmidt partial-trace head Gramians G_H^{(j)} for coupled modes
    heads = []
    g_h = weight
    for j in range(m):
        vals, vecs = jnp.linalg.eigh(g_h)
        factor = jnp.sqrt(jnp.clip(vals, 0.0))[:, None] * vecs.T
        heads.append(factor)
        moved = jnp.einsum('ab,bpk->apk', g_h, tensors[j])
        g_h = jnp.einsum('apl,apk->lk', tensors[j], moved)
        g_h = 0.5 * (g_h + g_h.T)

    return tuple(tensors), tuple(heads), overlap
