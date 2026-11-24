"""Trace-pinned 1-site TDVP with generic Controlled Bond Expansion (CBE).

Represents any N x N Hermitian electronic Hamiltonian H_e as an SVD-compressed
single-particle MPO and evolves the Hermitian comb backbone under
d rho / dt = -i (H_e rho - rho H_e) in O(N r_H A B^3) per step, preserving
Hermiticity, norm, and Tr(rho) = 1 to machine precision.
"""
import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from tnbt import comb
from tnbt.gaussian import CM_TO_RAD_FS

jax.config.update('jax_enable_x64', True)

_CBE_OVERSAMPLE = 4


def build_mpo(hamiltonian, tol=1e-13):
    """Build an exact SVD-compressed single-particle MPO for Hermitian H_e (cm^-1).

    Shifts H_e by Tr(H_e)/N * I (invariant under [H_e, rho]) to halve the
    spectral radius for Krylov convergence. Returns a tuple of N dicts keyed by
    (m_l, m_r) in comb.PAIRS mapping to 2D arrays (w_l, w_r) in rad/fs.
    """
    h = np.asarray(hamiltonian)
    h = (h.astype(np.complex128) if np.iscomplexobj(h) else h.astype(np.float64)) * CM_TO_RAD_FS
    n = h.shape[0]
    h = h - (np.trace(h).real / n) * np.eye(n, dtype=h.dtype)
    cutoff = tol * max(float(np.linalg.norm(h)), 1e-30)
    one = jnp.ones((1, 1), dtype=jnp.float64)

    tail = np.zeros((0, n), dtype=h.dtype)
    sites = []
    for s in range(n):
        w = {}
        if s < n - 1:
            w[0, 0] = one
        if s > 0:
            w[3, 3] = one
        w[0, 3] = jnp.asarray([[h[s, s].real]], dtype=jnp.float64)

        r_prev = tail.shape[0]
        if r_prev > 0:
            finish = tail[:, :1]
            w[2, 3] = jnp.asarray(finish)
            w[1, 3] = jnp.asarray(finish.conj())

        if s < n - 1:
            block = np.vstack((tail[:, 1:], h[s:s + 1, s + 1:]))
            u, sv, vh = np.linalg.svd(block, full_matrices=False)
            keep = int(np.sum(sv > cutoff))
            if keep > 0:
                u, sv, vh = u[:, :keep], sv[:keep], vh[:keep, :]
                start = u[-1:, :]
                w[0, 2] = jnp.asarray(start)
                w[0, 1] = jnp.asarray(start.conj())
                if r_prev > 0:
                    passed = u[:-1, :]
                    w[2, 2] = jnp.asarray(passed)
                    w[1, 1] = jnp.asarray(passed.conj())
                tail = sv[:, None] * vh
            else:
                tail = np.zeros((0, n - s - 1), dtype=h.dtype)
        sites.append(w)
    w_max = max((max(v.shape) for w in sites for v in w.values()), default=1)
    if w_max > 1:
        padded = []
        for w in sites:
            pw = {}
            for (ml, mr), arr in w.items():
                tl = w_max if ml in (1, 2) else arr.shape[0]
                tr = w_max if mr in (1, 2) else arr.shape[1]
                pw[ml, mr] = jnp.pad(arr, ((0, tl - arr.shape[0]), (0, tr - arr.shape[1])))
            padded.append(pw)
        sites = padded
    return tuple(sites)


@jax.jit
def update_left_env(left_env, root, w_site):
    """Advance left single-leg ket MPO environment across left-canonical `root`.

    Sectors with m_l == 0 ((0,0), (1,1)) are exact identities by left-orthonormality
    and are omitted from `left_env`.
    """
    nxt = {}
    for (l_out, r_out), a_out in root.items():
        for (l_in, r_in), a_in in root.items():
            if (r_out & 1) != (r_in & 1):
                continue
            m_l = 2 * (l_out >> 1) + (l_in >> 1)
            m_r = 2 * (r_out >> 1) + (r_in >> 1)
            if m_r == 0 or (m_l, m_r) not in w_site:
                continue
            if m_l == 0:
                if l_out != l_in:
                    continue
                t2 = comb.contract('xia,xib->ab', a_out.conj(), a_in)[:, None, :]
            else:
                if (l_out, l_in) not in left_env:
                    continue
                t1 = comb.contract('xwy,yib->xwib', left_env[l_out, l_in], a_in)
                t2 = comb.contract('xia,xwib->awb', a_out.conj(), t1)
            w_block = w_site[m_l, m_r]
            if (m_l, m_r) == (3, 3):
                val = t2
            elif (m_l, m_r) == (0, 3):
                val = t2 * w_block[0, 0]
            else:
                val = comb.contract('awb,wv->avb', t2, w_block)
            key = (r_out, r_in)
            nxt[key] = nxt[key] + val if key in nxt else val
    return nxt


@jax.jit
def update_right_env(right_env, root, w_site):
    """Advance right single-leg ket MPO environment across right-canonical `root`.

    Sectors with m_r == 3 ((2,2), (3,3)) are exact identities by right-orthonormality
    and are omitted from `right_env`.
    """
    nxt = {}
    for (l_out, r_out), b_out in root.items():
        for (l_in, r_in), b_in in root.items():
            if (l_out & 1) != (l_in & 1):
                continue
            m_l = 2 * (l_out >> 1) + (l_in >> 1)
            m_r = 2 * (r_out >> 1) + (r_in >> 1)
            if m_l == 3 or (m_l, m_r) not in w_site:
                continue
            if m_r == 3:
                if r_out != r_in:
                    continue
                t2 = comb.contract('ciy,aiy->ca', b_out.conj(), b_in)[:, None, :]
            else:
                if (r_out, r_in) not in right_env:
                    continue
                t1 = comb.contract('aiz,ywz->aiyw', b_in, right_env[r_out, r_in])
                t2 = comb.contract('ciy,aiyw->cwa', b_out.conj(), t1)
            w_block = w_site[m_l, m_r]
            if (m_l, m_r) == (0, 0):
                val = t2
            elif (m_l, m_r) == (0, 3):
                val = t2 * w_block[0, 0]
            else:
                val = comb.contract('cwa,vw->cva', t2, w_block)
            key = (l_out, l_in)
            nxt[key] = nxt[key] + val if key in nxt else val
    return nxt


def _prepare_site_ops(left_env, w_site, right_env, keys):
    """Pre-contract W_site into E_L or E_R once outside Lanczos to minimize matvecs."""
    ops = []
    for l_out, r_out in keys:
        for l_in, r_in in keys:
            if (l_out & 1) != (l_in & 1) or (r_out & 1) != (r_in & 1):
                continue
            m_l = 2 * (l_out >> 1) + (l_in >> 1)
            m_r = 2 * (r_out >> 1) + (r_in >> 1)
            if (m_l, m_r) not in w_site:
                continue
            if m_l != 0 and (l_out, l_in) not in left_env:
                continue
            if m_r != 3 and (r_out, r_in) not in right_env:
                continue
            w_block = w_site[m_l, m_r]
            if m_l == 0 and m_r == 3:
                ops.append(('scalar', (l_out, r_out), (l_in, r_in), w_block[0, 0], None))
            elif m_l == 0:
                er = right_env[r_out, r_in]
                rmat = er[:, 0, :] if (m_l, m_r) == (0, 0) else comb.contract('v,zvb->zb', w_block[0], er)
                ops.append(('right', (l_out, r_out), (l_in, r_in), rmat, None))
            elif m_r == 3:
                el = left_env[l_out, l_in]
                lmat = el[:, 0, :] if (m_l, m_r) == (3, 3) else comb.contract('xwy,w->xy', el, w_block[:, 0])
                ops.append(('left', (l_out, r_out), (l_in, r_in), lmat, None))
            else:
                el, er = left_env[l_out, l_in], right_env[r_out, r_in]
                if w_block.shape[0] <= w_block.shape[1]:
                    er_w = comb.contract('wv,zvb->zwb', w_block, er)
                    ops.append(('both', (l_out, r_out), (l_in, r_in), el, er_w))
                else:
                    el_w = comb.contract('xwy,wv->xvy', el, w_block)
                    ops.append(('both', (l_out, r_out), (l_in, r_in), el_w, er))
    return tuple(ops)


def _apply_site_L_prepared(x, ops):
    """Exact Hermitian-gauge superoperator action -i(H_ket X - X H_bra) using pre-contracted ops."""
    y = {}
    for kind, out_key, in_key, a, b in ops:
        val_in = x[in_key]
        if kind == 'scalar':
            term = a * val_in
        elif kind == 'right':
            term = comb.contract('xib,zb->xiz', val_in, a)
        elif kind == 'left':
            term = comb.contract('xy,yib->xib', a, val_in)
        else:
            t1 = comb.contract('xwy,yib->xwib', a, val_in)
            term = comb.contract('xwib,zwb->xiz', t1, b)
        y[out_key] = term if out_key not in y else y[out_key] + term
    out = {}
    for key, target in x.items():
        partner = (comb.SWAP[key[0]], comb.SWAP[key[1]])
        if key > partner:
            continue
        val = y.get(key)
        if key == partner:
            out[key] = jnp.zeros_like(target) if val is None else 2.0 * val.imag
        else:
            val_p = y.get(partner)
            if val is None and val_p is None:
                res = jnp.zeros_like(target)
            elif val is None:
                res = 1j * val_p.conj()
            elif val_p is None:
                res = -1j * val
            else:
                res = -1j * val + 1j * val_p.conj()
            out[key] = res
            out[partner] = res.conj()
    return out


def _apply_bond_L(c, left_env, right_env):
    """Exact Hermitian-gauge superoperator action -i(H_ket C - C H_bra) on one bond."""
    z = {}
    for q_out, target in c.items():
        acc = None
        for q_in, val_in in c.items():
            if (q_out & 1) != (q_in & 1):
                continue
            m = 2 * (q_out >> 1) + (q_in >> 1)
            if m == 0:
                if (q_out, q_in) not in right_env:
                    continue
                term = comb.contract('yb,zb->yz', val_in, right_env[q_out, q_in][:, 0, :])
            elif m == 3:
                if (q_out, q_in) not in left_env:
                    continue
                term = comb.contract('xy,yb->xb', left_env[q_out, q_in][:, 0, :], val_in)
            else:
                if (q_out, q_in) not in left_env or (q_out, q_in) not in right_env:
                    continue
                t1 = comb.contract('xwy,yb->xwb', left_env[q_out, q_in], val_in)
                term = comb.contract('xwb,zwb->xz', t1, right_env[q_out, q_in])
            acc = term if acc is None else acc + term
        z[q_out] = jnp.zeros_like(target) if acc is None else acc
    out = {}
    for q, val in z.items():
        partner = comb.SWAP[q]
        if q > partner:
            continue
        if q == partner:
            out[q] = 2.0 * val.imag
        else:
            res = -1j * val + 1j * z[partner].conj()
            out[q] = res
            out[partner] = res.conj()
    return out


def _lanczos_expm(matvec, x0, dt, krylov_dim):
    """Real skew-symmetric Lanczos exponential exp(dt * L) x0 on a Hermitian-gauge pytree."""
    leaves0, treedef = jax.tree_util.tree_flatten(x0)

    def _dot(a, b):
        return sum(jnp.sum((u.conj() * v).real) for u, v in zip(a, b))

    norm0 = jnp.sqrt(jnp.maximum(_dot(leaves0, leaves0), 0.0))
    safe_norm0 = jnp.where(norm0 > 0.0, norm0, 1.0)
    v0 = [jnp.where(norm0 > 0.0, leaf / safe_norm0, jnp.zeros_like(leaf)) for leaf in leaves0]
    basis = [jnp.zeros((krylov_dim,) + leaf.shape, dtype=leaf.dtype) for leaf in leaves0]
    basis = [b.at[0].set(v) for b, v in zip(basis, v0)]
    betas = jnp.zeros((krylov_dim - 1,), dtype=jnp.float64)

    def step(carry, j):
        v_cur, v_prev, beta_prev, basis_buf, beta_buf = carry
        w = jax.tree_util.tree_leaves(matvec(jax.tree_util.tree_unflatten(treedef, v_cur)))
        w = [wi + beta_prev * pi for wi, pi in zip(w, v_prev)]
        mask = jnp.arange(krylov_dim) <= j
        overlaps = sum(
            jnp.tensordot(buf.conj(), wi, axes=wi.ndim).real
            for buf, wi in zip(basis_buf, w)
        ) * mask
        w = [wi - jnp.tensordot(overlaps, buf, axes=1) for wi, buf in zip(w, basis_buf)]
        beta = jnp.sqrt(jnp.maximum(_dot(w, w), 0.0))
        active = beta > 1e-14
        safe_beta = jnp.where(active, beta, 1.0)
        v_next = [jnp.where(active, wi / safe_beta, jnp.zeros_like(wi)) for wi in w]
        beta_eff = jnp.where(active, beta, 0.0)
        basis_buf = [buf.at[j + 1].set(vn) for buf, vn in zip(basis_buf, v_next)]
        beta_buf = beta_buf.at[j].set(beta_eff)
        return (v_next, v_cur, beta_eff, basis_buf, beta_buf), None

    zeros_v = [jnp.zeros_like(leaf) for leaf in leaves0]
    (_, _, _, basis, betas), _ = lax.scan(
        step, (v0, zeros_v, jnp.asarray(0.0), basis, betas), jnp.arange(krylov_dim - 1),
    )
    tridiag = jnp.diag(betas, -1) - jnp.diag(betas, 1)
    evals, evecs = jnp.linalg.eigh(1j * tridiag)
    coeffs = (evecs @ (jnp.exp(-1j * dt * evals) * evecs[0, :].conj())).real
    out_leaves = [norm0 * jnp.tensordot(coeffs, buf, axes=1) for buf in basis]
    return jax.tree_util.tree_unflatten(treedef, out_leaves)


@partial(jax.jit, static_argnames=('krylov_dim', 'protect_trace'))
def evolve_site(root, left_env, w_site, right_env, dt, site=0, n_sites=1, krylov_dim=8, protect_trace=True):
    """Evolve a single site tensor forward by `dt` (fs), optionally with exact trace deflation."""
    ops = _prepare_site_ops(left_env, w_site, right_env, tuple(sorted(root)))
    if not protect_trace:
        return _lanczos_expm(lambda x: _apply_site_L_prepared(x, ops), root, dt, krylov_dim)
    inv_sqrt_n = jnp.reciprocal(jnp.sqrt(jnp.asarray(n_sites, dtype=jnp.float64)))
    w00 = jnp.sqrt(jnp.asarray(n_sites - 1 - site, dtype=jnp.float64)) * inv_sqrt_n
    w03 = inv_sqrt_n
    w33 = jnp.sqrt(jnp.asarray(site, dtype=jnp.float64)) * inv_sqrt_n
    tr_proj = w03 * root[0, 3][0, 0, 0]
    if (0, 0) in root:
        tr_proj = tr_proj + w00 * root[0, 0][0, 0, 0]
    if (3, 3) in root:
        tr_proj = tr_proj + w33 * root[3, 3][0, 0, 0]
    deflated = dict(root)
    deflated[0, 3] = root[0, 3].at[0, 0, 0].add(-tr_proj * w03)
    if (0, 0) in root:
        deflated[0, 0] = root[0, 0].at[0, 0, 0].add(-tr_proj * w00)
    if (3, 3) in root:
        deflated[3, 3] = root[3, 3].at[0, 0, 0].add(-tr_proj * w33)
    evolved = _lanczos_expm(lambda x: _apply_site_L_prepared(x, ops), deflated, dt, krylov_dim)
    evolved[0, 3] = evolved[0, 3].at[0, 0, 0].add(tr_proj * w03)
    if (0, 0) in evolved:
        evolved[0, 0] = evolved[0, 0].at[0, 0, 0].add(tr_proj * w00)
    if (3, 3) in evolved:
        evolved[3, 3] = evolved[3, 3].at[0, 0, 0].add(tr_proj * w33)
    return evolved


@partial(jax.jit, static_argnames=('krylov_dim', 'protect_trace'))
def evolve_bond(bond, left_env, right_env, dt, left_sites=1, n_sites=2, krylov_dim=8, protect_trace=True):
    """Evolve a bond tensor (typically backward by `-dt`), optionally with exact trace deflation."""
    if not protect_trace:
        return _lanczos_expm(lambda c: _apply_bond_L(c, left_env, right_env), bond, dt, krylov_dim)
    inv_sqrt_n = jnp.reciprocal(jnp.sqrt(jnp.asarray(n_sites, dtype=jnp.float64)))
    w0 = jnp.sqrt(jnp.asarray(n_sites - left_sites, dtype=jnp.float64)) * inv_sqrt_n
    w3 = jnp.sqrt(jnp.asarray(left_sites, dtype=jnp.float64)) * inv_sqrt_n
    tr_proj = w0 * bond[0][0, 0] + w3 * bond[3][0, 0]
    deflated = dict(bond)
    deflated[0] = bond[0].at[0, 0].add(-tr_proj * w0)
    deflated[3] = bond[3].at[0, 0].add(-tr_proj * w3)
    evolved = _lanczos_expm(lambda c: _apply_bond_L(c, left_env, right_env), deflated, dt, krylov_dim)
    evolved[0] = evolved[0].at[0, 0].add(tr_proj * w0)
    evolved[3] = evolved[3].at[0, 0].add(tr_proj * w3)
    return evolved


def _right_hop_factor(root_r, w_r, env_r_next, q_out, r_in):
    """Square-root Gram factor F_R of site s+1 for ket hop (q_out, r_in) across bond (s|s+1)."""
    m_mid = 2 * (q_out >> 1) + (r_in >> 1)
    rr_outs = sorted({k[0] for k in env_r_next} | {2, 3})
    pieces = []
    for rr_out in rr_outs:
        if q_out & rr_out != q_out:
            continue
        acc = None
        for rr_in in range(4):
            if (r_in, rr_in) not in root_r or (rr_out & 1) != (rr_in & 1):
                continue
            m_r = 2 * (rr_out >> 1) + (rr_in >> 1)
            if (m_mid, m_r) not in w_r:
                continue
            b_block = root_r[r_in, rr_in]
            w_block = w_r[m_mid, m_r]
            if m_r == 3:
                if rr_out != rr_in:
                    continue
                r2 = comb.contract('w,biz->wbiz', w_block[:, 0], b_block)
            else:
                if (rr_out, rr_in) not in env_r_next:
                    continue
                r1 = comb.contract('biu,zvu->bivz', b_block, env_r_next[rr_out, rr_in])
                r2 = comb.contract('wv,bivz->wbiz', w_block, r1)
            acc = r2 if acc is None else acc + r2
        if acc is not None:
            pieces.append(acc.reshape(acc.shape[0] * acc.shape[1], -1))
    if not pieces:
        return None
    rmat = jnp.concatenate(pieces, axis=1)
    gram = rmat @ rmat.conj().T
    vals, vecs = jnp.linalg.eigh(gram)
    return vecs * jnp.sqrt(jnp.clip(vals, 0.0))[None, :]


def _ket_left_candidates(root_l, w_l, env_l, root_r, w_r, env_r_next, q_out, row_keys):
    """Weighted ket-side 2-site tangent candidates on `row_keys` for right charge `q_out`."""
    row_shapes = {l: root_l[l, q_out].shape[0] * root_l[l, q_out].shape[1] for l in row_keys}
    cand_groups = []
    for r_in in range(4):
        if (r_in & 1) != (q_out & 1):
            continue
        m_mid = 2 * (q_out >> 1) + (r_in >> 1)
        if m_mid == 0:
            continue
        w_mid = None
        for m_l in range(4):
            if (m_l, m_mid) in w_l:
                w_mid = w_l[m_l, m_mid].shape[1]
                break
        if w_mid is None:
            continue
        r_blocks = [b for (_, rr), b in root_l.items() if rr == r_in]
        if not r_blocks:
            continue
        b_in = r_blocks[0].shape[2]
        n_cols = w_mid * b_in
        per_l = {}
        any_hit = False
        for l_out in row_keys:
            acc = None
            for (l_in, r_key), a_block in root_l.items():
                if r_key != r_in or (l_out & 1) != (l_in & 1):
                    continue
                m_l = 2 * (l_out >> 1) + (l_in >> 1)
                if (m_l, m_mid) not in w_l:
                    continue
                w_block = w_l[m_l, m_mid]
                if m_l == 0:
                    if l_out != l_in:
                        continue
                    t2 = comb.contract('xib,v->xivb', a_block, w_block[0])
                else:
                    if (l_out, l_in) not in env_l:
                        continue
                    if (m_l, m_mid) == (3, 3):
                        t2 = comb.contract('xy,yib->xib', env_l[l_out, l_in][:, 0, :], a_block)[:, :, None, :]
                    else:
                        el_w = comb.contract('xwy,wv->xvy', env_l[l_out, l_in], w_block)
                        t2 = comb.contract('xvy,yib->xivb', el_w, a_block)
                term = t2.reshape(row_shapes[l_out], n_cols)
                acc = term if acc is None else acc + term
            if acc is not None:
                any_hit = True
            per_l[l_out] = jnp.zeros((row_shapes[l_out], n_cols), dtype=jnp.complex128) if acc is None else acc
        if not any_hit:
            continue
        if m_mid in (1, 2):
            f_r = _right_hop_factor(root_r, w_r, env_r_next, q_out, r_in)
            if f_r is None:
                continue
            per_l = {l_out: mat @ f_r for l_out, mat in per_l.items()}
        cand_groups.append((m_mid, per_l))
    return cand_groups


def _orthogonal_expand(q_l, cand, k_add, key):
    """Select `k_add` orthonormal vectors in Q_L^perp maximizing projection of `cand`.

    Uses a randomized range finder + Rayleigh-Ritz (O(rows * n_cand * k_add)) with
    a projected Gaussian backup so the result is always orthonormal in Q_L^perp
    even when `cand == 0`.
    """
    rows, _ = q_l.shape
    n_cand = cand.shape[1]
    p = cand - q_l @ (q_l.conj().T @ cand)
    p = p - q_l @ (q_l.conj().T @ p)

    k1, k2 = jax.random.split(key)
    if jnp.iscomplexobj(q_l):
        rb = jax.random.normal(k2, (2, rows, k_add), dtype=jnp.float64)
        backup = lax.complex(rb[0], rb[1])
    else:
        backup = jax.random.normal(k2, (rows, k_add), dtype=jnp.float64)
    backup = backup - q_l @ (q_l.conj().T @ backup)
    backup = backup - q_l @ (q_l.conj().T @ backup)
    backup, _ = comb.qr(backup)

    if n_cand == 0:
        return backup

    sketch_dim = min(n_cand, k_add + _CBE_OVERSAMPLE)
    if n_cand > sketch_dim:
        if jnp.iscomplexobj(q_l):
            rw = jax.random.normal(k1, (2, n_cand, sketch_dim), dtype=jnp.float64)
            omega = lax.complex(rw[0], rw[1])
        else:
            omega = jax.random.normal(k1, (n_cand, sketch_dim), dtype=jnp.float64)
        y = p @ omega
        y = y - q_l @ (q_l.conj().T @ y)
        scale = 1e-13 * jnp.maximum(jnp.linalg.norm(y), 1.0)
        frame = comb.svd_left_basis(jnp.concatenate((y, scale * backup), axis=1))
        frame = frame - q_l @ (q_l.conj().T @ frame)
        frame, _ = comb.qr(frame)
        proj = frame.conj().T @ jnp.concatenate((p, scale * backup), axis=1)
        u_small = comb.svd_left_basis(proj, cap=k_add)
        u_exp = frame @ u_small
    else:
        scale = 1e-13 * jnp.maximum(jnp.linalg.norm(p), 1.0)
        u_exp = comb.svd_left_basis(jnp.concatenate((p, scale * backup), axis=1), cap=k_add)

    u_exp = u_exp - q_l @ (q_l.conj().T @ u_exp)
    u_exp = u_exp - q_l @ (q_l.conj().T @ u_exp)
    u_exp, _ = comb.qr(u_exp)
    return u_exp


@partial(jax.jit, static_argnames=('cap', 'k_exp', 'protect_trace'))
def expand_bond_cbe(root_l, root_r, w_l, w_r, env_l, env_r_next, cap, k_exp, prefix_sites=1, protect_trace=True):
    """Controlled Bond Expansion (CBE) on bond (s | s+1).

    Returns (q_root_l_exp, c_bond_exp) with identical state q_root_l_exp @ c_bond_exp == root_l
    and up to `k_exp` orthogonal 2-site tangent vectors appended per charge sector.
    """
    q_root, c_base = comb.split_right(
        root_l, cap=math.inf, protect_trace=protect_trace, prefix_sites=prefix_sites,
    )
    aa, c = {}, {}
    for charge in sorted({key[1] for key in root_l} - {2}):
        blocks = {key: value.reshape(-1, value.shape[-1])
                  for key, value in q_root.items() if key[1] == charge}
        real_bond = charge in (0, 3)
        q_l, layout, inverse = comb._pack(blocks, 0, real=real_bond)
        r = c_base[charge]

        rows_q, b_cur = q_l.shape
        k_add = max(0, min(k_exp, rows_q - b_cur, (cap + k_exp) - b_cur))
        if k_add > 0:
            row_keys = tuple(sorted({key[0] for key in blocks}))
            cand_cols = []
            if real_bond:
                if charge == 3 and protect_trace:
                    # Include local site population |s><s| ((0,3) vacuum) and nearest non-trace
                    # left population ((3,3) col 1) so protect_trace's nonlocal prefix identity
                    # never forces 2nd/4th-order hops to leak uniformly to j < s.
                    offset = 0
                    for key_b, size_b, paired_b in layout:
                        if key_b == (0, 3):
                            cand_cols.append(jnp.zeros((rows_q, 1), dtype=q_l.dtype).at[offset, 0].set(1.0))
                        elif key_b == (3, 3) and size_b > 1:
                            # (3,3) is shaped (b_l, b_arm) flattened; row (1, 0) = offset + b_arm
                            b_arm_33 = root_l[3, 3].shape[1]
                            if offset + b_arm_33 < offset + size_b:
                                cand_cols.append(jnp.zeros((rows_q, 1), dtype=q_l.dtype).at[offset + b_arm_33, 0].set(1.0))
                        offset += size_b * (2 if paired_b else 1)
                ket_groups = _ket_left_candidates(
                    root_l, w_l, env_l, root_r, w_r, env_r_next, charge, row_keys,
                )
                for m_mid, per_l in ket_groups:
                    h_im = {}
                    h_re = {}
                    for l_out in row_keys:
                        l_swap = comb.SWAP[l_out]
                        v = per_l[l_out]
                        v_sw = per_l[l_swap].conj()
                        h_im[l_out, charge] = 2.0 * v.imag if l_out == l_swap else (-1j * v + 1j * v_sw)
                        if m_mid in (1, 2):
                            h_re[l_out, charge] = 2.0 * v.real if l_out == l_swap else (v + v_sw)
                    packed_im, _, _ = comb._pack(h_im, 0, real=True)
                    cand_cols.append(packed_im)
                    if m_mid in (1, 2):
                        packed_re, _, _ = comb._pack(h_re, 0, real=True)
                        cand_cols.append(packed_re)
            else:
                ket_groups = _ket_left_candidates(
                    root_l, w_l, env_l, root_r, w_r, env_r_next, 1, row_keys,
                )
                for _, per_l in ket_groups:
                    cand_cols.append(jnp.concatenate([per_l[l] for l in row_keys], axis=0))
                swap_keys = tuple(comb.SWAP[l] for l in row_keys)
                bra_groups = _ket_left_candidates(
                    root_l, w_l, env_l, root_r, w_r, env_r_next, 2, swap_keys,
                )
                for _, per_l in bra_groups:
                    cand_cols.append(jnp.concatenate([per_l[comb.SWAP[l]].conj() for l in row_keys], axis=0))
            cand = (jnp.concatenate(cand_cols, axis=1) if cand_cols
                    else jnp.zeros((rows_q, 0), dtype=q_l.dtype))
            key = jax.random.PRNGKey(charge + 17 * prefix_sites)
            u_exp = _orthogonal_expand(q_l, cand, k_add, key)
            q_l = jnp.concatenate((q_l, u_exp), axis=1)
            r = jnp.pad(r, ((0, k_add), (0, 0)))

        for key, value in comb._unpack(q_l, layout, 0, inverse).items():
            value = value.reshape(root_l[key].shape[0], root_l[key].shape[1], q_l.shape[1])
            aa[key] = value
            partner = (comb.SWAP[key[0]], comb.SWAP[key[1]])
            if key != partner:
                aa[partner] = value.conj()
        c[charge] = r
        if charge == 1:
            c[2] = r.conj()
    return aa, c


@jax.jit
def _backbone_step_prep(bundle_site, heads_site, arm_transfer, transfer_back):
    """Factorized TN contraction of future backbone bundle with arm & right suffix overlaps."""
    a_dim = arm_transfer.shape[1]
    arm_t = jnp.zeros((arm_transfer.shape[0] + 1, a_dim), dtype=jnp.float64)
    arm_t = arm_t.at[0, 0].set(1.0)
    if a_dim > 1:
        arm_t = arm_t.at[1:, 1:].set(arm_transfer[:, 1:])
    reading = {}
    for (q, r), b_core in bundle_site.items():
        tmp = comb.contract('kpu,pi->kiu', b_core, arm_t)
        reading[q, r] = comb.contract('kiu,ub->kib', tmp, transfer_back[r])
    weights = {}
    for q in sorted({k[0] for k in reading} - {2}):
        blocks = {k: v.reshape(v.shape[0], -1) for k, v in reading.items() if k[0] == q}
        packed, _, _ = comb._pack(blocks, 1, real=q in (0, 3))
        weights[q] = heads_site[q] @ packed
    return reading, weights


@jax.jit
def _backbone_carry(reading, root_site):
    """Advance right backbone-bundle transfer across newly right-canonical `root_site`."""
    nxt = {}
    for (q, r), read_block in reading.items():
        if q == 2:
            continue
        val = comb.contract('kib,aib->ka', read_block, root_site[q, r].conj())
        nxt[q] = nxt[q] + val if q in nxt else val
    for q in (0, 3):
        if q in nxt:
            nxt[q] = nxt[q].real
    if 1 in nxt:
        nxt[2] = nxt[1].conj()
    return nxt


def apply(
    roots,
    mpo,
    duration_fs,
    center,
    cap=16,
    *,
    k_exp=2,
    krylov_dim=6,
    n_substeps=1,
    expander=expand_bond_cbe,
    back_bundle=None,
    arm_transfers=None,
    protect_trace=True,
):
    """Symmetric 2nd-order 1-site TDVP on the comb backbone.

    Returns roots canonicalized at site 0. `expander` is a pluggable zero-error
    bond expander (`expand_bond_cbe` by default, or `None` for fixed-rank TDVP);
    `back_bundle = (back_tensors, back_heads)` with `arm_transfers` enables
    full-tree Balanced Truncation on every backbone cut during the R->L sweep.
    """
    n = len(roots)
    roots = list(roots)
    if n == 1:
        return roots

    n_arr = jnp.asarray(n, dtype=jnp.int64)
    idx_arr = [jnp.asarray(i, dtype=jnp.int64) for i in range(n + 1)]

    while center > 0:
        roots[center - 1], roots[center] = comb.shift_left(
            roots[center - 1], roots[center], protect_trace=protect_trace, suffix_sites=idx_arr[n - center],
        )
        center -= 1

    right_envs = [None] * (n + 1)
    right_envs[n] = {}
    for s in range(n - 1, 0, -1):
        right_envs[s] = update_right_env(right_envs[s + 1], roots[s], mpo[s])

    half_dt = jnp.asarray(duration_fs / (2.0 * n_substeps), dtype=jnp.float64)
    neg_half_dt = -half_dt
    left_envs = [None] * (n + 1)
    left_envs[0] = {}
    use_bt = back_bundle is not None and arm_transfers is not None
    back_tensors, back_heads = back_bundle if use_bt else (None, None)

    for _ in range(n_substeps):
        for s in range(n):
            roots[s] = evolve_site(
                roots[s], left_envs[s], mpo[s], right_envs[s + 1], half_dt, idx_arr[s], n_arr, krylov_dim,
                protect_trace=protect_trace,
            )
            if s < n - 1:
                if expander is not None and k_exp > 0:
                    if expander is expand_bond_cbe:
                        roots[s], bond = expander(
                            roots[s], roots[s + 1], mpo[s], mpo[s + 1],
                            left_envs[s], right_envs[s + 2], cap, k_exp, idx_arr[s + 1],
                            protect_trace=protect_trace,
                        )
                    else:
                        roots[s], bond = expander(
                            roots[s], roots[s + 1], mpo[s], mpo[s + 1],
                            left_envs[s], right_envs[s + 2], cap, k_exp, idx_arr[s + 1],
                        )
                else:
                    roots[s], bond = comb.split_right(
                        roots[s], protect_trace=protect_trace, prefix_sites=idx_arr[s + 1],
                    )
                left_envs[s + 1] = update_left_env(left_envs[s], roots[s], mpo[s])
                bond = evolve_bond(
                    bond, left_envs[s + 1], right_envs[s + 1], neg_half_dt, idx_arr[s + 1], n_arr, krylov_dim,
                    protect_trace=protect_trace,
                )
                roots[s + 1] = comb.absorb_left(bond, roots[s + 1])

        transfer_back = {3: jnp.ones((1, 1), dtype=jnp.float64)} if use_bt else None
        for s in range(n - 1, -1, -1):
            roots[s] = evolve_site(
                roots[s], left_envs[s], mpo[s], right_envs[s + 1], half_dt, idx_arr[s], n_arr, krylov_dim,
                protect_trace=protect_trace,
            )
            if s > 0:
                if use_bt:
                    reading, weights = _backbone_step_prep(
                        back_tensors[s], back_heads[s], arm_transfers[s], transfer_back,
                    )
                else:
                    weights = None
                bond, roots[s] = comb.split_left(
                    roots[s], cap=cap, protect_trace=protect_trace,
                    suffix_sites=idx_arr[n - s], weights=weights,
                )
                if use_bt:
                    transfer_back = _backbone_carry(reading, roots[s])
                right_envs[s] = update_right_env(right_envs[s + 1], roots[s], mpo[s])
                bond = evolve_bond(
                    bond, left_envs[s], right_envs[s], neg_half_dt, idx_arr[s], n_arr, krylov_dim,
                    protect_trace=protect_trace,
                )
                roots[s - 1] = comb.absorb_right(roots[s - 1], bond)

    return roots


def make_propagator(
    hamiltonian,
    *,
    k_exp=2,
    krylov_dim=6,
    n_substeps=1,
    expander=expand_bond_cbe,
    tol=1e-13,
    protect_trace=True,
):
    """Build a pluggable TDVP backbone propagator for `hamiltonian` (cm^-1)."""
    mpo = build_mpo(hamiltonian, tol=tol)

    def propagate(roots, duration_fs, center, cap, *, back_bundle=None, arm_transfers=None):
        return apply(
            roots, mpo, duration_fs, center, cap,
            k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=n_substeps,
            expander=expander, back_bundle=back_bundle, arm_transfers=arm_transfers,
            protect_trace=protect_trace,
        )

    return propagate
