"""Multi-exciton `(nk, nb)` complex comb TN, 1-site TDVP+CBE, BT, and 2DES spectroscopy."""
from functools import lru_cache, partial
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from tnbt import bath as bath_mod, bt
from tnbt.evolve import tdvp
from tnbt.tn import arm as arm_ops

jax.config.update('jax_enable_x64', True)

_PHI = 0.5 * (1.0 + np.sqrt(5.0))
DODECAHEDRON_POLARIZATIONS = np.array([
    [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [-1.0, -1.0, 1.0],
    [0.0, 1.0 / _PHI, _PHI], [0.0, -1.0 / _PHI, _PHI],
    [1.0 / _PHI, _PHI, 0.0], [-1.0 / _PHI, _PHI, 0.0],
    [_PHI, 0.0, 1.0 / _PHI], [-_PHI, 0.0, 1.0 / _PHI],
], dtype=np.float64) / np.sqrt(3.0)

_LOCAL_MPO_TRANS = {
    (0, 0): ((0, 0), (1, 1), (2, 2), (3, 3)),
    (1, 1): ((0, 0), (1, 1), (2, 2), (3, 3), (0, 3)),
    (1, 0): ((0, 2), (1, 3)),
    (0, 1): ((0, 1), (2, 3)),
}


def _local_charge(l, r):
    return 2 * (r[0] - l[0]) + (r[1] - l[1])


# ---------------------------------------------------------------------------
# 1. Sector state builders, dipole kicks, and canonicalization
# ---------------------------------------------------------------------------

def vacuum_network(n_sites, value=1.0):
    one = jnp.ones((1, 1, 1), dtype=jnp.complex128)
    val = jnp.asarray([[[value]]], dtype=jnp.complex128)
    return [{((0, 0), (0, 0)): (val if s == 0 else one)} for s in range(n_sites)]


def identity_network(n_sites, n_ex=1):
    one = jnp.ones((1, 1, 1), dtype=jnp.complex128)
    roots = []
    for s in range(n_sites):
        root = {}
        rem = n_sites - 1 - s
        for k in range(max(0, n_ex - rem - 1), min(n_ex, s) + 1):
            if k <= n_ex and n_ex - k <= rem:
                root[(k, k), (k, k)] = one
            if k + 1 <= n_ex and n_ex - (k + 1) <= rem:
                root[(k, k), (k + 1, k + 1)] = one
        roots.append(root)
    return roots


def initial_arms(site_dims, init_vec=None):
    return arm_ops.initial_arms(site_dims, len(site_dims), init_vec=init_vec, stacked=True)


def adjoint_state(roots, arms):
    dag_roots = [
        {((l[1], l[0]), (r[1], r[0])): val.conj() for (l, r), val in root.items()}
        for root in roots
    ]
    return dag_roots, [arm.conj() for arm in arms]


def kick_ket(roots, mu, create=True):
    """Apply `mu @ X` (`create=True`) or `mu^H @ X` (`create=False`) with hard-core exclusion."""
    n = len(roots)
    mu = np.asarray(mu, dtype=np.complex128)
    n_k = max(r[0] for _, r in roots[-1])
    n_k_new = n_k + 1 if create else n_k - 1
    if n_k_new < 0:
        raise ValueError('Cannot annihilate ket excitation from N_k = 0.')

    old_bonds = [{(0, 0): 1}]
    for s in range(n):
        bd = {}
        for (_, r), val in roots[s].items():
            bd[r] = val.shape[2]
        old_bonds.append(bd)

    bond_map, bond_dim = [], []
    for s in range(n + 1):
        u_vals = (0,) if s == 0 else ((1,) if s == n else (0, 1))
        offsets, cur = {}, {}
        for u in u_vals:
            for q_old, dim in sorted(old_bonds[s].items()):
                nk_new = q_old[0] + (u if create else -u)
                if 0 <= nk_new <= n_k_new:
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
        for (l, r), val in roots[s].items():
            dk = r[0] - l[0]
            for u in (0, 1):
                if (u, l) in bm_l and (u, r) in bm_r:
                    ql, ol, dl = bm_l[u, l]
                    qr, or_, dr = bm_r[u, r]
                    key = (ql, qr)
                    if key not in acc:
                        acc[key] = jnp.zeros((bd_l[ql], b_arm, bd_r[qr]), dtype=jnp.complex128)
                    acc[key] = acc[key].at[ol:ol + dl, :, or_:or_ + dr].add(val)
            if (create and dk == 0) or ((not create) and dk == 1):
                if (0, l) in bm_l and (1, r) in bm_r:
                    ql, ol, dl = bm_l[0, l]
                    qr, or_, dr = bm_r[1, r]
                    coeff = mu[s] if create else mu[s].conj()
                    key = (ql, qr)
                    if key not in acc:
                        acc[key] = jnp.zeros((bd_l[ql], b_arm, bd_r[qr]), dtype=jnp.complex128)
                    acc[key] = acc[key].at[ol:ol + dl, :, or_:or_ + dr].add(coeff * val)
        new_roots.append({k: v for k, v in acc.items() if k[1][0] - k[0][0] in (0, 1)})
    return new_roots


def kick_bra(roots, mu, create=True):
    """Apply `X @ mu^H` (`create=True`) or `X @ mu` (`create=False`)."""
    swapped = [{((l[1], l[0]), (r[1], r[0])): v.conj() for (l, r), v in r_s.items()} for r_s in roots]
    kicked = kick_ket(swapped, mu, create=create)
    return [{((l[1], l[0]), (r[1], r[0])): v.conj() for (l, r), v in r_s.items()} for r_s in kicked]


@partial(jax.jit, static_argnames=('cap',))
def split_right(a, cap=math.inf):
    aa, c = {}, {}
    for q in sorted({r for _, r in a}):
        keys = sorted(k for k in a if k[1] == q)
        pieces = [a[k].reshape(-1, a[k].shape[-1]) for k in keys]
        mat = jnp.concatenate(pieces, axis=0)
        if cap == math.inf:
            q_mat, r_mat = bt.qr(mat)
        else:
            left_t, right_t = bt.svd_right(mat.T.conj(), cap)
            q_mat, r_mat = right_t.T.conj(), left_t.T.conj()
        off = 0
        for k, piece in zip(keys, pieces):
            nr = piece.shape[0]
            aa[k] = q_mat[off:off + nr].reshape(a[k].shape[0], a[k].shape[1], q_mat.shape[1])
            off += nr
        c[q] = r_mat
    return aa, c


@jax.jit
def absorb_left(c, b):
    return {k: jnp.einsum('ab,bcr->acr', c[k[0]], v) for k, v in b.items() if k[0] in c}


@partial(jax.jit, static_argnames=('cap',))
def shift_right(a, b, cap=math.inf):
    aa, c = split_right(a, cap=cap)
    return aa, absorb_left(c, b)


@partial(jax.jit, static_argnames=('cap',))
def split_left(b, cap=math.inf, weights=None):
    c, bb = {}, {}
    for q in sorted({l for l, _ in b}):
        keys = sorted(k for k in b if k[0] == q)
        pieces = [b[k].reshape(b[k].shape[0], -1) for k in keys]
        mat = jnp.concatenate(pieces, axis=1)
        weight = None if weights is None else weights.get(q)
        left, right = bt.cut(mat, cap, exact=None, weight=weight)
        off = 0
        for k, piece in zip(keys, pieces):
            nc = piece.shape[1]
            bb[k] = right[:, off:off + nc].reshape(right.shape[0], b[k].shape[1], b[k].shape[2])
            off += nc
        c[q] = left
    return c, bb


@jax.jit
def absorb_right(a, c):
    return {k: jnp.einsum('abc,cd->abd', v, c[k[1]]) for k, v in a.items() if k[1] in c}


@partial(jax.jit, static_argnames=('cap',))
def shift_left(a, b, cap=math.inf, weights=None):
    c, bb = split_left(b, cap=cap, weights=weights)
    return absorb_right(a, c), bb


def ensure_sectors(roots):
    n = len(roots)
    n_k = max(r[0] for _, r in roots[-1])
    n_b = max(r[1] for _, r in roots[-1])
    bonds = []
    for s in range(n + 1):
        rem = n - s
        bd = {}
        for nk in range(max(0, n_k - rem), min(n_k, s) + 1):
            for nb in range(max(0, n_b - rem), min(n_b, s) + 1):
                bd[nk, nb] = 1
        bonds.append(bd)
    for s in range(n):
        for (l, r), v in roots[s].items():
            bonds[s][l] = max(bonds[s].get(l, 1), v.shape[0])
            bonds[s + 1][r] = max(bonds[s + 1].get(r, 1), v.shape[2])
    out = []
    for s in range(n):
        b_arm = next(iter(roots[s].values())).shape[1]
        root = {}
        for l, dl in bonds[s].items():
            for r, dr in bonds[s + 1].items():
                if r[0] - l[0] in (0, 1) and r[1] - l[1] in (0, 1):
                    if (l, r) in roots[s]:
                        v = roots[s][l, r]
                        root[l, r] = jnp.pad(v, ((0, dl - v.shape[0]), (0, 0), (0, dr - v.shape[2])))
                    else:
                        root[l, r] = jnp.zeros((dl, b_arm, dr), dtype=jnp.complex128)
        out.append(root)
    return out


def canonicalize(roots, cap=math.inf):
    roots = list(roots)
    n = len(roots)
    for s in range(n - 1):
        roots[s], roots[s + 1] = shift_right(roots[s], roots[s + 1])
    for s in range(n - 1, 0, -1):
        roots[s - 1], roots[s] = shift_left(roots[s - 1], roots[s], cap=cap)
    return roots


@partial(jax.jit, static_argnames=('charges',))
def enter_arm(root, charges):
    factors, centers = {}, []
    for ch in charges:
        keys = sorted(k for k in root if _local_charge(*k) == ch)
        pieces = [root[k].transpose(0, 2, 1).reshape(-1, root[k].shape[1]) for k in keys]
        q_mat, r_mat = bt.qr(jnp.concatenate(pieces, axis=0))
        off = 0
        for k, piece in zip(keys, pieces):
            nr = piece.shape[0]
            factors[k] = q_mat[off:off + nr]
            off += nr
        centers.append(r_mat)
    return factors, tuple(centers)


@partial(jax.jit, static_argnames=('charges',))
def leave_arm(root, factors, centers, charges):
    cur = dict(zip(charges, centers))
    out = {}
    for k, factor in factors.items():
        cen = cur[_local_charge(*k)]
        mat = factor @ cen
        out[k] = mat.reshape(root[k].shape[0], root[k].shape[2], cen.shape[-1]).transpose(0, 2, 1)
    return out


def update_arm(root, arm, gates, cap=16, *, bundle=None, heads=None, exact='e0'):
    charges = tuple(sorted({_local_charge(l, r) for l, r in root}))
    factors, centers = enter_arm(root, charges)
    centers, updated, transfer = arm_ops.advance_gaussian_arm_complex(
        centers, arm, gates, charges, cap,
        bundle=bundle, heads=heads, exact=exact,
    )
    return leave_arm(root, factors, centers, charges), updated, transfer


# ---------------------------------------------------------------------------
# 2. Complex MPO & 1-site TDVP + square-root CBE (delegated to `evolve.tdvp`)
# ---------------------------------------------------------------------------

def build_mpo(hamiltonian, tol=1e-13):
    h = np.asarray(hamiltonian)
    h = (h.astype(np.complex128) if np.iscomplexobj(h) else h.astype(np.float64)) * bath_mod.CM_TO_RAD_FS
    n = h.shape[0]
    cutoff = tol * max(float(np.linalg.norm(h)), 1e-30)
    one = jnp.ones((1, 1), dtype=jnp.complex128)
    tail = np.zeros((0, n), dtype=np.complex128)
    sites = []
    for s in range(n):
        w = {}
        if s < n - 1:
            w[0, 0] = one
        if s > 0:
            w[3, 3] = one
        w[0, 3] = jnp.asarray([[h[s, s]]], dtype=jnp.complex128)
        r_prev = tail.shape[0]
        if r_prev > 0:
            finish = tail[:, :1]
            w[2, 3] = jnp.asarray(finish, dtype=jnp.complex128)
            w[1, 3] = jnp.asarray(finish.conj(), dtype=jnp.complex128)
        if s < n - 1:
            block = np.vstack((tail[:, 1:], h[s:s + 1, s + 1:]))
            u, sv, vh = np.linalg.svd(block, full_matrices=False)
            keep = int(np.sum(sv > cutoff))
            if keep > 0:
                u, sv, vh = u[:, :keep], sv[:keep], vh[:keep, :]
                start = u[-1:, :]
                w[0, 2] = jnp.asarray(start, dtype=jnp.complex128)
                w[0, 1] = jnp.asarray(start.conj(), dtype=jnp.complex128)
                if r_prev > 0:
                    passed = u[:-1, :]
                    w[2, 2] = jnp.asarray(passed, dtype=jnp.complex128)
                    w[1, 1] = jnp.asarray(passed.conj(), dtype=jnp.complex128)
                tail = sv[:, None] * vh
            else:
                tail = np.zeros((0, n - s - 1), dtype=np.complex128)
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


@partial(jax.jit, static_argnames=('leg',))
def _update_left_env(left_env, root, w_site, leg):
    other = 1 - leg
    nxt = {}
    for (lo, ro), ao in root.items():
        dno = ro[leg] - lo[leg]
        for (li, ri), ai in root.items():
            if ro[other] != ri[other] or lo[other] != li[other]:
                continue
            dni = ri[leg] - li[leg]
            for ml, mr in _LOCAL_MPO_TRANS[dno, dni]:
                if mr == 0 or (ml, mr) not in w_site:
                    continue
                if ml == 0:
                    if lo != li:
                        continue
                    t2 = jnp.einsum('xia,xib->ab', ao.conj(), ai)[:, None, :]
                else:
                    if (ml, lo, li) not in left_env:
                        continue
                    t1 = jnp.einsum('xwy,yib->xwib', left_env[ml, lo, li], ai)
                    t2 = jnp.einsum('xia,xwib->awb', ao.conj(), t1)
                wb = w_site[ml, mr].conj() if leg == 1 else w_site[ml, mr]
                if (ml, mr) == (3, 3):
                    val = t2
                elif (ml, mr) == (0, 3):
                    val = t2 * wb[0, 0]
                else:
                    val = jnp.einsum('awb,wv->avb', t2, wb)
                key = (mr, ro, ri)
                nxt[key] = nxt[key] + val if key in nxt else val
    return nxt


@partial(jax.jit, static_argnames=('leg',))
def _update_right_env(right_env, root, w_site, leg):
    other = 1 - leg
    nxt = {}
    for (lo, ro), bo in root.items():
        dno = ro[leg] - lo[leg]
        for (li, ri), bi in root.items():
            if ro[other] != ri[other] or lo[other] != li[other]:
                continue
            dni = ri[leg] - li[leg]
            for ml, mr in _LOCAL_MPO_TRANS[dno, dni]:
                if ml == 3 or (ml, mr) not in w_site:
                    continue
                if mr == 3:
                    if ro != ri:
                        continue
                    t2 = jnp.einsum('ciy,aiy->ca', bo.conj(), bi)[:, None, :]
                else:
                    if (mr, ro, ri) not in right_env:
                        continue
                    t1 = jnp.einsum('aiz,ywz->aiyw', bi, right_env[mr, ro, ri])
                    t2 = jnp.einsum('ciy,aiyw->cwa', bo.conj(), t1)
                wb = w_site[ml, mr].conj() if leg == 1 else w_site[ml, mr]
                if (ml, mr) == (0, 0):
                    val = t2
                elif (ml, mr) == (0, 3):
                    val = t2 * wb[0, 0]
                else:
                    val = jnp.einsum('cwa,vw->cva', t2, wb)
                key = (ml, lo, li)
                nxt[key] = nxt[key] + val if key in nxt else val
    return nxt


def _prepare_leg_ops(left_env, w_site, right_env, keys, leg):
    other = 1 - leg
    ops = []
    for lo, ro in keys:
        dno = ro[leg] - lo[leg]
        for li, ri in keys:
            if lo[other] != li[other] or ro[other] != ri[other]:
                continue
            dni = ri[leg] - li[leg]
            for ml, mr in _LOCAL_MPO_TRANS[dno, dni]:
                if (ml, mr) not in w_site:
                    continue
                if ml == 0 and lo != li:
                    continue
                if mr == 3 and ro != ri:
                    continue
                if ml != 0 and (ml, lo, li) not in left_env:
                    continue
                if mr != 3 and (mr, ro, ri) not in right_env:
                    continue
                wb = w_site[ml, mr].conj() if leg == 1 else w_site[ml, mr]
                if ml == 0 and mr == 3:
                    ops.append(('scalar', (lo, ro), (li, ri), wb[0, 0], None))
                elif ml == 0:
                    er = right_env[mr, ro, ri]
                    rmat = er[:, 0, :] if (ml, mr) == (0, 0) else jnp.einsum('v,zvb->zb', wb[0], er)
                    ops.append(('right', (lo, ro), (li, ri), rmat, None))
                elif mr == 3:
                    el = left_env[ml, lo, li]
                    lmat = el[:, 0, :] if (ml, mr) == (3, 3) else jnp.einsum('xwy,w->xy', el, wb[:, 0])
                    ops.append(('left', (lo, ro), (li, ri), lmat, None))
                else:
                    el, er = left_env[ml, lo, li], right_env[mr, ro, ri]
                    if wb.shape[0] <= wb.shape[1]:
                        ops.append(('both', (lo, ro), (li, ri), el, jnp.einsum('wv,zvb->zwb', wb, er)))
                    else:
                        ops.append(('both', (lo, ro), (li, ri), jnp.einsum('xwy,wv->xvy', el, wb), er))
    return tuple(ops)


def _apply_ops(x, ops, coeff):
    y = {}
    for kind, out_key, in_key, a, b in ops:
        v = x[in_key]
        if kind == 'scalar':
            term = a * v
        elif kind == 'right':
            term = jnp.einsum('xib,zb->xiz', v, a)
        elif kind == 'left':
            term = jnp.einsum('xy,yib->xib', a, v)
        else:
            term = jnp.einsum('xwib,zwb->xiz', jnp.einsum('xwy,yib->xwib', a, v), b)
        term = coeff * term
        y[out_key] = term if out_key not in y else y[out_key] + term
    return y


def _apply_bond_leg(c, left_env, right_env, leg, coeff):
    other = 1 - leg
    out = {}
    for qo in c:
        acc = None
        for qi, vi in c.items():
            if qo[other] != qi[other]:
                continue
            for m in (0, 1, 2, 3):
                if m == 0:
                    if qo != qi or (0, qo, qi) not in right_env:
                        continue
                    term = jnp.einsum('yb,zb->yz', vi, right_env[0, qo, qi][:, 0, :])
                elif m == 3:
                    if qo != qi or (3, qo, qi) not in left_env:
                        continue
                    term = jnp.einsum('xy,yb->xb', left_env[3, qo, qi][:, 0, :], vi)
                else:
                    if (m, qo, qi) not in left_env or (m, qo, qi) not in right_env:
                        continue
                    t1 = jnp.einsum('xwy,yb->xwb', left_env[m, qo, qi], vi)
                    term = jnp.einsum('xwb,zwb->xz', t1, right_env[m, qo, qi])
                acc = term if acc is None else acc + term
        if acc is not None:
            out[qo] = coeff * acc
    return out


@partial(jax.jit, static_argnames=('krylov_dim', 'use_ket', 'use_bra'))
def _evolve_site(root, lk, lb, w_site, rk, rb, dt, krylov_dim, use_ket, use_bra):
    keys = tuple(sorted(root))
    ops_k = _prepare_leg_ops(lk, w_site, rk, keys, 0) if use_ket else ()
    ops_b = _prepare_leg_ops(lb, w_site, rb, keys, 1) if use_bra else ()

    def h_mv(x):
        yk = _apply_ops(x, ops_k, 1.0) if use_ket else {}
        yb = _apply_ops(x, ops_b, -1.0) if use_bra else {}
        out = {}
        for k in keys:
            a, b = yk.get(k), yb.get(k)
            out[k] = jnp.zeros_like(x[k]) if (a is None and b is None) else (b if a is None else (a if b is None else a + b))
        return out

    return tdvp.lanczos_hermitian_expm(h_mv, root, dt, krylov_dim)


@partial(jax.jit, static_argnames=('krylov_dim', 'use_ket', 'use_bra'))
def _evolve_bond(bond, lk, lb, rk, rb, dt, krylov_dim, use_ket, use_bra):
    keys = tuple(sorted(bond))

    def h_mv(c):
        yk = _apply_bond_leg(c, lk, rk, 0, 1.0) if use_ket else {}
        yb = _apply_bond_leg(c, lb, rb, 1, -1.0) if use_bra else {}
        out = {}
        for k in keys:
            a, b = yk.get(k), yb.get(k)
            out[k] = jnp.zeros_like(c[k]) if (a is None and b is None) else (b if a is None else (a if b is None else a + b))
        return out

    return tdvp.lanczos_hermitian_expm(h_mv, bond, dt, krylov_dim)


def _right_hop_factor_leg(root_r, w_r, env_r_next, q_out, r_in, m_mid, leg):
    other = 1 - leg
    pieces = []
    for (r_k, rr_in), b_block in root_r.items():
        if r_k != r_in:
            continue
        dni = rr_in[leg] - r_in[leg]
        for dno in (0, 1):
            rr_out = ((q_out[0] + dno, q_out[1] + (rr_in[1] - r_in[1])) if leg == 0 else
                      (q_out[0] + (rr_in[0] - r_in[0]), q_out[1] + dno))
            if rr_out[other] != rr_in[other]:
                continue
            for ml, mr in _LOCAL_MPO_TRANS[dno, dni]:
                if ml != m_mid or (ml, mr) not in w_r:
                    continue
                wb = w_r[ml, mr].conj() if leg == 1 else w_r[ml, mr]
                if mr == 3:
                    if rr_out != rr_in:
                        continue
                    r2 = jnp.einsum('w,biz->wbiz', wb[:, 0], b_block)
                else:
                    if (mr, rr_out, rr_in) not in env_r_next:
                        continue
                    r1 = jnp.einsum('biu,zvu->bivz', b_block, env_r_next[mr, rr_out, rr_in])
                    r2 = jnp.einsum('wv,bivz->wbiz', wb, r1)
                pieces.append(r2.reshape(r2.shape[0] * r2.shape[1], -1))
    if not pieces:
        return None
    return tdvp.right_hop_factor(jnp.concatenate(pieces, axis=1))


def _leg_left_candidates(root_l, w_l, env_l, root_r, w_r, env_r_next, q_out, row_keys, leg):
    other = 1 - leg
    row_shapes = {l: root_l[l, q_out].shape[0] * root_l[l, q_out].shape[1] for l in row_keys}
    r_ins = sorted({r for _, r in root_l if r[other] == q_out[other]})
    cands = []
    for r_in in r_ins:
        b_in = next(v.shape[2] for (_, r), v in root_l.items() if r == r_in)
        for m_mid in (1, 2, 3):
            w_mid = next((w_l[ml, m_mid].shape[1] for ml in range(4) if (ml, m_mid) in w_l), None)
            if w_mid is None:
                continue
            n_cols = w_mid * b_in
            per_l = {}
            any_hit = False
            for l_out in row_keys:
                dno = q_out[leg] - l_out[leg]
                acc = None
                for (l_in, r_key), a_block in root_l.items():
                    if r_key != r_in or l_in[other] != l_out[other]:
                        continue
                    dni = r_in[leg] - l_in[leg]
                    for ml, mr in _LOCAL_MPO_TRANS[dno, dni]:
                        if mr != m_mid or (ml, mr) not in w_l:
                            continue
                        wb = w_l[ml, mr].conj() if leg == 1 else w_l[ml, mr]
                        if ml == 0:
                            if l_out != l_in:
                                continue
                            t2 = jnp.einsum('xib,v->xivb', a_block, wb[0])
                        else:
                            if (ml, l_out, l_in) not in env_l:
                                continue
                            if (ml, mr) == (3, 3):
                                t2 = jnp.einsum('xy,yib->xib', env_l[ml, l_out, l_in][:, 0, :], a_block)[:, :, None, :]
                            else:
                                el_w = jnp.einsum('xwy,wv->xvy', env_l[ml, l_out, l_in], wb)
                                t2 = jnp.einsum('xvy,yib->xivb', el_w, a_block)
                        term = t2.reshape(row_shapes[l_out], n_cols)
                        acc = term if acc is None else acc + term
                if acc is not None:
                    any_hit = True
                per_l[l_out] = jnp.zeros((row_shapes[l_out], n_cols), dtype=jnp.complex128) if acc is None else acc
            if not any_hit:
                continue
            if m_mid in (1, 2):
                f_r = _right_hop_factor_leg(root_r, w_r, env_r_next, q_out, r_in, m_mid, leg)
                if f_r is None:
                    continue
                per_l = {l_out: mat @ f_r for l_out, mat in per_l.items()}
            cands.append(jnp.concatenate([per_l[l] for l in row_keys], axis=0))
    return cands


@partial(jax.jit, static_argnames=('cap', 'k_exp', 'use_ket', 'use_bra'))
def expand_bond_cbe(root_l, root_r, w_l, w_r, lk, lb, rk_next, rb_next, cap, k_exp, seed, use_ket, use_bra):
    q_root, c_base = split_right(root_l, cap=math.inf)
    aa, c = {}, {}
    for q in sorted({r for _, r in root_l}):
        row_keys = tuple(sorted(l for l, r in root_l if r == q))
        pieces = [q_root[l, q].reshape(-1, q_root[l, q].shape[-1]) for l in row_keys]
        q_l = jnp.concatenate(pieces, axis=0)
        r_mat = c_base[q]
        rows_q, b_cur = q_l.shape
        target = min(rows_q, cap + k_exp)
        k_add = max(0, target - b_cur)
        if k_add > 0:
            cand_cols = []
            if use_ket:
                cand_cols.extend(_leg_left_candidates(root_l, w_l, lk, root_r, w_r, rk_next, q, row_keys, 0))
            if use_bra:
                cand_cols.extend(_leg_left_candidates(root_l, w_l, lb, root_r, w_r, rb_next, q, row_keys, 1))
            cand = (jnp.concatenate(cand_cols, axis=1) if cand_cols
                    else jnp.zeros((rows_q, 0), dtype=jnp.complex128))
            key = jax.random.key(seed + 17 * q[0] + 3 * q[1])
            u_exp = tdvp.orthogonal_expand(q_l, cand, k_add, key)
            q_l = jnp.concatenate((q_l, u_exp), axis=1)
            r_mat = jnp.pad(r_mat, ((0, k_add), (0, 0)))
        off = 0
        for l, piece in zip(row_keys, pieces):
            nr = piece.shape[0]
            aa[l, q] = q_l[off:off + nr].reshape(root_l[l, q].shape[0], root_l[l, q].shape[1], q_l.shape[1])
            off += nr
        c[q] = r_mat
    return aa, c


@jax.jit
def _backbone_step_prep(bundle_site, heads_site, arm_transfer, transfer_back):
    a_dim = arm_transfer.shape[1]
    arm_t = jnp.zeros((arm_transfer.shape[0] + 1, a_dim), dtype=jnp.complex128)
    arm_t = arm_t.at[0, 0].set(1.0)
    if a_dim > 1:
        arm_t = arm_t.at[1:, 1:].set(arm_transfer[:, 1:])
    reading = {}
    for (q, r), b_core in bundle_site.items():
        if r not in transfer_back:
            continue
        tmp = jnp.einsum('kpu,pi->kiu', b_core, arm_t)
        reading[q, r] = jnp.einsum('kiu,ub->kib', tmp, transfer_back[r])
    weights = {}
    for q in sorted({k[0] for k in reading}):
        keys = sorted(k for k in reading if k[0] == q)
        packed = jnp.concatenate([reading[k].reshape(reading[k].shape[0], -1) for k in keys], axis=1)
        weights[q] = heads_site[q] @ packed
    return reading, weights


@jax.jit
def _backbone_carry(reading, root_site):
    nxt = {}
    for (q, r), read_block in reading.items():
        if (q, r) not in root_site:
            continue
        val = jnp.einsum('kib,aib->ka', read_block, root_site[q, r].conj())
        nxt[q] = nxt[q] + val if q in nxt else val
    return nxt


def apply_tdvp(roots, mpo, duration_fs, center, cap=16, *,
               k_exp=2, krylov_dim=6, back_bundle=None, arm_transfers=None):
    n = len(roots)
    if n == 1:
        return list(roots)
    n_k = max(r[0] for _, r in roots[-1])
    n_b = max(r[1] for _, r in roots[-1])
    use_ket, use_bra = n_k > 0, n_b > 0
    if not use_ket and not use_bra:
        return list(roots)

    use_bt = back_bundle is not None and arm_transfers is not None
    back_tensors, back_heads = back_bundle if use_bt else (None, None)
    q_end = (n_k, n_b)

    def _upd_left(s, el, r):
        lk, lb = el
        return (
            _update_left_env(lk, r, mpo[s], 0) if use_ket else lk,
            _update_left_env(lb, r, mpo[s], 1) if use_bra else lb,
        )

    def _upd_right(s, er, r):
        rk, rb = er
        return (
            _update_right_env(rk, r, mpo[s], 0) if use_ket else rk,
            _update_right_env(rb, r, mpo[s], 1) if use_bra else rb,
        )

    def _split_or_expand(s, rl, rr, el, er_next):
        if k_exp > 0:
            return expand_bond_cbe(
                rl, rr, mpo[s], mpo[s + 1], el[0], el[1], er_next[0], er_next[1],
                cap, k_exp, jnp.asarray(101 * s, dtype=jnp.int32), use_ket, use_bra,
            )
        return split_right(rl)

    def _prep_w(s, tb):
        if back_tensors[s] is None:
            return None, None
        return _backbone_step_prep(back_tensors[s], back_heads[s], arm_transfers[s], tb)

    return tdvp.sweep_1site(
        roots, duration_fs, center,
        n_substeps=1,
        empty_env=lambda: ({}, {}),
        shift_left_fn=lambda _, rl, rr: shift_left(rl, rr),
        update_left_env_fn=_upd_left,
        update_right_env_fn=_upd_right,
        evolve_site_fn=lambda s, r, el, er, dt: _evolve_site(r, el[0], el[1], mpo[s], er[0], er[1], dt, krylov_dim, use_ket, use_bra),
        split_or_expand_right_fn=_split_or_expand,
        evolve_bond_fn=lambda _, c, el, er, dt: _evolve_bond(c, el[0], el[1], er[0], er[1], dt, krylov_dim, use_ket, use_bra),
        absorb_left_fn=absorb_left,
        split_left_fn=lambda _, r, w: split_left(r, cap=cap, weights=w),
        absorb_right_fn=absorb_right,
        init_back_carry_fn=(lambda: {q_end: jnp.ones((1, 1), dtype=jnp.complex128)}) if use_bt else None,
        prep_weight_fn=_prep_w if use_bt else None,
        carry_back_fn=_backbone_carry if use_bt else None,
    )


# ---------------------------------------------------------------------------
# 3. Exact comb inner products, `vmap` batching, and observability bundles
# ---------------------------------------------------------------------------

@jax.jit
def _arm_overlap(bra_arm, ket_arm, metric_mats=None):
    if metric_mats is not None:
        ket_arm = jnp.einsum('mpq,mlqr->mlpr', metric_mats, ket_arm)
    ov = jnp.zeros((bra_arm.shape[1], ket_arm.shape[1]), dtype=jnp.complex128).at[0, 0].set(1.0)

    def step(carry, data):
        b_t, k_t = data
        return jnp.einsum('bdk,adk->ba', b_t.conj(), jnp.einsum('adr,kr->adk', k_t, carry)), None

    ov, _ = lax.scan(step, ov, (bra_arm, ket_arm), reverse=True)
    return ov


def comb_inner(bra_roots, bra_arms, ket_roots, ket_arms, pair_mats=None):
    n = len(ket_roots)
    env = {(0, 0): jnp.ones((1, 1), dtype=jnp.complex128)}
    for s in range(n):
        m_mats = None if (pair_mats is None or pair_mats[s] is None) else pair_mats[s]
        arm_ov = _arm_overlap(bra_arms[s], ket_arms[s], m_mats)
        nxt = {}
        for (l, r), k_core in ket_roots[s].items():
            if l not in env or (l, r) not in bra_roots[s]:
                continue
            b_core = bra_roots[s][l, r]
            t1 = jnp.einsum('ba,aic->bic', env[l], k_core)
            t2 = jnp.einsum('ji,bic->bjc', arm_ov, t1)
            val = jnp.einsum('bjd,bjc->dc', b_core.conj(), t2)
            nxt[r] = nxt[r] + val if r in nxt else val
        env = nxt
    if not env:
        return jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128)
    return sum(v[0, 0] for v in env.values())


def prepare_bra_batch(state_list, pair_mats=None):
    n = len(state_list[0][0])
    q_end = next(iter(state_list[0][0][-1]))[1]
    bd = [{(0, 0): 1}] + [{} for _ in range(n - 1)] + [{q_end: 1}]
    arm_b = [1] * n
    for roots, arms in state_list:
        for s in range(n):
            for (_, r), v in roots[s].items():
                bd[s + 1][r] = max(bd[s + 1].get(r, 1), v.shape[2])
            arm_b[s] = max(arm_b[s], arms[s].shape[1])

    roots_batch, arms_batch = [], []
    for s in range(n):
        keys = sorted({k for roots, _ in state_list for k in roots[s]})
        r_site = {}
        for l, r in keys:
            dl, dr = bd[s][l], bd[s + 1][r]
            arrs = []
            for roots, _ in state_list:
                if (l, r) in roots[s]:
                    v = roots[s][l, r]
                    arrs.append(jnp.pad(v, ((0, dl - v.shape[0]), (0, arm_b[s] - v.shape[1]), (0, dr - v.shape[2]))))
                else:
                    arrs.append(jnp.zeros((dl, arm_b[s], dr), dtype=jnp.complex128))
            r_site[l, r] = jnp.stack(arrs, axis=0)
        roots_batch.append(r_site)

        m_adj = None if (pair_mats is None or pair_mats[s] is None) else pair_mats[s].conj().swapaxes(-1, -2)
        a_list = []
        for _, arms in state_list:
            padded = bt.pad_chain(arms[s], arm_b[s])
            if m_adj is not None:
                padded = jnp.einsum('mpq,mlqr->mlpr', m_adj, padded)
            a_list.append(padded)
        arms_batch.append(jnp.stack(a_list, axis=1))
    return tuple(roots_batch), tuple(arms_batch)


@jax.jit
def _arm_overlap_batch_site(bra_site_arms, ket_arm):
    t_len, b_bra = bra_site_arms.shape[1], bra_site_arms.shape[2]
    b_ket = ket_arm.shape[1]
    ov = jnp.zeros((t_len, b_bra, b_ket), dtype=jnp.complex128).at[:, 0, 0].set(1.0)

    def step(carry, data):
        b_t, k_t = data
        return jnp.einsum('tbdk,tadk->tba', b_t.conj(), jnp.einsum('adr,tkr->tadk', k_t, carry)), None

    ov, _ = lax.scan(step, ov, (bra_site_arms, ket_arm), reverse=True)
    return ov


@jax.jit
def _backbone_batch_step(env, bra_root, ket_root, arm_ov):
    nxt = {}
    for (l, r), k_core in ket_root.items():
        if l not in env or (l, r) not in bra_root:
            continue
        b_core = bra_root[l, r]
        t1 = jnp.einsum('tba,aic->tbic', env[l], k_core)
        t2 = jnp.einsum('tji,tbic->tbjc', arm_ov, t1)
        val = jnp.einsum('tbjd,tbjc->tdc', b_core.conj(), t2)
        nxt[r] = nxt[r] + val if r in nxt else val
    return nxt


_V_OPS = dict(
    shift_r=jax.jit(jax.vmap(lambda a, b: shift_right(a, b))),
    shift_l=jax.jit(jax.vmap(lambda a, b: shift_left(a, b))),
    split_r=jax.jit(jax.vmap(lambda a: split_right(a))),
    abs_l=jax.jit(jax.vmap(absorb_left)),
    abs_r=jax.jit(jax.vmap(absorb_right)),
    bb_prep=jax.jit(jax.vmap(_backbone_step_prep, in_axes=(None, None, 0, 0))),
    bb_carry=jax.jit(jax.vmap(_backbone_carry, in_axes=(0, 0))),
    arm_ov_batch=jax.jit(jax.vmap(_arm_overlap_batch_site, in_axes=(None, 0))),
    bb_inner_step=jax.jit(jax.vmap(_backbone_batch_step, in_axes=(0, None, 0, 0))),
)


@lru_cache(maxsize=64)
def _v_upd_left(leg):
    return jax.jit(jax.vmap(lambda e, r, w: _update_left_env(e, r, w, leg), in_axes=(0, 0, None)))


@lru_cache(maxsize=64)
def _v_upd_right(leg):
    return jax.jit(jax.vmap(lambda e, r, w: _update_right_env(e, r, w, leg), in_axes=(0, 0, None)))


@lru_cache(maxsize=64)
def _v_evolve_site(krylov_dim, use_ket, use_bra):
    return jax.jit(jax.vmap(
        lambda r, lk, lb, w, rk, rb, dt: _evolve_site(r, lk, lb, w, rk, rb, dt, krylov_dim, use_ket, use_bra),
        in_axes=(0, 0, 0, None, 0, 0, None),
    ))


@lru_cache(maxsize=64)
def _v_evolve_bond(krylov_dim, use_ket, use_bra):
    return jax.jit(jax.vmap(
        lambda b, lk, lb, rk, rb, dt: _evolve_bond(b, lk, lb, rk, rb, dt, krylov_dim, use_ket, use_bra),
        in_axes=(0, 0, 0, 0, 0, None),
    ))


@lru_cache(maxsize=64)
def _v_expand_cbe(cap, k_exp, use_ket, use_bra):
    return jax.jit(jax.vmap(
        lambda rl, rr, wl, wr, lk, lb, rk, rb, sd: expand_bond_cbe(
            rl, rr, wl, wr, lk, lb, rk, rb, cap, k_exp, sd, use_ket, use_bra,
        ),
        in_axes=(0, 0, None, None, 0, 0, 0, 0, None),
    ))


@lru_cache(maxsize=64)
def _v_split_left(cap, weighted):
    if weighted:
        return jax.jit(jax.vmap(lambda b, w: split_left(b, cap=cap, weights=w), in_axes=(0, 0)))
    return jax.jit(jax.vmap(lambda b: split_left(b, cap=cap), in_axes=0))


@lru_cache(maxsize=64)
def _v_arm_ops(charges, cap, weighted):
    en = jax.jit(jax.vmap(lambda r: enter_arm(r, charges), in_axes=0))
    lv = jax.jit(jax.vmap(lambda r, f, c: leave_arm(r, f, c, charges), in_axes=(0, 0, 0)))
    if weighted:
        ad = jax.jit(jax.vmap(
            lambda c, a, g, b, h: arm_ops.advance_gaussian_arm_complex(c, a, g, charges, cap, bundle=b, heads=h),
            in_axes=(0, 0, None, None, None),
        ))
    else:
        ad = jax.jit(jax.vmap(
            lambda c, a, g: arm_ops.advance_gaussian_arm_complex(c, a, g, charges, cap),
            in_axes=(0, 0, None),
        ))
    return en, ad, lv


def update_arm_batch(root, arm, gates, cap=16, bundle=None, heads=None):
    charges = tuple(sorted({_local_charge(l, r) for l, r in root}))
    en, ad, lv = _v_arm_ops(charges, cap, bundle is not None)
    factors, centers = en(root)
    centers, updated, transfer = (ad(centers, arm, gates, bundle, heads)
                                  if bundle is not None else ad(centers, arm, gates))
    return lv(root, factors, centers), updated, transfer


def apply_tdvp_batch(roots, mpo, duration_fs, center, cap=16, *,
                     k_exp=2, krylov_dim=6, back_bundle=None, arm_transfers=None):
    n = len(roots)
    roots = list(roots)
    if n == 1:
        return roots
    n_k = max(r[0] for _, r in roots[-1])
    n_b = max(r[1] for _, r in roots[-1])
    use_ket, use_bra = n_k > 0, n_b > 0
    if not use_ket and not use_bra:
        return roots
    batch_n = next(iter(roots[0].values())).shape[0]
    ops = _V_OPS
    upd_lk, upd_lb = _v_upd_left(0), _v_upd_left(1)
    upd_rk, upd_rb = _v_upd_right(0), _v_upd_right(1)
    ev_s = _v_evolve_site(krylov_dim, use_ket, use_bra)
    ev_b = _v_evolve_bond(krylov_dim, use_ket, use_bra)
    cbe_fn = _v_expand_cbe(cap, k_exp, use_ket, use_bra) if k_exp > 0 else None

    while center > 0:
        roots[center - 1], roots[center] = ops['shift_l'](roots[center - 1], roots[center])
        center -= 1

    rk, rb = [{}] * (n + 1), [{}] * (n + 1)
    for s in range(n - 1, 0, -1):
        if use_ket:
            rk[s] = upd_rk(rk[s + 1], roots[s], mpo[s])
        if use_bra:
            rb[s] = upd_rb(rb[s + 1], roots[s], mpo[s])

    half_dt = jnp.asarray(0.5 * duration_fs, dtype=jnp.float64)
    lk, lb = [{}] * (n + 1), [{}] * (n + 1)
    use_bt = back_bundle is not None and arm_transfers is not None
    back_tensors, back_heads = back_bundle if use_bt else (None, None)

    for s in range(n):
        roots[s] = ev_s(roots[s], lk[s], lb[s], mpo[s], rk[s + 1], rb[s + 1], half_dt)
        if s < n - 1:
            if k_exp > 0:
                roots[s], bond = cbe_fn(
                    roots[s], roots[s + 1], mpo[s], mpo[s + 1],
                    lk[s], lb[s], rk[s + 2], rb[s + 2], jnp.asarray(101 * s, dtype=jnp.int32),
                )
            else:
                roots[s], bond = ops['split_r'](roots[s])
            if use_ket:
                lk[s + 1] = upd_lk(lk[s], roots[s], mpo[s])
            if use_bra:
                lb[s + 1] = upd_lb(lb[s], roots[s], mpo[s])
            bond = ev_b(bond, lk[s + 1], lb[s + 1], rk[s + 1], rb[s + 1], -half_dt)
            roots[s + 1] = ops['abs_l'](bond, roots[s + 1])

    q_end = (n_k, n_b)
    transfer_back = {q_end: jnp.ones((batch_n, 1, 1), dtype=jnp.complex128)} if use_bt else None
    sp_l_w, sp_l_p = _v_split_left(cap, True), _v_split_left(cap, False)
    for s in range(n - 1, -1, -1):
        roots[s] = ev_s(roots[s], lk[s], lb[s], mpo[s], rk[s + 1], rb[s + 1], half_dt)
        if s > 0:
            if use_bt and back_tensors[s] is not None:
                reading, weights = ops['bb_prep'](back_tensors[s], back_heads[s], arm_transfers[s], transfer_back)
                bond, roots[s] = sp_l_w(roots[s], weights)
                transfer_back = ops['bb_carry'](reading, roots[s])
            else:
                bond, roots[s] = sp_l_p(roots[s])
            if use_ket:
                rk[s] = upd_rk(rk[s + 1], roots[s], mpo[s])
            if use_bra:
                rb[s] = upd_rb(rb[s + 1], roots[s], mpo[s])
            bond = ev_b(bond, lk[s], lb[s], rk[s], rb[s], -half_dt)
            roots[s - 1] = ops['abs_r'](roots[s - 1], bond)
    return roots


def batch_comb_inner_many(bra_batch, ket_roots_b, ket_arms_b):
    roots_batch, arms_batch = bra_batch
    t_len = arms_batch[0].shape[1]
    batch_n = ket_arms_b[0].shape[0]
    env = {(0, 0): jnp.ones((batch_n, t_len, 1, 1), dtype=jnp.complex128)}
    ops = _V_OPS
    for s in range(len(ket_roots_b)):
        arm_ov = ops['arm_ov_batch'](arms_batch[s], ket_arms_b[s])
        env = ops['bb_inner_step'](env, roots_batch[s], ket_roots_b[s], arm_ov)
    if not env:
        return jnp.zeros((batch_n, t_len), dtype=jnp.complex128)
    return sum(v[:, :, 0, 0] for v in env.values())


def batch_comb_inner(bra_batch, ket_roots, ket_arms):
    roots_batch, arms_batch = bra_batch
    t_len = arms_batch[0].shape[1]
    env = {(0, 0): jnp.ones((t_len, 1, 1), dtype=jnp.complex128)}
    for s in range(len(ket_roots)):
        arm_ov = _arm_overlap_batch_site(arms_batch[s], ket_arms[s])
        env = _backbone_batch_step(env, roots_batch[s], ket_roots[s], arm_ov)
    if not env:
        return jnp.zeros((t_len,), dtype=jnp.complex128)
    return sum(v[:, 0, 0] for v in env.values())


def stack_states(state_list, arm_rank=None):
    n = len(state_list[0][0])
    canon = [(canonicalize(ensure_sectors(r)), a) for r, a in state_list]
    q_end = next(iter(canon[0][0][-1]))[1]
    bd = [{(0, 0): 1}] + [{} for _ in range(n - 1)] + [{q_end: 1}]
    arm_b = [1 if arm_rank is None else arm_rank] * n
    for roots, arms in canon:
        for s in range(n):
            for (_, r), v in roots[s].items():
                bd[s + 1][r] = max(bd[s + 1].get(r, 1), v.shape[2])
            arm_b[s] = max(arm_b[s], arms[s].shape[1])
    roots_b, arms_b = [], []
    for s in range(n):
        keys = sorted({k for roots, _ in canon for k in roots[s]})
        r_site = {}
        for l, r in keys:
            dl, dr = bd[s][l], bd[s + 1][r]
            arrs = []
            for roots, _ in canon:
                if (l, r) in roots[s]:
                    v = roots[s][l, r]
                    arrs.append(jnp.pad(v, ((0, dl - v.shape[0]), (0, arm_b[s] - v.shape[1]), (0, dr - v.shape[2]))))
                else:
                    arrs.append(jnp.zeros((dl, arm_b[s], dr), dtype=jnp.complex128))
            r_site[l, r] = jnp.stack(arrs, axis=0)
        roots_b.append(r_site)
        arms_b.append(jnp.stack([bt.pad_chain(arms[s], arm_b[s]) for _, arms in canon], axis=0))
    return roots_b, tuple(arms_b)


@partial(jax.jit, static_argnames=('pad_bond',))
def _root_grams(roots, pad_bond):
    frame = [{k: v[:, 0, :] for k, v in root.items()} for root in roots]
    n = len(roots)
    left_env = [{(0, 0): jnp.ones((1, 1), dtype=jnp.complex128)}]
    for s in range(n - 1):
        nxt = {}
        for (l, r), f in frame[s].items():
            if l not in left_env[-1]:
                continue
            val = jnp.einsum('ab,ad->bd', f.conj(), jnp.einsum('ac,cd->ad', left_env[-1][l], f))
            nxt[r] = nxt[r] + val if r in nxt else val
        left_env.append(nxt)
    right_env = [None] * n
    q_end = next(iter(roots[-1]))[1]
    right_env[-1] = {q_end: jnp.ones((1, 1), dtype=jnp.complex128)}
    for s in range(n - 1, 0, -1):
        nxt = {}
        for (l, r), f in frame[s].items():
            if r not in right_env[s]:
                continue
            val = jnp.einsum('ad,cd->ac', jnp.einsum('ab,bd->ad', f, right_env[s][r]), f.conj())
            nxt[l] = nxt[l] + val if l in nxt else val
        right_env[s - 1] = nxt
    grams, active_vacs = [], []
    for s in range(n):
        b = next(iter(roots[s].values())).shape[1]
        g = jnp.zeros((b, b), dtype=jnp.complex128)
        vac = jnp.asarray(0.0, dtype=jnp.float64)
        for (l, r), core in roots[s].items():
            if l not in left_env[s] or r not in right_env[s]:
                continue
            tmp = jnp.einsum('ajb,bd->ajd', jnp.einsum('ac,cjb->ajb', left_env[s][l], core), right_env[s][r])
            contrib = jnp.einsum('aid,ajd->ij', core.conj(), tmp)
            g = g + contrib
            vac = vac + contrib[0, 0].real
        extra = pad_bond - b
        grams.append(jnp.pad(g, ((0, extra), (0, extra))))
        active_vacs.append(vac)
    return tuple(grams), tuple(active_vacs)


def _pad_and_project_root_complex(root, arm_overlap, left_dims, right_dims):
    out = {}
    cap_arm = arm_overlap.shape[1]
    for l, dl in left_dims.items():
        for r, dr in right_dims.items():
            if r[0] - l[0] not in (0, 1) or r[1] - l[1] not in (0, 1):
                continue
            if (l, r) in root:
                val = root[l, r]
                b_arm = val.shape[1]
                vac = val[:, :1, :]
                if b_arm > 1:
                    mem = jnp.einsum('aib,ik->akb', val[:, 1:, :], arm_overlap[1:b_arm, :])
                else:
                    mem = jnp.zeros((val.shape[0], cap_arm, val.shape[2]), dtype=jnp.complex128)
                proj = jnp.concatenate((vac, mem), axis=1)
                out[l, r] = jnp.pad(proj, ((0, dl - proj.shape[0]), (0, 0), (0, dr - proj.shape[2])))
            else:
                out[l, r] = jnp.zeros((dl, 1 + cap_arm, dr), dtype=jnp.complex128)
    return out


@jax.jit
def _backbone_left_gram_step_complex(left_grams, site_blocks):
    nxt = {}
    for (l, r), core in site_blocks.items():
        if l not in left_grams:
            continue
        tmp = jnp.einsum('tab,tbpc->tapc', left_grams[l], core)
        val = jnp.einsum('tapd,tapc->tdc', core.conj(), tmp)
        nxt[r] = nxt[r] + val if r in nxt else val
    return nxt


@partial(jax.jit, static_argnames=('cap',))
def _compress_backbone_site_complex(site_blocks, left_grams, right_overlap, site, cap, seed):
    tensors, heads, next_overlap = {}, {}, {}
    for q in sorted({k[0] for k in site_blocks}):
        if q not in left_grams:
            continue
        sub_keys = sorted(k for k in site_blocks if k[0] == q and k[1] in right_overlap)
        if not sub_keys:
            continue
        pieces, sub_shapes = [], {}
        for k in sub_keys:
            contracted = jnp.einsum('tlpu,tuk->tlpk', site_blocks[k], right_overlap[k[1]])
            sub_shapes[k] = (contracted.shape[2], contracted.shape[3])
            pieces.append(contracted.reshape(contracted.shape[0], contracted.shape[1], -1))
        tails = jnp.concatenate(pieces, axis=2)
        rank = min(cap, tails.shape[2])
        basis, heads[q], ov = bt.sketch_basis(
            tails, left_grams[q], cap, key=jax.random.key(seed + 41 * site + 7 * q[0] + q[1]),
        )
        off = 0
        for k, piece in zip(sub_keys, pieces):
            nc = piece.shape[2]
            tensors[k] = basis[:, off:off + nc].reshape(rank, *sub_shapes[k])
            off += nc
        next_overlap[q] = ov
    return tensors, heads, next_overlap


def _compress_backbone_complex(proj_roots, cap, seed=0):
    n = len(proj_roots)
    terms = next(iter(proj_roots[0].values())).shape[0]
    q_end = next(iter(proj_roots[-1]))[1]
    left_grams = [{(0, 0): jnp.ones((terms, 1, 1), dtype=jnp.complex128)}]
    for s in range(n - 1):
        left_grams.append(_backbone_left_gram_step_complex(left_grams[-1], proj_roots[s]))
    back_tensors, back_heads = [None] * n, [None] * n
    overlap = {q_end: jnp.ones((terms, 1, 1), dtype=jnp.complex128)}
    for s in range(n - 1, 0, -1):
        back_tensors[s], back_heads[s], overlap = _compress_backbone_site_complex(
            proj_roots[s], left_grams[s], overlap, s, cap, seed,
        )
    return tuple(back_tensors), tuple(back_heads)


def build_observability_from_states(
    state_list, mode_counts, *, observability='full', bundle_rank=16, backbone_bt=True,
    backbone_bundle_rank=16, leg_metrics=None, adjoint_guide=False, seed=0,
):
    if observability != 'full' or not state_list:
        return dict(bundles=None, back_bundle=None, bundle_rank=None)
    n_sites = len(mode_counts)
    pad_b = max(max(v.shape[1] for v in r_s.values()) for roots, _ in state_list for r_s in roots)
    with_backbone = backbone_bt and n_sites > 1
    terms = [([], []) for _ in range(n_sites)]
    root_terms = [[] for _ in range(n_sites)] if with_backbone else None

    for roots, arms in state_list:
        grams, _ = _root_grams(roots, pad_b)
        for s in range(n_sites):
            terms[s][0].append(bt.pad_chain(arms[s], pad_b))
            terms[s][1].append(grams[s])
            if with_backbone:
                root_terms[s].append(roots[s])

    bundles, back_bundle, bond_dims = [], None, None
    if with_backbone:
        q_end = next(iter(state_list[0][0][-1]))[1]
        bond_dims = [{(0, 0): 1}] + [{} for _ in range(n_sites - 1)] + [{q_end: 1}]
        for s in range(n_sites - 1):
            for r_t in root_terms[s]:
                for (_, r), v in r_t.items():
                    bond_dims[s + 1][r] = max(bond_dims[s + 1].get(r, 0), v.shape[2])
    proj_roots = [] if with_backbone else None
    for s in range(n_sites):
        lm = None if leg_metrics is None else leg_metrics[s]
        scale = 1.0 if lm is None else float(lm.trace_norm)
        tensors, factors, arm_overlap = bt.compress_chain(
            jnp.stack(terms[s][0], axis=1), jnp.stack(terms[s][1]), bundle_rank,
            seed=seed + 13 * s, scale=scale, metric=lm, adjoint_guide=adjoint_guide,
        )
        tensors = tensors.at[-1, :, :, 1:].set(0.0)
        bundles.append((tensors, factors))
        if with_backbone:
            projected = [
                _pad_and_project_root_complex(r_t, arm_overlap[t], bond_dims[s], bond_dims[s + 1])
                for t, r_t in enumerate(root_terms[s])
            ]
            proj_roots.append({k: jnp.stack([item[k] for item in projected], axis=0) for k in projected[0]})
    if with_backbone:
        back_bundle = _compress_backbone_complex(proj_roots, backbone_bundle_rank, seed=seed)
    return dict(bundles=bundles, back_bundle=back_bundle, bundle_rank=bundle_rank)


def prepare_propagator(hamiltonian, bath, step_fs, degree=6, basis='bargmann'):
    gate_fn, _ = bath_mod.gate_fn_for(basis)
    n_sites = hamiltonian.shape[0]
    raw_baths, shared = bath_mod.normalize_bath(bath, n_sites)
    site_params = [bath_mod.bath_parameters(raw) for raw in raw_baths]
    mode_counts = [site_params[0].shape[0]] * n_sites if shared else [p.shape[0] for p in site_params]
    dim = bath_mod.local_dim(basis, degree)
    site_dims = tuple(tuple(dim for _ in range(m)) for m in mode_counts)
    mpo = build_mpo(hamiltonian)
    step_arr = jnp.asarray(step_fs, dtype=jnp.float64)
    leg_metrics = bath_mod.metric(basis, site_params, shared, degree, n_sites=n_sites)
    m0 = leg_metrics[0]
    if shared:
        gf0 = gate_fn(site_params[0], step_arr, degree, adjoint=False)
        gb0 = bt.dual_map(gf0, m0) if not m0.is_ortho else gate_fn(site_params[0], step_arr, degree, adjoint=True)
        gf, gb = [gf0] * n_sites, [gb0] * n_sites
    else:
        gf = [gate_fn(p, step_arr, degree, adjoint=False) for p in site_params]
        gb = [
            bt.dual_map(gf[s], leg_metrics[s]) if not leg_metrics[s].is_ortho
            else gate_fn(site_params[s], step_arr, degree, adjoint=True)
            for s in range(n_sites)
        ]
    pair_mats = None if all(lm.is_ortho for lm in leg_metrics) else [lm.to_ortho for lm in leg_metrics]
    return dict(
        mpo=mpo, gates_fwd=gf, gates_bwd=gb, mode_counts=mode_counts,
        site_dims=site_dims, site_params=site_params, shared=shared,
        basis=basis, degree=degree, leg_metrics=leg_metrics,
        trace_vec=m0.trace_vec, pair_mats=pair_mats,
    )


def evolve_state(roots0, arms0, hamiltonian, bath, n_steps, step_fs, *,
                 degree=6, arm_rank=16, back_rank=16, k_exp=2, krylov_dim=6,
                 adjoint=False, fut=None, save_steps=None, prebuilt=None, basis='bargmann'):
    n_sites = hamiltonian.shape[0]
    if prebuilt is None:
        prebuilt = prepare_propagator(hamiltonian, bath, step_fs, degree=degree, basis=basis)
    mpo = prebuilt['mpo']
    gates = tuple(prebuilt['gates_bwd'] if adjoint else prebuilt['gates_fwd'])
    t_vec = None if (adjoint or prebuilt.get('basis', 'bargmann') != 'wh') else prebuilt['trace_vec']
    arm_exact = 'e0' if t_vec is None else t_vec
    bundles = None if fut is None else fut['bundles']
    back_bundle = None if fut is None else fut['back_bundle']

    arms = list(arms0)
    roots = canonicalize(ensure_sectors(roots0))
    for s in range(n_sites):
        if arms[s].shape[1] < arm_rank:
            arms[s] = bt.pad_chain(arms[s], arm_rank)
            roots[s] = {k: jnp.pad(v, ((0, 0), (0, arm_rank - v.shape[1]), (0, 0))) for k, v in roots[s].items()}
    dt_e = -step_fs if adjoint else step_fs
    arm_transfers = (
        [jnp.zeros((fut['bundle_rank'], next(iter(roots[s].values())).shape[1]), dtype=jnp.complex128)
         for s in range(n_sites)]
        if back_bundle is not None else None
    )
    save_set = None if save_steps is None else set(int(i) for i in save_steps)
    saved = {}
    if save_set is not None and 0 in save_set:
        saved[0] = (roots, tuple(arms))

    pending_half, center = False, 0
    for step in range(1, n_steps + 1):
        dt_u = dt_e if pending_half else 0.5 * dt_e
        use_bb = back_bundle is not None and pending_half
        roots = apply_tdvp(
            roots, mpo, dt_u, center, back_rank, k_exp=k_exp, krylov_dim=krylov_dim,
            back_bundle=(back_bundle if use_bb else None),
            arm_transfers=(arm_transfers if use_bb else None),
        )
        for s in range(n_sites):
            if s:
                roots[s - 1], roots[s] = shift_right(roots[s - 1], roots[s])
            if bundles is not None:
                roots[s], arms[s], tr = update_arm(
                    roots[s], arms[s], gates[s], arm_rank,
                    bundle=bundles[s][0], heads=bundles[s][1], exact=arm_exact,
                )
                if arm_transfers is not None:
                    arm_transfers[s] = tr
            else:
                roots[s], arms[s], _ = update_arm(roots[s], arms[s], gates[s], arm_rank, exact=arm_exact)
        center = n_sites - 1
        need_close = (step == n_steps) or (save_set is not None and step in save_set)
        if need_close:
            roots = apply_tdvp(
                roots, mpo, 0.5 * dt_e, center, back_rank, k_exp=k_exp, krylov_dim=krylov_dim,
                back_bundle=back_bundle, arm_transfers=arm_transfers,
            )
            center, pending_half = 0, False
            if save_set is not None and step in save_set:
                saved[step] = (roots, tuple(arms))
        else:
            pending_half = True
    return saved if save_set is not None else (roots, tuple(arms))


def evolve_states_batch(roots_b, arms_b, hamiltonian, bath, n_steps, step_fs, *,
                        degree=6, arm_rank=16, back_rank=16, k_exp=2, krylov_dim=6,
                        adjoint=False, fut=None, save_steps=None, prebuilt=None, basis='bargmann'):
    n_sites = hamiltonian.shape[0]
    if prebuilt is None:
        prebuilt = prepare_propagator(hamiltonian, bath, step_fs, degree=degree, basis=basis)
    mpo = prebuilt['mpo']
    gates = tuple(prebuilt['gates_bwd'] if adjoint else prebuilt['gates_fwd'])
    bundles = None if fut is None else fut['bundles']
    back_bundle = None if fut is None else fut['back_bundle']

    arms, roots = list(arms_b), list(roots_b)
    batch_n = arms[0].shape[0]
    dt_e = -step_fs if adjoint else step_fs
    arm_transfers = (
        [jnp.zeros((batch_n, fut['bundle_rank'], next(iter(roots[s].values())).shape[2]), dtype=jnp.complex128)
         for s in range(n_sites)]
        if back_bundle is not None else None
    )
    save_set = None if save_steps is None else set(int(i) for i in save_steps)
    saved = {}
    if save_set is not None and 0 in save_set:
        saved[0] = (roots, tuple(arms))

    pending_half, center = False, 0
    shift_r_b = _V_OPS['shift_r']
    for step in range(1, n_steps + 1):
        dt_u = dt_e if pending_half else 0.5 * dt_e
        use_bb = back_bundle is not None and pending_half
        roots = apply_tdvp_batch(
            roots, mpo, dt_u, center, back_rank, k_exp=k_exp, krylov_dim=krylov_dim,
            back_bundle=(back_bundle if use_bb else None),
            arm_transfers=(arm_transfers if use_bb else None),
        )
        for s in range(n_sites):
            if s:
                roots[s - 1], roots[s] = shift_r_b(roots[s - 1], roots[s])
            if bundles is not None:
                roots[s], arms[s], tr = update_arm_batch(roots[s], arms[s], gates[s], arm_rank, *bundles[s])
                if arm_transfers is not None:
                    arm_transfers[s] = tr
            else:
                roots[s], arms[s], _ = update_arm_batch(roots[s], arms[s], gates[s], arm_rank)
        center = n_sites - 1
        need_close = (step == n_steps) or (save_set is not None and step in save_set)
        if need_close:
            roots = apply_tdvp_batch(
                roots, mpo, 0.5 * dt_e, center, back_rank, k_exp=k_exp, krylov_dim=krylov_dim,
                back_bundle=back_bundle, arm_transfers=arm_transfers,
            )
            center, pending_half = 0, False
            if save_set is not None and step in save_set:
                saved[step] = (roots, tuple(arms))
        else:
            pending_half = True
    return saved if save_set is not None else (roots, tuple(arms))


# ---------------------------------------------------------------------------
# 4. Linear absorption & 3rd-order 2DES spectroscopy
# ---------------------------------------------------------------------------

def _shift_hamiltonian(h, frame_freq=None):
    h = np.asarray(h, dtype=np.float64)
    if frame_freq is None:
        frame_freq = float(np.trace(h) / h.shape[0])
    return h - frame_freq * np.eye(h.shape[0]), float(frame_freq)


def _sample_from(steps, count):
    if len(steps) <= count:
        return list(steps)
    idx = sorted(set(int(i) for i in np.linspace(0, len(steps) - 1, count)))
    return [steps[i] for i in idx]


def linear_absorption(hamiltonian, bath, dipole, n_steps, step_fs, *,
                      degree=6, arm_rank=16, back_rank=16, k_exp=2, krylov_dim=6,
                      frame_freq=None, observability='full', bundle_rank=16,
                      q_samples=24, basis='bargmann'):
    h_rot, w_ref = _shift_hamiltonian(hamiltonian, frame_freq)
    n_sites = h_rot.shape[0]
    prep = prepare_propagator(h_rot, bath, step_fs, degree=degree, basis=basis)

    mu = np.asarray(dipole, dtype=np.complex128)
    vac_r = vacuum_network(n_sites)
    init_r = kick_ket(vac_r, mu, create=True)
    init_a = initial_arms(prep['site_dims'])
    init_a_bwd = initial_arms(prep['site_dims'], init_vec=prep['leg_metrics'][0].dual_init_vec)

    fut = None
    if observability == 'full' and n_steps > 0:
        bwd_steps = _sample_from(list(range(1, n_steps + 1)), q_samples)
        bwd_saved = evolve_state(
            init_r, init_a_bwd, h_rot, bath, max(bwd_steps), step_fs,
            degree=degree, arm_rank=min(arm_rank, 8), back_rank=min(back_rank, 8),
            k_exp=k_exp, krylov_dim=krylov_dim, adjoint=True, save_steps=bwd_steps,
            prebuilt=prep, basis=basis,
        )
        fut = build_observability_from_states(
            [bwd_saved[k] for k in bwd_steps], prep['mode_counts'],
            observability=observability, bundle_rank=bundle_rank, leg_metrics=prep['leg_metrics'],
        )

    fwd_steps = list(range(n_steps + 1))
    saved = evolve_state(
        init_r, init_a, h_rot, bath, n_steps, step_fs,
        degree=degree, arm_rank=arm_rank, back_rank=back_rank,
        k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False, fut=fut,
        save_steps=fwd_steps, prebuilt=prep, basis=basis,
    )
    corr = np.array([
        complex(comb_inner(init_r, init_a_bwd, *saved[k], pair_mats=prep['pair_mats']))
        for k in fwd_steps
    ], dtype=np.complex128)
    return np.arange(n_steps + 1, dtype=np.float64) * step_fs, corr, w_ref


def isotropic_linear(hamiltonian, bath, dipole_vectors, n_steps, step_fs, **kwargs):
    vecs = np.asarray(dipole_vectors, dtype=np.float64)
    assert vecs.ndim == 2 and vecs.shape[1] == 3
    corr_avg = None
    for axis in range(3):
        times, corr, w_ref = linear_absorption(hamiltonian, bath, vecs[:, axis], n_steps, step_fs, **kwargs)
        corr_avg = corr / 3.0 if corr_avg is None else corr_avg + corr / 3.0
    return times, corr_avg, w_ref


def response_2des(hamiltonian, bath, dipoles, n1, n2, n3, step_fs, *,
                  degree=6, arm_rank=16, back_rank=16, bundle_rank=16,
                  k_exp=2, krylov_dim=6, observability='full', backbone_bt=True,
                  dual_iters=1, frame_freq=None, t2_save=None,
                  pathways=('R1', 'R2', 'R3', 'R4', 'R5', 'R6'),
                  q_samples=24, sample_stride=1, t1_batch_size=16, basis='bargmann'):
    if observability not in ('none', 'trace', 'full'):
        raise ValueError(f"observability must be 'none', 'trace', or 'full', got {observability!r}.")
    h_rot, w_ref = _shift_hamiltonian(hamiltonian, frame_freq)
    n_sites = h_rot.shape[0]
    if isinstance(dipoles, (tuple, list)) and len(dipoles) == 4 and np.ndim(dipoles[0]) == 1:
        mu1, mu2, mu3, mu4 = [np.asarray(m, dtype=np.complex128) for m in dipoles]
    else:
        m = np.asarray(dipoles, dtype=np.complex128)
        mu1 = mu2 = mu3 = mu4 = m

    stride = max(1, int(sample_stride))
    prep = prepare_propagator(h_rot, bath, step_fs, degree=degree, basis=basis)
    leg_metrics = prep['leg_metrics']
    t1_steps = list(range(0, n1 + 1, stride))
    bwd_steps = list(range(0, n3 + 1, stride))
    t2_steps = list(range(n2 + 1)) if t2_save is None else sorted(set(int(i) for i in t2_save))
    t2_max = max(t2_steps)
    p_set = set(pathways)
    need_eg = bool(p_set & {'R1', 'R2', 'R4', 'R5'})
    need_fe = bool(p_set & {'R3', 'R6'})
    need_gsb = bool(p_set & {'R2', 'R5'})
    need_reph_se = bool(p_set & {'R1', 'R3'})
    need_nr_se = bool(p_set & {'R4', 'R6'})

    vac_r = vacuum_network(n_sites)
    vac_a = initial_arms(prep['site_dims'])
    vac_a_bwd = initial_arms(prep['site_dims'], init_vec=leg_metrics[0].dual_init_vec)

    def _transform_arms(arms, mats):
        if mats is None:
            return arms
        return tuple(jnp.einsum('mpq,mlqr->mlpr', mats[s], arms[s]) for s in range(n_sites))

    def _build_q(b_eg, b_fe):
        f_t1 = f_t2 = None
        if observability != 'full':
            return f_t1, f_t2
        nz_bwd = [k for k in bwd_steps if k > 0]
        if b_eg is not None and nz_bwd:
            q_idx1 = _sample_from(nz_bwd, q_samples)
            f_t1 = build_observability_from_states(
                [b_eg[k] for k in q_idx1], prep['mode_counts'], observability='full',
                bundle_rank=bundle_rank, backbone_bt=backbone_bt,
                backbone_bundle_rank=bundle_rank, leg_metrics=leg_metrics,
            )
        if need_reph_se or need_nr_se:
            q_idx2 = _sample_from(bwd_steps, q_samples)
            q_states_2 = []
            for k in q_idx2:
                if b_eg is not None and (p_set & {'R1', 'R4'}):
                    q_states_2.append((kick_bra(b_eg[k][0], mu3, create=True), b_eg[k][1]))
                if b_fe is not None and (p_set & {'R3', 'R6'}):
                    q_states_2.append((kick_ket(b_fe[k][0], mu3, create=False), b_fe[k][1]))
            if need_reph_se and need_nr_se:
                q_states_2 = q_states_2 + [adjoint_state(*q) for q in q_states_2]
            f_t2 = build_observability_from_states(
                q_states_2, prep['mode_counts'], observability='full',
                bundle_rank=bundle_rank, backbone_bt=backbone_bt,
                backbone_bundle_rank=bundle_rank, leg_metrics=leg_metrics,
            )
        return f_t1, f_t2

    def _run_backward(f_bwd_eg, f_bwd_fe):
        b_eg = b_fe = None
        if need_eg:
            o_eg0 = kick_ket(vac_r, mu4, create=True)
            b_eg = evolve_state(
                o_eg0, vac_a_bwd, h_rot, bath, bwd_steps[-1], step_fs,
                degree=degree, arm_rank=arm_rank, back_rank=back_rank,
                k_exp=k_exp, krylov_dim=krylov_dim, adjoint=True,
                fut=f_bwd_eg, save_steps=bwd_steps, prebuilt=prep, basis=basis,
            )
        if need_fe:
            o_fe0 = kick_ket(identity_network(n_sites, 1), mu4, create=True)
            b_fe = evolve_state(
                o_fe0, vac_a_bwd, h_rot, bath, bwd_steps[-1], step_fs,
                degree=degree, arm_rank=arm_rank, back_rank=back_rank,
                k_exp=k_exp, krylov_dim=krylov_dim, adjoint=True,
                fut=f_bwd_fe, save_steps=bwd_steps, prebuilt=prep, basis=basis,
            )
        return b_eg, b_fe

    n_iters = int(dual_iters)
    if n_iters < 0:
        raise ValueError(f'dual_iters must be >= 0, got {dual_iters!r}.')
    fut_t1 = fut_t2 = None
    bwd_eg = bwd_fe = None
    if observability != 'full' or n_iters == 0:
        bwd_eg, bwd_fe = _run_backward(None, None)
        fut_t1, fut_t2 = _build_q(bwd_eg, bwd_fe)
    else:
        pil_arm, pil_back = min(arm_rank, 6), min(back_rank, 6)
        pil_t1_idx = _sample_from(t1_steps, min(12, len(t1_steps)))
        pil_t2_idx = _sample_from(list(range(t2_max + 1)), min(12, t2_max + 1))
        for _ in range(n_iters):
            p_eg_states, p_fe_states = [], []
            if need_eg and pil_t1_idx:
                a_pil0 = kick_ket(vac_r, mu1, create=True)
                a_pil = evolve_state(
                    a_pil0, vac_a, h_rot, bath, pil_t1_idx[-1], step_fs,
                    degree=degree, arm_rank=pil_arm, back_rank=pil_back,
                    k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False,
                    fut=fut_t1, save_steps=pil_t1_idx, prebuilt=prep, basis=basis,
                )
                p_eg_states.extend(a_pil[k] for k in pil_t1_idx)
            if (need_fe or (need_eg and (need_reph_se or need_nr_se))) and pil_t2_idx:
                y_pil0 = kick_ket(kick_bra(vac_r, mu1, create=True), mu2, create=True)
                y_pil = evolve_state(
                    y_pil0, vac_a, h_rot, bath, pil_t2_idx[-1], step_fs,
                    degree=degree, arm_rank=pil_arm, back_rank=pil_back,
                    k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False,
                    fut=fut_t2, save_steps=pil_t2_idx, prebuilt=prep, basis=basis,
                )
                for k in pil_t2_idx:
                    r_p, a_p = y_pil[k]
                    if need_eg and (p_set & {'R1', 'R4'}):
                        p_eg_states.append((kick_bra(r_p, mu3, create=False), a_p))
                    if need_fe:
                        p_fe_states.append((kick_ket(r_p, mu3, create=True), a_p))
            fut_bwd_eg = (build_observability_from_states(
                p_eg_states, prep['mode_counts'], observability='full',
                bundle_rank=bundle_rank, backbone_bt=backbone_bt,
                backbone_bundle_rank=bundle_rank, leg_metrics=leg_metrics, adjoint_guide=True,
            ) if (need_eg and p_eg_states) else None)
            fut_bwd_fe = (build_observability_from_states(
                p_fe_states, prep['mode_counts'], observability='full',
                bundle_rank=bundle_rank, backbone_bt=backbone_bt,
                backbone_bundle_rank=bundle_rank, leg_metrics=leg_metrics, adjoint_guide=True,
            ) if (need_fe and p_fe_states) else None)
            bwd_eg, bwd_fe = _run_backward(fut_bwd_eg, fut_bwd_fe)
            fut_t1, fut_t2 = _build_q(bwd_eg, bwd_fe)

    batch_eg = (prepare_bra_batch([bwd_eg[k] for k in bwd_steps], pair_mats=prep['pair_mats'])
                if bwd_eg is not None else None)
    batch_fe = (prepare_bra_batch([bwd_fe[k] for k in bwd_steps], pair_mats=prep['pair_mats'])
                if bwd_fe is not None else None)

    gsb_gates = None
    if need_gsb:
        gate_fn, _ = bath_mod.gate_fn_for(basis)
        gsb_gates = []
        for s2 in t2_steps:
            t2_arr = jnp.asarray(s2 * step_fs, dtype=jnp.float64)
            if prep['shared']:
                g0 = gate_fn(prep['site_params'][0], t2_arr, degree, adjoint=False)[:, 0]
                gsb_gates.append([g0] * n_sites)
            else:
                gsb_gates.append([gate_fn(p, t2_arr, degree, adjoint=False)[:, 0] for p in prep['site_params']])

    a0_r = kick_ket(vac_r, mu1, create=True)
    a_saved = evolve_state(
        a0_r, vac_a, h_rot, bath, t1_steps[-1], step_fs,
        degree=degree, arm_rank=arm_rank, back_rank=back_rank,
        k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False, fut=fut_t1,
        save_steps=t1_steps, prebuilt=prep, basis=basis,
    )

    out = {k: np.zeros((len(t1_steps), len(t2_steps), len(bwd_steps)), dtype=np.complex128) for k in pathways}

    def _transform_arms_b(arms_b, mats):
        if mats is None:
            return arms_b
        return tuple(jnp.einsum('mpq,bmlqr->bmlpr', mats[s], arms_b[s]) for s in range(n_sites))

    def _adjoint_batch(roots_b, arms_b):
        return (
            [{((l[1], l[0]), (r[1], r[0])): v.conj() for (l, r), v in rs.items()} for rs in roots_b],
            tuple(a.conj() for a in arms_b),
        )

    def _kick_batch(roots_b, mu_vec, ket=True, create=True):
        b_n = next(iter(roots_b[0].values())).shape[0]
        fn = kick_ket if ket else kick_bra
        kicked = [fn([{k: v[i] for k, v in rs.items()} for rs in roots_b], mu_vec, create=create) for i in range(b_n)]
        return [{k: jnp.stack([r[s][k] for r in kicked], axis=0) for k in kicked[0][s]} for s in range(n_sites)]

    bs = max(1, int(t1_batch_size))
    n_t1 = len(t1_steps)
    for start in range(0, n_t1, bs):
        end = min(n_t1, start + bs)
        chunk_s1 = t1_steps[start:end]
        actual = len(chunk_s1)
        pad_s1 = chunk_s1 + [chunk_s1[-1]] * (bs - actual) if (n_t1 > bs and actual < bs) else chunk_s1

        if bs == 1:
            r1_nr, a1_nr = a_saved[chunk_s1[0]]
            r1_reph, a1_reph = adjoint_state(r1_nr, a1_nr)
            if 'R2' in p_set:
                r2_gsb = kick_ket(kick_bra(r1_reph, mu2, create=False), mu3, create=True)
                for j2 in range(len(t2_steps)):
                    out['R2'][start, j2, :] = np.asarray(batch_comb_inner(batch_eg, r2_gsb, _transform_arms(a1_reph, gsb_gates[j2])))
            if 'R5' in p_set:
                r5_gsb = kick_ket(kick_ket(r1_nr, mu2, create=False), mu3, create=True)
                for j2 in range(len(t2_steps)):
                    out['R5'][start, j2, :] = np.asarray(batch_comb_inner(batch_eg, r5_gsb, _transform_arms(a1_nr, gsb_gates[j2])))
            if need_reph_se:
                y0_r = kick_ket(r1_reph, mu2, create=True)
                y2_saved = evolve_state(
                    y0_r, a1_reph, h_rot, bath, t2_max, step_fs,
                    degree=degree, arm_rank=arm_rank, back_rank=back_rank,
                    k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False, fut=fut_t2,
                    save_steps=t2_steps, prebuilt=prep, basis=basis,
                )
                for j2, s2 in enumerate(t2_steps):
                    r2, a2 = y2_saved[s2]
                    if 'R1' in p_set:
                        out['R1'][start, j2, :] = np.asarray(batch_comb_inner(batch_eg, kick_bra(r2, mu3, create=False), a2))
                    if 'R3' in p_set:
                        out['R3'][start, j2, :] = -np.asarray(batch_comb_inner(batch_fe, kick_ket(r2, mu3, create=True), a2))
                    if need_nr_se:
                        r2_nr, a2_nr = adjoint_state(r2, a2)
                        if 'R4' in p_set:
                            out['R4'][start, j2, :] = np.asarray(batch_comb_inner(batch_eg, kick_bra(r2_nr, mu3, create=False), a2_nr))
                        if 'R6' in p_set:
                            out['R6'][start, j2, :] = -np.asarray(batch_comb_inner(batch_fe, kick_ket(r2_nr, mu3, create=True), a2_nr))
            elif need_nr_se:
                y0_r = kick_bra(r1_nr, mu2, create=True)
                y2_saved = evolve_state(
                    y0_r, a1_nr, h_rot, bath, t2_max, step_fs,
                    degree=degree, arm_rank=arm_rank, back_rank=back_rank,
                    k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False, fut=fut_t2,
                    save_steps=t2_steps, prebuilt=prep, basis=basis,
                )
                for j2, s2 in enumerate(t2_steps):
                    r2, a2 = y2_saved[s2]
                    if 'R4' in p_set:
                        out['R4'][start, j2, :] = np.asarray(batch_comb_inner(batch_eg, kick_bra(r2, mu3, create=False), a2))
                    if 'R6' in p_set:
                        out['R6'][start, j2, :] = -np.asarray(batch_comb_inner(batch_fe, kick_ket(r2, mu3, create=True), a2))
            continue

        nr_list = [a_saved[s1] for s1 in pad_s1]
        reph_list = [adjoint_state(r, a) for r, a in nr_list]
        if 'R2' in p_set:
            r2_b, a2_b = stack_states([(kick_ket(kick_bra(r, mu2, create=False), mu3, create=True), a) for r, a in reph_list], arm_rank=arm_rank)
            for j2 in range(len(t2_steps)):
                out['R2'][start:end, j2, :] = np.asarray(batch_comb_inner_many(batch_eg, r2_b, _transform_arms_b(a2_b, gsb_gates[j2])))[:actual]
        if 'R5' in p_set:
            r5_b, a5_b = stack_states([(kick_ket(kick_ket(r, mu2, create=False), mu3, create=True), a) for r, a in nr_list], arm_rank=arm_rank)
            for j2 in range(len(t2_steps)):
                out['R5'][start:end, j2, :] = np.asarray(batch_comb_inner_many(batch_eg, r5_b, _transform_arms_b(a5_b, gsb_gates[j2])))[:actual]
        if need_reph_se:
            y0_b, ay0_b = stack_states([(kick_ket(r, mu2, create=True), a) for r, a in reph_list], arm_rank=arm_rank)
            y2_saved = evolve_states_batch(
                y0_b, ay0_b, h_rot, bath, t2_max, step_fs,
                degree=degree, arm_rank=arm_rank, back_rank=back_rank,
                k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False, fut=fut_t2,
                save_steps=t2_steps, prebuilt=prep, basis=basis,
            )
            for j2, s2 in enumerate(t2_steps):
                r2_b, a2_b = y2_saved[s2]
                if 'R1' in p_set:
                    out['R1'][start:end, j2, :] = np.asarray(batch_comb_inner_many(batch_eg, _kick_batch(r2_b, mu3, ket=False, create=False), a2_b))[:actual]
                if 'R3' in p_set:
                    out['R3'][start:end, j2, :] = -np.asarray(batch_comb_inner_many(batch_fe, _kick_batch(r2_b, mu3, ket=True, create=True), a2_b))[:actual]
                if need_nr_se:
                    r2_nrb, a2_nrb = _adjoint_batch(r2_b, a2_b)
                    if 'R4' in p_set:
                        out['R4'][start:end, j2, :] = np.asarray(batch_comb_inner_many(batch_eg, _kick_batch(r2_nrb, mu3, ket=False, create=False), a2_nrb))[:actual]
                    if 'R6' in p_set:
                        out['R6'][start:end, j2, :] = -np.asarray(batch_comb_inner_many(batch_fe, _kick_batch(r2_nrb, mu3, ket=True, create=True), a2_nrb))[:actual]
        elif need_nr_se:
            y0_b, ay0_b = stack_states([(kick_bra(r, mu2, create=True), a) for r, a in nr_list], arm_rank=arm_rank)
            y2_saved = evolve_states_batch(
                y0_b, ay0_b, h_rot, bath, t2_max, step_fs,
                degree=degree, arm_rank=arm_rank, back_rank=back_rank,
                k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False, fut=fut_t2,
                save_steps=t2_steps, prebuilt=prep, basis=basis,
            )
            for j2, s2 in enumerate(t2_steps):
                r2_b, a2_b = y2_saved[s2]
                if 'R4' in p_set:
                    out['R4'][start:end, j2, :] = np.asarray(batch_comb_inner_many(batch_eg, _kick_batch(r2_b, mu3, ket=False, create=False), a2_b))[:actual]
                if 'R6' in p_set:
                    out['R6'][start:end, j2, :] = -np.asarray(batch_comb_inner_many(batch_fe, _kick_batch(r2_b, mu3, ket=True, create=True), a2_b))[:actual]

    t1 = np.asarray(t1_steps, dtype=np.float64) * step_fs
    t2 = np.asarray(t2_steps, dtype=np.float64) * step_fs
    t3 = np.asarray(bwd_steps, dtype=np.float64) * step_fs
    return t1, t2, t3, out, w_ref


def isotropic_2des(hamiltonian, bath, dipole_vectors, n1, n2, n3, step_fs, **kwargs):
    vecs = np.asarray(dipole_vectors, dtype=np.float64)
    assert vecs.ndim == 2 and vecs.shape[1] == 3
    out_avg = None
    for e_vec in DODECAHEDRON_POLARIZATIONS:
        mu = vecs @ e_vec
        t1, t2, t3, res, w_ref = response_2des(hamiltonian, bath, mu, n1, n2, n3, step_fs, **kwargs)
        if out_avg is None:
            out_avg = {k: v / len(DODECAHEDRON_POLARIZATIONS) for k, v in res.items()}
        else:
            for k in out_avg:
                out_avg[k] += res[k] / len(DODECAHEDRON_POLARIZATIONS)
    return t1, t2, t3, out_avg, w_ref


def spectrum_2des(t1, t3, responses, w_ref=0.0, *, pad_factor=4, gamma_fs=0.0):
    dt = float(t1[1] - t1[0])
    n1, n3 = len(t1), len(t3)
    m1 = int(2 ** np.ceil(np.log2(max(2, n1 * pad_factor))))
    m3 = int(2 ** np.ceil(np.log2(max(2, n3 * pad_factor))))
    w1_win = np.ones(n1, dtype=np.float64); w1_win[0] = 0.5
    w3_win = np.ones(n3, dtype=np.float64); w3_win[0] = 0.5
    if gamma_fs > 0.0:
        w1_win *= np.exp(-t1 / gamma_fs)
        w3_win *= np.exp(-t3 / gamma_fs)
    r_reph = sum(responses[k] for k in ('R1', 'R2', 'R3') if k in responses)
    r_nr = sum(responses[k] for k in ('R4', 'R5', 'R6') if k in responses)
    win = w1_win[:, None, None] * w3_win[None, None, :]
    s_reph = np.fft.fftshift(np.fft.ifft(np.fft.fft(r_reph * win, n=m1, axis=0), n=m3, axis=2) * (m3 * dt * dt), axes=(0, 2))
    s_nr = np.fft.fftshift(np.fft.ifft(np.fft.ifft(r_nr * win, n=m1, axis=0), n=m3, axis=2) * (m1 * m3 * dt * dt), axes=(0, 2))
    w1_cm = np.fft.fftshift(np.fft.fftfreq(m1, d=dt)) * (2.0 * np.pi / bath_mod.CM_TO_RAD_FS) + w_ref
    w3_cm = np.fft.fftshift(np.fft.fftfreq(m3, d=dt)) * (2.0 * np.pi / bath_mod.CM_TO_RAD_FS) + w_ref
    return w1_cm, w3_cm, (s_reph + s_nr).real, s_reph, s_nr
