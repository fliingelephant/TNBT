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
ICOSAHEDRON_POLARIZATIONS = np.array([
    [0.0, 1.0, _PHI], [0.0, -1.0, _PHI],
    [1.0, _PHI, 0.0], [-1.0, _PHI, 0.0],
    [_PHI, 0.0, 1.0], [_PHI, 0.0, -1.0],
], dtype=np.float64) / np.sqrt(1.0 + _PHI ** 2)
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


def _split_right_impl(a, cap=math.inf, trim_tol=0.0):
    aa, c = {}, {}
    for q in sorted({r for _, r in a}):
        keys = sorted(k for k in a if k[1] == q)
        pieces = [a[k].reshape(-1, a[k].shape[-1]) for k in keys]
        mat = jnp.concatenate(pieces, axis=0)
        if trim_tol > 0.0:
            left_t, right_t = bt.cut(mat.T.conj(), cap, exact=None, trim_tol=trim_tol)
            q_mat, r_mat = right_t.T.conj(), left_t.T.conj()
        elif cap == math.inf:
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


@partial(jax.jit, static_argnames=('cap',))
def split_right(a, cap=math.inf):
    return _split_right_impl(a, cap=cap)


@jax.jit
def absorb_left(c, b):
    return {k: jnp.einsum('ab,bcr->acr', c[k[0]], v) for k, v in b.items() if k[0] in c}


@partial(jax.jit, static_argnames=('cap',))
def shift_right(a, b, cap=math.inf):
    aa, c = split_right(a, cap=cap)
    return aa, absorb_left(c, b)


def _split_left_impl(b, cap=math.inf, weights=None, trim_tol=0.0):
    c, bb = {}, {}
    for q in sorted({l for l, _ in b}):
        keys = sorted(k for k in b if k[0] == q)
        pieces = [b[k].reshape(b[k].shape[0], -1) for k in keys]
        mat = jnp.concatenate(pieces, axis=1)
        weight = None if weights is None else weights.get(q)
        left, right = bt.cut(mat, cap, exact=None, weight=weight, trim_tol=trim_tol)
        off = 0
        for k, piece in zip(keys, pieces):
            nc = piece.shape[1]
            bb[k] = right[:, off:off + nc].reshape(right.shape[0], b[k].shape[1], b[k].shape[2])
            off += nc
        c[q] = left
    return c, bb


@partial(jax.jit, static_argnames=('cap',))
def split_left(b, cap=math.inf, weights=None):
    return _split_left_impl(b, cap=cap, weights=weights)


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


def canonicalize(roots, cap=math.inf, *, trim_tol=1e-13):
    """Minimal-support L->R then R->L canonicalization with center at site 0."""
    roots = list(roots)
    n = len(roots)
    for s in range(n - 1):
        q, c = _split_right_impl(roots[s], trim_tol=trim_tol)
        roots[s], roots[s + 1] = q, absorb_left(c, roots[s + 1])
    for s in range(n - 1, 0, -1):
        c, q = _split_left_impl(roots[s], cap=cap, trim_tol=trim_tol)
        roots[s - 1], roots[s] = absorb_right(roots[s - 1], c), q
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


def update_arm(root, arm, gates, cap=16, *, bundle=None, heads=None,
               exact='e0', metric=None):
    charges = tuple(sorted({_local_charge(l, r) for l, r in root}))
    factors, centers = enter_arm(root, charges)
    centers, updated, transfer, _ = arm_ops.advance_gaussian_arm_complex(
        centers, arm, gates, charges, cap,
        bundle=bundle, heads=heads, exact=exact, metric=metric,
    )
    return leave_arm(root, factors, centers, charges), updated, transfer


# ---------------------------------------------------------------------------
# 2. Complex MPO & 1-site TDVP + square-root CBE (delegated to `evolve.tdvp`)
# ---------------------------------------------------------------------------

def build_mpo(hamiltonian, tol=1e-13):
    h = np.asarray(hamiltonian)
    h = (h.astype(np.complex128) if np.iscomplexobj(h) else h.astype(np.float64)) * bath_mod.CM_TO_RAD_FS
    n = h.shape[0]
    one = jnp.ones((1, 1), dtype=jnp.complex128)
    factors = tdvp.hopping_mpo_factors(h, tol=tol)
    sites = []
    for s, (r_prev, r_next, start, passed, finish) in enumerate(factors):
        w = {}
        if s < n - 1:
            w[0, 0] = one
        if s > 0:
            w[3, 3] = one
        w[0, 3] = jnp.asarray([[h[s, s]]], dtype=jnp.complex128)
        if r_prev > 0:
            w[2, 3] = jnp.asarray(finish, dtype=jnp.complex128)
            w[1, 3] = jnp.asarray(finish.conj(), dtype=jnp.complex128)
        if r_next > 0:
            w[0, 2] = jnp.asarray(start, dtype=jnp.complex128)
            w[0, 1] = jnp.asarray(start.conj(), dtype=jnp.complex128)
            if r_prev > 0:
                w[2, 2] = jnp.asarray(passed, dtype=jnp.complex128)
                w[1, 1] = jnp.asarray(passed.conj(), dtype=jnp.complex128)
        sites.append(w)
    w_max = max((max(v.shape) for w in sites for v in w.values()), default=1)
    if w_max > 1:
        sites = [
            {
                (ml, mr): jnp.pad(arr, ((0, (w_max if ml in (1, 2) else arr.shape[0]) - arr.shape[0]),
                                        (0, (w_max if mr in (1, 2) else arr.shape[1]) - arr.shape[1])))
                for (ml, mr), arr in w.items()
            }
            for w in sites
        ]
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
    by_out = {}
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
                by_out[rr_out] = r2 if rr_out not in by_out else by_out[rr_out] + r2
    if not by_out:
        return None
    pieces = [val.reshape(val.shape[0] * val.shape[1], -1) for _, val in sorted(by_out.items())]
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
        max_add = max(0, target - b_cur)
        if max_add > 0:
            cand_cols = []
            if use_ket:
                cand_cols.extend(_leg_left_candidates(root_l, w_l, lk, root_r, w_r, rk_next, q, row_keys, 0))
            if use_bra:
                cand_cols.extend(_leg_left_candidates(root_l, w_l, lb, root_r, w_r, rb_next, q, row_keys, 1))
            cand = (jnp.concatenate(cand_cols, axis=1) if cand_cols
                    else jnp.zeros((rows_q, 0), dtype=jnp.complex128))
            k_add = min(max_add, cand.shape[1])
            if k_add > 0:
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
    reading = {}
    for (q, r), b_core in bundle_site.items():
        if r not in transfer_back:
            continue
        tmp = jnp.einsum('kpu,pi->kiu', b_core, arm_transfer)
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


def _needs_pre_expand(roots, cap, batch=False):
    o = 1 if batch else 0
    for s in range(len(roots) - 1):
        for q in {r for _, r in roots[s]}:
            cur_b = next(v.shape[o + 2] for (_, r), v in roots[s].items() if r == q)
            if cur_b >= cap:
                continue
            rows_l = sum(v.shape[o] * v.shape[o + 1] for (_, r), v in roots[s].items() if r == q)
            cols_r = sum(v.shape[o + 1] * v.shape[o + 2] for (l, _), v in roots[s + 1].items() if l == q)
            if cur_b < min(cap, rows_l, cols_r):
                return True
    return False


def apply_tdvp(roots, mpo, duration_fs, center, cap=16, *,
               k_exp=2, krylov_dim=6, back_bundle=None, arm_transfers=None):
    n = len(roots)
    n_k = max(r[0] for _, r in roots[-1])
    n_b = max(r[1] for _, r in roots[-1])
    use_ket, use_bra = n_k > 0, n_b > 0
    if not use_ket and not use_bra:
        return list(roots)
    if n == 1:
        dt = jnp.asarray(duration_fs, dtype=jnp.float64)
        return [_evolve_site(roots[0], {}, {}, mpo[0], {}, {}, dt, krylov_dim, use_ket, use_bra)]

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

    def _pre_expand_step(s, rl, rr, el, er_next):
        return expand_bond_cbe(
            rl, rr, mpo[s], mpo[s + 1], el[0], el[1], er_next[0], er_next[1],
            cap, 0, jnp.asarray(101 * s, dtype=jnp.int32), use_ket, use_bra,
        )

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
        pre_expand_fn=(lambda rs: _needs_pre_expand(rs, cap)) if k_exp > 0 else None,
        pre_expand_right_fn=_pre_expand_step if k_exp > 0 else None,
    )


# ---------------------------------------------------------------------------
# 3. Exact comb inner products, `vmap` batching, and observability bundles
# ---------------------------------------------------------------------------

@jax.jit
def _arm_overlap(bra_arm, ket_arm, metric_mats=None, log_scale=0.0):
    if bra_arm.shape[0] == 0:
        return jnp.zeros((bra_arm.shape[1], ket_arm.shape[1]), dtype=jnp.complex128).at[0, 0].set(1.0)
    if metric_mats is not None:
        sub = 'pq,mlqr->mlpr' if metric_mats.ndim == 2 else 'mpq,mlqr->mlpr'
        ket_arm = jnp.einsum(sub, metric_mats, ket_arm)
    ov0 = jnp.zeros((bra_arm.shape[1], ket_arm.shape[1]), dtype=jnp.complex128).at[0, 0].set(1.0)
    log0 = jnp.asarray(log_scale, dtype=jnp.float64)

    def step(carry, data):
        ov, log_acc = carry
        b_t, k_t = data
        val = jnp.einsum('bdk,adk->ba', b_t.conj(), jnp.einsum('adr,kr->adk', k_t, ov))
        nrm = jnp.linalg.norm(val)
        safe = jnp.where(nrm > 0.0, nrm, 1.0)
        nxt = jnp.where(nrm > 0.0, val / safe, 0.0)
        log_next = jnp.where(nrm > 0.0, log_acc + jnp.log(safe), -jnp.inf)
        return (nxt, log_next), None

    (ov, log_acc), _ = lax.scan(step, (ov0, log0), (bra_arm, ket_arm), reverse=True)
    return ov * jnp.exp(log_acc)


def comb_inner(bra_roots, bra_arms, ket_roots, ket_arms, pair_mats=None, log_scales=None):
    n = len(ket_roots)
    env = {(0, 0): jnp.ones((1, 1), dtype=jnp.complex128)}
    for s in range(n):
        m_mats = None if (pair_mats is None or pair_mats[s] is None) else pair_mats[s]
        lsc = 0.0 if log_scales is None else log_scales[s]
        arm_ov = _arm_overlap(bra_arms[s], ket_arms[s], m_mats, log_scale=lsc)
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


def prepare_bra_batch(state_list, pair_mats=None, log_scales=None):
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
            if padded.shape[0] > 0 and m_adj is not None:
                sub = 'pq,mlqr->mlpr' if m_adj.ndim == 2 else 'mpq,mlqr->mlpr'
                padded = jnp.einsum(sub, m_adj, padded)
            a_list.append(padded)
        arms_batch.append(jnp.stack(a_list, axis=1))
    lsc_t = tuple(jnp.asarray(0.0 if log_scales is None else log_scales[s], dtype=jnp.float64) for s in range(n))
    return tuple(roots_batch), tuple(arms_batch), lsc_t


@jax.jit
def _arm_overlap_batch_site(bra_site_arms, ket_arm, log_scale):
    t_len, b_bra = bra_site_arms.shape[1], bra_site_arms.shape[2]
    b_ket = ket_arm.shape[1]
    if bra_site_arms.shape[0] == 0:
        return jnp.zeros((t_len, b_bra, b_ket), dtype=jnp.complex128).at[:, 0, 0].set(1.0)
    ov0 = jnp.zeros((t_len, b_bra, b_ket), dtype=jnp.complex128).at[:, 0, 0].set(1.0)
    log0 = jnp.full((t_len,), log_scale, dtype=jnp.float64)

    def step(carry, data):
        ov, log_acc = carry
        b_t, k_t = data
        val = jnp.einsum('tbdk,tadk->tba', b_t.conj(), jnp.einsum('adr,tkr->tadk', k_t, ov))
        nrm = jnp.linalg.norm(val, axis=(-2, -1))
        safe = jnp.where(nrm > 0.0, nrm, 1.0)
        nxt = jnp.where(nrm[:, None, None] > 0.0, val / safe[:, None, None], 0.0)
        log_next = jnp.where(nrm > 0.0, log_acc + jnp.log(safe), -jnp.inf)
        return (nxt, log_next), None

    (ov, log_acc), _ = lax.scan(step, (ov0, log0), (bra_site_arms, ket_arm), reverse=True)
    return ov * jnp.exp(log_acc)[:, None, None]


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
    arm_ov_batch=jax.jit(jax.vmap(_arm_overlap_batch_site, in_axes=(None, 0, None))),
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
def _v_arm_ops(charges, cap, exact_mode):
    en = jax.jit(jax.vmap(lambda r: enter_arm(r, charges), in_axes=0))
    lv = jax.jit(jax.vmap(lambda r, f, c: leave_arm(r, f, c, charges), in_axes=(0, 0, 0)))
    ad = jax.jit(jax.vmap(
        lambda c, a, g, b, h, tv, s_a, si_a: arm_ops._advance_gaussian_arm_complex_jit(
            c, a, g, charges, cap, b, h, exact_mode, tv, s_a, si_a,
        ),
        in_axes=(0, 0, None, None, None, None, None, None),
    ))
    return en, ad, lv


def update_arm_batch(root, arm, gates, cap=16, bundle=None, heads=None, *,
                     exact='e0', metric=None):
    charges = tuple(sorted({_local_charge(l, r) for l, r in root}))
    mode, vec = arm_ops._split_exact_arg(exact)
    s_arr, si_arr = arm_ops._prep_arm_metric(metric, arm.shape[1])
    en, ad, lv = _v_arm_ops(charges, cap, mode)
    factors, centers = en(root)
    centers, updated, transfer, _ = ad(centers, arm, gates, bundle, heads, vec, s_arr, si_arr)
    return lv(root, factors, centers), updated, transfer


def apply_tdvp_batch(roots, mpo, duration_fs, center, cap=16, *,
                     k_exp=2, krylov_dim=6, back_bundle=None, arm_transfers=None):
    n = len(roots)
    n_k = max(r[0] for _, r in roots[-1])
    n_b = max(r[1] for _, r in roots[-1])
    use_ket, use_bra = n_k > 0, n_b > 0
    if not use_ket and not use_bra:
        return list(roots)
    ev_s = _v_evolve_site(krylov_dim, use_ket, use_bra)
    if n == 1:
        dt = jnp.asarray(duration_fs, dtype=jnp.float64)
        return [ev_s(roots[0], {}, {}, mpo[0], {}, {}, dt)]
    batch_n = next(iter(roots[0].values())).shape[0]
    ops = _V_OPS
    upd_lk, upd_lb = _v_upd_left(0), _v_upd_left(1)
    upd_rk, upd_rb = _v_upd_right(0), _v_upd_right(1)
    ev_b = _v_evolve_bond(krylov_dim, use_ket, use_bra)
    cbe_fn = _v_expand_cbe(cap, k_exp, use_ket, use_bra) if k_exp > 0 else None
    pre_cbe_fn = _v_expand_cbe(cap, 0, use_ket, use_bra) if k_exp > 0 else None
    sp_l_w, sp_l_p = _v_split_left(cap, True), _v_split_left(cap, False)
    use_bt = back_bundle is not None and arm_transfers is not None
    back_tensors, back_heads = back_bundle if use_bt else (None, None)
    q_end = (n_k, n_b)

    def _upd_left(s, el, r):
        lk, lb = el
        return (upd_lk(lk, r, mpo[s]) if use_ket else lk, upd_lb(lb, r, mpo[s]) if use_bra else lb)

    def _upd_right(s, er, r):
        rk, rb = er
        return (upd_rk(rk, r, mpo[s]) if use_ket else rk, upd_rb(rb, r, mpo[s]) if use_bra else rb)

    def _split_or_expand(s, rl, rr, el, er_next):
        if k_exp > 0:
            return cbe_fn(rl, rr, mpo[s], mpo[s + 1], el[0], el[1], er_next[0], er_next[1], jnp.asarray(101 * s, dtype=jnp.int32))
        return ops['split_r'](rl)

    def _pre_expand_step(s, rl, rr, el, er_next):
        return pre_cbe_fn(rl, rr, mpo[s], mpo[s + 1], el[0], el[1], er_next[0], er_next[1], jnp.asarray(101 * s, dtype=jnp.int32))

    def _prep_w(s, tb):
        if back_tensors[s] is None:
            return None, None
        return ops['bb_prep'](back_tensors[s], back_heads[s], arm_transfers[s], tb)

    return tdvp.sweep_1site(
        roots, duration_fs, center,
        n_substeps=1,
        empty_env=lambda: ({}, {}),
        shift_left_fn=lambda _, rl, rr: ops['shift_l'](rl, rr),
        update_left_env_fn=_upd_left,
        update_right_env_fn=_upd_right,
        evolve_site_fn=lambda s, r, el, er, dt: ev_s(r, el[0], el[1], mpo[s], er[0], er[1], dt),
        split_or_expand_right_fn=_split_or_expand,
        evolve_bond_fn=lambda _, c, el, er, dt: ev_b(c, el[0], el[1], er[0], er[1], dt),
        absorb_left_fn=ops['abs_l'],
        split_left_fn=lambda _, r, w: sp_l_w(r, w) if w is not None else sp_l_p(r),
        absorb_right_fn=ops['abs_r'],
        init_back_carry_fn=(lambda: {q_end: jnp.ones((batch_n, 1, 1), dtype=jnp.complex128)}) if use_bt else None,
        prep_weight_fn=_prep_w if use_bt else None,
        carry_back_fn=ops['bb_carry'] if use_bt else None,
        pre_expand_fn=(lambda rs: _needs_pre_expand(rs, cap, batch=True)) if k_exp > 0 else None,
        pre_expand_right_fn=_pre_expand_step if k_exp > 0 else None,
    )


def batch_comb_inner_many(bra_batch, ket_roots_b, ket_arms_b):
    roots_batch, arms_batch, log_scales = bra_batch
    t_len = arms_batch[0].shape[1]
    batch_n = ket_arms_b[0].shape[0]
    env = {(0, 0): jnp.ones((batch_n, t_len, 1, 1), dtype=jnp.complex128)}
    ops = _V_OPS
    for s in range(len(ket_roots_b)):
        arm_ov = ops['arm_ov_batch'](arms_batch[s], ket_arms_b[s], log_scales[s])
        env = ops['bb_inner_step'](env, roots_batch[s], ket_roots_b[s], arm_ov)
    if not env:
        return jnp.zeros((batch_n, t_len), dtype=jnp.complex128)
    return sum(v[:, :, 0, 0] for v in env.values())


def batch_comb_inner(bra_batch, ket_roots, ket_arms):
    roots_batch, arms_batch, log_scales = bra_batch
    t_len = arms_batch[0].shape[1]
    env = {(0, 0): jnp.ones((t_len, 1, 1), dtype=jnp.complex128)}
    for s in range(len(ket_roots)):
        arm_ov = _arm_overlap_batch_site(arms_batch[s], ket_arms[s], log_scales[s])
        env = _backbone_batch_step(env, roots_batch[s], ket_roots[s], arm_ov)
    if not env:
        return jnp.zeros((t_len,), dtype=jnp.complex128)
    return sum(v[:, 0, 0] for v in env.values())


def stack_states(state_list, arm_rank=None):
    n = len(state_list[0][0])
    canon = [(canonicalize(ensure_sectors(r)), a) for r, a in state_list]
    q_end = next(iter(canon[0][0][-1]))[1]
    bd = [{(0, 0): 1}] + [{} for _ in range(n - 1)] + [{q_end: 1}]
    arm_b = [1 if (arm_rank is None or canon[0][1][s].shape[0] == 0) else arm_rank for s in range(n)]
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
    """Exact partial-trace site-arm Gramians over unit-orthonormal (`G = I`) sibling arms."""
    n = len(roots)
    left_env = [{(0, 0): jnp.ones((1, 1), dtype=jnp.complex128)}]
    for s in range(n - 1):
        nxt = {}
        for (l, r), core in roots[s].items():
            if l not in left_env[-1]:
                continue
            val = jnp.einsum('aib,aid->bd', core.conj(), jnp.einsum('ac,cid->aid', left_env[-1][l], core))
            nxt[r] = nxt[r] + val if r in nxt else val
        left_env.append(nxt)
    right_env = [None] * n
    q_end = next(iter(roots[-1]))[1]
    right_env[-1] = {q_end: jnp.ones((1, 1), dtype=jnp.complex128)}
    for s in range(n - 1, 0, -1):
        nxt = {}
        for (l, r), core in roots[s].items():
            if r not in right_env[s]:
                continue
            val = jnp.einsum('aid,cid->ac', jnp.einsum('aib,bd->aid', core, right_env[s][r]), core.conj())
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
    cap_arm = 1 if arm_overlap is None else arm_overlap.shape[1]
    for l, dl in left_dims.items():
        for r, dr in right_dims.items():
            if r[0] - l[0] not in (0, 1) or r[1] - l[1] not in (0, 1):
                continue
            if (l, r) in root:
                val = root[l, r]
                proj = (val[:, :1, :] if arm_overlap is None
                        else jnp.einsum('aib,ik->akb', val, arm_overlap[:val.shape[1], :]))
                out[l, r] = jnp.pad(proj, ((0, dl - proj.shape[0]), (0, 0), (0, dr - proj.shape[2])))
            else:
                out[l, r] = jnp.zeros((dl, cap_arm, dr), dtype=jnp.complex128)
    return out


@jax.jit
def _backbone_left_factor_step_complex(left_factors, site_blocks):
    pieces = {}
    for (l, r), core in site_blocks.items():
        if l not in left_factors:
            continue
        terms = core.shape[0]
        moved = jnp.einsum('tab,tbpc->tapc', left_factors[l], core).reshape(terms, -1, core.shape[3])
        pieces.setdefault(r, []).append(moved)
    nxt = {}
    sq_sum = jnp.asarray(0.0, dtype=jnp.float64)
    for r, plist in pieces.items():
        stacked = plist[0] if len(plist) == 1 else jnp.concatenate(plist, axis=1)
        _, c_r = jax.vmap(bt.qr)(stacked)
        nxt[r] = c_r
        sq_sum = sq_sum + jnp.sum(jnp.abs(c_r) ** 2)
    sc = jnp.sqrt(sq_sum)
    inv_sc = jnp.where(sc > 0.0, 1.0 / jnp.where(sc > 0.0, sc, 1.0), 1.0)
    return {r: c_r * inv_sc for r, c_r in nxt.items()}


@partial(jax.jit, static_argnames=('cap',))
def _compress_backbone_site_complex(site_blocks, left_factors, right_overlap, site, cap, seed):
    tensors, heads, next_overlap = {}, {}, {}
    for q in sorted({k[0] for k in site_blocks}):
        if q not in left_factors:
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
            tails, None, cap, key=jax.random.key(seed + 41 * site + 7 * q[0] + q[1]),
            left_factor=left_factors[q],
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
    left_factors = [{(0, 0): jnp.ones((terms, 1, 1), dtype=jnp.complex128)}]
    for s in range(n - 1):
        left_factors.append(_backbone_left_factor_step_complex(left_factors[-1], proj_roots[s]))
    back_tensors, back_heads = [None] * n, [None] * n
    overlap = {q_end: jnp.ones((terms, 1, 1), dtype=jnp.complex128)}
    for s in range(n - 1, 0, -1):
        back_tensors[s], back_heads[s], overlap = _compress_backbone_site_complex(
            proj_roots[s], left_factors[s], overlap, s, cap, seed,
        )
    return tuple(back_tensors), tuple(back_heads)


@jax.jit
def _reortho_arm_ortho(arm):
    """Exact R->L right-orthonormalization of stacked arm `(M, b, d, b)` (tip col 0 only), returning `(r0, q_arm)`."""
    m_cnt, b, d, _ = arm.shape
    dtype = arm.dtype
    qs = [None] * m_cnt
    r_carry = jnp.ones((b, 1), dtype=dtype)
    # Handle tip modes where active right bond `r_dim < b` (at most ceil(log_d(b)) modes)
    j = m_cnt - 1
    r_dim = 1
    while j >= 0 and r_dim < b:
        t_j = arm[j, :, :, :r_dim]
        cur = (t_j if j == m_cnt - 1 else jnp.einsum('lpk,kr->lpr', arm[j], r_carry)).reshape(b, d * r_dim)
        q_t, r_t = bt.qr(cur.conj().T)
        k_new = q_t.shape[1]
        q_blk = q_t.conj().T.reshape(k_new, d, r_dim)
        qs[j] = jnp.zeros((b, d, b), dtype=dtype).at[:k_new, :, :r_dim].set(q_blk)
        r_carry = r_t.conj().T
        r_dim = k_new
        j -= 1
    if j >= 0:
        def _bulk_step(r_c, t_s):
            cur = jnp.einsum('lpk,kr->lpr', t_s, r_c).reshape(b, d * b)
            q_t, r_t = bt.qr(cur.conj().T)
            return r_t.conj().T, q_t.conj().T.reshape(b, d, b)
        r_carry, q_bulk = lax.scan(_bulk_step, r_carry, arm[:j + 1], reverse=True)
        for idx in range(j + 1):
            qs[idx] = q_bulk[idx]
    if r_carry.shape[1] < b:
        r0 = jnp.pad(r_carry, ((0, 0), (0, b - r_carry.shape[1])))
    else:
        r0 = r_carry
    return r0, jnp.stack(qs, axis=0)


def reorthogonalize_arms(roots, arms, *, leg_metrics=None, primal=False):
    """Restore right-orthonormality of bath arms in physical-HS coordinates, absorbing `R0` into `roots`."""
    new_roots = [dict(r_s) for r_s in roots]
    new_arms = []
    for s, arm in enumerate(arms):
        if arm.shape[0] == 0:
            new_arms.append(arm)
            continue
        lm = None if leg_metrics is None else leg_metrics[s]
        need_metric = primal and lm is not None and not lm.is_ortho
        arm_work = bt.pullback_leg(arm, lm, axis=2, adjoint_guide=True) if need_metric else arm
        r0, q_work = _reortho_arm_ortho(arm_work)
        if need_metric:
            s_inv = lm.from_ortho
            if s_inv.ndim == 2:
                q_arm = jnp.einsum('qp,mlpr->mlqr', s_inv, q_work)
            else:
                q_arm = jnp.einsum('mqp,mlpr->mlqr', s_inv, q_work)
        else:
            q_arm = q_work
        new_arms.append(q_arm)
        b_arm = next(iter(new_roots[s].values())).shape[1]
        r0_use = r0[:b_arm, :]
        new_roots[s] = {k: jnp.einsum('aib,ij->ajb', v, r0_use) for k, v in new_roots[s].items()}
    return new_roots, tuple(new_arms)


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
            if mode_counts[s] > 0:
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
        if mode_counts[s] == 0:
            bundles.append(None)
            arm_overlap = None
        else:
            lm = None if leg_metrics is None else leg_metrics[s]
            tensors, factors, arm_overlap = bt.compress_chain(
                jnp.stack(terms[s][0], axis=1), jnp.stack(terms[s][1]), bundle_rank,
                seed=seed + 13 * s, metric=lm, adjoint_guide=adjoint_guide,
            )
            tensors = tensors.at[-1, :, :, 1:].set(0.0)
            bundles.append((tensors, factors))
        if with_backbone:
            projected = [
                _pad_and_project_root_complex(r_t, (None if arm_overlap is None else arm_overlap[t]), bond_dims[s], bond_dims[s + 1])
                for t, r_t in enumerate(root_terms[s])
            ]
            proj_roots.append({k: jnp.stack([item[k] for item in projected], axis=0) for k in projected[0]})
    if with_backbone:
        back_bundle = _compress_backbone_complex(proj_roots, backbone_bundle_rank, seed=seed)
    return dict(bundles=(bundles if any(b is not None for b in bundles) else None), back_bundle=back_bundle, bundle_rank=bundle_rank)


def prepare_propagator(hamiltonian, bath, step_fs, degree=6, basis='bargmann', *,
                       exact='auto', custom_metric=None):
    n_sites = hamiltonian.shape[0]
    raw_baths, shared = bath_mod.normalize_bath(bath, n_sites)
    site_params = [bath_mod.bath_parameters(raw) for raw in raw_baths]
    mode_counts = [site_params[0].shape[0]] * n_sites if shared else [p.shape[0] for p in site_params]
    dim = bath_mod.local_dim(basis, degree)
    site_dims = tuple(tuple(dim for _ in range(m)) for m in mode_counts)
    mpo = build_mpo(hamiltonian)
    leg_metrics = bath_mod.metric(
        basis, site_params, shared, degree, n_sites=n_sites, custom_metric=custom_metric,
    )
    gf = bath_mod.step_gates(basis, site_params, shared, step_fs, degree, n_sites=n_sites, adjoint=False, metrics=leg_metrics)
    gb = [bt.dual_map(g, lm) for g, lm in zip(gf, leg_metrics)]
    pair_mats = None if all(lm.is_ortho for lm in leg_metrics) else [lm.to_ortho for lm in leg_metrics]
    log_scales = tuple(lm.log_scale(m) for lm, m in zip(leg_metrics, mode_counts))
    return dict(
        mpo=mpo, gates_fwd=gf, gates_bwd=gb, mode_counts=mode_counts,
        site_dims=site_dims, site_params=site_params, shared=shared,
        basis=basis, degree=degree, leg_metrics=leg_metrics,
        pair_mats=pair_mats, log_scales=log_scales,
    )


def _resolve_arm_exact(prebuilt, adjoint, exact, site=0):
    if exact is None:
        return None
    if exact != 'auto':
        return exact
    lm = prebuilt['leg_metrics'][site]
    t_vec = lm.dual_trace_vec if adjoint else lm.trace_vec
    return 'e0' if t_vec is None else t_vec


def evolve_state(roots0, arms0, hamiltonian, bath, n_steps, step_fs, *,
                 degree=6, arm_rank=16, back_rank=16, k_exp=2, krylov_dim=6,
                 adjoint=False, fut=None, save_steps=None, on_save=None, prebuilt=None,
                 basis='bargmann', exact='auto', custom_metric=None):
    n_sites = hamiltonian.shape[0]
    if prebuilt is None:
        prebuilt = prepare_propagator(
            hamiltonian, bath, step_fs, degree=degree, basis=basis,
            exact=exact, custom_metric=custom_metric,
        )
    mpo = prebuilt['mpo']
    gates = tuple(prebuilt['gates_bwd'] if adjoint else prebuilt['gates_fwd'])
    arm_exacts = [_resolve_arm_exact(prebuilt, adjoint, exact, s) for s in range(n_sites)]
    leg_metrics = prebuilt['leg_metrics']
    bundles = None if fut is None else fut['bundles']
    back_bundle = None if fut is None else fut['back_bundle']

    arms = list(arms0)
    roots = canonicalize(ensure_sectors(roots0))
    for s in range(n_sites):
        if arms[s].shape[0] > 0 and arms[s].shape[1] < arm_rank:
            arms[s] = bt.pad_chain(arms[s], arm_rank)
            roots[s] = {k: jnp.pad(v, ((0, 0), (0, arm_rank - v.shape[1]), (0, 0))) for k, v in roots[s].items()}
    dt_e = -step_fs if adjoint else step_fs
    arm_transfers = (
        [arm_ops.bundle_overlap(
            bundles[s][0] if (bundles is not None and bundles[s] is not None) else None,
            arms[s],
        ) for s in range(n_sites)]
        if back_bundle is not None else None
    )
    save_set = None if save_steps is None else set(int(i) for i in save_steps)
    saved = {}

    def _emit(step_idx, r_cur, a_cur):
        if on_save is not None:
            on_save(step_idx, r_cur, a_cur)
        else:
            saved[step_idx] = (r_cur, a_cur)

    if save_set is not None and 0 in save_set:
        _emit(0, roots, tuple(arms))

    # Fixed staggered Strang grid decoupled from `save_steps`: intermediate saves close a readout copy only.
    center = 0
    for step in range(1, n_steps + 1):
        dt_u = 0.5 * dt_e if step == 1 else dt_e
        roots = apply_tdvp(
            roots, mpo, dt_u, center, back_rank, k_exp=k_exp, krylov_dim=krylov_dim,
            back_bundle=back_bundle, arm_transfers=arm_transfers,
        )
        for s in range(n_sites):
            if s:
                roots[s - 1], roots[s] = shift_right(roots[s - 1], roots[s])
            if arms[s].shape[0] == 0:
                continue
            b_s, h_s = bundles[s] if (bundles is not None and bundles[s] is not None) else (None, None)
            roots[s], arms[s], tr = update_arm(
                roots[s], arms[s], gates[s], arm_rank,
                bundle=b_s, heads=h_s, exact=arm_exacts[s],
                metric=(None if adjoint else leg_metrics[s]),
            )
            if arm_transfers is not None and b_s is not None:
                arm_transfers[s] = tr
        center = n_sites - 1
        if step == n_steps:
            roots = apply_tdvp(
                roots, mpo, 0.5 * dt_e, center, back_rank, k_exp=k_exp, krylov_dim=krylov_dim,
                back_bundle=back_bundle, arm_transfers=arm_transfers,
            )
            center = 0
            if save_set is not None and step in save_set:
                _emit(step, roots, tuple(arms))
        elif save_set is not None and step in save_set:
            r_out = apply_tdvp(
                roots, mpo, 0.5 * dt_e, center, back_rank, k_exp=k_exp, krylov_dim=krylov_dim,
                back_bundle=back_bundle, arm_transfers=arm_transfers,
            )
            _emit(step, r_out, tuple(arms))
    if on_save is not None:
        return None
    return saved if save_set is not None else (roots, tuple(arms))


def evolve_states_batch(roots_b, arms_b, hamiltonian, bath, n_steps, step_fs, *,
                        degree=6, arm_rank=16, back_rank=16, k_exp=2, krylov_dim=6,
                        adjoint=False, fut=None, save_steps=None, prebuilt=None,
                        basis='bargmann', exact='auto', custom_metric=None):
    n_sites = hamiltonian.shape[0]
    if prebuilt is None:
        prebuilt = prepare_propagator(
            hamiltonian, bath, step_fs, degree=degree, basis=basis,
            exact=exact, custom_metric=custom_metric,
        )
    mpo = prebuilt['mpo']
    gates = tuple(prebuilt['gates_bwd'] if adjoint else prebuilt['gates_fwd'])
    arm_exacts = [_resolve_arm_exact(prebuilt, adjoint, exact, s) for s in range(n_sites)]
    leg_metrics = prebuilt['leg_metrics']
    bundles = None if fut is None else fut['bundles']
    back_bundle = None if fut is None else fut['back_bundle']

    arms, roots = list(arms_b), list(roots_b)
    dt_e = -step_fs if adjoint else step_fs
    arm_transfers = (
        [jax.vmap(
            lambda a, b=(bundles[s][0] if (bundles is not None and bundles[s] is not None) else None):
                arm_ops.bundle_overlap(b, a),
        )(arms[s]) for s in range(n_sites)]
        if back_bundle is not None else None
    )
    save_set = None if save_steps is None else set(int(i) for i in save_steps)
    saved = {}
    if save_set is not None and 0 in save_set:
        saved[0] = (roots, tuple(arms))

    center = 0
    shift_r_b = _V_OPS['shift_r']
    for step in range(1, n_steps + 1):
        dt_u = 0.5 * dt_e if step == 1 else dt_e
        roots = apply_tdvp_batch(
            roots, mpo, dt_u, center, back_rank, k_exp=k_exp, krylov_dim=krylov_dim,
            back_bundle=back_bundle, arm_transfers=arm_transfers,
        )
        for s in range(n_sites):
            if s:
                roots[s - 1], roots[s] = shift_r_b(roots[s - 1], roots[s])
            if arms[s].shape[1] == 0:
                continue
            b_s, h_s = bundles[s] if (bundles is not None and bundles[s] is not None) else (None, None)
            roots[s], arms[s], tr = update_arm_batch(
                roots[s], arms[s], gates[s], arm_rank, b_s, h_s,
                exact=arm_exacts[s],
                metric=(None if adjoint else leg_metrics[s]),
            )
            if arm_transfers is not None and b_s is not None:
                arm_transfers[s] = tr
        center = n_sites - 1
        if step == n_steps:
            roots = apply_tdvp_batch(
                roots, mpo, 0.5 * dt_e, center, back_rank, k_exp=k_exp, krylov_dim=krylov_dim,
                back_bundle=back_bundle, arm_transfers=arm_transfers,
            )
            center = 0
            if save_set is not None and step in save_set:
                saved[step] = (roots, tuple(arms))
        elif save_set is not None and step in save_set:
            r_out = apply_tdvp_batch(
                roots, mpo, 0.5 * dt_e, center, back_rank, k_exp=k_exp, krylov_dim=krylov_dim,
                back_bundle=back_bundle, arm_transfers=arm_transfers,
            )
            saved[step] = (r_out, tuple(arms))
    return saved if save_set is not None else (roots, tuple(arms))
