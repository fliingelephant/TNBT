"""Generic multi-excitation (nk, nb) comb MPS, TDVP+CBE, and Balanced Truncation.

Supports arbitrary Frenkel-exciton particle-number sectors (N_k, N_b), including
optical coherences (1, 0), ground-state bleach (0, 0), single-exciton manifold
(1, 1), and biexciton excited-state absorption (2, 1), with exact dipole-kick
MPOs, exact comb inner products, and observability-weighted balanced truncation.
"""
import math
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.linalg import solve_triangular

from tnbt import comb, gaussian, tdvp

jax.config.update('jax_enable_x64', True)

_OVERSAMPLE = 8
_CBE_OVERSAMPLE = 4


def _local_charge(l, r):
    return 2 * (r[0] - l[0]) + (r[1] - l[1])


def vacuum_network(n_sites, value=1.0):
    """Product comb root network for `value * |g><g|` in sector (0, 0)."""
    one = jnp.ones((1, 1, 1), dtype=jnp.complex128)
    val = jnp.asarray([[[value]]], dtype=jnp.complex128)
    return [{((0, 0), (0, 0)): (val if s == 0 else one)} for s in range(n_sites)]


def identity_network(n_sites, n_ex=1):
    """Exact rank-1 comb root network for sum_{|S|=n_ex} |S><S| in sector (n_ex, n_ex)."""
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
    """Complex thermal-vacuum (or custom init_vec, e.g. WH trace) arms of shape (M_s, 1, d, 1)."""
    if init_vec is None:
        return [
            jnp.zeros((len(dims), 1, dims[0], 1), dtype=jnp.complex128).at[:, 0, 0, 0].set(1.0)
            for dims in site_dims
        ]
    v = jnp.asarray(init_vec, dtype=jnp.complex128)
    return [
        jnp.broadcast_to(v[None, None, :, None], (len(dims), 1, dims[0], 1)).copy()
        for dims in site_dims
    ]


def adjoint_state(roots, arms):
    """Exact Hermitian conjugate X^H of a comb state in unwhitened Bargmann coords."""
    dag_roots = [
        {((l[1], l[0]), (r[1], r[0])): val.conj() for (l, r), val in root.items()}
        for root in roots
    ]
    dag_arms = [arm.conj() for arm in arms]
    return dag_roots, dag_arms


def kick_ket(roots, mu, create=True):
    """Apply dipole operator on the ket: mu @ X (create=True) or mu^H @ X (create=False).

    Here mu = sum_s mu_s |1_s><0_s| raises N_k -> N_k + 1, and mu^H = sum_s mu_s^* |0_s><1_s|
    lowers N_k -> N_k - 1, preserving hard-core exciton exclusion on every site.
    """
    n = len(roots)
    mu = np.asarray(mu, dtype=np.complex128)
    n_k = max(r[0] for _, r in roots[-1])
    n_k_new = n_k + 1 if create else n_k - 1
    if n_k_new < 0:
        raise ValueError('Cannot annihilate ket excitation from N_k = 0.')

    # Collect virtual bond sizes per (bond_idx, u, old_q) -> new_q
    old_bonds = [{(0, 0): 1}]
    for s in range(n):
        bd = {}
        for (_, r), val in roots[s].items():
            bd[r] = val.shape[2]
        old_bonds.append(bd)

    # For each bond s in 0..n, map (u, old_q) -> (new_q, offset, size)
    bond_map = []
    bond_dim = []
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
            # Pass-through u=0 -> u=0 and u=1 -> u=1
            for u in (0, 1):
                if (u, l) in bm_l and (u, r) in bm_r:
                    ql, ol, dl = bm_l[u, l]
                    qr, or_, dr = bm_r[u, r]
                    key = (ql, qr)
                    if key not in acc:
                        acc[key] = jnp.zeros((bd_l[ql], b_arm, bd_r[qr]), dtype=jnp.complex128)
                    acc[key] = acc[key].at[ol:ol + dl, :, or_:or_ + dr].add(val)
            # Kick transition u=0 -> u=1
            if (create and dk == 0) or ((not create) and dk == 1):
                if (0, l) in bm_l and (1, r) in bm_r:
                    ql, ol, dl = bm_l[0, l]
                    qr, or_, dr = bm_r[1, r]
                    coeff = mu[s] if create else mu[s].conj()
                    key = (ql, qr)
                    if key not in acc:
                        acc[key] = jnp.zeros((bd_l[ql], b_arm, bd_r[qr]), dtype=jnp.complex128)
                    acc[key] = acc[key].at[ol:ol + dl, :, or_:or_ + dr].add(coeff * val)
        # Drop any (ql, qr) with invalid local charge
        new_roots.append({k: v for k, v in acc.items() if k[1][0] - k[0][0] in (0, 1)})
    return new_roots


def kick_bra(roots, mu, create=True):
    """Apply dipole operator on the bra: X @ mu^H (create=True, raises N_b) or X @ mu (create=False)."""
    # (X @ mu^H)^H = mu @ X^H, and (X @ mu)^H = mu^H @ X^H!
    swapped = [{((l[1], l[0]), (r[1], r[0])): v.conj() for (l, r), v in r_s.items()} for r_s in roots]
    kicked = kick_ket(swapped, mu, create=create)
    return [{((l[1], l[0]), (r[1], r[0])): v.conj() for (l, r), v in r_s.items()} for r_s in kicked]


# --- Backbone canonicalization & cuts (complex128, general (nk, nb)) ---

@partial(jax.jit, static_argnames=('cap',))
def split_right(a, cap=math.inf):
    """Left-orthogonalize site `a` into `(q_root, bond_c)`."""
    aa, c = {}, {}
    for q in sorted({r for _, r in a}):
        keys = sorted(k for k in a if k[1] == q)
        pieces = [a[k].reshape(-1, a[k].shape[-1]) for k in keys]
        mat = jnp.concatenate(pieces, axis=0)
        if cap == math.inf:
            q_mat, r_mat = comb.qr(mat)
        else:
            left_t, right_t = comb.svd_right(mat.T.conj(), cap)
            q_mat, r_mat = right_t.T.conj(), left_t.T.conj()
        off = 0
        for k, piece in zip(keys, pieces):
            n_rows = piece.shape[0]
            aa[k] = q_mat[off:off + n_rows].reshape(a[k].shape[0], a[k].shape[1], q_mat.shape[1])
            off += n_rows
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
    """Right-orthogonalize site `b` into `(bond_c, q_root)` with optional BT `weights`."""
    c, bb = {}, {}
    for q in sorted({l for l, _ in b}):
        keys = sorted(k for k in b if k[0] == q)
        pieces = [b[k].reshape(b[k].shape[0], -1) for k in keys]
        mat = jnp.concatenate(pieces, axis=1)
        weight = None if weights is None else weights.get(q)
        left, right = comb.cut(mat, cap, weight=weight, pin_zero=False)
        off = 0
        for k, piece in zip(keys, pieces):
            n_cols = piece.shape[1]
            bb[k] = right[:, off:off + n_cols].reshape(right.shape[0], b[k].shape[1], b[k].shape[2])
            off += n_cols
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
    """Ensure every physically reachable (nk, nb) sector has bond dim >= 1 (zero-padded).

    Needed so 1-site TDVP + CBE can populate sectors that start identically zero
    (e.g. off-diagonal (0, 1) and (2, 0) bonds in O_fe(0) = mu @ I_{(1,1)}).
    """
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
    """Sweep right then left so canonical center sits at site 0."""
    roots = list(roots)
    n = len(roots)
    for s in range(n - 1):
        roots[s], roots[s + 1] = shift_right(roots[s], roots[s + 1])
    for s in range(n - 1, 0, -1):
        roots[s - 1], roots[s] = shift_left(roots[s - 1], roots[s], cap=cap)
    return roots


# --- Complex arm update (exact vacuum-pinned, optional BT bundle) ---

@partial(jax.jit, static_argnames=('charges',))
def enter_arm(root, charges):
    factors, centers = {}, []
    for ch in charges:
        keys = sorted(k for k in root if _local_charge(*k) == ch)
        pieces = [root[k].transpose(0, 2, 1).reshape(-1, root[k].shape[1]) for k in keys]
        mat = jnp.concatenate(pieces, axis=0)
        q_mat, r_mat = comb.qr(mat)
        off = 0
        for k, piece in zip(keys, pieces):
            n_rows = piece.shape[0]
            factors[k] = q_mat[off:off + n_rows]
            off += n_rows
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


@partial(jax.jit, static_argnames=('charges', 'cap'))
def advance_arm(centers, arm, gates, charges, cap=16, bundle=None, heads=None, trace_vec=None):
    """Apply conditional mode gates along one fixed-shape (M, b, d, b) complex arm via lax.scan."""
    m_cnt, b_in, phys, _ = arm.shape
    b_out = cap

    def forward(current, data):
        tensor, gate = data
        following, blocks = [], []
        for center, ch in zip(current, charges):
            sel = gate[ch]
            rows = center.shape[0]
            out_d = sel.shape[0]
            if rows * b_in * phys + rows * phys * out_d <= b_in * phys * out_d + rows * b_in * out_d:
                theta = jnp.einsum('al,ldr->adr', center, tensor)
                theta = jnp.einsum('adr,pd->apr', theta, sel)
            else:
                theta = jnp.einsum('ldr,pd->lpr', tensor, sel)
                theta = jnp.einsum('al,lpr->apr', center, theta)
            q, r = comb.qr(theta.reshape(-1, b_in))
            k = q.shape[-1]
            if k < b_in:
                q = jnp.pad(q, ((0, 0), (0, b_in - k)))
                r = jnp.pad(r, ((0, b_in - k), (0, 0)))
            following.append(r)
            blocks.append(q.reshape(rows, out_d, b_in))
        return tuple(following), tuple(blocks)

    # Mode 0 maps (rows_ch, b_in) -> (b_in, b_in); modes 1..M-1 scan at constant (b_in, b_in)!
    c_mid, branch0 = forward(centers, (arm[0], gates[0]))
    if m_cnt > 1:
        c_end, branches_rest = lax.scan(forward, c_mid, (arm[1:], gates[1:]))
    else:
        c_end, branches_rest = c_mid, None

    # Right boundary of the arm is pinned to column 0 (columns >= 1 are identically 0)
    bwd_init = tuple(jnp.pad(c[:, :1], ((0, 0), (0, b_out - 1))) for c in c_end)
    weighted = bundle is not None
    use_trace = trace_vec is not None
    t_vec_c = trace_vec.astype(jnp.complex128) if use_trace else None

    def backward(state, data):
        if weighted and use_trace:
            current, transfer, t_right = state
            block, b_tensor, head = data
        elif weighted:
            current, transfer = state
            block, b_tensor, head = data
            t_right = None
        elif use_trace:
            current, t_right = state
            block = data
        else:
            current, block = state, data
            t_right = None
        theta = tuple(jnp.einsum('adr,rb->adb', br, c) for br, c in zip(block, current))
        out_d = theta[0].shape[1]
        cols = out_d * b_out
        reading = jnp.einsum('lpk,kr->lpr', b_tensor, transfer) if weighted else None
        mat = jnp.concatenate([v.reshape(v.shape[0], cols) for v in theta], axis=0)
        weight = head @ reading.reshape(reading.shape[0], cols) if weighted else None
        if use_trace:
            t_col = jnp.outer(t_vec_c, t_right).reshape(-1)
            left, right = comb.cut_covector(mat, t_col, b_out, weight=weight)
            next_t = right @ t_col
            if next_t.shape[0] < b_out:
                next_t = jnp.pad(next_t, (0, b_out - next_t.shape[0]))
        else:
            left, right = comb.cut(mat, b_out, weight=weight, pin_zero=True)
            next_t = None
        k = right.shape[0]
        if k < b_out:
            left = jnp.pad(left, ((0, 0), (0, b_out - k)))
            right = jnp.pad(right, ((0, b_out - k), (0, 0)))
        following = []
        off = 0
        for v in theta:
            nr = v.shape[0]
            following.append(left[off:off + nr])
            off += nr
        tensor = right.reshape(b_out, out_d, b_out)
        next_tr = jnp.einsum('lpr,spr->ls', reading, tensor.conj()) if weighted else None
        if weighted and use_trace:
            return (tuple(following), next_tr, next_t), tensor
        if weighted:
            return (tuple(following), next_tr), tensor
        if use_trace:
            return (tuple(following), next_t), tensor
        return tuple(following), tensor

    def _align_root(out_c, t0, t_root, tr):
        # Complex Householder H with H @ t_root = alpha * e_0 (real alpha > 0)
        t_c = t_root.conj()  # align so row 0 of H is t_root^T / alpha -> (H @ t0)[0] contracts with t_root!
        alpha = jnp.linalg.norm(t_c)
        safe_a = jnp.where(alpha > 1e-30, alpha, 1.0)
        e0 = jnp.zeros_like(t_c).at[0].set(1.0)
        ph = jnp.where(jnp.abs(t_c[0]) > 1e-30, t_c[0] / jnp.where(jnp.abs(t_c[0]) > 1e-30, jnp.abs(t_c[0]), 1.0), 1.0)
        u = t_c + ph * alpha * e0
        un2 = jnp.vdot(u, u).real
        hh = -ph.conj() * (jnp.eye(b_out, dtype=jnp.complex128)
                           - jnp.where(un2 > 1e-30, 2.0 / jnp.where(un2 > 1e-30, un2, 1.0), 0.0)
                           * jnp.outer(u, u.conj()))
        # hh @ t_c = alpha * e0 -> hh.conj() @ t_root = alpha * e0!
        h_arm = hh.conj()
        t0_rot = jnp.einsum('ab,bdr->adr', h_arm, t0)
        t0_rot = t0_rot.at[0].set(t0_rot[0] / safe_a)
        c_rot = tuple(jnp.einsum('ra,ba->rb', c, h_arm.conj()) for c in out_c)
        c_rot = tuple(c.at[:, 0].set(c[:, 0] * safe_a) for c in c_rot)
        if tr is not None:
            tr = jnp.einsum('la,ba->lb', tr, h_arm.conj())
            tr = tr.at[:, 0].set(tr[:, 0] / safe_a)
        return c_rot, t0_rot, tr

    t_r0 = jnp.zeros((b_out,), dtype=jnp.complex128).at[0].set(1.0) if use_trace else None
    if weighted:
        tr0 = jnp.zeros((bundle.shape[1], b_out), dtype=jnp.complex128).at[0, 0].set(1.0)
        state = (bwd_init, tr0, t_r0) if use_trace else (bwd_init, tr0)
        if m_cnt > 1:
            state, rest_tensors = lax.scan(
                backward, state, (branches_rest, bundle[1:], heads[1:]), reverse=True,
            )
            state_end, tensor0 = backward(state, (branch0, bundle[0], heads[0]))
        else:
            state_end, tensor0 = backward(state, (branch0, bundle[0], heads[0]))
            rest_tensors = None
        if use_trace:
            out_centers, transfer, t_root = state_end
            out_centers, tensor0, transfer = _align_root(out_centers, tensor0, t_root, transfer)
        else:
            out_centers, transfer = state_end
        updated = jnp.concatenate((tensor0[None], rest_tensors), axis=0) if m_cnt > 1 else tensor0[None]
        return out_centers, updated, transfer

    state = (bwd_init, t_r0) if use_trace else bwd_init
    if m_cnt > 1:
        state, rest_tensors = lax.scan(backward, state, branches_rest, reverse=True)
        state_end, tensor0 = backward(state, branch0)
    else:
        state_end, tensor0 = backward(state, branch0)
        rest_tensors = None
    if use_trace:
        out_centers, t_root = state_end
        out_centers, tensor0, _ = _align_root(out_centers, tensor0, t_root, None)
    else:
        out_centers = state_end
    updated = jnp.concatenate((tensor0[None], rest_tensors), axis=0) if m_cnt > 1 else tensor0[None]
    return out_centers, updated, None


def update_arm(root, arm, gates, cap=16, bundle=None, heads=None, trace_vec=None):
    charges = tuple(sorted({_local_charge(l, r) for l, r in root}))
    factors, centers = enter_arm(root, charges)
    centers, updated, transfer = advance_arm(centers, arm, gates, charges, cap, bundle, heads, trace_vec)
    return leave_arm(root, factors, centers, charges), updated, transfer


# --- General complex 1-site TDVP + CBE for -i (H_ket X - X H_bra) ---

def build_mpo(hamiltonian, tol=1e-13):
    """Exact SVD-compressed single-particle MPO for H_e (cm^-1) WITHOUT trace shift."""
    h = np.asarray(hamiltonian)
    h = (h.astype(np.complex128) if np.iscomplexobj(h) else h.astype(np.float64)) * gaussian.CM_TO_RAD_FS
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


_LOCAL_MPO_TRANS = {
    (0, 0): ((0, 0), (1, 1), (2, 2), (3, 3)),
    (1, 1): ((0, 0), (1, 1), (2, 2), (3, 3), (0, 3)),
    (1, 0): ((0, 2), (1, 3)),
    (0, 1): ((0, 1), (2, 3)),
}


@partial(jax.jit, static_argnames=('leg',))
def _update_left_env(left_env, root, w_site, leg):
    """Advance left MPO environment for ket (leg=0) or bra (leg=1).

    Keys in `left_env` are `(m, q_out, q_in)` for `m in (1, 2, 3)`; `m=0` is exact
    identity on `q_out == q_in` and omitted.
    """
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
                wb = w_site[ml, mr]
                if leg == 1:
                    wb = wb.conj()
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
    """Advance right MPO environment for ket (leg=0) or bra (leg=1).

    Keys in `right_env` are `(m, q_out, q_in)` for `m in (0, 1, 2)`; `m=3` is exact
    identity on `q_out == q_in` and omitted.
    """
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
                wb = w_site[ml, mr]
                if leg == 1:
                    wb = wb.conj()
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
    for qo, target in c.items():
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


def _hermitian_lanczos_expm(h_matvec, x0, dt, krylov_dim):
    """Exact complex Lanczos exp(-i * dt * H_eff) x0 for Hermitian H_eff."""
    leaves0, treedef = jax.tree_util.tree_flatten(x0)

    def _dot(a, b):
        return sum(jnp.sum(u.conj() * v) for u, v in zip(a, b))

    norm0 = jnp.sqrt(jnp.maximum(_dot(leaves0, leaves0).real, 0.0))
    safe_n0 = jnp.where(norm0 > 0.0, norm0, 1.0)
    v0 = [jnp.where(norm0 > 0.0, l / safe_n0, jnp.zeros_like(l)) for l in leaves0]
    basis = [jnp.zeros((krylov_dim,) + l.shape, dtype=l.dtype).at[0].set(v) for l, v in zip(leaves0, v0)]
    alphas = jnp.zeros((krylov_dim,), dtype=jnp.float64)
    betas = jnp.zeros((krylov_dim - 1,), dtype=jnp.float64)

    def step(carry, j):
        v_cur, v_prev, beta_prev, b_buf, a_buf, bt_buf = carry
        w = jax.tree_util.tree_leaves(h_matvec(jax.tree_util.tree_unflatten(treedef, v_cur)))
        w = [wi - beta_prev * pi for wi, pi in zip(w, v_prev)]
        alpha = _dot(v_cur, w).real
        w = [wi - alpha * ci for wi, ci in zip(w, v_cur)]
        # Full reorthogonalization against existing basis vectors 0..j
        mask = (jnp.arange(krylov_dim) <= j).astype(jnp.float64)
        overlaps = sum(
            jnp.tensordot(buf.conj(), wi, axes=wi.ndim) for buf, wi in zip(b_buf, w)
        ) * mask
        w = [wi - jnp.tensordot(overlaps, buf, axes=1) for wi, buf in zip(w, b_buf)]
        beta = jnp.sqrt(jnp.maximum(_dot(w, w).real, 0.0))
        active = beta > 1e-14
        safe_b = jnp.where(active, beta, 1.0)
        v_next = [jnp.where(active, wi / safe_b, jnp.zeros_like(wi)) for wi in w]
        beta_eff = jnp.where(active, beta, 0.0)
        a_buf = a_buf.at[j].set(alpha)
        bt_buf = bt_buf.at[j].set(beta_eff)
        b_buf = [buf.at[j + 1].set(vn) for buf, vn in zip(b_buf, v_next)]
        return (v_next, v_cur, beta_eff, b_buf, a_buf, bt_buf), None

    zeros_v = [jnp.zeros_like(l) for l in leaves0]
    (v_last, v_prev, beta_last, basis, alphas, betas), _ = lax.scan(
        step, (v0, zeros_v, jnp.asarray(0.0), basis, alphas, betas), jnp.arange(krylov_dim - 1),
    )
    w_last = jax.tree_util.tree_leaves(h_matvec(jax.tree_util.tree_unflatten(treedef, v_last)))
    w_last = [wi - beta_last * pi for wi, pi in zip(w_last, v_prev)]
    alphas = alphas.at[-1].set(_dot(v_last, w_last).real)

    tridiag = jnp.diag(alphas) + jnp.diag(betas, 1) + jnp.diag(betas, -1)
    evals, evecs = jnp.linalg.eigh(tridiag)
    coeffs = evecs @ (jnp.exp(-1j * dt * evals) * evecs[0, :].conj())
    out_leaves = [norm0 * jnp.tensordot(coeffs, buf, axes=1) for buf in basis]
    return jax.tree_util.tree_unflatten(treedef, out_leaves)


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
            if a is None and b is None:
                out[k] = jnp.zeros_like(x[k])
            elif a is None:
                out[k] = b
            elif b is None:
                out[k] = a
            else:
                out[k] = a + b
        return out

    return _hermitian_lanczos_expm(h_mv, root, dt, krylov_dim)


@partial(jax.jit, static_argnames=('krylov_dim', 'use_ket', 'use_bra'))
def _evolve_bond(bond, lk, lb, rk, rb, dt, krylov_dim, use_ket, use_bra):
    keys = tuple(sorted(bond))

    def h_mv(c):
        yk = _apply_bond_leg(c, lk, rk, 0, 1.0) if use_ket else {}
        yb = _apply_bond_leg(c, lb, rb, 1, -1.0) if use_bra else {}
        out = {}
        for k in keys:
            a, b = yk.get(k), yb.get(k)
            if a is None and b is None:
                out[k] = jnp.zeros_like(c[k])
            elif a is None:
                out[k] = b
            elif b is None:
                out[k] = a
            else:
                out[k] = a + b
        return out

    return _hermitian_lanczos_expm(h_mv, bond, dt, krylov_dim)


def _right_hop_factor_leg(root_r, w_r, env_r_next, q_out, r_in, m_mid, leg):
    other = 1 - leg
    pieces = []
    for (r_k, rr_in), b_block in root_r.items():
        if r_k != r_in:
            continue
        dni = rr_in[leg] - r_in[leg]
        for dno in (0, 1):
            rr_out = (q_out[0] + dno, q_out[1] + (rr_in[1] - r_in[1])) if leg == 0 else (
                q_out[0] + (rr_in[0] - r_in[0]), q_out[1] + dno)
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
    rmat = jnp.concatenate(pieces, axis=1)
    vals, vecs = jnp.linalg.eigh(rmat @ rmat.conj().T)
    return vecs * jnp.sqrt(jnp.clip(vals, 0.0))[None, :]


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
    """Generic complex Controlled Bond Expansion on bond (site | site+1)."""
    q_root, c_base = split_right(root_l, cap=math.inf)
    aa, c = {}, {}
    for q in sorted({r for _, r in root_l}):
        row_keys = tuple(sorted(l for l, r in root_l if r == q))
        pieces = [q_root[l, q].reshape(-1, q_root[l, q].shape[-1]) for l in row_keys]
        q_l = jnp.concatenate(pieces, axis=0)
        r_mat = c_base[q]
        rows_q, b_cur = q_l.shape
        # Jump directly to cap + k_exp on the first step to avoid multi-step shape churn / recompilation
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
            key = jax.random.PRNGKey(seed + 17 * q[0] + 3 * q[1])
            u_exp = tdvp._orthogonal_expand(q_l, cand, k_add, key)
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


def apply_tdvp(
    roots, mpo, duration_fs, center, cap=16, *,
    k_exp=2, krylov_dim=6, back_bundle=None, arm_transfers=None,
):
    """Symmetric 2nd-order 1-site TDVP+CBE for -i(H_ket X - X H_bra) in any (N_k, N_b)."""
    n = len(roots)
    roots = list(roots)
    if n == 1:
        return roots
    n_k = max(r[0] for _, r in roots[-1])
    n_b = max(r[1] for _, r in roots[-1])
    use_ket, use_bra = n_k > 0, n_b > 0
    if not use_ket and not use_bra:
        return roots

    while center > 0:
        roots[center - 1], roots[center] = shift_left(roots[center - 1], roots[center])
        center -= 1

    rk = [{}] * (n + 1)
    rb = [{}] * (n + 1)
    for s in range(n - 1, 0, -1):
        if use_ket:
            rk[s] = _update_right_env(rk[s + 1], roots[s], mpo[s], 0)
        if use_bra:
            rb[s] = _update_right_env(rb[s + 1], roots[s], mpo[s], 1)

    half_dt = jnp.asarray(0.5 * duration_fs, dtype=jnp.float64)
    lk = [{}] * (n + 1)
    lb = [{}] * (n + 1)
    use_bt = back_bundle is not None and arm_transfers is not None
    back_tensors, back_heads = back_bundle if use_bt else (None, None)

    for s in range(n):
        roots[s] = _evolve_site(roots[s], lk[s], lb[s], mpo[s], rk[s + 1], rb[s + 1], half_dt, krylov_dim, use_ket, use_bra)
        if s < n - 1:
            if k_exp > 0:
                roots[s], bond = expand_bond_cbe(
                    roots[s], roots[s + 1], mpo[s], mpo[s + 1],
                    lk[s], lb[s], rk[s + 2], rb[s + 2], cap, k_exp, jnp.asarray(101 * s, dtype=jnp.int32), use_ket, use_bra,
                )
            else:
                roots[s], bond = split_right(roots[s])
            if use_ket:
                lk[s + 1] = _update_left_env(lk[s], roots[s], mpo[s], 0)
            if use_bra:
                lb[s + 1] = _update_left_env(lb[s], roots[s], mpo[s], 1)
            bond = _evolve_bond(bond, lk[s + 1], lb[s + 1], rk[s + 1], rb[s + 1], -half_dt, krylov_dim, use_ket, use_bra)
            roots[s + 1] = absorb_left(bond, roots[s + 1])

    q_end = (n_k, n_b)
    transfer_back = {q_end: jnp.ones((1, 1), dtype=jnp.complex128)} if use_bt else None
    for s in range(n - 1, -1, -1):
        roots[s] = _evolve_site(roots[s], lk[s], lb[s], mpo[s], rk[s + 1], rb[s + 1], half_dt, krylov_dim, use_ket, use_bra)
        if s > 0:
            if use_bt and back_tensors[s] is not None:
                reading, weights = _backbone_step_prep(back_tensors[s], back_heads[s], arm_transfers[s], transfer_back)
            else:
                reading, weights = None, None
            bond, roots[s] = split_left(roots[s], cap=cap, weights=weights)
            if use_bt and reading is not None:
                transfer_back = _backbone_carry(reading, roots[s])
            if use_ket:
                rk[s] = _update_right_env(rk[s + 1], roots[s], mpo[s], 0)
            if use_bra:
                rb[s] = _update_right_env(rb[s + 1], roots[s], mpo[s], 1)
            bond = _evolve_bond(bond, lk[s], lb[s], rk[s], rb[s], -half_dt, krylov_dim, use_ket, use_bra)
            roots[s - 1] = absorb_right(roots[s - 1], bond)
    return roots


# --- Exact comb inner product (scan-based & batched over t3) ---

@jax.jit
def _arm_overlap(bra_arm, ket_arm, metric_mats=None):
    """Exact inner product <bra_arm | M | ket_arm> -> (b_bra, b_ket) via lax.scan."""
    if metric_mats is not None:
        ket_arm = jnp.einsum('mpq,mlqr->mlpr', metric_mats, ket_arm)
    ov = jnp.zeros((bra_arm.shape[1], ket_arm.shape[1]), dtype=jnp.complex128).at[0, 0].set(1.0)

    def step(carry, data):
        b_t, k_t = data
        tmp = jnp.einsum('adr,kr->adk', k_t, carry)
        return jnp.einsum('bdk,adk->ba', b_t.conj(), tmp), None

    ov, _ = lax.scan(step, ov, (bra_arm, ket_arm), reverse=True)
    return ov


def comb_inner(bra_roots, bra_arms, ket_roots, ket_arms, bra_inv=None, ket_inv=None):
    """Exact Hilbert-Schmidt inner product <O | rho> = Tr(O^H rho) of two comb states."""
    n = len(ket_roots)
    env = {(0, 0): jnp.ones((1, 1), dtype=jnp.complex128)}
    for s in range(n):
        if bra_inv is not None or ket_inv is not None:
            m_cnt, _, d, _ = ket_arms[s].shape
            eye_m = jnp.broadcast_to(jnp.eye(d, dtype=jnp.complex128), (m_cnt, d, d))
            b_m = bra_inv[s].conj().swapaxes(-1, -2) if bra_inv is not None else eye_m
            k_m = ket_inv[s] if ket_inv is not None else eye_m
            m_mats = b_m @ k_m
        else:
            m_mats = None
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


def prepare_bra_batch(state_list, bra_inv=None, ket_inv=None):
    """Pack a sequence of backward comb states `(roots, arms)` for batched `comb_inner`.

    Pre-applies `M^H = ket_inv^H @ bra_inv` onto `bra` arms ONCE and stores arms
    directly in `(M, T, b_bra, d, b_bra)` layout so `batch_comb_inner` runs a single
    zero-copy reverse `lax.scan` over `M`.
    """
    n = len(state_list[0][0])
    q_end = next(iter(state_list[0][0][-1]))[1]
    bd = [{(0, 0): 1}] + [{} for _ in range(n - 1)] + [{q_end: 1}]
    arm_b = [1] * n
    for roots, arms in state_list:
        for s in range(n):
            for (_, r), v in roots[s].items():
                bd[s + 1][r] = max(bd[s + 1].get(r, 1), v.shape[2])
            arm_b[s] = max(arm_b[s], arms[s].shape[1])

    roots_batch = []
    arms_batch = []
    for s in range(n):
        keys = sorted({k for roots, _ in state_list for k in roots[s]})
        r_site = {}
        for l, r in keys:
            dl, dr = bd[s][l], bd[s + 1][r]
            arrs = []
            for roots, _ in state_list:
                if (l, r) in roots[s]:
                    v = roots[s][l, r]
                    arrs.append(jnp.pad(
                        v, ((0, dl - v.shape[0]), (0, arm_b[s] - v.shape[1]), (0, dr - v.shape[2])),
                    ))
                else:
                    arrs.append(jnp.zeros((dl, arm_b[s], dr), dtype=jnp.complex128))
            r_site[l, r] = jnp.stack(arrs, axis=0)
        roots_batch.append(r_site)

        m_cnt, _, d, _ = state_list[0][1][s].shape
        if bra_inv is not None or ket_inv is not None:
            eye_m = jnp.broadcast_to(jnp.eye(d, dtype=jnp.complex128), (m_cnt, d, d))
            k_h = ket_inv[s].conj().swapaxes(-1, -2) if ket_inv is not None else eye_m
            b_i = bra_inv[s] if bra_inv is not None else eye_m
            m_adj = k_h @ b_i
        else:
            m_adj = None

        a_list = []
        for _, arms in state_list:
            b_cur = arms[s].shape[1]
            padded = _pad_arm(arms[s], arm_b[s]) if b_cur < arm_b[s] else arms[s]
            if m_adj is not None:
                padded = jnp.einsum('mpq,mlqr->mlpr', m_adj, padded)
            a_list.append(padded)
        # Store as (M, T, b_bra, d, b_bra) for direct zero-transpose lax.scan!
        arms_batch.append(jnp.stack(a_list, axis=1))
    return tuple(roots_batch), tuple(arms_batch)


@jax.jit
def _arm_overlap_batch_site(bra_site_arms, ket_arm):
    """Vectorized overlap (T, b_bra, b_ket) over all T backward states via one lax.scan."""
    t_len, b_bra = bra_site_arms.shape[1], bra_site_arms.shape[2]
    b_ket = ket_arm.shape[1]
    ov = jnp.zeros((t_len, b_bra, b_ket), dtype=jnp.complex128).at[:, 0, 0].set(1.0)

    def step(carry, data):
        b_t, k_t = data  # b_t: (T, b_bra, d, b_bra), k_t: (b_ket, d, b_ket)
        tmp = jnp.einsum('adr,tkr->tadk', k_t, carry)
        return jnp.einsum('tbdk,tadk->tba', b_t.conj(), tmp), None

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
            lambda c, a, g, b, h: advance_arm(c, a, g, charges, cap, b, h),
            in_axes=(0, 0, None, None, None),
        ))
    else:
        ad = jax.jit(jax.vmap(
            lambda c, a, g: advance_arm(c, a, g, charges, cap),
            in_axes=(0, 0, None),
        ))
    return en, ad, lv


def update_arm_batch(root, arm, gates, cap=16, bundle=None, heads=None):
    charges = tuple(sorted({_local_charge(l, r) for l, r in root}))
    en, ad, lv = _v_arm_ops(charges, cap, bundle is not None)
    factors, centers = en(root)
    if bundle is not None:
        centers, updated, transfer = ad(centers, arm, gates, bundle, heads)
    else:
        centers, updated, transfer = ad(centers, arm, gates)
    return lv(root, factors, centers), updated, transfer


def apply_tdvp_batch(
    roots, mpo, duration_fs, center, cap=16, *,
    k_exp=2, krylov_dim=6, back_bundle=None, arm_transfers=None,
):
    """Vectorized (`jax.vmap`) 2nd-order 1-site TDVP+CBE over leading batch axis `B`."""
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
    """Evaluate <O_t | rho_b> for all B ket states and T backward states -> (B, T)."""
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


def stack_states(state_list, arm_rank=None):
    """Canonicalize, ensure sectors, pad to common bond dims, and stack into leading batch axis `B`."""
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
        arms_b.append(jnp.stack([_pad_arm(arms[s], arm_b[s]) for _, arms in canon], axis=0))
    return roots_b, tuple(arms_b)


def evolve_states_batch(
    roots_b, arms_b, hamiltonian, bath, n_steps, step_fs, *,
    degree=6, arm_rank=16, back_rank=16, k_exp=2, krylov_dim=6,
    adjoint=False, fut=None, save_steps=None, prebuilt=None,
):
    """Vectorized (`jax.vmap`) Strang evolution for a stacked batch `(roots_b, arms_b)` of size `B`."""
    n_sites = hamiltonian.shape[0]
    if prebuilt is None:
        prebuilt = prepare_propagator(hamiltonian, bath, step_fs, degree=degree)
    mpo = prebuilt['mpo']
    raw_gates = prebuilt['gates_bwd'] if adjoint else prebuilt['gates_fwd']

    whitening = None if fut is None else fut['whitening']
    inverse = None if fut is None else fut['inverse']
    bundles = None if fut is None else fut['bundles']
    back_bundle = None if fut is None else fut['back_bundle']

    gates = []
    arms = list(arms_b)
    for s in range(n_sites):
        g_s = raw_gates[s]
        if whitening is not None:
            g_s = whitening[s][:, None] @ (g_s @ inverse[s][:, None])
            arms[s] = jnp.einsum('mpq,bmlqr->bmlpr', whitening[s], arms[s])
        gates.append(g_s)
    gates = tuple(gates)

    roots = list(roots_b)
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

    pending_half = False
    center = 0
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
            center = 0
            pending_half = False
            if save_set is not None and step in save_set:
                saved[step] = (roots, tuple(arms))
        else:
            pending_half = True

    if save_set is not None:
        return saved, inverse
    return (roots, tuple(arms)), inverse


def batch_comb_inner(bra_batch, ket_roots, ket_arms):
    """Evaluate <O_t | rho> for all T packed backward states in ONE vectorized pass."""
    roots_batch, arms_batch = bra_batch
    t_len = arms_batch[0].shape[1]
    env = {(0, 0): jnp.ones((t_len, 1, 1), dtype=jnp.complex128)}
    for s in range(len(ket_roots)):
        arm_ov = _arm_overlap_batch_site(arms_batch[s], ket_arms[s])
        env = _backbone_batch_step(env, roots_batch[s], ket_roots[s], arm_ov)
    if not env:
        return jnp.zeros((t_len,), dtype=jnp.complex128)
    return sum(v[:, 0, 0] for v in env.values())


# --- Complex Balanced Truncation (observability Gramian Q, whitening, bundles) ---

@partial(jax.jit, static_argnames=('pad_bond',))
def _root_grams(roots, pad_bond):
    """Exact Hermitian PSD root Gram matrices G_s[i, j] = sum Z_s[:,i,:]^* Z_s[:,j,:]."""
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


def _pad_arm(arm, bond):
    b = arm.shape[1]
    if b == bond:
        return arm
    return jnp.pad(arm, ((0, 0), (0, bond - b), (0, 0), (0, bond - b)))


@jax.jit
def _mode_marginals(padded, gram):
    scalar, bond = padded[:, :, 0, :], padded.shape[1]
    _, prefix = lax.scan(lambda m, p: (m @ p, m), jnp.eye(bond, dtype=padded.dtype), scalar)
    vectors = jnp.einsum('mil,mla->mai', prefix, padded[:, :, :, 0])
    # Exact Hermitian PSD marginal M_m[a, b] = sum O_a O_b^* = sum_{i,j} v[m,a,j] G[i,j] v[m,b,i]^*
    # so that x^H M_m x = |<O | x>|^2 = |O^H x|^2 for genuinely complex bra states O!
    return jnp.einsum('mai,mbi->mab', jnp.einsum('maj,ij->mai', vectors, gram), vectors.conj())


@jax.jit
def _whiten_metric_complex(metric, reg=1e-4):
    """Upper-triangular complex Cholesky whitening W on [1:, 1:] with W[0,0]=1."""
    dim = metric.shape[-1]
    mem = 0.5 * (metric[:, 1:, 1:] + metric[:, 1:, 1:].conj().swapaxes(-1, -2))
    vals, vecs = jnp.linalg.eigh(mem)
    psd = jnp.einsum('mik,mk,mjk->mij', vecs, jnp.maximum(vals, 0.0), vecs.conj())
    eye_m = jnp.eye(dim - 1, dtype=jnp.complex128)
    reg_m = psd + reg * eye_m[None]
    upper = jnp.linalg.cholesky(reg_m).conj().swapaxes(-1, -2)
    id_b = jnp.broadcast_to(eye_m, upper.shape)
    inv_u = jax.vmap(lambda a, b: solve_triangular(a, b, lower=False))(upper, id_b)
    eye_f = jnp.broadcast_to(jnp.eye(dim, dtype=jnp.complex128), metric.shape)
    w = eye_f.at[:, 1:, 1:].set(upper)
    w_inv = eye_f.at[:, 1:, 1:].set(inv_u)
    return w, w_inv


@partial(jax.jit, static_argnames=('cap',))
def _compress_arm_bundle(arms, grams, tests, cap):
    """Complex observability arm bundle compression (exact Hermitian Gramian)."""
    _, terms, bond, dim, _ = arms.shape
    grams = grams.at[:, 0, :].set(0.0).at[:, :, 0].set(0.0)

    def left_scan(gram, tensors):
        moved = jnp.einsum('tij,tjps->tips', gram, tensors)
        return jnp.einsum('tipr,tips->trs', tensors.conj(), moved), gram

    _, lefts = lax.scan(left_scan, grams, arms)

    def right_sweep(overlap, data):
        tensors, gram, test = data
        tails = jnp.einsum('tipr,trk->tipk', tensors, overlap).reshape(terms, bond, dim * cap)
        weighted = jnp.einsum('tij,tjc->tic', gram, tails)
        sketch = jnp.einsum('tic,tiq->cq', tails.conj(), jnp.einsum('tic,cq->tiq', weighted, test))
        frame, _ = comb.qr(sketch)
        reduced = jnp.einsum('tic,cq->tiq', tails, frame)
        core = jnp.einsum('tiq,tis->qs', reduced.conj(), jnp.einsum('tij,tjs->tis', gram, reduced))
        _, vecs = jnp.linalg.eigh(0.5 * (core + core.conj().T))
        top = vecs[:, ::-1][:, :cap]
        basis = (frame @ top).conj().T.reshape(cap, dim, cap)
        return jnp.einsum('tiq,qk->tik', reduced, top), basis

    start = jnp.zeros((terms, bond, cap), dtype=jnp.complex128).at[:, 0, 0].set(1.0)
    overlap, tensors = lax.scan(right_sweep, start, (arms, lefts, tests), reverse=True)
    weight = jnp.einsum('tik,til->kl', overlap.conj(), jnp.einsum('tij,tjl->til', grams, overlap))
    weight = 0.5 * (weight + weight.conj().T)
    return tensors, weight, overlap


@jax.jit
def _bundle_heads_complex(tensors, weight):
    def step(gram, tensor):
        vals, vecs = jnp.linalg.eigh(0.5 * (gram + gram.conj().T))
        factor = jnp.sqrt(jnp.clip(vals, 0.0))[:, None] * vecs.conj().T
        scalar = tensor[:, 0, :]
        return scalar.conj().T @ gram @ scalar, factor

    _, factors = lax.scan(step, weight, tensors)
    return factors


def _pad_and_project_root_complex(root, arm_overlap, left_dims, right_dims):
    """Project one backward site root onto (e_0, arm_bundle) and pad per-charge bonds."""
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
                out[l, r] = jnp.pad(
                    proj, ((0, dl - proj.shape[0]), (0, 0), (0, dr - proj.shape[2])),
                )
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
        cols = tails.shape[2]
        rank = min(cap, cols)
        gram_l = left_grams[q]
        if cols <= cap:
            basis = jnp.eye(cols, dtype=jnp.complex128)
            ov = tails
        else:
            sketch_dim = min(cols, rank + _OVERSAMPLE)
            key = jax.random.PRNGKey(seed + 41 * site + 7 * q[0] + q[1])
            rw = jax.random.normal(key, (2, cols, sketch_dim), dtype=jnp.float64)
            omega = lax.complex(rw[0], rw[1])
            weighted = jnp.einsum('tab,tbc->tac', gram_l, tails)
            sketch = jnp.einsum('tac,taq->cq', tails.conj(), jnp.einsum('tac,cq->taq', weighted, omega))
            frame, _ = comb.qr(sketch)
            reduced = jnp.einsum('tac,cq->taq', tails, frame)
            core_mat = jnp.einsum('taq,tas->qs', reduced.conj(),
                                  jnp.einsum('tab,tbs->tas', gram_l, reduced))
            _, vecs = jnp.linalg.eigh(0.5 * (core_mat + core_mat.conj().T))
            top = vecs[:, ::-1][:, :rank]
            basis = (frame @ top).conj().T
            ov = jnp.einsum('taq,qk->tak', reduced, top)
        h_gram = jnp.einsum('tak,tal->kl', ov.conj(), jnp.einsum('tab,tbl->tal', gram_l, ov))
        vals, vecs = jnp.linalg.eigh(0.5 * (h_gram + h_gram.conj().T))
        heads[q] = jnp.sqrt(jnp.clip(vals, 0.0))[:, None] * vecs.conj().T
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
    back_tensors = [None] * n
    back_heads = [None] * n
    overlap = {q_end: jnp.ones((terms, 1, 1), dtype=jnp.complex128)}
    for s in range(n - 1, 0, -1):
        back_tensors[s], back_heads[s], overlap = _compress_backbone_site_complex(
            proj_roots[s], left_grams[s], overlap, s, cap, seed,
        )
    return tuple(back_tensors), tuple(back_heads)


def build_metric_from_states(
    state_list, mode_counts, *, metric='full', bundle_rank=16, backbone_bt=True,
    backbone_bundle_rank=16, guide_inv=None, real_whitening=False, preset_whitening=None,
    skip_whitening=False, seed=0,
):
    """Build whitening + arm bundles (+ optional backbone bundle) from backward `(roots, arms)`.

    If `state_list` lives in `guide`-whitened right-canonical coordinates (inverse `guide_inv`),
    keep arms right-canonical throughout marginal & bundle compression and compose `guide_inv`
    into the final coordinate map (exact complex analogue of `future.build_future`).
    """
    if metric == 'plain' or not state_list:
        return dict(whitening=None, inverse=None, bundles=None, back_bundle=None, bundle_rank=None)
    n_sites = len(mode_counts)
    dim = state_list[0][1][0].shape[2]
    pad_b = max(
        max(v.shape[1] for v in r_s.values())
        for roots, _ in state_list for r_s in roots
    )
    need_whiten = (preset_whitening is None) and (not skip_whitening)
    total = [jnp.zeros((m, dim, dim), dtype=jnp.complex128) for m in mode_counts] if need_whiten else None
    active_vac = [jnp.asarray(0.0, dtype=jnp.float64) for _ in mode_counts] if need_whiten else None
    with_bundles = metric == 'full'
    with_backbone = with_bundles and backbone_bt and n_sites > 1
    terms = [([], []) for _ in range(n_sites)] if with_bundles else None
    root_terms = [[] for _ in range(n_sites)] if with_backbone else None

    for roots, arms in state_list:
        grams, av = _root_grams(roots, pad_b)
        for s in range(n_sites):
            padded = _pad_arm(arms[s], pad_b)
            if need_whiten:
                marg = _mode_marginals(padded, grams[s])
                total[s] = total[s] + marg
                active_vac[s] = active_vac[s] + av[s]
            if with_bundles:
                terms[s][0].append(padded)
                terms[s][1].append(grams[s])
            if with_backbone:
                root_terms[s].append(roots[s])

    if skip_whitening:
        whitening, inverse = None, None
    elif not need_whiten:
        whitening, inverse = preset_whitening
    else:
        whitening, inverse = [], []
        for s in range(n_sites):
            site_total = total[s]
            if guide_inv is not None:
                gi = guide_inv[s]
                site_total = jnp.einsum('maq,mqr,mbr->mab', gi, site_total, gi.conj())
            if real_whitening:
                site_total = site_total.real.astype(jnp.complex128)
            vac = jnp.maximum(active_vac[s], 1e-30)
            w, w_inv = _whiten_metric_complex(site_total / vac)
            whitening.append(w)
            inverse.append(w_inv)

    bundles = None
    back_bundle = None
    if with_bundles:
        bundles = []
        bond_dims = None
        if with_backbone:
            q_end = next(iter(state_list[0][0][-1]))[1]
            bond_dims = [{(0, 0): 1}] + [{} for _ in range(n_sites - 1)] + [{q_end: 1}]
            for s in range(n_sites - 1):
                for r_t in root_terms[s]:
                    for (_, r), v in r_t.items():
                        bond_dims[s + 1][r] = max(bond_dims[s + 1].get(r, 0), v.shape[2])
        proj_roots = [] if with_backbone else None
        for s in range(n_sites):
            m = mode_counts[s]
            key = jax.random.PRNGKey(seed + 13 * s)
            rw = jax.random.normal(key, (2, m, dim * bundle_rank, bundle_rank + _OVERSAMPLE), dtype=jnp.float64)
            tests = lax.complex(rw[0], rw[1])
            tensors, weight, arm_overlap = _compress_arm_bundle(
                jnp.stack(terms[s][0], axis=1), jnp.stack(terms[s][1]), tests, bundle_rank,
            )
            factors = _bundle_heads_complex(tensors, weight)
            # Pull bundle into whitened coordinates x' = W x via (guide_inv^T @ W^{-1}^*)
            if inverse is not None:
                if guide_inv is not None:
                    coord_inv = jnp.einsum('mnq,mnp->mqp', guide_inv[s], inverse[s].conj())
                else:
                    coord_inv = inverse[s].conj()
                tensors = jnp.einsum('mlnk,mnp->mlpk', tensors, coord_inv)
            elif guide_inv is not None:
                tensors = jnp.einsum('mlnk,mnq->mlqk', tensors, guide_inv[s])
            tensors = tensors.at[-1, :, :, 1:].set(0.0)
            bundles.append((tensors, factors))
            if with_backbone:
                projected = [
                    _pad_and_project_root_complex(r_t, arm_overlap[t], bond_dims[s], bond_dims[s + 1])
                    for t, r_t in enumerate(root_terms[s])
                ]
                proj_roots.append({
                    k: jnp.stack([item[k] for item in projected], axis=0)
                    for k in projected[0]
                })
        if with_backbone:
            back_bundle = _compress_backbone_complex(proj_roots, backbone_bundle_rank, seed=seed)

    return dict(
        whitening=whitening, inverse=inverse, bundles=bundles,
        back_bundle=back_bundle, bundle_rank=(bundle_rank if with_bundles else None),
    )


# --- Prebuilt propagator & merged-Strang generic state evolution ---

def prepare_propagator(hamiltonian, bath, step_fs, degree=6, basis='bargmann'):
    """Prebuild MPO and forward/adjoint mode gates once for repeated evolutions."""
    n_sites = hamiltonian.shape[0]
    raw_baths, shared = gaussian.normalize_bath(bath, n_sites)
    site_params = [gaussian.bath_parameters(raw) for raw in raw_baths]
    mode_counts = [site_params[0].shape[0]] * n_sites if shared else [p.shape[0] for p in site_params]
    dim = (degree + 1) * (degree + 2) // 2
    site_dims = tuple(tuple(dim for _ in range(m)) for m in mode_counts)
    mpo = build_mpo(hamiltonian)
    step_arr = jnp.asarray(step_fs, dtype=jnp.float64)
    gate_fn = gaussian.wh_mode_gates if basis == 'wh' else gaussian.mode_gates
    trace_vec = gaussian.wh_trace_vector(degree) if basis == 'wh' else None
    if shared:
        gf = [gate_fn(site_params[0], step_arr, degree, adjoint=False)] * n_sites
        gb = [gate_fn(site_params[0], step_arr, degree, adjoint=True)] * n_sites
    else:
        gf = [gate_fn(p, step_arr, degree, adjoint=False) for p in site_params]
        gb = [gate_fn(p, step_arr, degree, adjoint=True) for p in site_params]
    return dict(
        mpo=mpo, gates_fwd=gf, gates_bwd=gb, mode_counts=mode_counts,
        site_dims=site_dims, site_params=site_params, shared=shared,
        basis=basis, trace_vec=trace_vec,
    )


def evolve_state(
    roots0, arms0, hamiltonian, bath, n_steps, step_fs, *,
    degree=6, arm_rank=16, back_rank=16, k_exp=2, krylov_dim=6,
    adjoint=False, fut=None, save_steps=None, prebuilt=None, basis='bargmann',
):
    """Evolve a comb state `(roots0, arms0)` for `n_steps` symmetric Strang steps.

    Merges adjacent U(dt/2) half-steps into a single U(dt) across unsaved interior
    steps (halving TDVP work while remaining mathematically identical to S^k).
    """
    n_sites = hamiltonian.shape[0]
    if prebuilt is None:
        prebuilt = prepare_propagator(hamiltonian, bath, step_fs, degree=degree, basis=basis)
    mpo = prebuilt['mpo']
    raw_gates = prebuilt['gates_bwd'] if adjoint else prebuilt['gates_fwd']
    t_vec = None if (adjoint or prebuilt.get('basis', 'bargmann') != 'wh') else prebuilt['trace_vec']

    whitening = None if fut is None else fut['whitening']
    inverse = None if fut is None else fut['inverse']
    bundles = None if fut is None else fut['bundles']
    back_bundle = None if fut is None else fut['back_bundle']

    gates = []
    arms = list(arms0)
    for s in range(n_sites):
        g_s = raw_gates[s]
        if whitening is not None:
            g_s = whitening[s][:, None] @ (g_s @ inverse[s][:, None])
            arms[s] = jnp.einsum('mpq,mlqr->mlpr', whitening[s], arms[s])
        gates.append(g_s)
    gates = tuple(gates)

    roots = canonicalize(ensure_sectors(roots0))
    # Pad arms and root arm-legs to arm_rank ONCE on entry so shapes never drift across steps!
    for s in range(n_sites):
        b_cur = arms[s].shape[1]
        if b_cur < arm_rank:
            arms[s] = _pad_arm(arms[s], arm_rank)
            roots[s] = {
                k: jnp.pad(v, ((0, 0), (0, arm_rank - v.shape[1]), (0, 0)))
                for k, v in roots[s].items()
            }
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

    pending_half = False
    center = 0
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
                roots[s], arms[s], tr = update_arm(roots[s], arms[s], gates[s], arm_rank, *bundles[s], trace_vec=t_vec)
                if arm_transfers is not None:
                    arm_transfers[s] = tr
            else:
                roots[s], arms[s], _ = update_arm(roots[s], arms[s], gates[s], arm_rank, trace_vec=t_vec)
        center = n_sites - 1
        need_close = (step == n_steps) or (save_set is not None and step in save_set)
        if need_close:
            roots = apply_tdvp(
                roots, mpo, 0.5 * dt_e, center, back_rank, k_exp=k_exp, krylov_dim=krylov_dim,
                back_bundle=back_bundle, arm_transfers=arm_transfers,
            )
            center = 0
            pending_half = False
            if save_set is not None and step in save_set:
                saved[step] = (roots, tuple(arms))
        else:
            pending_half = True

    if save_set is not None:
        return saved, inverse
    return (roots, tuple(arms)), inverse
