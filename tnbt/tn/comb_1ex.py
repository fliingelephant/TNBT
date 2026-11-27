"""Single-exciton Hermitian sparse comb TN, MPO, 1-site TDVP+CBE, BT compression, and readout."""
from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np

from tnbt import bath, bt
from tnbt.evolve import tdvp, tebd
from tnbt.tn import arm as arm_ops

jax.config.update('jax_enable_x64', True)

SWAP = (0, 2, 1, 3)
PAIRS = tuple((a, b) for a in range(4) for b in range(4) if a & b == a)


# ---------------------------------------------------------------------------
# 1. Hermitian block packing, state/observable builders, and canonicalization
# ---------------------------------------------------------------------------

def _pack(blocks, axis, real=False):
    keys = [key for key in sorted(blocks)
            if not real or key <= (SWAP[key[0]], SWAP[key[1]])]
    paired = real and any(key != (SWAP[key[0]], SWAP[key[1]]) for key in keys)
    scale = jnp.sqrt(jnp.asarray(2.0, dtype=jnp.float64)) if paired else jnp.asarray(1.0)
    inverse = jnp.reciprocal(scale) if paired else scale
    imag_scale = scale if axis == 0 else -scale
    pieces, layout = [], []
    for key in keys:
        value = blocks[key]
        pair = real and key != (SWAP[key[0]], SWAP[key[1]])
        if pair:
            pieces.extend((scale * value.real, imag_scale * value.imag))
        else:
            pieces.append(value)
        layout.append((key, value.shape[axis], pair))
    return jnp.concatenate(pieces, axis=axis), tuple(layout), inverse


def _unpack(matrix, layout, axis, inverse):
    blocks = {}
    offset = 0
    imag_scale = inverse if axis == 0 else -inverse
    for key, size, paired in layout:
        first = matrix[offset:offset + size] if axis == 0 else matrix[:, offset:offset + size]
        offset += size
        if paired:
            second = matrix[offset:offset + size] if axis == 0 else matrix[:, offset:offset + size]
            offset += size
            first = jax.lax.complex(first * inverse, second * imag_scale)
        blocks[key] = first
    return blocks


def _givens(matrix, index, c, s, axis):
    if axis == 0:
        a, b = matrix[0, :], matrix[index, :]
        return matrix.at[0, :].set(c * a + s * b).at[index, :].set(-s * a + c * b)
    a, b = matrix[:, 0], matrix[:, index]
    return matrix.at[:, 0].set(c * a + s * b).at[:, index].set(-s * a + c * b)


def matrix_network(matrix, tol=1e-14):
    """Encode a Hermitian `(N, N)` matrix into minimal-rank Hermitian-gauge comb roots."""
    h = 0.5 * (jnp.asarray(matrix, dtype=jnp.complex128)
               + jnp.asarray(matrix, dtype=jnp.complex128).conj().T)
    n = h.shape[0]
    evals, evecs = jnp.linalg.eigh(h)
    max_ev = float(jnp.max(jnp.abs(evals)))
    keep = jnp.abs(evals) > tol * max(max_ev, 1e-30)
    lam, vecs = evals[keep], evecs[:, keep]
    r = int(lam.shape[0])
    if r == 0:
        lam = jnp.zeros((1,), dtype=jnp.float64)
        vecs = jnp.zeros((n, 1), dtype=jnp.complex128)
        r = 1
    one_r = jnp.ones((1, 1, 1), dtype=jnp.float64)
    eye_c = jnp.eye(r, dtype=jnp.complex128)[:, None, :]
    roots = []
    for s in range(n):
        v = vecs[s]
        lv = lam * v
        root = {(0, 3): h[s, s].real.reshape(1, 1, 1)}
        if s < n - 1:
            root[0, 0] = one_r
            root[0, 1] = v.conj().reshape(1, 1, r)
            root[0, 2] = v.reshape(1, 1, r)
        if s > 0:
            root[3, 3] = one_r
            root[1, 3] = lv.reshape(r, 1, 1)
            root[2, 3] = lv.conj().reshape(r, 1, 1)
        if 0 < s < n - 1:
            root[1, 1] = eye_c
            root[2, 2] = eye_c
        roots.append(root)
    return roots


@partial(jax.jit, static_argnames=('sites',))
def shadow_observable_network(key, sites):
    """Traceless unit-modulus 2-design observable directly as a bond-dim-1 comb MPS."""
    k_phase, k_perm, k_sign = jax.random.split(key, 3)
    phases = jnp.exp(1j * jax.random.uniform(k_phase, (sites,), maxval=2.0 * math.pi, dtype=jnp.float64))
    if sites <= 1:
        diags = jnp.zeros((sites,), dtype=jnp.float64)
    elif sites % 2 == 0:
        val = math.sqrt((sites - 1.0) / sites)
        base = jnp.concatenate((jnp.full(sites // 2, val), jnp.full(sites // 2, -val)))
        diags = jax.random.permutation(k_perm, base)
    else:
        half = sites // 2
        a = math.sqrt((sites + 1.0) / sites)
        b = (sites - 1.0) / math.sqrt(sites * (sites + 1.0))
        base = jnp.concatenate((jnp.full(half, a), jnp.full(half + 1, -b)))
        sign = jnp.where(jax.random.bernoulli(k_sign), 1.0, -1.0)
        diags = sign * jax.random.permutation(k_perm, base)
    one_r = jnp.ones((1, 1, 1), dtype=jnp.float64)
    one_c = jnp.ones((1, 1, 1), dtype=jnp.complex128)
    roots = []
    for s in range(sites):
        p = phases[s]
        root = {(0, 3): diags[s].reshape(1, 1, 1)}
        if s < sites - 1:
            root[0, 0] = one_r
            root[0, 1] = p.conj().reshape(1, 1, 1)
            root[0, 2] = p.reshape(1, 1, 1)
        if s > 0:
            root[3, 3] = one_r
            root[1, 3] = p.reshape(1, 1, 1)
            root[2, 3] = p.conj().reshape(1, 1, 1)
        if 0 < s < sites - 1:
            root[1, 1] = one_c
            root[2, 2] = one_c
        roots.append(root)
    return roots


def shadow_observables(sites, count=2, seed=0):
    """Build `count` independent traceless unit-modulus 2-design observable comb MPSs."""
    return [shadow_observable_network(jax.random.key(seed + idx), sites) for idx in range(count)]


def _split_right_impl(a, cap=math.inf, *, exact='e0', prefix_sites=1, trim_tol=0.0):
    aa, c = {}, {}
    for charge in sorted({key[1] for key in a} - {2}):
        blocks = {key: value.reshape(-1, value.shape[-1])
                  for key, value in a.items() if key[1] == charge}
        matrix, layout, inverse = _pack(blocks, 0, real=charge in (0, 3))
        if exact is not None and charge in (0, 3):
            rotate_trace = charge == 3 and (3, 3) in blocks
            if rotate_trace:
                offset = 0
                for key, size, paired in layout:
                    if key == (3, 3):
                        prefix_row = offset
                    offset += size * (2 if paired else 1)
                sites = jnp.asarray(prefix_sites, dtype=jnp.float64)
                sine = jnp.sqrt(1.0 / sites)
                cosine = jnp.sqrt((sites - 1.0) / sites)
                matrix = _givens(matrix, prefix_row, sine, cosine, 0)
            left_t, right_t = bt.cut(matrix.T, cap, exact=exact, trim_tol=trim_tol)
            q, r = right_t.T, left_t.T
            if rotate_trace:
                q = _givens(q, prefix_row, sine, -cosine, 0)
        elif trim_tol > 0.0:
            left_t, right_t = bt.cut(matrix.T.conj(), cap, exact=None, trim_tol=trim_tol)
            q, r = right_t.T.conj(), left_t.T.conj()
        elif cap == math.inf:
            q, r = bt.qr(matrix)
        else:
            left_t, right_t = bt.svd_right(matrix.T.conj(), cap)
            q, r = right_t.T.conj(), left_t.T.conj()
        for key, value in _unpack(q, layout, 0, inverse).items():
            value = value.reshape(a[key].shape[0], a[key].shape[1], q.shape[1])
            aa[key] = value
            partner = (SWAP[key[0]], SWAP[key[1]])
            if key != partner:
                aa[partner] = value.conj()
        c[charge] = r
        if charge == 1:
            c[2] = r.conj()
    return aa, c


@partial(jax.jit, static_argnames=('cap', 'exact'))
def split_right(a, cap=math.inf, *, exact='e0', prefix_sites=1):
    """Left-orthogonalize site `a` into `(q_root, bond_c)`."""
    return _split_right_impl(a, cap=cap, exact=exact, prefix_sites=prefix_sites)


@jax.jit
def absorb_left(c, b):
    bb = {}
    for key in sorted(b):
        partner = (SWAP[key[0]], SWAP[key[1]])
        if key[0] == 1 or (key[0] != 2 and key <= partner):
            value = bt.contract('ab,bcr->acr', c[key[0]], b[key])
            bb[key] = value
            if key != partner:
                bb[partner] = value.conj()
    return bb


@partial(jax.jit, static_argnames=('cap', 'exact'))
def shift_right(a, b, cap=math.inf, *, exact='e0', prefix_sites=1):
    aa, c = split_right(a, cap=cap, exact=exact, prefix_sites=prefix_sites)
    return aa, absorb_left(c, b)


def _split_left_impl(b, cap=math.inf, *, exact='e0', suffix_sites=1, weights=None, trim_tol=0.0):
    c, bb = {}, {}
    for charge in sorted({key[0] for key in b} - {2}):
        blocks = {key: value.reshape(value.shape[0], -1)
                  for key, value in b.items() if key[0] == charge}
        matrix, layout, inverse = _pack(blocks, 1, real=charge in (0, 3))
        weight = None if weights is None else weights.get(charge)
        rotate_trace = exact is not None and charge == 0 and (0, 0) in blocks
        if rotate_trace:
            offset = 0
            for key, size, paired in layout:
                if key == (0, 3):
                    pop_col = offset
                offset += size * (2 if paired else 1)
            sites = jnp.asarray(suffix_sites, dtype=jnp.float64)
            sine = jnp.sqrt(1.0 / sites)
            cosine = jnp.sqrt((sites - 1.0) / sites)
            matrix = _givens(matrix, pop_col, cosine, sine, 1)
            if weight is not None:
                weight = _givens(weight, pop_col, cosine, sine, 1)
        blk_exact = exact if (exact is not None and charge in (0, 3)) else None
        left, right = bt.cut(matrix, cap, exact=blk_exact, weight=weight, trim_tol=trim_tol)
        if rotate_trace:
            right = _givens(right, pop_col, cosine, -sine, 1)
        for key, value in _unpack(right, layout, 1, inverse).items():
            value = value.reshape(right.shape[0], b[key].shape[1], b[key].shape[2])
            bb[key] = value
            partner = (SWAP[key[0]], SWAP[key[1]])
            if key != partner:
                bb[partner] = value.conj()
        c[charge] = left
        if charge == 1:
            c[2] = left.conj()
    return c, bb


@partial(jax.jit, static_argnames=('cap', 'exact'))
def split_left(b, cap=math.inf, *, exact='e0', suffix_sites=1, weights=None):
    """Right-orthogonalize site `b` into `(bond_c, q_root)` with optional BT `weights`."""
    return _split_left_impl(b, cap=cap, exact=exact, suffix_sites=suffix_sites, weights=weights)


@jax.jit
def absorb_right(a, c):
    aa = {}
    for key in sorted(a):
        partner = (SWAP[key[0]], SWAP[key[1]])
        if key[1] == 1 or (key[1] != 2 and key <= partner):
            value = bt.contract('abc,cd->abd', a[key], c[key[1]])
            aa[key] = value
            if key != partner:
                aa[partner] = value.conj()
    return aa


@partial(jax.jit, static_argnames=('cap', 'exact'))
def shift_left(a, b, cap=math.inf, *, exact='e0', suffix_sites=1, weights=None):
    c, bb = split_left(b, cap=cap, exact=exact, suffix_sites=suffix_sites, weights=weights)
    return absorb_right(a, c), bb


def canonicalize(roots, cap=math.inf, *, exact='e0', arm_dims=None, trim_tol=1e-13):
    """Minimal-support L->R then R->L canonicalization onto `span(S, exact)` with center at site 0."""
    roots = list(roots)
    n = len(roots)
    idx_arr = [jnp.asarray(i, dtype=jnp.int64) for i in range(n + 1)]
    for site in range(n - 1):
        q, c = _split_right_impl(roots[site], exact=exact, prefix_sites=idx_arr[site + 1], trim_tol=trim_tol)
        roots[site], roots[site + 1] = q, absorb_left(c, roots[site + 1])
    for site in range(n - 1, 0, -1):
        c, q = _split_left_impl(roots[site], cap=cap, exact=exact, suffix_sites=idx_arr[n - site], trim_tol=trim_tol)
        roots[site - 1], roots[site] = absorb_right(roots[site - 1], c), q
    if arm_dims is not None:
        roots = [
            {k: jnp.pad(v, ((0, 0), (0, max(int(a_s) - v.shape[1], 0)), (0, 0))) for k, v in r.items()}
            for r, a_s in zip(roots, arm_dims)
        ]
    return roots


# ---------------------------------------------------------------------------
# 2. Arm interface and exact electronic readouts
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=('pad_arm',))
def enter_arm(root, pad_arm=False):
    charges = tuple(sorted({right - left for left, right in root} - {2}))
    a_dim = next(iter(root.values())).shape[1]
    factors, centers = {}, []
    for charge in charges:
        blocks = {key: value.transpose(0, 2, 1).reshape(-1, value.shape[1])
                  for key, value in root.items() if key[1] - key[0] == charge}
        matrix, layout, inverse = _pack(blocks, 0, real=charge in (0, 3))
        q, r = bt.qr(matrix)
        if pad_arm and r.shape[0] < a_dim:
            extra = a_dim - r.shape[0]
            q = jnp.pad(q, ((0, 0), (0, extra)))
            r = jnp.pad(r, ((0, extra), (0, 0)))
        factors.update(_unpack(q, layout, 0, inverse))
        centers.append(r)
    return factors, tuple(centers)


@jax.jit
def leave_arm(root, factors, centers):
    charges = tuple(sorted({right - left for left, right in root} - {2}))
    current = dict(zip(charges, centers))
    result = {}
    for key, factor in factors.items():
        center = current[key[1] - key[0]]
        matrix = bt.contract('ab,bc->ac', factor, center)
        value = matrix.reshape(root[key].shape[0], root[key].shape[2],
                               center.shape[-1]).transpose(0, 2, 1)
        result[key] = value
        partner = (SWAP[key[0]], SWAP[key[1]])
        if key != partner:
            result[partner] = value.conj()
    return result


def update_arm(root, arm, gates, cap=16, *, bundle=None, heads=None,
               exact='e0', pad_arm=False, metric=None):
    charges = tuple(sorted({right - left for left, right in root} - {2}))
    factors, centers = enter_arm(root, pad_arm=pad_arm)
    centers, updated, transfer, log_tau = arm_ops.advance_gaussian_arm(
        centers, arm, gates, charges, cap,
        bundle=bundle, heads=heads, exact=exact, metric=metric,
    )
    return leave_arm(root, factors, centers), updated, transfer, log_tau


def update_coupled_arm(root, arm, mpos, trace_vecs, dt, cap=16, *, tdvp_cap=None,
                       krylov_dim=10, bundle=None, heads=None):
    charges = tuple(sorted({right - left for left, right in root} - {2}))
    factors, centers = enter_arm(root)
    t_cap = cap if tdvp_cap is None else tdvp_cap
    centers, updated, transfer, log_tau = arm_ops.advance_coupled_arm(
        centers, arm, mpos, trace_vecs, charges, dt, cap=cap,
        tdvp_cap=t_cap, krylov_dim=krylov_dim, bundle=bundle, heads=heads,
    )
    return leave_arm(root, factors, centers), updated, transfer, log_tau


def output_frame(roots, arms=None, trace_vec=None, log_taus=None):
    """Exact bath-traced readout frame; trace-anchored arms read index 0 scaled by `exp(log_tau)`."""
    if arms is None:
        if log_taus is None:
            return [{key: value[:, 0, :] for key, value in root.items()} for root in roots]
        return [{key: value[:, 0, :] * jnp.exp(lt) for key, value in root.items()}
                for root, lt in zip(roots, log_taus)]
    per_site_tv = isinstance(trace_vec, (list, tuple))
    frame = []
    for s, (root, arm) in enumerate(zip(roots, arms)):
        tv = trace_vec[s] if per_site_tv else trace_vec
        t_arm = arm_ops.contract_arm(arm, tv)
        frame.append({key: bt.contract('aib,i->ab', value, t_arm) for key, value in root.items()})
    return frame


@jax.jit
def contract_matrix(frame):
    """Contract a site-backbone frame into the dense `(N, N)` density matrix in `O(N^2 chi^2)`."""
    n = len(frame)
    p0 = [jnp.ones((1,), dtype=jnp.float64)]
    for s in range(n - 1):
        p0.append(bt.contract('a,ab->b', p0[-1], frame[s][0, 0])
                  if (0, 0) in frame[s] else jnp.zeros((1,), dtype=jnp.float64))
    s3 = [None] * n
    s3[-1] = jnp.ones((1,), dtype=jnp.float64)
    for s in range(n - 1, 0, -1):
        s3[s - 1] = (bt.contract('ab,b->a', frame[s][3, 3], s3[s])
                     if (3, 3) in frame[s] else jnp.zeros((1,), dtype=jnp.float64))

    rho = jnp.zeros((n, n), dtype=jnp.complex128)
    open1 = open2 = None
    for s, root in enumerate(frame):
        if (0, 3) in root:
            rho = rho.at[s, s].set(bt.contract('a,a->', p0[s], bt.contract('ab,b->a', root[0, 3], s3[s])))
        if open1 is not None and (1, 3) in root:
            rho = rho.at[s, :s].set(bt.contract('ja,a->j', open1, bt.contract('ab,b->a', root[1, 3], s3[s])))
        if open2 is not None and (2, 3) in root:
            rho = rho.at[:s, s].set(bt.contract('ia,a->i', open2, bt.contract('ab,b->a', root[2, 3], s3[s])))
        if s < n - 1:
            if (1, 1) in root or (0, 1) in root:
                b1 = root[1, 1].shape[1] if (1, 1) in root else root[0, 1].shape[1]
                prev1 = (bt.contract('ja,ab->jb', open1, root[1, 1])
                         if (open1 is not None and (1, 1) in root)
                         else jnp.zeros((s, b1), dtype=jnp.complex128))
                cur1 = (bt.contract('a,ab->b', p0[s], root[0, 1])[None, :]
                        if (0, 1) in root else jnp.zeros((1, b1), dtype=jnp.complex128))
                open1 = jnp.concatenate((prev1, cur1), axis=0)
            else:
                open1 = None
            if (2, 2) in root or (0, 2) in root:
                b2 = root[2, 2].shape[1] if (2, 2) in root else root[0, 2].shape[1]
                prev2 = (bt.contract('ia,ab->ib', open2, root[2, 2])
                         if (open2 is not None and (2, 2) in root)
                         else jnp.zeros((s, b2), dtype=jnp.complex128))
                cur2 = (bt.contract('a,ab->b', p0[s], root[0, 2])[None, :]
                        if (0, 2) in root else jnp.zeros((1, b2), dtype=jnp.complex128))
                open2 = jnp.concatenate((prev2, cur2), axis=0)
            else:
                open2 = None
    return rho


@jax.jit
def observe(frame, rotation):
    """Boundary electronic density matrix `U rho U^H`."""
    rho = contract_matrix(frame)
    return rotation @ rho @ rotation.T.conj()


@jax.jit
def observe_interior(roots, arms, frame, coherence_rows, pre, post):
    """Exact interior-offset electronic density matrix using per-site coherence rows."""
    local = []
    for root, arm, current, site_rows in zip(roots, arms, frame, coherence_rows):
        coh = arm_ops.contract_arm(arm, site_rows)
        traces = jnp.stack((coh, coh.conj()))
        local.append({
            key: jnp.concatenate((current[key][None], bt.contract('aib,ci->cab', tensor, traces)))
            for key, tensor in root.items()
        })
    n = len(roots)
    row = jnp.arange(n)[:, None]
    col = jnp.arange(n)[None, :]
    carry = {0: jnp.ones((n, n, 1), dtype=pre.dtype)}
    for site, root in enumerate(local):
        charge = 2 * (row == site) + (col == site)
        charge = jnp.where(charge == 3, 0, charge)
        following = {}
        for (left, right), matrix in root.items():
            if left not in carry:
                continue
            weight = jnp.ones((n, n), dtype=pre.dtype)
            if (right - left) & 2:
                weight = weight * pre[:, site, None]
            if (right - left) & 1:
                weight = weight * pre[None, :, site].conj()
            value = jnp.einsum('sta,stab->stb', carry[left], matrix[charge]) * weight[:, :, None]
            following[right] = following[right] + value if right in following else value
        carry = following
    return post @ carry[3][:, :, 0] @ post.T.conj()


# ---------------------------------------------------------------------------
# 3. Single-exciton MPO & 1-site TDVP + square-root CBE + backbone BT
# ---------------------------------------------------------------------------

def build_mpo(hamiltonian, tol=1e-13):
    """Exact SVD-compressed single-particle MPO for Hermitian `H_e` (cm^-1)."""
    h = np.asarray(hamiltonian)
    h = (h.astype(np.complex128) if np.iscomplexobj(h) else h.astype(np.float64)) * bath.CM_TO_RAD_FS
    n = h.shape[0]
    h = h - (np.trace(h).real / n) * np.eye(n, dtype=h.dtype)
    one = jnp.ones((1, 1), dtype=jnp.float64)
    factors = tdvp.hopping_mpo_factors(h, tol=tol)

    sites = []
    for s, (r_prev, r_next, start, passed, finish) in enumerate(factors):
        w = {}
        if s < n - 1:
            w[0, 0] = one
        if s > 0:
            w[3, 3] = one
        w[0, 3] = jnp.asarray([[h[s, s].real]], dtype=jnp.float64)
        if r_prev > 0:
            w[2, 3] = jnp.asarray(finish)
            w[1, 3] = jnp.asarray(finish.conj())
        if r_next > 0:
            w[0, 2] = jnp.asarray(start)
            w[0, 1] = jnp.asarray(start.conj())
            if r_prev > 0:
                w[2, 2] = jnp.asarray(passed)
                w[1, 1] = jnp.asarray(passed.conj())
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


@jax.jit
def update_left_env(left_env, root, w_site):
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
                t2 = bt.contract('xia,xib->ab', a_out.conj(), a_in)[:, None, :]
            else:
                if (l_out, l_in) not in left_env:
                    continue
                t1 = bt.contract('xwy,yib->xwib', left_env[l_out, l_in], a_in)
                t2 = bt.contract('xia,xwib->awb', a_out.conj(), t1)
            w_block = w_site[m_l, m_r]
            if (m_l, m_r) == (3, 3):
                val = t2
            elif (m_l, m_r) == (0, 3):
                val = t2 * w_block[0, 0]
            else:
                val = bt.contract('awb,wv->avb', t2, w_block)
            key = (r_out, r_in)
            nxt[key] = nxt[key] + val if key in nxt else val
    return nxt


@jax.jit
def update_right_env(right_env, root, w_site):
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
                t2 = bt.contract('ciy,aiy->ca', b_out.conj(), b_in)[:, None, :]
            else:
                if (r_out, r_in) not in right_env:
                    continue
                t1 = bt.contract('aiz,ywz->aiyw', b_in, right_env[r_out, r_in])
                t2 = bt.contract('ciy,aiyw->cwa', b_out.conj(), t1)
            w_block = w_site[m_l, m_r]
            if (m_l, m_r) == (0, 0):
                val = t2
            elif (m_l, m_r) == (0, 3):
                val = t2 * w_block[0, 0]
            else:
                val = bt.contract('cwa,vw->cva', t2, w_block)
            key = (l_out, l_in)
            nxt[key] = nxt[key] + val if key in nxt else val
    return nxt


def _prepare_site_ops(left_env, w_site, right_env, keys):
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
                rmat = er[:, 0, :] if (m_l, m_r) == (0, 0) else bt.contract('v,zvb->zb', w_block[0], er)
                ops.append(('right', (l_out, r_out), (l_in, r_in), rmat, None))
            elif m_r == 3:
                el = left_env[l_out, l_in]
                lmat = el[:, 0, :] if (m_l, m_r) == (3, 3) else bt.contract('xwy,w->xy', el, w_block[:, 0])
                ops.append(('left', (l_out, r_out), (l_in, r_in), lmat, None))
            else:
                el, er = left_env[l_out, l_in], right_env[r_out, r_in]
                if w_block.shape[0] <= w_block.shape[1]:
                    ops.append(('both', (l_out, r_out), (l_in, r_in), el, bt.contract('wv,zvb->zwb', w_block, er)))
                else:
                    ops.append(('both', (l_out, r_out), (l_in, r_in), bt.contract('xwy,wv->xvy', el, w_block), er))
    return tuple(ops)


def _apply_site_L(x, ops):
    y = {}
    for kind, out_key, in_key, a, b in ops:
        val_in = x[in_key]
        if kind == 'scalar':
            term = a * val_in
        elif kind == 'right':
            term = bt.contract('xib,zb->xiz', val_in, a)
        elif kind == 'left':
            term = bt.contract('xy,yib->xib', a, val_in)
        else:
            term = bt.contract('xwib,zwb->xiz', bt.contract('xwy,yib->xwib', a, val_in), b)
        y[out_key] = term if out_key not in y else y[out_key] + term
    out = {}
    for key, target in x.items():
        partner = (SWAP[key[0]], SWAP[key[1]])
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
                term = bt.contract('yb,zb->yz', val_in, right_env[q_out, q_in][:, 0, :])
            elif m == 3:
                if (q_out, q_in) not in left_env:
                    continue
                term = bt.contract('xy,yb->xb', left_env[q_out, q_in][:, 0, :], val_in)
            else:
                if (q_out, q_in) not in left_env or (q_out, q_in) not in right_env:
                    continue
                t1 = bt.contract('xwy,yb->xwb', left_env[q_out, q_in], val_in)
                term = bt.contract('xwb,zwb->xz', t1, right_env[q_out, q_in])
            acc = term if acc is None else acc + term
        z[q_out] = jnp.zeros_like(target) if acc is None else acc
    out = {}
    for q, val in z.items():
        partner = SWAP[q]
        if q > partner:
            continue
        if q == partner:
            out[q] = 2.0 * val.imag
        else:
            res = -1j * val + 1j * z[partner].conj()
            out[q] = res
            out[partner] = res.conj()
    return out


@partial(jax.jit, static_argnames=('krylov_dim', 'exact'))
def evolve_site(root, left_env, w_site, right_env, dt, site=0, n_sites=1, krylov_dim=8, exact='e0'):
    ops = _prepare_site_ops(left_env, w_site, right_env, tuple(sorted(root)))
    if exact is None:
        return tdvp.lanczos_skew_expm(lambda x: _apply_site_L(x, ops), root, dt, krylov_dim)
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
    evolved = tdvp.lanczos_skew_expm(lambda x: _apply_site_L(x, ops), deflated, dt, krylov_dim)
    evolved[0, 3] = evolved[0, 3].at[0, 0, 0].add(tr_proj * w03)
    if (0, 0) in evolved:
        evolved[0, 0] = evolved[0, 0].at[0, 0, 0].add(tr_proj * w00)
    if (3, 3) in evolved:
        evolved[3, 3] = evolved[3, 3].at[0, 0, 0].add(tr_proj * w33)
    return evolved


@partial(jax.jit, static_argnames=('krylov_dim', 'exact'))
def evolve_bond(bond, left_env, right_env, dt, left_sites=1, n_sites=2, krylov_dim=8, exact='e0'):
    if exact is None:
        return tdvp.lanczos_skew_expm(lambda c: _apply_bond_L(c, left_env, right_env), bond, dt, krylov_dim)
    inv_sqrt_n = jnp.reciprocal(jnp.sqrt(jnp.asarray(n_sites, dtype=jnp.float64)))
    w0 = jnp.sqrt(jnp.asarray(n_sites - left_sites, dtype=jnp.float64)) * inv_sqrt_n
    w3 = jnp.sqrt(jnp.asarray(left_sites, dtype=jnp.float64)) * inv_sqrt_n
    tr_proj = w0 * bond[0][0, 0] + w3 * bond[3][0, 0]
    deflated = dict(bond)
    deflated[0] = bond[0].at[0, 0].add(-tr_proj * w0)
    deflated[3] = bond[3].at[0, 0].add(-tr_proj * w3)
    evolved = tdvp.lanczos_skew_expm(lambda c: _apply_bond_L(c, left_env, right_env), deflated, dt, krylov_dim)
    evolved[0] = evolved[0].at[0, 0].add(tr_proj * w0)
    evolved[3] = evolved[3].at[0, 0].add(tr_proj * w3)
    return evolved


def _right_hop_factor(root_r, w_r, env_r_next, q_out, r_in):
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
                r2 = bt.contract('w,biz->wbiz', w_block[:, 0], b_block)
            else:
                if (rr_out, rr_in) not in env_r_next:
                    continue
                r1 = bt.contract('biu,zvu->bivz', b_block, env_r_next[rr_out, rr_in])
                r2 = bt.contract('wv,bivz->wbiz', w_block, r1)
            acc = r2 if acc is None else acc + r2
        if acc is not None:
            pieces.append(acc.reshape(acc.shape[0] * acc.shape[1], -1))
    if not pieces:
        return None
    return tdvp.right_hop_factor(jnp.concatenate(pieces, axis=1))


def _ket_left_candidates(root_l, w_l, env_l, root_r, w_r, env_r_next, q_out, row_keys):
    row_shapes = {l: root_l[l, q_out].shape[0] * root_l[l, q_out].shape[1] for l in row_keys}
    cand_groups = []
    for r_in in range(4):
        if (r_in & 1) != (q_out & 1):
            continue
        m_mid = 2 * (q_out >> 1) + (r_in >> 1)
        if m_mid == 0:
            continue
        w_mid = next((w_l[m_l, m_mid].shape[1] for m_l in range(4) if (m_l, m_mid) in w_l), None)
        if w_mid is None:
            continue
        r_blocks = [b for (_, rr), b in root_l.items() if rr == r_in]
        if not r_blocks:
            continue
        n_cols = w_mid * r_blocks[0].shape[2]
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
                    t2 = bt.contract('xib,v->xivb', a_block, w_block[0])
                else:
                    if (l_out, l_in) not in env_l:
                        continue
                    if (m_l, m_mid) == (3, 3):
                        t2 = bt.contract('xy,yib->xib', env_l[l_out, l_in][:, 0, :], a_block)[:, :, None, :]
                    else:
                        el_w = bt.contract('xwy,wv->xvy', env_l[l_out, l_in], w_block)
                        t2 = bt.contract('xvy,yib->xivb', el_w, a_block)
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


@partial(jax.jit, static_argnames=('cap', 'k_exp', 'exact'))
def expand_bond_cbe(root_l, root_r, w_l, w_r, env_l, env_r_next, cap, k_exp, prefix_sites=1, exact='e0'):
    """Square-root Controlled Bond Expansion (CBE) on bond `(s | s+1)`."""
    q_root, c_base = split_right(root_l, cap=math.inf, exact=exact, prefix_sites=prefix_sites)
    aa, c = {}, {}
    for charge in sorted({key[1] for key in root_l} - {2}):
        blocks = {key: value.reshape(-1, value.shape[-1])
                  for key, value in q_root.items() if key[1] == charge}
        real_bond = charge in (0, 3)
        q_l, layout, inverse = _pack(blocks, 0, real=real_bond)
        r = c_base[charge]

        rows_q, b_cur = q_l.shape
        max_add = max(0, min(rows_q, cap + k_exp) - b_cur)
        if max_add > 0:
            row_keys = tuple(sorted({key[0] for key in blocks}))
            cand_cols = []
            if real_bond:
                if charge == 3 and exact is not None:
                    offset = 0
                    for key_b, size_b, paired_b in layout:
                        if key_b == (0, 3):
                            cand_cols.append(jnp.zeros((rows_q, 1), dtype=q_l.dtype).at[offset, 0].set(1.0))
                        elif key_b == (3, 3) and size_b > 1:
                            b_arm_33 = root_l[3, 3].shape[1]
                            if offset + b_arm_33 < offset + size_b:
                                cand_cols.append(jnp.zeros((rows_q, 1), dtype=q_l.dtype).at[offset + b_arm_33, 0].set(1.0))
                        offset += size_b * (2 if paired_b else 1)
                ket_groups = _ket_left_candidates(
                    root_l, w_l, env_l, root_r, w_r, env_r_next, charge, row_keys,
                )
                for m_mid, per_l in ket_groups:
                    h_im, h_re = {}, {}
                    for l_out in row_keys:
                        l_swap = SWAP[l_out]
                        v, v_sw = per_l[l_out], per_l[l_swap].conj()
                        h_im[l_out, charge] = 2.0 * v.imag if l_out == l_swap else (-1j * v + 1j * v_sw)
                        if m_mid in (1, 2):
                            h_re[l_out, charge] = 2.0 * v.real if l_out == l_swap else (v + v_sw)
                    packed_im, _, _ = _pack(h_im, 0, real=True)
                    cand_cols.append(packed_im)
                    if m_mid in (1, 2):
                        packed_re, _, _ = _pack(h_re, 0, real=True)
                        cand_cols.append(packed_re)
            else:
                ket_groups = _ket_left_candidates(
                    root_l, w_l, env_l, root_r, w_r, env_r_next, 1, row_keys,
                )
                for _, per_l in ket_groups:
                    cand_cols.append(jnp.concatenate([per_l[l] for l in row_keys], axis=0))
                swap_keys = tuple(SWAP[l] for l in row_keys)
                bra_groups = _ket_left_candidates(
                    root_l, w_l, env_l, root_r, w_r, env_r_next, 2, swap_keys,
                )
                for _, per_l in bra_groups:
                    cand_cols.append(jnp.concatenate([per_l[SWAP[l]].conj() for l in row_keys], axis=0))
            cand = (jnp.concatenate(cand_cols, axis=1) if cand_cols
                    else jnp.zeros((rows_q, 0), dtype=q_l.dtype))
            k_add = min(max_add, cand.shape[1])
            if k_add > 0:
                u_exp = tdvp.orthogonal_expand(q_l, cand, k_add, jax.random.key(charge + 17 * prefix_sites))
                q_l = jnp.concatenate((q_l, u_exp), axis=1)
                r = jnp.pad(r, ((0, k_add), (0, 0)))

        for key, value in _unpack(q_l, layout, 0, inverse).items():
            value = value.reshape(root_l[key].shape[0], root_l[key].shape[1], q_l.shape[1])
            aa[key] = value
            partner = (SWAP[key[0]], SWAP[key[1]])
            if key != partner:
                aa[partner] = value.conj()
        c[charge] = r
        if charge == 1:
            c[2] = r.conj()
    return aa, c


@jax.jit
def backbone_step_prep(bundle_site, heads_site, arm_transfer, transfer_back):
    reading = {}
    for (q, r), b_core in bundle_site.items():
        tmp = bt.contract('kpu,pi->kiu', b_core, arm_transfer)
        reading[q, r] = bt.contract('kiu,ub->kib', tmp, transfer_back[r])
    weights = {}
    for q in sorted({k[0] for k in reading} - {2}):
        blocks = {k: v.reshape(v.shape[0], -1) for k, v in reading.items() if k[0] == q}
        packed, _, _ = _pack(blocks, 1, real=q in (0, 3))
        weights[q] = heads_site[q] @ packed
    return reading, weights


@jax.jit
def backbone_carry(reading, root_site):
    nxt = {}
    for (q, r), read_block in reading.items():
        if q == 2:
            continue
        val = bt.contract('kib,aib->ka', read_block, root_site[q, r].conj())
        nxt[q] = nxt[q] + val if q in nxt else val
    for q in (0, 3):
        if q in nxt:
            nxt[q] = nxt[q].real
    if 1 in nxt:
        nxt[2] = nxt[1].conj()
    return nxt


def _needs_pre_expand(roots, cap):
    for s in range(len(roots) - 1):
        for q in (0, 1, 3):
            cur_b = next((v.shape[2] for (_, r), v in roots[s].items() if r == q), 0)
            if cur_b == 0 or cur_b >= cap:
                continue
            rows_l = sum(v.shape[0] * v.shape[1] for (_, r), v in roots[s].items() if r == q)
            cols_r = sum(v.shape[1] * v.shape[2] for (l, _), v in roots[s + 1].items() if l == q)
            if cur_b < min(cap, rows_l, cols_r):
                return True
    return False


def apply_tdvp(
    roots, mpo, duration_fs, center, cap=16, *,
    k_exp=2, krylov_dim=6, n_substeps=1,
    expander=expand_bond_cbe, back_bundle=None, arm_transfers=None, exact='e0',
):
    """Symmetric 2nd-order 1-site TDVP + pre-sweep/inline CBE + optional Backbone BT on `comb_1ex`."""
    n = len(roots)
    if n == 1:
        return list(roots)
    n_arr = jnp.asarray(n, dtype=jnp.int64)
    idx_arr = [jnp.asarray(i, dtype=jnp.int64) for i in range(n + 1)]
    use_bt = back_bundle is not None and arm_transfers is not None
    back_tensors, back_heads = back_bundle if use_bt else (None, None)

    def _split_or_expand(s, r_l, r_r, el, er_next):
        if expander is not None and k_exp > 0:
            if expander is expand_bond_cbe:
                return expander(r_l, r_r, mpo[s], mpo[s + 1], el, er_next, cap, k_exp, idx_arr[s + 1], exact=exact)
            return expander(r_l, r_r, mpo[s], mpo[s + 1], el, er_next, cap, k_exp, idx_arr[s + 1])
        return split_right(r_l, exact=exact, prefix_sites=idx_arr[s + 1])

    def _pre_expand_step(s, r_l, r_r, el, er_next):
        if expander is expand_bond_cbe:
            return expander(r_l, r_r, mpo[s], mpo[s + 1], el, er_next, cap, 0, idx_arr[s + 1], exact=exact)
        return _split_or_expand(s, r_l, r_r, el, er_next)

    return tdvp.sweep_1site(
        roots, duration_fs, center,
        n_substeps=n_substeps,
        empty_env=dict,
        shift_left_fn=lambda c, rl, rr: shift_left(rl, rr, exact=exact, suffix_sites=idx_arr[n - c]),
        update_left_env_fn=lambda s, el, r: update_left_env(el, r, mpo[s]),
        update_right_env_fn=lambda s, er, r: update_right_env(er, r, mpo[s]),
        evolve_site_fn=lambda s, r, el, er, dt: evolve_site(r, el, mpo[s], er, dt, idx_arr[s], n_arr, krylov_dim, exact=exact),
        split_or_expand_right_fn=_split_or_expand,
        evolve_bond_fn=lambda b, c, el, er, dt: evolve_bond(c, el, er, dt, idx_arr[b], n_arr, krylov_dim, exact=exact),
        absorb_left_fn=absorb_left,
        split_left_fn=lambda s, r, w: split_left(r, cap=cap, exact=exact, suffix_sites=idx_arr[n - s], weights=w),
        absorb_right_fn=absorb_right,
        init_back_carry_fn=(lambda: {3: jnp.ones((1, 1), dtype=jnp.float64)}) if use_bt else None,
        prep_weight_fn=(lambda s, tb: backbone_step_prep(back_tensors[s], back_heads[s], arm_transfers[s], tb)) if use_bt else None,
        carry_back_fn=backbone_carry if use_bt else None,
        pre_expand_fn=(lambda rs: _needs_pre_expand(rs, cap)) if (expander is not None and k_exp > 0) else None,
        pre_expand_right_fn=_pre_expand_step if (expander is not None and k_exp > 0) else None,
    )


def make_tdvp_propagator(hamiltonian, *, k_exp=2, krylov_dim=6, n_substeps=1,
                         expander=expand_bond_cbe, tol=1e-13):
    """Build a pluggable 1-site TDVP propagator for `comb_1ex`."""
    mpo = build_mpo(hamiltonian, tol=tol)

    def propagate(roots, duration_fs, center, cap, *, exact='e0', back_bundle=None, arm_transfers=None):
        return apply_tdvp(
            roots, mpo, duration_fs, center, cap,
            k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=n_substeps,
            expander=expander, back_bundle=back_bundle, arm_transfers=arm_transfers,
            exact=exact,
        )

    return propagate


@jax.jit
def _apply_onsite_phase(root, phase):
    """Apply diagonal phase `exp(-i h_s t)` to ket and `exp(+i h_s t)` to bra of one root."""
    out = {}
    phase_c = phase.conj()
    for (l, r), val in root.items():
        ket_here = ((l >> 1) == 0) and ((r >> 1) == 1)
        bra_here = ((l & 1) == 0) and ((r & 1) == 1)
        if ket_here and not bra_here:
            out[l, r] = val * phase
        elif bra_here and not ket_here:
            out[l, r] = val * phase_c
        else:
            out[l, r] = val
    return out


@partial(jax.jit, static_argnames=('cap', 'exact', 'center_right', 'swap'))
def _pair_gate_swap(root_l, root_r, phi, cap, exact, center_right, prefix_sites, suffix_sites, swap=True):
    """Exact 2-site unitary `exp(-i (phi |A><B| + phi^* |B><A|))` (optionally composed with site SWAP) and split."""
    if jnp.iscomplexobj(phi):
        mag = jnp.abs(phi)
        phase = jnp.where(mag > 0.0, phi / jnp.where(mag > 0.0, mag, 1.0), 1.0 + 0.0j)
        phase_c = phase.conj()
        c, s = jnp.cos(mag), jnp.sin(mag)
    else:
        phase = phase_c = 1.0
        c, s = jnp.cos(phi), jnp.sin(phi)
    c2, s2, cs = c * c, s * s, c * s
    is_p, is_m = 1j * s * phase, 1j * s * phase_c

    raw = {}
    for (l, m), vl in root_l.items():
        for (m2, r), vr in root_r.items():
            if m == m2:
                raw[l, m, r] = bt.contract('lia,ajr->lijr', vl, vr)

    def _orient(x):
        return jnp.swapaxes(x, 1, 2) if swap else x

    swapped = {}
    for q in (0, 1, 3):
        if (q, q, q) in raw:
            swapped[q, q, q] = _orient(raw[q, q, q])
    if (1, 1, 1) in swapped:
        swapped[2, 2, 2] = swapped[1, 1, 1].conj()

    if (0, 1, 1) in raw or (0, 0, 1) in raw:
        t_a, t_b = raw[0, 1, 1], raw[0, 0, 1]
        a_out, b_out = c * t_a + is_m * t_b, is_p * t_a + c * t_b
        swapped[0, 1, 1] = _orient(b_out if swap else a_out)
        swapped[0, 0, 1] = _orient(a_out if swap else b_out)
        swapped[0, 2, 2] = swapped[0, 1, 1].conj()
        swapped[0, 0, 2] = swapped[0, 0, 1].conj()

    if (1, 3, 3) in raw or (1, 1, 3) in raw:
        t_a, t_b = raw[1, 3, 3], raw[1, 1, 3]
        a_out, b_out = c * t_a - is_p * t_b, -is_m * t_a + c * t_b
        swapped[1, 3, 3] = _orient(b_out if swap else a_out)
        swapped[1, 1, 3] = _orient(a_out if swap else b_out)
        swapped[2, 3, 3] = swapped[1, 3, 3].conj()
        swapped[2, 2, 3] = swapped[1, 1, 3].conj()

    if (0, 3, 3) in raw:
        t_aa, t_bb, t_ba = raw[0, 3, 3], raw[0, 0, 3], raw[0, 1, 3]
        imag_ba = (phase * t_ba).imag
        aa_out = c2 * t_aa + s2 * t_bb + 2.0 * cs * imag_ba
        bb_out = s2 * t_aa + c2 * t_bb - 2.0 * cs * imag_ba
        swapped[0, 3, 3] = _orient(bb_out if swap else aa_out)
        swapped[0, 0, 3] = _orient(aa_out if swap else bb_out)
        if swap:
            swapped[0, 1, 3] = jnp.swapaxes(
                1j * cs * phase * (t_aa - t_bb) + c2 * t_ba.conj() + s2 * (phase * phase) * t_ba, 1, 2,
            )
        else:
            swapped[0, 1, 3] = (
                -1j * cs * phase_c * (t_aa - t_bb) + c2 * t_ba + s2 * (phase_c * phase_c) * t_ba.conj()
            )
        swapped[0, 2, 3] = swapped[0, 1, 3].conj()

    new_l, new_r = {}, {}
    for m in (0, 1, 3):
        left_keys = sorted({l for (l, mm, _) in swapped if mm == m})
        right_keys = sorted({r for (_, mm, r) in swapped if mm == m})
        if not left_keys or not right_keys:
            continue
        b_l_dims = {l: swapped[l, m, right_keys[0]].shape[0] for l in left_keys}
        b_r_dims = {r: swapped[left_keys[0], m, r].shape[3] for r in right_keys}
        a_left = swapped[left_keys[0], m, right_keys[0]].shape[1]
        a_right = swapped[left_keys[0], m, right_keys[0]].shape[2]

        if m == 0:
            cols_blocks = {
                (0, r): swapped[0, 0, r].reshape(b_l_dims[0] * a_left, a_right * b_r_dims[r])
                for r in right_keys
            }
            mat, col_layout, col_inv = _pack(cols_blocks, 1, real=True)
            if center_right:
                r_t, q_lt = bt.cut(mat.T, cap=cap, exact=exact)
                q_l, r_fac = q_lt.T, r_t.T
            else:
                rotate_trace = exact is not None and ((0, 0) in cols_blocks) and ((0, 3) in cols_blocks)
                if rotate_trace:
                    offset = 0
                    for rk, sz, pr in col_layout:
                        if rk == (0, 3):
                            pop_col = offset
                        offset += sz * (2 if pr else 1)
                    sites_f = jnp.asarray(suffix_sites, dtype=jnp.float64)
                    sine, cosine = jnp.sqrt(1.0 / sites_f), jnp.sqrt((sites_f - 1.0) / sites_f)
                    mat = _givens(mat, pop_col, cosine, sine, 1)
                q_l, r_fac = bt.cut(mat, cap=cap, exact=exact)
                if rotate_trace:
                    r_fac = _givens(r_fac, pop_col, cosine, -sine, 1)
            rank = q_l.shape[1]
            new_l[0, 0] = q_l.reshape(b_l_dims[0], a_left, rank)
            for (_, r), blk in _unpack(r_fac, col_layout, 1, col_inv).items():
                blk3 = blk.reshape(rank, a_right, b_r_dims[r])
                new_r[0, r] = blk3
                if r == 1:
                    new_r[0, 2] = blk3.conj()
        elif m == 3:
            rows_blocks = {
                (l, 3): swapped[l, 3, 3].reshape(b_l_dims[l] * a_left, a_right * b_r_dims[3])
                for l in left_keys
            }
            mat, row_layout, row_inv = _pack(rows_blocks, 0, real=True)
            if center_right:
                rotate_trace = exact is not None and ((0, 3) in rows_blocks) and ((3, 3) in rows_blocks)
                if rotate_trace:
                    offset = 0
                    for lk, sz, pr in row_layout:
                        if lk == (3, 3):
                            prefix_row = offset
                        offset += sz * (2 if pr else 1)
                    sites_f = jnp.asarray(prefix_sites, dtype=jnp.float64)
                    sine, cosine = jnp.sqrt(1.0 / sites_f), jnp.sqrt((sites_f - 1.0) / sites_f)
                    mat = _givens(mat, prefix_row, sine, cosine, 0)
                r_t, q_lt = bt.cut(mat.T, cap=cap, exact=exact)
                q_l, r_fac = q_lt.T, r_t.T
                if rotate_trace:
                    q_l = _givens(q_l, prefix_row, sine, -cosine, 0)
            else:
                q_l, r_fac = bt.cut(mat, cap=cap, exact=exact)
            rank = q_l.shape[1]
            for (l, _), blk in _unpack(q_l, row_layout, 0, row_inv).items():
                blk3 = blk.reshape(b_l_dims[l], a_left, rank)
                new_l[l, 3] = blk3
                if l == 1:
                    new_l[2, 3] = blk3.conj()
            new_r[3, 3] = r_fac.reshape(rank, a_right, b_r_dims[3])
        else:
            row_offsets, row_list = [], []
            for l in left_keys:
                row_blocks = [
                    swapped[l, 1, r].reshape(b_l_dims[l] * a_left, a_right * b_r_dims[r])
                    for r in right_keys
                ]
                row_list.append(jnp.concatenate(row_blocks, axis=1))
                row_offsets.append((l, b_l_dims[l] * a_left))
            mat = jnp.concatenate(row_list, axis=0)
            if center_right:
                r_t, q_lt = bt.svd_right(mat.T.conj(), cap)
                q_l, r_fac = q_lt.T.conj(), r_t.T.conj()
            else:
                q_l, r_fac = bt.svd_right(mat, cap)
            rank = q_l.shape[1]
            off = 0
            for l, sz in row_offsets:
                blk = q_l[off:off + sz].reshape(b_l_dims[l], a_left, rank)
                new_l[l, 1] = blk
                new_l[SWAP[l], 2] = blk.conj()
                off += sz
            off = 0
            for r in right_keys:
                sz = a_right * b_r_dims[r]
                blk = r_fac[:, off:off + sz].reshape(rank, a_right, b_r_dims[r])
                new_r[1, r] = blk
                new_r[2, SWAP[r]] = blk.conj()
                off += sz
    return new_l, new_r


def make_tebd_propagator(hamiltonian, *, n_substeps=1, slack=2):
    """Build a pluggable 2nd-order swap-network TEBD propagator for `comb_1ex`."""
    raw_h = np.asarray(hamiltonian)
    h = raw_h.astype(np.complex128 if np.iscomplexobj(raw_h) else np.float64)
    n = h.shape[0]
    h_shift = h - (np.trace(h).real / n) * np.eye(n, dtype=h.dtype)
    return tebd.make_swap_propagator(
        n,
        diag_rad=h_shift.diagonal().real * bath.CM_TO_RAD_FS,
        off_rad=h_shift * bath.CM_TO_RAD_FS,
        apply_onsite=_apply_onsite_phase,
        apply_pair=_pair_gate_swap,
        shift_right=shift_right,
        shift_left=shift_left,
        split_left=split_left,
        absorb_right=absorb_right,
        backbone_prep=backbone_step_prep,
        backbone_carry=backbone_carry,
        init_back_carry_fn=lambda: {3: jnp.ones((1, 1), dtype=jnp.float64)},
        n_substeps=n_substeps,
        slack=slack,
    )


# ---------------------------------------------------------------------------
# 4. Observability Gramians and future-comb pass for `comb_1ex`
# ---------------------------------------------------------------------------

@jax.jit
def _gram_left_step(env, root_site):
    nxt = {}
    for (l, r), core in root_site.items():
        if l not in env:
            continue
        tmp = bt.contract('ac,cid->aid', env[l], core)
        val = bt.contract('aib,aid->bd', core.conj(), tmp)
        nxt[r] = nxt[r] + val if r in nxt else val
    return nxt


@jax.jit
def _gram_right_step(env, root_site):
    nxt = {}
    for (l, r), core in root_site.items():
        if r not in env:
            continue
        tmp = bt.contract('aib,bd->aid', core, env[r])
        val = bt.contract('aid,cid->ac', tmp, core.conj())
        nxt[l] = nxt[l] + val if l in nxt else val
    return nxt


@partial(jax.jit, static_argnames=('pad_bond',))
def _gram_site(root_site, el_site, er_site, pad_bond):
    b = next(iter(root_site.values())).shape[1]
    g = jnp.zeros((b, b), dtype=jnp.float64)
    vac_act = jnp.asarray(0.0, dtype=jnp.float64)
    for (l, r), core in root_site.items():
        tmp = bt.contract('ac,cjb->ajb', el_site[l], core)
        tmp = bt.contract('ajb,bd->ajd', tmp, er_site[r])
        contrib = bt.contract('aid,ajd->ij', core.conj(), tmp).real
        g = g + contrib
        if l != r:
            vac_act = vac_act + contrib[0, 0]
    extra = pad_bond - b
    return jnp.pad(g, ((0, extra), (0, extra))), vac_act


def root_grams(roots, pad_bond, return_active=False):
    n = len(roots)
    left_env = [{0: jnp.ones((1, 1), dtype=jnp.float64)}]
    for s in range(n - 1):
        left_env.append(_gram_left_step(left_env[-1], roots[s]))
    right_env = [None] * n
    right_env[-1] = {3: jnp.ones((1, 1), dtype=jnp.float64)}
    for s in range(n - 1, 0, -1):
        right_env[s - 1] = _gram_right_step(right_env[s], roots[s])
    grams, active_vacs = [], []
    for s in range(n):
        g, va = _gram_site(roots[s], left_env[s], right_env[s], pad_bond)
        grams.append(g)
        active_vacs.append(va)
    return (tuple(grams), tuple(active_vacs)) if return_active else tuple(grams)


def _pad_and_project_root(root, arm_overlap, left_dims, right_dims):
    out = {}
    for (l, r), val in root.items():
        proj = (val[:, :1, :] if arm_overlap is None
                else bt.contract('aib,ik->akb', val, arm_overlap[:val.shape[1], :]))
        out[l, r] = jnp.pad(
            proj, ((0, left_dims[l] - proj.shape[0]), (0, 0), (0, right_dims[r] - proj.shape[2])),
        )
    return out


_SQRT2 = math.sqrt(2.0)


@jax.jit
def _backbone_left_factor_step(left_factors, site_blocks):
    pieces = {}
    for (l, r), core in site_blocks.items():
        if l not in left_factors:
            continue
        terms, b_r = core.shape[0], core.shape[3]
        if r in (0, 3):
            if l == 2:
                continue
            moved = bt.contract('tab,tbpc->tapc', left_factors[l], core).reshape(terms, -1, b_r)
            if l == 1:
                pieces.setdefault(r, []).extend((_SQRT2 * moved.real, _SQRT2 * moved.imag))
            else:
                pieces.setdefault(r, []).append(moved.real)
        elif r == 1:
            moved = bt.contract('tab,tbpc->tapc', left_factors[l], core).reshape(terms, -1, b_r)
            pieces.setdefault(1, []).append(moved)
    nxt = {}
    sq_sum = jnp.asarray(0.0, dtype=jnp.float64)
    for r, plist in pieces.items():
        stacked = plist[0] if len(plist) == 1 else jnp.concatenate(plist, axis=1)
        _, c_r = jax.vmap(bt.qr)(stacked)
        nxt[r] = c_r
        sq_sum = sq_sum + (2.0 if r == 1 else 1.0) * jnp.sum(jnp.abs(c_r) ** 2)
    sc = jnp.sqrt(sq_sum)
    inv_sc = jnp.where(sc > 0.0, 1.0 / jnp.where(sc > 0.0, sc, 1.0), 1.0)
    out = {r: c_r * inv_sc for r, c_r in nxt.items()}
    if 1 in out:
        out[2] = out[1].conj()
    return out


@partial(jax.jit, static_argnames=('cap',))
def _compress_backbone_site(site_blocks, left_factors, right_overlap, site, cap, seed):
    tensors, heads, next_overlap = {}, {}, {}
    for q in sorted({k[0] for k in site_blocks} - {2}):
        real_bond = q in (0, 3)
        sub_flat, sub_shapes = {}, {}
        for (l, r), core in site_blocks.items():
            if l != q:
                continue
            contracted = bt.contract('tlpu,tuk->tlpk', core, right_overlap[r])
            sub_shapes[l, r] = (contracted.shape[2], contracted.shape[3])
            sub_flat[l, r] = contracted.reshape(contracted.shape[0], contracted.shape[1], -1)
        tails, layout, inverse = _pack(sub_flat, 2, real=real_bond)
        rank = min(cap, tails.shape[2])
        basis, heads[q], ov = bt.sketch_basis(
            tails, None, cap, key=jax.random.key(seed + 31 * site + q), left_factor=left_factors[q],
        )
        for k, block in _unpack(basis, layout, 1, inverse).items():
            block = block.reshape(rank, *sub_shapes[k])
            tensors[k] = block
            partner = (SWAP[k[0]], SWAP[k[1]])
            if k != partner:
                tensors[partner] = block.conj()
        next_overlap[q] = ov
        if q == 1:
            next_overlap[2] = ov.conj()
    return tensors, heads, next_overlap


def compress_backbone(proj_roots, cap, seed=0):
    n = len(proj_roots)
    terms = next(iter(proj_roots[0].values())).shape[0]
    left_factors = [{0: jnp.ones((terms, 1, 1), dtype=jnp.float64)}]
    for s in range(n - 1):
        left_factors.append(_backbone_left_factor_step(left_factors[-1], proj_roots[s]))
    back_tensors, back_heads = [None] * n, [None] * n
    overlap = {3: jnp.ones((terms, 1, 1), dtype=jnp.float64)}
    seed_arr = jnp.asarray(seed, dtype=jnp.int64)
    for s in range(n - 1, 0, -1):
        back_tensors[s], back_heads[s], overlap = _compress_backbone_site(
            proj_roots[s], left_factors[s], overlap, jnp.asarray(s, dtype=jnp.int64), cap, seed_arr,
        )
    return tuple(back_tensors), tuple(back_heads)


def strip_global_identity(roots, arms=None, id_vecs=None):
    """Quotient out physical global identity `I_S \\otimes I_B^{\\otimes N}` when representable in the arm span."""
    n = len(roots)
    v_ids, alphas = [], []
    cos_prod = 1.0
    for s, root in enumerate(roots):
        b_arm = next(iter(root.values())).shape[1]
        a = None if arms is None else arms[s]
        if a is None or len(a) == 0:
            e0 = jnp.zeros((b_arm,), dtype=jnp.float64).at[0].set(1.0)
            v_ids.append(e0)
            alphas.append(e0)
        else:
            iv = None if id_vecs is None else id_vecs[s]
            if iv is None:
                rows = None
            elif isinstance(iv, (tuple, list)):
                rows = tuple(
                    jnp.where((nm := jnp.linalg.norm(r.conj())) > 0.0, r.conj() / jnp.where(nm > 0.0, nm, 1.0), r.conj())
                    for r in iv
                )
            else:
                rc = iv.conj()
                nm = jnp.linalg.norm(rc, axis=-1, keepdims=True) if rc.ndim == 2 else jnp.linalg.norm(rc)
                rows = jnp.where(nm > 0.0, rc / jnp.where(nm > 0.0, nm, 1.0), rc)
            v = arm_ops.contract_arm(a, rows)
            nrm = float(jnp.linalg.norm(v))
            cos_prod *= nrm
            if cos_prod < 1.0 - 1e-6:
                return list(roots)
            alpha = v.conj()
            if v.shape[0] < b_arm:
                pad_k = b_arm - v.shape[0]
                v = jnp.pad(v, (0, pad_k))
                alpha = jnp.pad(alpha, (0, pad_k))
            v_ids.append(v)
            alphas.append(alpha)

    frame = [{k: bt.contract('aib,i->ab', val, v) for k, val in r.items()} for r, v in zip(roots, v_ids)]
    mat = contract_matrix(frame)
    c_val = jnp.trace(mat).real / float(n)
    c_abs = float(jnp.abs(c_val))
    mat_nrm = float(jnp.linalg.norm(mat))
    if c_abs == 0.0 or c_abs <= 1e-14 * mat_nrm:
        return list(roots)

    if n == 1:
        r0 = dict(roots[0])
        a0 = jnp.asarray(alphas[0].real, dtype=r0[0, 3].dtype)
        r0[0, 3] = r0[0, 3].at[0, :, 0].add(-c_val * a0)
        return [r0]

    b0 = [1] + [0] * n
    b3 = [0] * n + [1]
    for s, root in enumerate(roots):
        for (l, r), val in root.items():
            if l == 0:
                b0[s] = max(b0[s], val.shape[0])
            elif l == 3:
                b3[s] = max(b3[s], val.shape[0])
            if r == 0:
                b0[s + 1] = max(b0[s + 1], val.shape[2])
            elif r == 3:
                b3[s + 1] = max(b3[s + 1], val.shape[2])

    out = []
    for s, (root, alpha) in enumerate(zip(roots, alphas)):
        b_arm = next(iter(root.values())).shape[1]
        dl0 = 0 if s == 0 else 1
        dr0 = 0 if s == n - 1 else 1
        dl3 = 0 if s == 0 else 1
        dr3 = 0 if s == n - 1 else 1
        nr = {}
        for (l, r), val in root.items():
            pl = dl0 if l == 0 else (dl3 if l == 3 else 0)
            pr = dr0 if r == 0 else (dr3 if r == 3 else 0)
            nr[l, r] = jnp.pad(val, ((0, pl), (0, 0), (0, pr))) if (pl or pr) else val
        a_r = jnp.asarray(alpha.real, dtype=jnp.float64)
        if s < n - 1:
            blk = nr.get((0, 0), jnp.zeros((b0[s] + dl0, b_arm, b0[s + 1] + 1), dtype=jnp.float64))
            nr[0, 0] = blk.at[b0[s] if dl0 else 0, :, b0[s + 1]].set(a_r)
        if s > 0:
            blk = nr.get((3, 3), jnp.zeros((b3[s] + 1, b_arm, b3[s + 1] + dr3), dtype=jnp.float64))
            nr[3, 3] = blk.at[b3[s], :, b3[s + 1] if dr3 else 0].set(a_r)
        blk03 = nr.get((0, 3), jnp.zeros((b0[s] + dl0, b_arm, b3[s + 1] + dr3), dtype=jnp.float64))
        nr[0, 3] = blk03.at[b0[s] if dl0 else 0, :, b3[s + 1] if dr3 else 0].add(-c_val * a_r)
        out.append(nr)
    return out


def build_future(
    hamiltonian, site_params, shared_bath, step_fs, *,
    degree=6, observables=None, max_lags=75, stop_tol=1e-2,
    dual_arm_rank=6, dual_back_rank=6, bundle_rank=16,
    backbone_bt=True, backbone_bundle_rank=16,
    propagator=None, k_exp=2, krylov_dim=6, expander=expand_bond_cbe,
    seed=0, adjoint=True, guide=None,
    basis='bargmann', custom_gates=None, custom_metric=None,
):
    """Run one primal or dual observability pass on `comb_1ex`."""
    if observables is None or isinstance(observables, (int, np.integer)) or len(observables) == 0:
        raise ValueError(
            "observability='full' requires an explicit non-empty sequence of `observables` "
            "(comb TNs or (N, N) matrices, e.g. `comb_1ex.shadow_observables(n, 2, seed=0)`)."
        )
    n_sites = hamiltonian.shape[0]
    leg_metrics = bath.metric(
        basis, site_params, shared_bath, degree,
        n_sites=n_sites, custom_metric=custom_metric,
    )
    init_vecs = [lm.dual_init_vec if adjoint else lm.init_vec for lm in leg_metrics]
    trace_vecs = [lm.dual_trace_vec if adjoint else lm.trace_vec for lm in leg_metrics]
    arm_exacts = ['e0' if tv is None else tv for tv in trace_vecs]

    raw_gates = bath.step_gates(
        basis, site_params, shared_bath, step_fs, degree,
        n_sites=n_sites, adjoint=adjoint, metrics=leg_metrics, custom_gates=custom_gates,
    )
    step_gates = [tuple(g[k] for k in range(g.shape[0])) for g in raw_gates]
    mode_counts = [int(g.shape[0]) for g in raw_gates]
    vac_rows = []
    for s in range(n_sites):
        m_s, lm, iv = mode_counts[s], leg_metrics[s], init_vecs[s]
        if m_s == 0 or adjoint or lm.is_ortho:
            vac_rows.append(None if iv is None else iv.conj())
        else:
            s_arr, _ = arm_ops._prep_arm_metric(lm, m_s)
            g0 = (s_arr[:, :, 0] if iv is None
                  else jnp.einsum('mqp,mp->mq', s_arr, jnp.broadcast_to(jnp.asarray(iv, dtype=s_arr.dtype), (m_s, s_arr.shape[-1]))))
            vac_rows.append(jnp.einsum('mqp,mq->mp', s_arr, g0.conj()))

    if propagator is None:
        propagator = make_tdvp_propagator(
            hamiltonian, k_exp=k_exp, krylov_dim=krylov_dim, expander=expander,
        )
    site_dims = tuple(tuple(int(g.shape[-1]) for _ in range(int(g.shape[0]))) for g in raw_gates)
    g_bundles = guide['bundles'] if guide is not None else None
    g_back = guide['back_bundle'] if guide is not None else None
    dt_signed = -step_fs if adjoint else step_fs

    with_backbone = backbone_bt and n_sites > 1
    terms = [([], []) if m > 0 else None for m in mode_counts]
    root_terms = [[] for _ in range(n_sites)] if with_backbone else None
    def _prep_obs_net(obs):
        if isinstance(obs, (jnp.ndarray, np.ndarray)):
            mat = jnp.asarray(obs, dtype=jnp.complex128)
            if adjoint:
                mat = mat - (jnp.trace(mat) / float(n_sites)) * jnp.eye(n_sites, dtype=mat.dtype)
            return matrix_network(mat)
        if adjoint:
            return strip_global_identity(obs)
        return obs

    init_nets = [_prep_obs_net(obs) for obs in observables]

    site_idx = [jnp.asarray(s, dtype=jnp.int64) for s in range(n_sites)]
    has_bath = any(m > 0 for m in mode_counts)
    states = []
    for net0 in init_nets:
        arms = [
            arm_ops.initial_arms((site_dims[s],), 1, init_vec=init_vecs[s], bond=dual_arm_rank)[0]
            for s in range(n_sites)
        ]
        arm_dims = [a[0].shape[0] if len(a) > 0 else 1 for a in arms]
        roots = canonicalize(net0, cap=dual_back_rank, exact='e0', arm_dims=arm_dims)
        if has_bath:
            # Opening Strang half-step aligns backward/pilot lags with the forward staggered cut boundary.
            roots = propagator(roots, 0.5 * dt_signed, 0, dual_back_rank, exact='e0')
        arm_transfers = (
            [arm_ops.bundle_overlap(
                g_bundles[s][0] if (g_bundles is not None and g_bundles[s] is not None) else None,
                arms[s], a_dim=next(iter(roots[s].values())).shape[1],
            ) for s in range(n_sites)]
            if g_back is not None else None
        )
        states.append([roots, arms, arm_transfers])

    used = 0
    if states:
        lag_mems = []
        for lag in range(max_lags):
            lag_mem = 0.0
            for st in states:
                roots, arms, arm_transfers = st
                for site in range(n_sites):
                    if site:
                        roots[site - 1], roots[site] = shift_right(
                            roots[site - 1], roots[site], exact='e0', prefix_sites=site_idx[site],
                        )
                    if mode_counts[site] == 0:
                        continue
                    b_s, h_s = g_bundles[site] if (g_bundles is not None and g_bundles[site] is not None) else (None, None)
                    roots[site], arms[site], tr, _ = update_arm(
                        roots[site], arms[site], step_gates[site], dual_arm_rank,
                        bundle=b_s, heads=h_s, exact=arm_exacts[site],
                        pad_arm=True, metric=(None if adjoint else leg_metrics[site]),
                    )
                    if arm_transfers is not None and b_s is not None:
                        arm_transfers[site] = tr
                roots = propagator(
                    roots, dt_signed, n_sites - 1, dual_back_rank,
                    exact='e0', back_bundle=g_back, arm_transfers=arm_transfers,
                )
                st[0] = roots
                snap_roots = (
                    strip_global_identity(roots, arms, init_vecs)
                    if (with_backbone and adjoint) else roots
                )
                grams = root_grams(roots, dual_arm_rank)
                for site in range(n_sites):
                    if mode_counts[site] > 0:
                        padded = bt.pad_chain(arms[site], dual_arm_rank)
                        if stop_tol > 0.0:
                            v_u = arm_ops.contract_arm(arms[site], vac_rows[site])
                            g_s = grams[site]
                            tot_n2 = float(jnp.sum(jnp.diagonal(g_s)))
                            u_n2 = float(jnp.vdot(v_u, g_s[:v_u.shape[0], :v_u.shape[0]] @ v_u).real)
                            lag_mem += max(tot_n2 - u_n2, 0.0)
                        terms[site][0].append(padded)
                        terms[site][1].append(grams[site])
                    if with_backbone:
                        root_terms[site].append(snap_roots[site])
            used = lag + 1
            if stop_tol > 0.0:
                lag_mems.append(lag_mem)
                if bt.should_stop_lags(lag_mems, stop_tol):
                    break
    lags_used = [used] * len(init_nets)

    bundles = []
    back_bundle = None
    bond_dims = None
    if with_backbone:
        bond_dims = [{0: 1}] + [{} for _ in range(n_sites - 1)] + [{3: 1}]
        for site in range(n_sites - 1):
            for r_t in root_terms[site]:
                for (_, r), v in r_t.items():
                    bond_dims[site + 1][r] = max(bond_dims[site + 1].get(r, 0), v.shape[2])
    proj_roots = [] if with_backbone else None

    for site in range(n_sites):
        m = mode_counts[site]
        if m == 0:
            bundles.append(None)
            arm_overlap = None
        else:
            padded_list, gram_list = terms[site]
            tensors, factors, arm_overlap = bt.compress_chain(
                jnp.stack(padded_list, axis=1),
                jnp.stack(gram_list),
                bundle_rank,
                seed=seed + site,
                metric=leg_metrics[site],
                adjoint_guide=not adjoint,
            )
            terms[site] = None
            bundles.append((
                tuple(tensors[k] for k in range(m - 1)) + (tensors[-1][:, :, :1],),
                tuple(factors[k] for k in range(m)),
            ))
        if with_backbone:
            projected = [
                _pad_and_project_root(r_t, (None if arm_overlap is None else arm_overlap[t]), bond_dims[site], bond_dims[site + 1])
                for t, r_t in enumerate(root_terms[site])
            ]
            root_terms[site] = None
            proj_roots.append({
                k: jnp.stack([item[k] for item in projected], axis=0)
                for k in projected[0]
            })
    if with_backbone:
        back_bundle = compress_backbone(proj_roots, backbone_bundle_rank, seed=seed)

    eff_rank = max((b[0][0].shape[0] for b in bundles if b is not None), default=None)
    info = dict(
        basis=basis,
        observables=len(init_nets),
        lags_used=lags_used,
        bundle_rank=eff_rank,
        backbone_bt=with_backbone,
        backbone_bundle_rank=backbone_bundle_rank if with_backbone else None,
        bundle_terms_per_site=sum(lags_used),
    )
    return dict(bundles=(bundles if any(b is not None for b in bundles) else None), back_bundle=back_bundle, info=info)
