"""Hermitian comb state, trace-pinned cuts, arm updates, and exact readout."""
import math
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax

jax.config.update('jax_enable_x64', True)

SWAP = (0, 2, 1, 3)
PAIRS = tuple((a, b) for a in range(4) for b in range(4) if a & b == a)
DEFAULT_REG = float(jnp.finfo(jnp.float64).eps) ** 0.5
_TINY = float(jnp.finfo(jnp.float64).tiny)


def contract(equation, left, right):
    """Mixed real/complex einsum without promoting real operands to complex."""
    if left.dtype == right.dtype:
        return jnp.einsum(equation, left, right)
    if left.dtype == jnp.complex128:
        return lax.complex(jnp.einsum(equation, left.real, right),
                           jnp.einsum(equation, left.imag, right))
    return lax.complex(jnp.einsum(equation, left, right.real),
                       jnp.einsum(equation, left, right.imag))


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
            first = lax.complex(first * inverse, second * imag_scale)
        blocks[key] = first
    return blocks


def _householder_qr(matrix):
    """Pure-JAX reduced Householder QR (real/complex, any shape, GPU/vmap-native)."""
    m, n = matrix.shape
    k = min(m, n)
    if k == 0:
        return jnp.zeros((m, 0), dtype=matrix.dtype), jnp.zeros((0, n), dtype=matrix.dtype)
    rows = jnp.arange(m)

    def eliminate(r, j):
        col = jnp.where(rows >= j, r[:, j], 0.0)
        alpha = r[j, j]
        norm2 = jnp.sum((col.conj() * col).real)
        norm_x = jnp.where(norm2 > 0.0, jnp.sqrt(jnp.where(norm2 > 0.0, norm2, 1.0)), 0.0)
        abs_a = jnp.abs(alpha)
        sign = jnp.where(abs_a > 0.0, alpha / jnp.where(abs_a > 0.0, abs_a, 1.0), 1.0)
        v = col.at[j].set(alpha + sign * norm_x)
        v_norm2 = jnp.sum((v.conj() * v).real)
        tau = jnp.where(v_norm2 > 0.0, 2.0 / jnp.where(v_norm2 > 0.0, v_norm2, 1.0), 0.0)
        r = r - tau * jnp.outer(v, v.conj() @ r)
        return r, (v, tau)

    r, (vs, taus) = lax.scan(eliminate, matrix, jnp.arange(k))

    def accumulate(q, data):
        v, tau = data
        return q - tau * jnp.outer(v, v.conj() @ q), None

    q, _ = lax.scan(accumulate, jnp.eye(m, k, dtype=matrix.dtype), (vs, taus), reverse=True)
    return q, jnp.triu(r[:k, :])


def qr(matrix):
    """Reduced QR: LAPACK on CPU, pure-XLA Householder on GPU (avoids cuSOLVER stalls)."""
    if jax.default_backend() == 'cpu':
        return jnp.linalg.qr(matrix, mode='reduced')
    return _householder_qr(matrix)


def _svd_right_jw(matrix, rank):
    """Exact rank-capped right-orthonormal SVD on GPU via Householder QR + Jordan-Wielandt eigh.

    Avoids cuSOLVER's serial-batched gesvd (24x-40x faster on H100/A800) with zero
    condition-number squaring (exact to ~1e-14 down to sigma=1e-14*sigma_max) and exact
    1e-15 right-orthonormality even on rank-deficient matrices.
    """
    rows, columns = matrix.shape
    tall = rows >= columns
    if tall:
        q_red, r_sq = qr(matrix)
    else:
        q_red, r_t = qr(matrix.T.conj())
        r_sq = r_t.T.conj()
    k = r_sq.shape[0]
    z = jnp.zeros((k, k), dtype=r_sq.dtype)
    h_jw = jnp.block([[z, r_sq.T.conj()], [r_sq, z]])
    _, evecs = jnp.linalg.eigh(h_jw)
    v_orth, _ = qr(evecs[:k, ::-1][:, :rank])
    if tall:
        return q_red @ (r_sq @ v_orth), v_orth.T.conj()
    return r_sq @ v_orth, v_orth.T.conj() @ q_red.T.conj()


def svd_right(matrix, cap=math.inf):
    """Right-orthonormal rank-capped SVD (QR-SVD on CPU for O108 safety, JW-eigh on GPU)."""
    rows, columns = matrix.shape
    rank = min(cap, rows, columns)
    if rank == columns:
        return matrix, jnp.eye(columns, dtype=matrix.dtype)
    if rank == rows:
        q, r = qr(matrix.T.conj())
        return r.T.conj(), q.T.conj()
    if jax.default_backend() != 'cpu':
        return _svd_right_jw(matrix, rank)
    alg = lax.linalg.SvdAlgorithm.QR
    small, large = min(rows, columns), max(rows, columns)
    complex_input = matrix.dtype == jnp.complex128
    decomp, prod, scale = (4, 8, 6) if complex_input else (1, 2, 1)
    direct = decomp * (18 * large * small**2 + 60 * small**3) + 3 * scale * rows * rank
    qr_cost = (decomp * (12 * large * small**2 + 74 * small**3)
               + 3 * prod * rows * columns * rank + 3 * scale * small * rank)
    if qr_cost < direct:
        if rows < columns:
            q, r = qr(matrix.T.conj())
            u, s, vh = lax.linalg.svd(r.T.conj(), full_matrices=False, algorithm=alg)
            return u[:, :rank] * s[:rank], vh[:rank] @ q.T.conj()
        q, r = qr(matrix)
        u, s, vh = lax.linalg.svd(r, full_matrices=False, algorithm=alg)
        return q @ (u[:, :rank] * s[:rank]), vh[:rank]
    u, s, vh = lax.linalg.svd(matrix, full_matrices=False, algorithm=alg)
    return u[:, :rank] * s[:rank], vh[:rank]


def svd_left_basis(matrix, cap=math.inf):
    """Leading `min(cap, m, n)` orthonormal left singular vectors (QR-SVD on CPU, JW-eigh on GPU)."""
    rows, columns = matrix.shape
    rank = min(cap, rows, columns)
    if jax.default_backend() == 'cpu':
        u, _, _ = lax.linalg.svd(matrix, full_matrices=False, algorithm=lax.linalg.SvdAlgorithm.QR)
        return u[:, :rank]
    _, right = svd_right(matrix.T.conj(), cap=rank)
    return right.T.conj()


def cut(matrix, cap=16, weight=None, reg=DEFAULT_REG, pin_zero=True):
    """Orthogonal cut: optionally pin column 0 exact; optimize rows on the rest.

    With weight=None this is plain (or trace-pinned) SVD. With weight (channels, cols)
    it selects the leading left singular subspace of active @ weight^H with
    plain-norm tie-breaking at scale `reg`, then forms a non-expansive orthogonal
    projection.
    """
    rows, columns = matrix.shape
    if not pin_zero:
        if weight is None:
            return svd_right(matrix, cap)
        kept = min(cap, rows, columns)
        if kept == columns:
            return matrix, jnp.eye(columns, dtype=matrix.dtype)
        seen = matrix @ weight.conj().T
        future, plain = seen @ seen.conj().T, matrix @ matrix.conj().T
        gram = (future / jnp.maximum(jnp.trace(future).real, _TINY)
                + reg * plain / jnp.maximum(jnp.trace(plain).real, _TINY))
        _, vectors = jnp.linalg.eigh(gram)
        frame = vectors[:, ::-1][:, :kept]
        q, r = qr((frame.conj().T @ matrix).conj().T)
        return frame @ r.conj().T, q.conj().T
    if columns <= min(cap, rows + 1):
        return matrix, jnp.eye(columns, dtype=matrix.dtype)
    if cap == 1:
        return matrix[:, :1], jnp.zeros((1, columns), dtype=matrix.dtype).at[0, 0].set(1.0)
    if weight is None:
        left_rest, right_rest = svd_right(matrix[:, 1:], cap - 1)
        basis = jnp.zeros((right_rest.shape[0] + 1, columns), dtype=matrix.dtype)
        basis = basis.at[0, 0].set(1.0).at[1:, 1:].set(right_rest)
        return jnp.concatenate((matrix[:, :1], left_rest), axis=1), basis
    rest = matrix[:, 1:]
    kept = min(cap - 1, rows, columns - 1)
    seen = rest @ weight[:, 1:].conj().T
    future, plain = seen @ seen.conj().T, rest @ rest.conj().T
    gram = (future / jnp.maximum(jnp.trace(future).real, _TINY)
            + reg * plain / jnp.maximum(jnp.trace(plain).real, _TINY))
    _, vectors = jnp.linalg.eigh(gram)
    frame = vectors[:, ::-1][:, :kept]
    q, r = qr((frame.conj().T @ rest).conj().T)
    left = jnp.concatenate((matrix[:, :1], frame @ r.conj().T), axis=1)
    basis = jnp.zeros((kept + 1, columns), dtype=matrix.dtype)
    basis = basis.at[0, 0].set(1.0).at[1:, 1:].set(q.conj().T)
    return left, basis


def cut_covector(matrix, covector, cap=16, weight=None, reg=DEFAULT_REG):
    """Right-orthonormal cut M ~= L Q pinning unit(covector) as row 0 of Q.

    Conjugates columns by the exact unitary Householder reflection H mapping
    unit(covector) -> e_0, delegates to `cut(..., pin_zero=True)` on the strict
    orthogonal complement, and transforms back by H. Guarantees exact action
    `(L Q) @ covector == M @ covector`, exact unitarity `Q Q^H == I`, and exact
    subspace invariance `Q^H Q @ covector == covector` even for rank-deficient M.
    """
    vnorm = jnp.linalg.norm(covector)
    has_v = vnorm > 1e-30
    vhat = jnp.where(has_v, covector / jnp.where(has_v, vnorm, 1.0),
                     jnp.zeros_like(covector).at[0].set(1.0))
    e0 = jnp.zeros_like(vhat).at[0].set(1.0)
    v0 = vhat[0]
    abs_v0 = jnp.abs(v0)
    ph = jnp.where(abs_v0 > 1e-30, v0 / jnp.where(abs_v0 > 1e-30, abs_v0, 1.0), 1.0)
    u = vhat + ph * e0
    tau = 2.0 / jnp.vdot(u, u).real  # ||u||^2 = 2 + 2|v0| >= 2 always

    # Apply unitary H^H from the right in O(rows * cols): X H^H = -ph * (X - tau (X u) u^H)
    m_rot = -ph * (matrix - tau * jnp.outer(matrix @ u, u.conj()))
    w_rot = (None if weight is None else
             -ph * (weight - tau * jnp.outer(weight @ u, u.conj())))
    left, q_rot = cut(m_rot, cap=cap, weight=w_rot, reg=reg, pin_zero=True)
    # Transform right basis back by H: Q = Q_rot H = -ph^* * (Q_rot - tau (Q_rot u) u^H)
    q = -ph.conj() * (q_rot - tau * jnp.outer(q_rot @ u, u.conj()))
    return left, q


def matrix_network(matrix, tol=1e-14):
    """Encode a Hermitian (N, N) matrix into minimal-rank Hermitian-gauge backbone roots."""
    h = 0.5 * (jnp.asarray(matrix, dtype=jnp.complex128)
               + jnp.asarray(matrix, dtype=jnp.complex128).conj().T)
    n = h.shape[0]
    evals, evecs = jnp.linalg.eigh(h)
    max_ev = float(jnp.max(jnp.abs(evals)))
    keep = jnp.abs(evals) > tol * max(max_ev, 1e-30)
    lam = evals[keep]
    vecs = evecs[:, keep]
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
    """Traceless unit-modulus 2-design observable directly as a bond-dim-1 comb MPS.

    Satisfies E[O_{ij} O_{kl}^*] = delta_{ik} delta_{jl} - delta_{ij} delta_{kl}/N
    with uniform site weights (zero site-dropout variance for any N), exact Tr(O) = 0,
    exact ||O||_F = sqrt(N^2 - 1), and bond dimension 1 in every charge sector.
    """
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


def _givens(matrix, index, c, s, axis):
    if axis == 0:
        a, b = matrix[0, :], matrix[index, :]
        return matrix.at[0, :].set(c * a + s * b).at[index, :].set(-s * a + c * b)
    a, b = matrix[:, 0], matrix[:, index]
    return matrix.at[:, 0].set(c * a + s * b).at[:, index].set(-s * a + c * b)


@partial(jax.jit, static_argnames=('cap', 'protect_trace'))
def split_right(a, cap=math.inf, protect_trace=False, prefix_sites=1):
    """Left-orthogonalize site `a` into `(q_root, bond_c)`; optionally pin prefix identity."""
    aa, c = {}, {}
    for charge in sorted({key[1] for key in a} - {2}):
        blocks = {key: value.reshape(-1, value.shape[-1])
                  for key, value in a.items() if key[1] == charge}
        matrix, layout, inverse = _pack(blocks, 0, real=charge in (0, 3))
        if protect_trace and charge in (0, 3):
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
            left_t, right_t = cut(matrix.T, cap)
            q, r = right_t.T, left_t.T
            if rotate_trace:
                q = _givens(q, prefix_row, sine, -cosine, 0)
        elif cap == math.inf:
            q, r = qr(matrix)
        else:
            left_t, right_t = svd_right(matrix.T.conj(), cap)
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


@jax.jit
def absorb_left(c, b):
    """Contract bond matrix `c` into the left bond of site `b`."""
    bb = {}
    for key in sorted(b):
        partner = (SWAP[key[0]], SWAP[key[1]])
        if key[0] == 1 or (key[0] != 2 and key <= partner):
            value = contract('ab,bcr->acr', c[key[0]], b[key])
            bb[key] = value
            if key != partner:
                bb[partner] = value.conj()
    return bb


@partial(jax.jit, static_argnames=('cap', 'protect_trace'))
def shift_right(a, b, cap=math.inf, protect_trace=False, prefix_sites=1):
    """Move canonical center right; when protect_trace=True preserve the prefix identity."""
    aa, c = split_right(a, cap=cap, protect_trace=protect_trace, prefix_sites=prefix_sites)
    return aa, absorb_left(c, b)


@partial(jax.jit, static_argnames=('cap', 'protect_trace'))
def split_left(b, cap=math.inf, protect_trace=False, suffix_sites=1, weights=None):
    """Right-orthogonalize site `b` into `(bond_c, q_root)`; optionally pin suffix identity."""
    c, bb = {}, {}
    for charge in sorted({key[0] for key in b} - {2}):
        blocks = {key: value.reshape(value.shape[0], -1)
                  for key, value in b.items() if key[0] == charge}
        matrix, layout, inverse = _pack(blocks, 1, real=charge in (0, 3))
        weight = None if weights is None else weights.get(charge)
        rotate_trace = protect_trace and charge == 0 and (0, 0) in blocks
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
        left, right = cut(matrix, cap, weight=weight, pin_zero=protect_trace and charge in (0, 3))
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


@jax.jit
def absorb_right(a, c):
    """Contract bond matrix `c` into the right bond of site `a`."""
    aa = {}
    for key in sorted(a):
        partner = (SWAP[key[0]], SWAP[key[1]])
        if key[1] == 1 or (key[1] != 2 and key <= partner):
            value = contract('abc,cd->abd', a[key], c[key[1]])
            aa[key] = value
            if key != partner:
                aa[partner] = value.conj()
    return aa


@partial(jax.jit, static_argnames=('cap', 'protect_trace'))
def shift_left(a, b, cap=math.inf, protect_trace=False, suffix_sites=1, weights=None):
    """Move canonical center left; when protect_trace=True preserve the suffix identity."""
    c, bb = split_left(b, cap=cap, protect_trace=protect_trace,
                       suffix_sites=suffix_sites, weights=weights)
    return absorb_right(a, c), bb


def canonicalize(roots, protect_trace=False):
    """Sweep right then left so the comb center sits at site 0."""
    n = len(roots)
    idx_arr = [jnp.asarray(i, dtype=jnp.int64) for i in range(n + 1)]
    for site in range(n - 1):
        roots[site], roots[site + 1] = shift_right(
            roots[site], roots[site + 1], protect_trace=protect_trace, prefix_sites=idx_arr[site + 1],
        )
    for site in range(n - 1, 0, -1):
        roots[site - 1], roots[site] = shift_left(
            roots[site - 1], roots[site], protect_trace=protect_trace, suffix_sites=idx_arr[n - site],
        )
    return roots


def initial_arms(dimensions, n_sites, init_vec=None, bond=1):
    """Thermal vacuum arms for shared `(d_0, ...)` or per-site `((d_0, ...), ...)` dims.

    When `bond > 1`, pre-allocates exact static right-to-left arm bond shapes
    `r[m] = min(bond, d_m * r[m+1])` with `vec` at `[0, :, 0]` so `advance_arm`
    compiles once with zero dynamic-shape recompilations.
    """
    def _build_arm(site_dims):
        m = len(site_dims)
        r = [1] * (m + 1)
        if bond > 1:
            for i in range(m - 1, -1, -1):
                r[i] = min(bond, site_dims[i] * r[i + 1])
        cores = []
        for i, d in enumerate(site_dims):
            core = jnp.zeros((r[i], d, r[i + 1]), dtype=jnp.float64)
            if init_vec is None:
                core = core.at[0, 0, 0].set(1.0)
            else:
                core = core.at[0, :, 0].set(jnp.asarray(init_vec, dtype=jnp.float64))
            cores.append(core)
        return tuple(cores)

    if dimensions and isinstance(dimensions[0], int):
        arm = _build_arm(dimensions)
        return [arm for _ in range(n_sites)]
    return [_build_arm(site_dims) for site_dims in dimensions]


def pad_roots(roots, arm_rank, back_rank, site_dims, protect_trace=True):
    """Zero-pad `roots` to static `(b[s][l], a_site[s], b[s+1][r])` and right-canonicalize.

    Eliminates step-to-step bond-growth recompilations while preserving the initial
    state, right-canonical orthonormality, and trace pinning to machine precision.
    """
    n = len(roots)
    a_site = []
    for dims in site_dims:
        r = 1
        for d in reversed(dims):
            r = min(arm_rank, d * r)
        a_site.append(r)

    lq = [{0: 1, 1: 0, 3: 0}]
    for s in range(n):
        a = a_site[s]
        lq.append({
            0: min(back_rank, lq[s][0] * a),
            1: min(back_rank, (lq[s][0] + lq[s][1]) * a),
            3: min(back_rank, (lq[s][0] + 2 * lq[s][1] + lq[s][3]) * a),
        })
    rq = [None] * (n + 1)
    rq[n] = {0: 0, 1: 0, 3: 1}
    for s in range(n - 1, -1, -1):
        a = a_site[s]
        rq[s] = {
            3: min(back_rank, rq[s + 1][3] * a),
            1: min(back_rank, (rq[s + 1][1] + rq[s + 1][3]) * a),
            0: min(back_rank, (rq[s + 1][0] + 2 * rq[s + 1][1] + rq[s + 1][3]) * a),
        }

    b = [{0: 1}]
    for s in range(1, n):
        b0 = min(back_rank, lq[s][0], rq[s][0])
        b1 = min(back_rank, lq[s][1], rq[s][1])
        b3 = min(back_rank, lq[s][3], rq[s][3])
        b.append({0: b0, 1: b1, 2: b1, 3: b3})
    b.append({3: 1})

    # Respect any existing larger initial bond (truncated cleanly by the R->L sweep below)
    for s, root in enumerate(roots):
        for (l, r), val in root.items():
            b[s][l] = max(b[s][l], val.shape[0])
            a_site[s] = max(a_site[s], val.shape[1])
            b[s + 1][r] = max(b[s + 1][r], val.shape[2])

    padded = [
        {
            (l, r): jnp.pad(
                val,
                ((0, b[s][l] - val.shape[0]),
                 (0, a_site[s] - val.shape[1]),
                 (0, b[s + 1][r] - val.shape[2])),
            )
            for (l, r), val in root.items()
        }
        for s, root in enumerate(roots)
    ]
    idx_arr = [jnp.asarray(i, dtype=jnp.int64) for i in range(n + 1)]
    for s in range(n - 1, 0, -1):
        padded[s - 1], padded[s] = shift_left(
            padded[s - 1], padded[s], cap=back_rank,
            protect_trace=protect_trace, suffix_sites=idx_arr[n - s],
        )
    return padded


@partial(jax.jit, static_argnames=('pad_arm',))
def enter_arm(root, pad_arm=False):
    charges = tuple(sorted({right - left for left, right in root} - {2}))
    a_dim = next(iter(root.values())).shape[1]
    factors, centers = {}, []
    for charge in charges:
        blocks = {key: value.transpose(0, 2, 1).reshape(-1, value.shape[1])
                  for key, value in root.items() if key[1] - key[0] == charge}
        matrix, layout, inverse = _pack(blocks, 0, real=charge in (0, 3))
        q, r = qr(matrix)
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
        matrix = contract('ab,bc->ac', factor, center)
        value = matrix.reshape(root[key].shape[0], root[key].shape[2],
                               center.shape[-1]).transpose(0, 2, 1)
        result[key] = value
        partner = (SWAP[key[0]], SWAP[key[1]])
        if key != partner:
            result[partner] = value.conj()
    return result


@partial(jax.jit, static_argnames=('charges', 'cap', 'protect_trace'))
def advance_arm(centers, arm, gates, charges, cap=16, bundle=None, heads=None,
                trace_vec=None, bundle_scale=1.0, protect_trace=True):
    """Apply conditional mode gates along one arm and sweep back with trace-exact cuts."""
    branches = []

    def forward(current, data):
        tensor, gate = data
        following, blocks = [], []
        for center, charge in zip(current, charges):
            selected = gate[charge]
            complex_branch = center.dtype == jnp.complex128
            if not complex_branch:
                selected = selected.real
            rows, left = center.shape
            physical, output = tensor.shape[1], selected.shape[0]
            mixed, same = (4, 8) if complex_branch else (2, 2)
            center_first = mixed * rows * left * physical + same * rows * physical * output
            gate_first = mixed * left * physical * output + same * rows * left * output
            if center_first <= gate_first:
                theta = contract('al,ldr->adr', center, tensor)
                theta = contract('adr,pd->apr', theta, selected)
            else:
                theta = contract('ldr,pd->lpr', tensor, selected)
                theta = contract('al,lpr->apr', center, theta)
            q, r = qr(theta.reshape(-1, tensor.shape[-1]))
            following.append(r)
            blocks.append(q.reshape(rows, output, q.shape[-1]))
        return tuple(following), tuple(blocks)

    index = 0
    while index < len(arm):
        tensor = arm[index]
        stationary = all(
            center.shape[1] == tensor.shape[-1]
            and min(center.shape[0] * tensor.shape[1], tensor.shape[-1]) == center.shape[0]
            for center in centers
        )
        stop = index + 1
        if stationary:
            while (stop < len(arm) and arm[stop].shape == tensor.shape
                   and gates[stop].shape == gates[index].shape):
                stop += 1
        if stop - index == 1:
            centers, block = forward(centers, (tensor, gates[index]))
            branches.append(block)
        else:
            centers, packed = lax.scan(
                forward, centers,
                (jnp.stack(arm[index:stop]), jnp.stack(gates[index:stop])),
            )
            branches.extend(tuple(packed[c][j] for c in range(len(charges)))
                            for j in range(stop - index))
        index = stop

    order = (tuple(i for i, c in enumerate(charges) if c != 1)
             + tuple(i for i, c in enumerate(charges) if c == 1))
    weighted = bundle is not None
    orth_trace = protect_trace and (trace_vec is not None)

    def backward(state, data):
        if orth_trace:
            if weighted:
                current, transfer, t_right = state
                block, b_tensor, head = data
            else:
                current, t_right = state
                block = data
        elif weighted:
            current, transfer = state
            block, b_tensor, head = data
        else:
            current, block = state, data
        theta = tuple(contract('adr,rb->adb', branch, center)
                      for branch, center in zip(block, current))
        physical, new_right = theta[0].shape[1:]
        columns = physical * new_right
        rows = sum((2 if c == 1 else 1) * v.shape[0] for c, v in zip(charges, theta))
        reading = (jnp.einsum('lpk,kr->lpr', bundle_scale * b_tensor, transfer)
                   if weighted else None)
        t_col = jnp.outer(trace_vec, t_right).reshape(-1) if orth_trace else None
        keep_all = columns <= (min(cap, rows + 1) if protect_trace else min(cap, rows))
        if keep_all:
            tensor = jnp.eye(columns, dtype=jnp.float64).reshape(columns, physical, new_right)
            next_centers = tuple(v.reshape(v.shape[0], columns) for v in theta)
            if orth_trace:
                if weighted:
                    return (next_centers, jnp.einsum('lpr,spr->ls', reading, tensor), t_col), tensor
                return (next_centers, t_col), tensor
            if weighted:
                return (next_centers, jnp.einsum('lpr,spr->ls', reading, tensor)), tensor
            return next_centers, tensor
        scale = jnp.sqrt(jnp.asarray(2.0, dtype=jnp.float64)) if 1 in charges else jnp.asarray(1.0)
        inverse = jnp.reciprocal(scale) if 1 in charges else scale
        pieces = []
        for idx in order:
            matrix = theta[idx].reshape(theta[idx].shape[0], -1)
            if charges[idx] == 1:
                pieces.extend((scale * matrix.real, scale * matrix.imag))
            else:
                pieces.append(matrix)
        weight = head @ reading.reshape(reading.shape[0], columns) if weighted else None
        if orth_trace:
            left, right = cut_covector(jnp.concatenate(pieces), t_col, cap, weight)
            next_t = right @ t_col
        else:
            left, right = cut(jnp.concatenate(pieces), cap, weight, pin_zero=protect_trace)
        following = [None] * len(charges)
        offset = 0
        for idx in order:
            n_rows = theta[idx].shape[0]
            value = left[offset:offset + n_rows]
            offset += n_rows
            if charges[idx] == 1:
                imag = left[offset:offset + n_rows]
                offset += n_rows
                value = lax.complex(value * inverse, imag * inverse)
            following[idx] = value
        tensor = right.reshape(right.shape[0], physical, new_right)
        if orth_trace:
            if weighted:
                return (tuple(following), jnp.einsum('lpr,spr->ls', reading, tensor), next_t), tensor
            return (tuple(following), next_t), tensor
        if weighted:
            return (tuple(following), jnp.einsum('lpr,spr->ls', reading, tensor)), tensor
        return tuple(following), tensor

    updated = [None] * len(arm)
    t_init = jnp.ones((1,), dtype=jnp.float64)
    if orth_trace:
        state = (
            (centers, jnp.ones((bundle[-1].shape[-1], centers[0].shape[-1]), dtype=jnp.float64), t_init)
            if weighted else (centers, t_init)
        )
    else:
        state = (
            (centers, jnp.ones((bundle[-1].shape[-1], centers[0].shape[-1]), dtype=jnp.float64))
            if weighted else centers
        )
    index = len(arm) - 1
    while index >= 0:
        cur_centers = state[0] if (weighted or orth_trace) else state
        block = branches[index]
        physical, new_right = block[0].shape[1], cur_centers[0].shape[-1]
        rows = sum((2 if c == 1 else 1) * b.shape[0] for c, b in zip(charges, block))
        rank = (1 + min(cap - 1, rows, physical * new_right - 1) if protect_trace
                else min(cap, rows, physical * new_right))
        stationary = all(center.shape == (branch.shape[0], rank)
                         for center, branch in zip(cur_centers, block))
        start = index
        if stationary:
            while (start > 0
                   and (not weighted or bundle[start - 1].shape == bundle[index].shape)
                   and all(p.shape == c.shape for p, c in zip(branches[start - 1], block))):
                start -= 1
        if start == index:
            step_data = (block, bundle[index], heads[index]) if weighted else block
            state, updated[index] = backward(state, step_data)
        else:
            packed_branches = tuple(jnp.stack([branches[j][c] for j in range(start, index + 1)])
                                    for c in range(len(charges)))
            step_data = ((packed_branches, jnp.stack(bundle[start:index + 1]),
                          jnp.stack(heads[start:index + 1]))
                         if weighted else packed_branches)
            state, tensors = lax.scan(backward, state, step_data, reverse=True)
            for j in range(start, index + 1):
                updated[j] = tensors[j - start]
        index = start - 1
    if orth_trace:
        if weighted:
            out_centers, transfer, t_root = state
        else:
            out_centers, t_root = state
            transfer = None
        alpha = jnp.linalg.norm(t_root)
        safe_a = jnp.where(alpha > 1e-30, alpha, 1.0)
        e0 = jnp.zeros_like(t_root).at[0].set(1.0)
        sign = jnp.where(t_root[0] >= 0.0, 1.0, -1.0)
        u = t_root + sign * alpha * e0
        u_n2 = jnp.dot(u, u)
        eye = jnp.eye(t_root.shape[0], dtype=jnp.float64)
        hh = -sign * (eye - jnp.where(u_n2 > 1e-30, 2.0 / jnp.where(u_n2 > 1e-30, u_n2, 1.0), 0.0)
                      * jnp.outer(u, u))
        root_arm = contract('ab,bdr->adr', hh, updated[0])
        updated[0] = root_arm.at[0].set(root_arm[0] / safe_a)
        out_centers = tuple(contract('ra,ba->rb', c, hh) for c in out_centers)
        out_centers = tuple(c.at[:, 0].set(c[:, 0] * safe_a) for c in out_centers)
        if weighted:
            transfer = contract('la,ba->lb', transfer, hh)
            transfer = transfer.at[:, 0].set(transfer[:, 0] / safe_a)
        return out_centers, tuple(updated), transfer
    if weighted:
        return state[0], tuple(updated), state[1]
    return state, tuple(updated), None


def update_arm(root, arm, gates, cap=16, bundle=None, heads=None,
               trace_vec=None, bundle_scale=1.0, protect_trace=True, pad_arm=False):
    charges = tuple(sorted({right - left for left, right in root} - {2}))
    factors, centers = enter_arm(root, pad_arm=pad_arm)
    centers, updated, transfer = advance_arm(
        centers, arm, gates, charges, cap, bundle, heads,
        trace_vec=trace_vec, bundle_scale=bundle_scale, protect_trace=protect_trace,
    )
    return leave_arm(root, factors, centers), updated, transfer


def output_frame(roots, arms=None, trace_vec=None):
    """Exact bath-traced readout frame; protected arms contract directly via index 0."""
    if arms is None:
        return [{key: value[:, 0, :] for key, value in root.items()} for root in roots]
    frame = []
    for root, arm in zip(roots, arms):
        rows = (trace_vec,) * len(arm) if trace_vec is not None else ()
        t_arm = contract_arm(arm, rows)
        frame.append({key: contract('aib,i->ab', value, t_arm) for key, value in root.items()})
    return frame


def contract_arm(arm, rows=()):
    """Contract an arm with vacuum e_0 (rows=()) or per-mode vectors `rows` (modes, d)."""
    vacuum = not rows
    value = jnp.ones((1,), dtype=jnp.result_type(arm[0], *rows))

    def step(value, data):
        if vacuum:
            return contract('r,lr->l', value, data[:, 0, :]), None
        tensor, row = data
        return contract('ad,d->a', contract('adr,r->ad', tensor, value), row), None

    index = len(arm) - 1
    while index >= 0:
        start = index
        if arm[index].shape[0] == arm[index].shape[-1]:
            while start > 0 and arm[start - 1].shape == arm[index].shape:
                start -= 1
        if start == index:
            data = arm[index] if vacuum else (arm[index], rows[index])
            value, _ = step(value, data)
        else:
            tensors = jnp.stack(arm[start:index + 1])
            data = tensors if vacuum else (tensors, jnp.stack(rows[start:index + 1]))
            value, _ = lax.scan(step, value, data, reverse=True)
        index = start - 1
    return value


@jax.jit
def contract_matrix(frame):
    """Contract a site-backbone frame into the dense (N, N) electronic matrix."""
    carry = {0: jnp.ones((1,), dtype=jnp.float64)}
    for site, root in enumerate(frame):
        following = {}
        for (left, right), matrix in root.items():
            if left not in carry:
                continue
            value = contract('...a,ab->...b', carry[left], matrix)
            if right not in following:
                axes = 2 if right == 3 else int(right != 0)
                dtype = jnp.float64 if right == 0 else jnp.complex128
                following[right] = jnp.zeros((site + 1,) * axes + (matrix.shape[-1],), dtype=dtype)
            if left == right:
                indices = ((slice(None),) if right == 0 else
                           (slice(0, site),) * (2 if right == 3 else 1))
            elif left == 0:
                indices = (site, site) if right == 3 else (site,)
            else:
                indices = (site, slice(0, site)) if left == 1 else (slice(0, site), site)
            following[right] = following[right].at[indices].set(value)
        carry = following
    return carry[3][:, :, 0]


@jax.jit
def observe(frame, rotation):
    """Boundary electronic density matrix U rho U^H."""
    rho = contract_matrix(frame)
    return rotation @ rho @ rotation.T.conj()


@jax.jit
def observe_interior(roots, arms, frame, coherence_rows, pre, post):
    """Exact interior-offset electronic density matrix using per-site coherence rows."""
    local = []
    for root, arm, current, site_rows in zip(roots, arms, frame, coherence_rows):
        coh = contract_arm(arm, site_rows)
        traces = jnp.stack((coh, coh.conj()))
        local.append({
            key: jnp.concatenate((current[key][None], contract('aib,ci->cab', tensor, traces)))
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
