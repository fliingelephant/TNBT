"""Topology-, solver-, and basis-independent Tensor Network Balanced Truncation (BT).

Pure-JAX core with zero imports from any other `tnbt` module:
  1. Unified observability-weighted truncation `cut(M, cap, *, exact, weight, ...)`:
       - Plain SVD:        `exact=None, weight=None`
       - Trace-only BT:    `exact='e0'` or `exact=t` (`Q = {I}`, zero-lag BT)
       - Full BT:          `exact=t, weight=W` (`Q = {I} U Q_future`)
       - Traceless BT:     `exact=None, weight=W` (e.g. 2DES off-diagonal sectors)
       - General exact Q:  `exact=(p, cols)` (arbitrary p conserved linear functionals)
     Uses QR-reduced square-root SVD (zero normal-equation squaring) and supports
     static-shape padding (`pad=True`).
  2. Universal local leg basis/metric `LocalMetric(to_ortho, from_ortho, trace_vec)`
     (PyTree-native) with intrinsic adjoint `dual_map` and arbitrary-leg `pullback_leg`.
  3. Observability compression (`sketch_basis`, `compress_chain`, `chain_heads`) and
     unified primal-dual fixed-point driver `build_observability(..., dual_iters=0)`.
"""
from dataclasses import dataclass
from functools import partial
import math

import jax
import jax.numpy as jnp
from jax import lax

jax.config.update('jax_enable_x64', True)

DEFAULT_REG = float(jnp.finfo(jnp.float64).eps) ** 0.5
_OVERSAMPLE = 8


# ---------------------------------------------------------------------------
# 1. Mixed-dtype contraction, GPU-safe QR/SVD, and unified BT `cut`
# ---------------------------------------------------------------------------

def contract(equation, left, right):
    """Mixed real/complex einsum without promoting real operands to complex."""
    if left.dtype == right.dtype:
        return jnp.einsum(equation, left, right)
    if left.dtype == jnp.complex128:
        return lax.complex(jnp.einsum(equation, left.real, right),
                           jnp.einsum(equation, left.imag, right))
    return lax.complex(jnp.einsum(equation, left, right.real),
                       jnp.einsum(equation, left, right.imag))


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
    """Reduced QR: LAPACK on CPU, pure-XLA Householder on GPU."""
    if jax.default_backend() == 'cpu':
        return jnp.linalg.qr(matrix, mode='reduced')
    return _householder_qr(matrix)


def _svd_right_jw(matrix, rank):
    """Exact rank-capped right-orthonormal SVD on GPU via Householder QR + Jordan-Wielandt eigh."""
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
    """Right-orthonormal rank-capped SVD (QR-SVD on CPU, JW-eigh on GPU)."""
    rows, columns = matrix.shape
    rank = min(cap, rows, columns)
    if rank == 0:
        return jnp.zeros((rows, 0), dtype=matrix.dtype), jnp.zeros((0, columns), dtype=matrix.dtype)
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
    if rank == 0:
        return jnp.zeros((rows, 0), dtype=matrix.dtype)
    if jax.default_backend() == 'cpu':
        u, _, _ = lax.linalg.svd(matrix, full_matrices=False, algorithm=lax.linalg.SvdAlgorithm.QR)
        return u[:, :rank]
    _, right = svd_right(matrix.T.conj(), cap=rank)
    return right.T.conj()


def _pad_cut_factors(left, basis, cap):
    k = basis.shape[0]
    if cap == math.inf or k >= cap:
        return left, basis
    pad_k = cap - k
    return jnp.pad(left, ((0, 0), (0, pad_k))), jnp.pad(basis, ((0, pad_k), (0, 0)))


def _weighted_frame(active, weight, kept, reg):
    """Square-root SVD left frame maximizing `||U^H active weight^H||_F^2 + reg ||U^H active||_F^2`."""
    seen = active @ weight.conj().T
    n_s = jnp.linalg.norm(seen)
    s_blk = jnp.where(n_s > 0.0, seen / jnp.where(n_s > 0.0, n_s, 1.0), 0.0)
    if active.shape[1] > active.shape[0]:
        _, r_t = qr(active.T.conj())
        r_mat = r_t.T.conj()
    else:
        r_mat = active
    n_r = jnp.linalg.norm(r_mat)
    r_blk = jnp.where(n_r > 0.0, r_mat / jnp.where(n_r > 0.0, n_r, 1.0), 0.0)
    stacked = jnp.concatenate((s_blk, jnp.sqrt(reg) * r_blk), axis=1)
    return svd_left_basis(stacked, cap=kept)


def _cut_unconstrained(matrix, cap, weight, reg):
    rows, columns = matrix.shape
    if weight is None:
        return svd_right(matrix, cap)
    kept = min(cap, rows, columns)
    if kept == 0:
        return jnp.zeros((rows, 0), dtype=matrix.dtype), jnp.zeros((0, columns), dtype=matrix.dtype)
    if kept == columns:
        return matrix, jnp.eye(columns, dtype=matrix.dtype)
    if kept == rows:
        q, r = qr(matrix.conj().T)
        return r.conj().T, q.conj().T
    frame = _weighted_frame(matrix, weight, kept, reg)
    q, r = qr((frame.conj().T @ matrix).conj().T)
    return frame @ r.conj().T, q.conj().T


def cut(matrix, cap=16, *, exact=None, weight=None, reg=DEFAULT_REG, pad=False):
    """Unified Balanced Truncation cut `M ~= L Q` for observability `Q = (exact, weight)`.

    - `exact=None, weight=None`: Plain SVD (`Q = empty`).
    - `exact='e0'`: Fast exact preservation of column 0 (trace-anchored `Q_exact = {e_0}`).
    - `exact=vec` (1D `(cols,)`): Unitary Householder preservation of `unit(vec)` (`(L Q) @ vec == M @ vec`).
    - `exact=mat` (2D `(p, cols)`): Exact preservation of `p` arbitrary linear functionals (`(L Q) @ mat^H == M @ mat^H`).
    - `weight` (`(channels, cols)`): Future observability factor minimized via square-root SVD
      (no normal-equation squaring) with plain-norm tie-breaking at scale `reg`.
    - `pad=True`: Zero-pad bond axis to static width `cap` (zero XLA recompilation).
    """
    rows, columns = matrix.shape
    dtype = matrix.dtype
    if weight is not None:
        dtype = jnp.result_type(dtype, weight)
    if exact is not None and not isinstance(exact, str):
        dtype = jnp.result_type(dtype, exact)
    matrix = jnp.asarray(matrix, dtype=dtype)
    if weight is not None:
        weight = jnp.asarray(weight, dtype=dtype)

    if exact is None:
        left, basis = _cut_unconstrained(matrix, cap, weight, reg)
        return _pad_cut_factors(left, basis, cap) if pad else (left, basis)

    if isinstance(exact, str):
        if exact != 'e0':
            raise ValueError(f"exact string must be 'e0', got {exact!r}.")
        if columns <= min(cap, rows + 1):
            left, basis = matrix, jnp.eye(columns, dtype=matrix.dtype)
            return _pad_cut_factors(left, basis, cap) if pad else (left, basis)
        if cap == 1 or columns == 1:
            left = matrix[:, :1]
            basis = jnp.zeros((1, columns), dtype=matrix.dtype).at[0, 0].set(1.0)
            return _pad_cut_factors(left, basis, cap) if pad else (left, basis)
        w_rest = None if weight is None else weight[:, 1:]
        left_rest, right_rest = _cut_unconstrained(matrix[:, 1:], cap - 1, w_rest, reg)
        left = jnp.concatenate((matrix[:, :1], left_rest), axis=1)
        basis = jnp.zeros((right_rest.shape[0] + 1, columns), dtype=matrix.dtype)
        basis = basis.at[0, 0].set(1.0).at[1:, 1:].set(right_rest)
        return _pad_cut_factors(left, basis, cap) if pad else (left, basis)

    exact = jnp.asarray(exact, dtype=dtype)
    if exact.ndim == 1:
        vnorm = jnp.linalg.norm(exact)
        has_v = vnorm > 1e-30
        vhat = jnp.where(has_v, exact / jnp.where(has_v, vnorm, 1.0),
                         jnp.zeros_like(exact).at[0].set(1.0))
        e0 = jnp.zeros_like(vhat).at[0].set(1.0)
        v0 = vhat[0]
        abs_v0 = jnp.abs(v0)
        ph = jnp.where(abs_v0 > 1e-30, v0 / jnp.where(abs_v0 > 1e-30, abs_v0, 1.0), 1.0)
        u = vhat + ph * e0
        tau = 2.0 / jnp.vdot(u, u).real
        m_rot = -ph * (matrix - tau * jnp.outer(matrix @ u, u.conj()))
        w_rot = (None if weight is None else
                 -ph * (weight - tau * jnp.outer(weight @ u, u.conj())))
        left, q_rot = cut(m_rot, cap=cap, exact='e0', weight=w_rot, reg=reg, pad=pad)
        q = -ph.conj() * (q_rot - tau * jnp.outer(q_rot @ u, u.conj()))
        return left, q

    if exact.ndim == 2:
        p = exact.shape[0]
        if p == 0:
            left, basis = _cut_unconstrained(matrix, cap, weight, reg)
            return _pad_cut_factors(left, basis, cap) if pad else (left, basis)
        row_norms = jnp.linalg.norm(exact, axis=1, keepdims=True)
        exact_n = jnp.where(row_norms > 0.0, exact / jnp.where(row_norms > 0.0, row_norms, 1.0), 0.0)
        _, sv_ex, vh_ex = lax.linalg.svd(exact_n, full_matrices=False, algorithm=lax.linalg.SvdAlgorithm.QR)
        if isinstance(sv_ex, jax.core.Tracer):
            k_ex = min(p, columns)
            if cap != math.inf and k_ex > cap:
                raise ValueError(f'cap={cap} cannot satisfy {k_ex} exact constraints.')
            u_full, _ = jnp.linalg.qr(exact_n.conj().T, mode='complete')
        else:
            tol_ex = 1e-13 * jnp.maximum(sv_ex[0], 1e-30)
            k_ind = int(jnp.sum(sv_ex > tol_ex))
            if k_ind == 0:
                left, basis = _cut_unconstrained(matrix, cap, weight, reg)
                return _pad_cut_factors(left, basis, cap) if pad else (left, basis)
            if cap != math.inf and k_ind > cap:
                raise ValueError(f'cap={cap} cannot satisfy {k_ind} independent exact constraints.')
            k_ex = k_ind
            u_full, _ = jnp.linalg.qr(vh_ex[:k_ex].conj().T, mode='complete')
        u_ex = u_full[:, :k_ex]
        basis_ex = u_ex.conj().T
        left_ex = matrix @ u_ex
        if (cap != math.inf and k_ex >= cap) or k_ex >= columns:
            return _pad_cut_factors(left_ex, basis_ex, cap) if pad else (left_ex, basis_ex)
        u_perp = u_full[:, k_ex:]
        m_perp = matrix @ u_perp
        w_perp = None if weight is None else (weight @ u_perp)
        rem_cap = math.inf if cap == math.inf else cap - k_ex
        left_p, basis_p_sub = _cut_unconstrained(m_perp, rem_cap, w_perp, reg)
        basis_p = basis_p_sub @ u_perp.conj().T
        left = jnp.concatenate((left_ex, left_p), axis=1)
        basis = jnp.concatenate((basis_ex, basis_p), axis=0)
        return _pad_cut_factors(left, basis, cap) if pad else (left, basis)

    raise ValueError(f'exact must be None, "e0", 1D covector, or 2D (p, cols); got ndim={exact.ndim}.')


# ---------------------------------------------------------------------------
# 2. Universal local leg basis/metric, intrinsic adjoint, and leg pullback
# ---------------------------------------------------------------------------

@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class LocalMetric:
    """Universal PyTree-native local leg coordinate metric: `<y, x> = (S y)^H (S x)`.

    Unifies system legs (trace-anchored Pauli B^(alpha)), bath legs (Bargmann, thermal Fock,
    Wigner-Hermite), and temporal legs (CC-TEMPO):
      - `to_ortho`: `S` of shape `(d, d)` or `(M, d, d)`, or `None` when orthonormal (`S = I`).
      - `from_ortho`: `S^-1` of matching shape, or `None`.
      - `trace_vec`: trace covector `t` of shape `(d,)`, or `None` when trace-anchored (`t = e_0`).
    """
    to_ortho: object = None
    from_ortho: object = None
    trace_vec: object = None

    @property
    def is_ortho(self):
        return self.to_ortho is None

    @property
    def trace_norm(self):
        return 1.0 if self.trace_vec is None else jnp.linalg.norm(self.trace_vec)

    @property
    def dual_init_vec(self):
        if self.trace_vec is None:
            return None
        return self.trace_vec / jnp.linalg.norm(self.trace_vec)

    @property
    def dual_trace_vec(self):
        if self.trace_vec is None:
            return None
        return jnp.zeros_like(self.trace_vec).at[0].set(jnp.linalg.norm(self.trace_vec))


def dual_map(op, metric=None):
    """Intrinsic adjoint `(S op S^-1)^H` for any operator tensor `op` of shape `(..., d, d)`."""
    if metric is None or metric.to_ortho is None:
        return op.swapaxes(-1, -2).conj()
    s_mat, s_inv = metric.to_ortho, metric.from_ortho
    if s_mat.ndim > 2:
        lead = s_mat.shape[:-2]
        extra = (1,) * (op.ndim - s_mat.ndim)
        s_mat = s_mat.reshape(lead + extra + s_mat.shape[-2:])
        s_inv = s_inv.reshape(lead + extra + s_inv.shape[-2:])
    return (s_mat @ (op @ s_inv)).swapaxes(-1, -2).conj()


def pullback_leg(tensor, metric, axis=-1, *, adjoint_guide=False):
    """Map an arbitrary-rank tensor across primal/dual leg coordinates along `axis`.

    - `adjoint_guide=False`: pull dual (`g`-frame) observability tensor `Q` into primal `c` via `S^H`.
    - `adjoint_guide=True`: push primal (`c`-frame) pilot tensor `P` into dual `g` via `S`.
    """
    if metric is None or metric.to_ortho is None:
        return tensor
    ax = axis % tensor.ndim
    s_mat = metric.to_ortho
    if s_mat.ndim == 2:
        mat = s_mat if adjoint_guide else s_mat.conj().T
        return jnp.moveaxis(jnp.tensordot(tensor, mat, axes=([ax], [1])), -1, ax)
    mat = s_mat if adjoint_guide else s_mat.conj().swapaxes(-1, -2)
    return jax.vmap(
        lambda x, m: jnp.moveaxis(jnp.tensordot(x, m, axes=([ax - 1], [1])), -1, ax - 1),
    )(tensor, mat)


# ---------------------------------------------------------------------------
# 3. Primal-dual observability fixed-point driver & 1D-chain bundle compression
# ---------------------------------------------------------------------------

def build_observability(run_pass, *, observability='full', dual_iters=0):
    """Unified observability builder `P <-> Q` for `'none'`, `'trace'`, or `'full'`.

    - `'none'`: plain SVD (`Q = empty`).
    - `'trace'`: zero-lag trace-only BT (`Q = {I}`, no future pass needed).
    - `'full'`: runs `dual_iters == 0` one-shot backward `Q`, or `dual_iters >= 1`
      symmetric primal-dual fixed-point iterations `P^(k) <-> Q^(k+1)`.
    """
    if observability in ('none', 'trace'):
        return dict(bundles=None, back_bundle=None, info=dict(observability=observability, dual_iters=0))
    if observability != 'full':
        raise ValueError(f"observability must be 'none', 'trace', or 'full', got {observability!r}.")
    n_iters = int(dual_iters)
    if n_iters < 0:
        raise ValueError(f'dual_iters must be >= 0, got {dual_iters!r}.')
    if n_iters == 0:
        out = run_pass(adjoint=True, guide=None)
        out['info']['observability'] = 'full'
        out['info']['dual_iters'] = 0
        return out
    q_metric = None
    for _ in range(n_iters):
        p_metric = run_pass(adjoint=False, guide=q_metric)
        q_metric = run_pass(adjoint=True, guide=p_metric)
    q_metric['info']['observability'] = 'full'
    q_metric['info']['dual_iters'] = n_iters
    return q_metric


def sketch_basis(tails, left_gram, cap, *, key=None, test=None, exact=False, return_head=True):
    """Compress observability factors `tails (terms, bond, cols)` under PSD `left_gram (terms, bond, bond)`."""
    cols = tails.shape[2]
    rank = min(cap, cols)
    is_complex = jnp.iscomplexobj(tails)
    vals_kept = None
    if cols <= cap:
        basis = jnp.eye(cols, dtype=tails.dtype)
        overlap = tails
    elif exact:
        weighted = jnp.einsum('tab,tbc->tac', left_gram, tails)
        core = jnp.einsum('tac,tad->cd', tails.conj(), weighted)
        if is_complex:
            core = 0.5 * (core + core.conj().T)
        vals, vecs = jnp.linalg.eigh(core)
        vals_kept = vals[::-1][:rank]
        top = vecs[:, ::-1][:, :rank]
        basis = top.conj().T
        overlap = jnp.einsum('tac,ck->tak', tails, top)
    else:
        if test is None:
            sketch_dim = min(cols, rank + _OVERSAMPLE)
            if is_complex:
                rw = jax.random.normal(key, (2, cols, sketch_dim), dtype=jnp.float64)
                test = lax.complex(rw[0], rw[1])
            else:
                test = jax.random.normal(key, (cols, sketch_dim), dtype=jnp.float64)
        weighted = jnp.einsum('tab,tbc->tac', left_gram, tails)
        sketch = jnp.einsum('tac,taq->cq', tails.conj(), jnp.einsum('tac,cq->taq', weighted, test))
        frame, _ = qr(sketch)
        reduced = jnp.einsum('tac,cq->taq', tails, frame)
        core = jnp.einsum('taq,tas->qs', reduced.conj(), jnp.einsum('tab,tbs->tas', left_gram, reduced))
        if is_complex:
            core = 0.5 * (core + core.conj().T)
        vals, vecs = jnp.linalg.eigh(core)
        vals_kept = vals[::-1][:rank]
        top = vecs[:, ::-1][:, :rank]
        basis = (frame @ top).conj().T
        overlap = jnp.einsum('taq,qk->tak', reduced, top)
    if not return_head:
        return basis, overlap
    if vals_kept is not None:
        head = jnp.diag(jnp.sqrt(jnp.clip(vals_kept, 0.0)).astype(tails.dtype))
        return basis, head, overlap
    h_gram = jnp.einsum('tak,tal->kl', overlap.conj(), jnp.einsum('tab,tbl->tal', left_gram, overlap))
    if is_complex:
        h_gram = 0.5 * (h_gram + h_gram.conj().T)
    vals, vecs = jnp.linalg.eigh(h_gram)
    head = jnp.sqrt(jnp.clip(vals, 0.0))[:, None] * vecs.conj().T
    return basis, head, overlap


def pad_chain(chain, bond):
    """Stack or zero-pad a 1D chain of cores to static `(L, bond, d, bond)`."""
    if isinstance(chain, jnp.ndarray):
        b = chain.shape[1]
        if b == bond:
            return chain
        return jnp.pad(chain, ((0, 0), (0, bond - b), (0, 0), (0, bond - b)))
    return jnp.stack([
        jnp.pad(core, ((0, bond - core.shape[0]), (0, 0), (0, bond - core.shape[2])))
        for core in chain
    ])


@partial(jax.jit, static_argnames=('cap', 'skip_zero', 'exact'))
def _compress_chain_jit(chains, grams, tests, cap, skip_zero, exact):
    _, terms, bond, dim, _ = chains.shape
    is_complex = jnp.iscomplexobj(chains)
    if skip_zero:
        grams = grams.at[:, 0, :].set(0.0).at[:, :, 0].set(0.0)

    def left_scan(gram, tensors):
        moved = jnp.einsum('tij,tjps->tips', gram, tensors)
        return jnp.einsum('tipr,tips->trs', tensors.conj(), moved), gram

    _, lefts = lax.scan(left_scan, grams, chains)

    def right_sweep(overlap, data):
        tensors, gram, test = data
        tails = jnp.einsum('tipr,trk->tipk', tensors, overlap).reshape(terms, bond, dim * cap)
        basis, next_ov = sketch_basis(
            tails, gram, cap, test=(None if exact else test), exact=exact, return_head=False,
        )
        return next_ov, basis.reshape(cap, dim, cap)

    start = jnp.zeros((terms, bond, cap), dtype=chains.dtype).at[:, 0, 0].set(1.0)
    overlap, tensors = lax.scan(right_sweep, start, (chains, lefts, tests), reverse=True)
    weight = jnp.einsum('tik,til->kl', overlap.conj(), jnp.einsum('tij,tjl->til', grams, overlap))
    if is_complex:
        weight = 0.5 * (weight + weight.conj().T)
    return tensors, weight, overlap


@partial(jax.jit, static_argnames=('head_mode',))
def chain_heads(tensors, weight, scale=1.0, *, head_mode='vacuum'):
    """Square-root observability factors `R_m (L, cap, cap)` at each chain bond."""
    is_complex = jnp.iscomplexobj(tensors)

    def step(gram, tensor):
        g = 0.5 * (gram + gram.conj().T) if is_complex else gram
        values, vectors = jnp.linalg.eigh(g)
        factor = jnp.sqrt(jnp.clip(values, 0.0))[:, None] * vectors.conj().T
        if head_mode == 'hs':
            moved = jnp.einsum('ab,bpk->apk', g, tensor)
            nxt = jnp.einsum('apl,apk->lk', tensor.conj(), moved)
        else:
            scalar = scale * tensor[:, 0, :]
            nxt = scalar.conj().T @ g @ scalar
        return nxt, factor

    _, factors = lax.scan(step, weight, tensors)
    return factors


def _pullback_list(items, metric, axis, adjoint_guide):
    if metric is None:
        return items
    if isinstance(metric, (list, tuple)):
        return [pullback_leg(x, m, axis=axis, adjoint_guide=adjoint_guide) for x, m in zip(items, metric)]
    if metric.to_ortho is not None and metric.to_ortho.ndim == 3:
        return [
            pullback_leg(x, LocalMetric(to_ortho=metric.to_ortho[j], from_ortho=metric.from_ortho[j]),
                         axis=axis, adjoint_guide=adjoint_guide)
            for j, x in enumerate(items)
        ]
    return [pullback_leg(x, metric, axis=axis, adjoint_guide=adjoint_guide) for x in items]


def compress_chain(
    chains, grams, cap, *,
    seed=0, scale=1.0, metric=None, adjoint_guide=False,
    skip_zero=True, head_mode='vacuum', exact=False,
):
    """Compress 1D chain terms in physical orthonormal coordinates (`g = S c`).

    - `adjoint_guide=False` (dual `g` -> primal `c`): compress in `g`, then pull covectors via `S^H`.
    - `adjoint_guide=True`  (primal `c` -> dual `g`): push `c -> g` via `S`, then compress in `g`.
    Accepts a stacked 5D array `(L, terms, b, d, b)` or a list of per-site 4D arrays `(terms, b_l, d_j, b_r)`.
    """
    if isinstance(chains, jnp.ndarray):
        if metric is not None and adjoint_guide:
            chains = pullback_leg(chains, metric, axis=3, adjoint_guide=True)
        length, _, _, dim, _ = chains.shape
        if exact:
            tests = jnp.zeros((length,), dtype=jnp.float64)
        else:
            key = jax.random.key(int(seed))
            if jnp.iscomplexobj(chains):
                rw = jax.random.normal(key, (2, length, dim * cap, cap + _OVERSAMPLE), dtype=jnp.float64)
                tests = lax.complex(rw[0], rw[1])
            else:
                tests = jax.random.normal(key, (length, dim * cap, cap + _OVERSAMPLE), dtype=jnp.float64)
        tensors_ortho, weight, overlap = _compress_chain_jit(chains, grams, tests, cap, skip_zero, exact)
        tensors = (pullback_leg(tensors_ortho, metric, axis=2, adjoint_guide=False)
                   if (metric is not None and not adjoint_guide) else tensors_ortho)
        head_tensors = tensors_ortho if head_mode == 'hs' else tensors
        factors = chain_heads(head_tensors, weight, scale=scale, head_mode=head_mode)
        return tensors, factors, overlap

    # Variable-dim chain list: each element has shape (terms, b_l, d_j, b_r)
    site_chains = list(chains)
    if metric is not None and adjoint_guide:
        site_chains = _pullback_list(site_chains, metric, axis=2, adjoint_guide=True)
    length = len(site_chains)
    is_complex = jnp.iscomplexobj(site_chains[0])
    n_terms = site_chains[0].shape[0]
    g_cur = grams.at[:, 0, :].set(0.0).at[:, :, 0].set(0.0) if skip_zero else grams
    lefts = [g_cur]
    for j in range(length - 1):
        moved = jnp.einsum('tij,tjps->tips', g_cur, site_chains[j])
        g_cur = jnp.einsum('tipr,tips->trs', site_chains[j].conj(), moved)
        lefts.append(g_cur)

    overlap = jnp.ones((n_terms, 1, 1), dtype=site_chains[0].dtype)
    tensors_ortho = [None] * length
    for j in range(length - 1, -1, -1):
        t_j = site_chains[j]
        b_l, d_j = t_j.shape[1], t_j.shape[2]
        cap_r = overlap.shape[2]
        tails = jnp.einsum('tipr,trk->tipk', t_j, overlap).reshape(n_terms, b_l, d_j * cap_r)
        basis, overlap = sketch_basis(
            tails, lefts[j], cap,
            key=jax.random.key(int(seed) + 37 * j), exact=exact, return_head=False,
        )
        tensors_ortho[j] = basis.reshape(basis.shape[0], d_j, cap_r)

    tensors = (_pullback_list(tensors_ortho, metric, axis=1, adjoint_guide=False)
               if (metric is not None and not adjoint_guide) else tensors_ortho)
    head_tensors = tensors_ortho if head_mode == 'hs' else tensors

    g0 = grams.at[:, 0, :].set(0.0).at[:, :, 0].set(0.0) if skip_zero else grams
    weight = jnp.einsum('tik,til->kl', overlap.conj(), jnp.einsum('tij,tjl->til', g0, overlap))
    weight = 0.5 * (weight + weight.conj().T) if is_complex else 0.5 * (weight + weight.T)

    heads = []
    g_h = weight
    for j in range(length):
        g_sym = 0.5 * (g_h + g_h.conj().T) if is_complex else 0.5 * (g_h + g_h.T)
        vals, vecs = jnp.linalg.eigh(g_sym)
        heads.append(jnp.sqrt(jnp.clip(vals, 0.0))[:, None] * vecs.conj().T)
        if head_mode == 'hs':
            moved = jnp.einsum('ab,bpk->apk', g_sym, head_tensors[j])
            g_h = jnp.einsum('apl,apk->lk', head_tensors[j].conj(), moved)
        else:
            scalar = scale * head_tensors[j][:, 0, :]
            g_h = scalar.conj().T @ g_sym @ scalar
    return tuple(tensors), tuple(heads), overlap
