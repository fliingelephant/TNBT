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
  2. Universal local leg basis/metric `LocalMetric(to_ortho, from_ortho, trace_vec, init_vec)`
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
    """Leading `min(cap, m, n)` orthonormal left singular vectors (ordered by singular value)."""
    rows, columns = matrix.shape
    rank = min(cap, rows, columns)
    if rank == 0:
        return jnp.zeros((rows, 0), dtype=matrix.dtype)
    if columns > 2 * rows:
        _, r_t = qr(matrix.conj().T)
        matrix = r_t.conj().T
    if jax.default_backend() == 'cpu':
        u, _, _ = lax.linalg.svd(matrix, full_matrices=False, algorithm=lax.linalg.SvdAlgorithm.QR)
        return u[:, :rank]
    _, right = _svd_right_jw(matrix.T.conj(), rank)
    return right.T.conj()


def _pad_cut_factors(left, basis, cap):
    k = basis.shape[0]
    if cap == math.inf or k >= cap:
        return left, basis
    pad_k = cap - k
    return jnp.pad(left, ((0, 0), (0, pad_k))), jnp.pad(basis, ((0, pad_k), (0, 0)))


def _weighted_frame(active, weight, kept):
    """Lexicographic square-root BT left frame: observed `active @ weight^H` first, nullspace tie-break."""
    seen = active @ weight.conj().T
    if seen.shape[1] == 0:
        return svd_left_basis(active, cap=kept)
    bound = jnp.linalg.norm(jnp.abs(active) @ jnp.abs(weight).T)
    if seen.shape[1] > 2 * seen.shape[0]:
        _, r_seen = qr(seen.conj().T)
        svd_in = r_seen.conj().T
    else:
        svd_in = seen
    if jax.default_backend() == 'cpu':
        u_obs, s_obs, _ = lax.linalg.svd(svd_in, full_matrices=False, algorithm=lax.linalg.SvdAlgorithm.QR)
    else:
        u_obs, s_obs, _ = lax.linalg.svd(svd_in, full_matrices=False)
    tol = 1e-13 * jnp.maximum(s_obs[0], bound)
    obs_mask = s_obs > tol

    def _with_null(_):
        if active.shape[1] > active.shape[0]:
            _, r_t = qr(active.T.conj())
            r_mat = r_t.T.conj()
        else:
            r_mat = active
        u_act = jnp.where(obs_mask[None, :], u_obs, 0.0)
        p_null = jnp.eye(active.shape[0], dtype=active.dtype) - u_act @ u_act.conj().T
        u_null = svd_left_basis(p_null @ r_mat, cap=kept)
        cands = jnp.concatenate((u_act, u_null), axis=1)
        prio = jnp.concatenate((
            jnp.where(obs_mask, 0, 2),
            jnp.ones((u_null.shape[1],), dtype=jnp.int32),
        ))
        q_frame, _ = qr(cands[:, jnp.argsort(prio, stable=True)[:kept]])
        return q_frame

    if u_obs.shape[1] >= kept:
        return lax.cond(jnp.sum(obs_mask) >= kept, lambda _: u_obs[:, :kept], _with_null, None)
    return _with_null(None)


def _cut_unconstrained(matrix, cap, weight):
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
    frame = _weighted_frame(matrix, weight, kept)
    q, r = qr((frame.conj().T @ matrix).conj().T)
    return frame @ r.conj().T, q.conj().T


def cut(matrix, cap=16, *, exact=None, weight=None, pad=False):
    """Unified Balanced Truncation cut `M ~= L Q` for observability `Q = (exact, weight)`.

    - `exact=None, weight=None`: Plain SVD (`Q = empty`).
    - `exact='e0'`: Fast exact preservation of column 0 (trace-anchored `Q_exact = {e_0}`).
    - `exact=vec` (1D `(cols,)`): Unitary Householder preservation of `unit(vec)` (`(L Q) @ vec == M @ vec`).
    - `exact=mat` (2D `(p, cols)`): Exact preservation of `p` arbitrary linear functionals (`(L Q) @ mat^H == M @ mat^H`).
    - `weight` (`(channels, cols)`): Future observability factor minimized via lexicographic square-root SVD
      (observed directions first, plain-norm tie-breaking strictly in the unobserved nullspace).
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
        left, basis = _cut_unconstrained(matrix, cap, weight)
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
        left_rest, right_rest = _cut_unconstrained(matrix[:, 1:], cap - 1, w_rest)
        left = jnp.concatenate((matrix[:, :1], left_rest), axis=1)
        basis = jnp.zeros((right_rest.shape[0] + 1, columns), dtype=matrix.dtype)
        basis = basis.at[0, 0].set(1.0).at[1:, 1:].set(right_rest)
        return _pad_cut_factors(left, basis, cap) if pad else (left, basis)

    exact = jnp.asarray(exact, dtype=dtype)
    if exact.ndim == 1:
        vmax = jnp.max(jnp.abs(exact))
        has_v = vmax > 0.0

        def _with_1d(_):
            v_sc = jnp.where(has_v, exact / jnp.where(has_v, vmax, 1.0), 0.0)
            vnorm = jnp.linalg.norm(v_sc)
            vhat = jnp.where(has_v, v_sc / jnp.where(has_v, vnorm, 1.0),
                             jnp.zeros_like(exact).at[0].set(1.0))
            e0 = jnp.zeros_like(vhat).at[0].set(1.0)
            v0 = vhat[0]
            abs_v0 = jnp.abs(v0)
            ph = jnp.where(abs_v0 > 0.0, v0 / jnp.where(abs_v0 > 0.0, abs_v0, 1.0), 1.0)
            u = vhat + ph * e0
            tau = 2.0 / jnp.vdot(u, u).real
            m_rot = -ph * (matrix - tau * jnp.outer(matrix @ u, u.conj()))
            w_rot = (None if weight is None else
                     -ph * (weight - tau * jnp.outer(weight @ u, u.conj())))
            left, q_rot = cut(m_rot, cap=cap, exact='e0', weight=w_rot, pad=pad)
            q = -ph.conj() * (q_rot - tau * jnp.outer(q_rot @ u, u.conj()))
            return left, q

        def _without_1d(_):
            left, basis = _cut_unconstrained(matrix, cap, weight)
            return _pad_cut_factors(left, basis, cap) if pad else (left, basis)

        if not isinstance(has_v, jax.core.Tracer):
            return _with_1d(None) if bool(has_v) else _without_1d(None)
        if pad or min(cap, rows + 1, columns) == min(cap, rows, columns):
            return lax.cond(has_v, _with_1d, _without_1d, None)
        return _with_1d(None)

    if exact.ndim == 2:
        p = exact.shape[0]
        if p == 0:
            left, basis = _cut_unconstrained(matrix, cap, weight)
            return _pad_cut_factors(left, basis, cap) if pad else (left, basis)
        rmax = jnp.max(jnp.abs(exact), axis=1, keepdims=True)
        has_r = rmax > 0.0
        exact_sc = jnp.where(has_r, exact / jnp.where(has_r, rmax, 1.0), 0.0)
        row_norms = jnp.linalg.norm(exact_sc, axis=1, keepdims=True)
        exact_n = jnp.where(has_r, exact_sc / jnp.where(has_r, row_norms, 1.0), 0.0)
        _, sv_ex, vh_ex = lax.linalg.svd(exact_n, full_matrices=False, algorithm=lax.linalg.SvdAlgorithm.QR)
        mask = (sv_ex > 1e-13 * sv_ex[0]) & (sv_ex > 0.0)
        if not isinstance(sv_ex, jax.core.Tracer):
            k_ex = int(jnp.sum(mask))
            if k_ex == 0:
                left, basis = _cut_unconstrained(matrix, cap, weight)
                return _pad_cut_factors(left, basis, cap) if pad else (left, basis)
            if cap != math.inf and k_ex > cap:
                raise ValueError(f'cap={cap} cannot satisfy {k_ex} independent exact constraints.')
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
            left_p, basis_p_sub = _cut_unconstrained(m_perp, rem_cap, w_perp)
            basis_p = basis_p_sub @ u_perp.conj().T
            left = jnp.concatenate((left_ex, left_p), axis=1)
            basis = jnp.concatenate((basis_ex, basis_p), axis=0)
            return _pad_cut_factors(left, basis, cap) if pad else (left, basis)
        if cap == math.inf or columns <= cap:
            left, basis = matrix, jnp.eye(columns, dtype=matrix.dtype)
            return _pad_cut_factors(left, basis, cap) if pad else (left, basis)
        q_ex = jnp.where(mask[:, None], vh_ex, 0.0)
        p_ex = q_ex.conj().T @ q_ex
        p_perp = jnp.eye(columns, dtype=dtype) - p_ex
        m_perp = matrix @ p_perp
        k_ex = jnp.sum(mask)
        rem_cap = jnp.maximum(cap - k_ex, 0)
        if weight is None:
            if jax.default_backend() == 'cpu':
                _, _, vh_p = lax.linalg.svd(m_perp, full_matrices=False, algorithm=lax.linalg.SvdAlgorithm.QR)
            else:
                _, _, vh_p = lax.linalg.svd(m_perp, full_matrices=False)
            right_p = vh_p[:min(cap, vh_p.shape[0])] @ p_perp
            m_approx = None
        else:
            w_perp = weight @ p_perp
            k_f = min(cap, rows, columns)
            frame = _weighted_frame(m_perp, w_perp, k_f)
            rem_mask = jnp.arange(k_f) < rem_cap
            frame_keep = jnp.where(rem_mask[None, :], frame, 0.0)
            right_p = frame_keep.conj().T @ m_perp
            m_approx = matrix @ p_ex + frame_keep @ right_p
        p_active = (jnp.arange(right_p.shape[0]) < rem_cap)
        cands = jnp.concatenate((q_ex, right_p), axis=0)
        prio = jnp.concatenate((
            jnp.where(mask, 0, 2),
            jnp.where(p_active, 1, 2),
        ))
        k_keep = min(cap, cands.shape[0], columns)
        picked = cands[jnp.argsort(prio, stable=True)[:k_keep]]
        q_b, _ = qr(picked.conj().T)
        basis = q_b.conj().T
        left = (matrix if m_approx is None else m_approx) @ q_b
        return _pad_cut_factors(left, basis, cap) if pad else (left, basis)

    raise ValueError(f'exact must be None, "e0", 1D covector, or 2D (p, cols); got ndim={exact.ndim}.')


def cut_anchored(matrix, covector, cap=16, *, weight=None, pad=False):
    """Golub-Hoffman-Stewart optimal rank-<=cap cut `M ~= L Q` preserving `(L Q) t == M t`.

    Guarantees `Q Q^H == I` and `Q t == tau e_0` (`tau >= 0` real) without forcing `t in row(Q)`.
    Minimizes `||(M - L Q) W^H||_F` (or `||M - L Q||_F` when `weight is None`).
    When `M t == 0` (or `t == 0`), uses all `cap` directions with `tau == 0`.
    """
    rows, columns = matrix.shape
    dtype = jnp.result_type(matrix, covector)
    if weight is not None:
        dtype = jnp.result_type(dtype, weight)
    matrix = jnp.asarray(matrix, dtype=dtype)
    covector = jnp.asarray(covector, dtype=dtype)
    if weight is not None:
        weight = jnp.asarray(weight, dtype=dtype)

    tmax = jnp.max(jnp.abs(covector))
    has_t = tmax > 0.0
    t_sc = jnp.where(has_t, covector / jnp.where(has_t, tmax, 1.0), 0.0)
    t_sc_n = jnp.linalg.norm(t_sc)
    t_norm = jnp.where(has_t, tmax * t_sc_n, 0.0)
    e0 = jnp.zeros((columns,), dtype=dtype).at[0].set(1.0)
    that = jnp.where(has_t, t_sc / jnp.where(has_t, t_sc_n, 1.0), e0)
    v0_t = that[0]
    abs_v0 = jnp.abs(v0_t)
    ph = jnp.where(abs_v0 > 0.0, v0_t / jnp.where(abs_v0 > 0.0, abs_v0, 1.0), 1.0)
    u = that + ph * e0
    u_n2 = jnp.vdot(u, u).real
    hh_tau = jnp.where(u_n2 > 0.0, 2.0 / jnp.where(u_n2 > 0.0, u_n2, 1.0), 0.0)

    def _reflect_cols(arr):
        return -ph * (arr - hh_tau * jnp.outer(arr @ u, u.conj()))

    def _reflect_back(arr):
        return -ph.conj() * (arr - hh_tau * jnp.outer(arr @ u, u.conj()))

    k_out = min(cap, rows, columns)
    if k_out == 0:
        left = jnp.zeros((rows, 0), dtype=dtype)
        basis = jnp.zeros((0, columns), dtype=dtype)
        tau0 = jnp.asarray(0.0, dtype=jnp.float64)
        return (*_pad_cut_factors(left, basis, cap), tau0) if pad else (left, basis, tau0)

    if columns <= min(cap, rows):
        eye_c = jnp.eye(columns, dtype=dtype)
        left, basis, tau = lax.cond(
            has_t,
            lambda _: (_reflect_cols(matrix).at[:, 0].set(matrix @ that),
                       _reflect_back(eye_c), t_norm.astype(jnp.float64)),
            lambda _: (matrix, eye_c, jnp.asarray(0.0, dtype=jnp.float64)),
            None,
        )
        return (*_pad_cut_factors(left, basis, cap), tau) if pad else (left, basis, tau)

    m_rot = _reflect_cols(matrix).at[:, 0].set(matrix @ that)
    w_rot = None if weight is None else _reflect_cols(weight)
    w_sub = None if w_rot is None else w_rot[:, 1:]
    m0 = m_rot[:, 0]
    m0_n = jnp.linalg.norm(m0)
    has_m0 = has_t & (m0_n > 0.0)

    def _with_m0(_):
        safe_m0 = jnp.where(m0_n > 0.0, m0_n, 1.0)
        u0 = jnp.where(m0_n > 0.0, m0 / safe_m0, 0.0)
        v0 = m_rot.conj().T @ u0
        m_perp = m_rot - jnp.outer(u0, v0.conj())
        k_sub = k_out - 1
        if k_sub == 0:
            l_sub = jnp.zeros((rows, 0), dtype=dtype)
            v_sub = jnp.zeros((0, columns - 1), dtype=dtype)
        else:
            l_sub, v_sub = _cut_unconstrained(m_perp[:, 1:], k_sub, w_sub)
        v0_tail = v0[1:]
        r0_tail = v0_tail - v_sub.conj().T @ (v_sub @ v0_tail)
        r0_tail = r0_tail - v_sub.conj().T @ (v_sub @ r0_tail)
        r0 = jnp.concatenate((m0_n[None].astype(dtype), r0_tail))
        r0_n = jnp.linalg.norm(r0)
        q0 = jnp.where(r0_n > 0.0, r0 / jnp.where(r0_n > 0.0, r0_n, 1.0), e0)
        tau_val = (q0[0].real * t_norm).astype(jnp.float64)
        q_rot = jnp.vstack((q0.conj()[None, :], jnp.pad(v_sub, ((0, 0), (1, 0)))))
        l_mat = jnp.concatenate(((r0_n * u0)[:, None], jnp.outer(u0, (v_sub @ v0_tail).conj()) + l_sub), axis=1)
        return l_mat, _reflect_back(q_rot), tau_val

    def _without_m0(_):
        l_sub, v_sub = _cut_unconstrained(m_rot[:, 1:], k_out, w_sub)
        q_rot = jnp.pad(v_sub, ((0, 0), (1, 0)))
        return l_sub, _reflect_back(q_rot), jnp.asarray(0.0, dtype=jnp.float64)

    def _unconstrained(_):
        l_u, q_u = _cut_unconstrained(matrix, k_out, weight)
        return l_u, q_u, jnp.asarray(0.0, dtype=jnp.float64)

    left, basis, tau = lax.cond(
        has_t,
        lambda _: lax.cond(has_m0, _with_m0, _without_m0, None),
        _unconstrained,
        None,
    )
    return (*_pad_cut_factors(left, basis, cap), tau) if pad else (left, basis, tau)


# ---------------------------------------------------------------------------
# 2. Universal local leg basis/metric, intrinsic adjoint, and leg pullback
# ---------------------------------------------------------------------------

@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class LocalMetric:
    """Universal PyTree-native local leg coordinate metric: `<y, x> = (S y)^H (S x)`.

    Unifies system legs (trace-anchored Pauli B^(alpha)), bath legs (Bargmann, Fock,
    Wigner-Hermite), and custom non-orthogonal bases:
      - `to_ortho`: `S` of shape `(d, d)` or `(M, d, d)`, or `None` when orthonormal (`S = I`).
      - `from_ortho`: `S^-1` of matching shape, or `None`.
      - `trace_vec`: trace covector `t` of shape `(d,)` or `(M, d)`, or `None` when `t = e_0`.
      - `init_vec`: initial state vector `v_0` of shape `(d,)` or `(M, d)`, or `None` when `v_0 = e_0`.
    """
    to_ortho: object = None
    from_ortho: object = None
    trace_vec: object = None
    init_vec: object = None

    @property
    def is_ortho(self):
        return self.to_ortho is None

    def _dual_trace_raw(self):
        """Unnormalized dual initial vector `t_g = S^{-H} t` in orthonormal coordinates (`None` means `e_0`)."""
        fi, tv = self.from_ortho, self.trace_vec
        if fi is None:
            return tv
        if fi.ndim == 2:
            if tv is None:
                return fi[0, :].conj()
            if tv.ndim == 1:
                return fi.conj().T @ tv
            return jnp.einsum('ba,mb->ma', fi.conj(), tv)
        if tv is None:
            return fi[:, 0, :].conj()
        if tv.ndim == 1:
            return jnp.einsum('mba,b->ma', fi.conj(), tv)
        return jnp.einsum('mba,mb->ma', fi.conj(), tv)

    def log_scale(self, n_modes):
        """Total log-norm `sum_m log ||S_m^{-H} t_m||` across `n_modes` modes."""
        t_g = self._dual_trace_raw()
        if t_g is None or n_modes == 0:
            return jnp.asarray(0.0, dtype=jnp.float64)
        nrms = jnp.linalg.norm(t_g, axis=-1)
        if nrms.ndim == 0:
            return float(n_modes) * jnp.log(jnp.where(nrms > 0.0, nrms, 1.0))
        return jnp.sum(jnp.log(jnp.where(nrms > 0.0, nrms, 1.0)))

    @staticmethod
    def _unit_or_none(vec):
        if vec is None or (vec.ndim == 2 and vec.shape[0] == 0):
            return None
        nrm = jnp.linalg.norm(vec, axis=-1, keepdims=True)
        u = vec / jnp.where(nrm > 0.0, nrm, 1.0)
        if not isinstance(u, jax.core.Tracer):
            if u.ndim == 1:
                if float(jnp.linalg.norm(u[1:])) < 1e-14 and abs(float(jnp.real(u[0])) - 1.0) < 1e-14:
                    return None
            elif float(jnp.linalg.norm(u[:, 1:])) < 1e-14 and float(jnp.max(jnp.abs(u[:, 0] - 1.0))) < 1e-14:
                return None
        return u

    @property
    def dual_init_vec(self):
        """Unit dual initial vector `unit(S^{-H} t)`, or `None` when `e_0`."""
        return self._unit_or_none(self._dual_trace_raw())

    @property
    def dual_trace_vec(self):
        """Unit dual conserved covector `unit(S v_0)` (left fixed point of `dual_map(G)`), or `None` when `e_0`."""
        s_mat, iv = self.to_ortho, self.init_vec
        if s_mat is None:
            return self._unit_or_none(iv)
        if s_mat.ndim == 2:
            if iv is None:
                v = s_mat[:, 0]
            elif iv.ndim == 1:
                v = s_mat @ iv
            else:
                v = jnp.einsum('ab,mb->ma', s_mat, iv)
        else:
            if iv is None:
                v = s_mat[:, :, 0]
            elif iv.ndim == 1:
                v = jnp.einsum('mab,b->ma', s_mat, iv)
            else:
                v = jnp.einsum('mab,mb->ma', s_mat, iv)
        return self._unit_or_none(v)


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
    """Unified observability builder `P <-> Q` for `'none'`, `'trace_only'`, or `'full'`.

    - `'none'`: plain physical-metric SVD (`Q = empty`).
    - `'trace_only'`: zero-lag trace-only BT (`Q = {I}`, no future pass needed).
    - `'full'`: runs `dual_iters == 0` one-shot backward `Q`, or `dual_iters >= 1`
      symmetric primal-dual fixed-point iterations `P^(k) <-> Q^(k+1)`.
    """
    if observability in ('none', 'trace_only'):
        return dict(bundles=None, back_bundle=None, info=dict(observability=observability, dual_iters=0))
    if observability != 'full':
        raise ValueError(f"observability must be 'none', 'trace_only', or 'full', got {observability!r}.")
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


def should_stop_lags(weights, stop_tol):
    """Stop when the exponential tail estimate `(I_2 / I_1)^2` over `[0, T/2]` vs `[T/2, T]` is `<= stop_tol`."""
    if stop_tol <= 0.0 or len(weights) < 2:
        return False
    mid = len(weights) // 2
    first = sum(weights[:mid])
    if first <= 0.0:
        return False
    ratio = sum(weights[mid:]) / first
    return ratio * ratio <= stop_tol


_EXACT_SVD_THRESHOLD = 256


def _gram_sqrt_stack(tails, left_gram):
    """Form stacked square-root matrix `X = stack_t(C_t A_t)` with `C_t^H C_t = G_t`."""
    terms, bond, cols = tails.shape
    is_complex = jnp.iscomplexobj(left_gram)
    g_sym = (0.5 * (left_gram + left_gram.conj().swapaxes(-1, -2))
             if is_complex else 0.5 * (left_gram + left_gram.swapaxes(-1, -2)))
    vals, vecs = jnp.linalg.eigh(g_sym)
    c_fac = jnp.sqrt(jnp.clip(vals, 0.0))[..., None] * vecs.conj().swapaxes(-1, -2)
    return jnp.einsum('tab,tbc->tac', c_fac, tails).reshape(terms * bond, cols)


def _thin_right_svd(x_mat, rank):
    """Exact leading `rank` right singular vectors and singular values of `x_mat` (no `X^H X`)."""
    rows, cols = x_mat.shape
    if rows < rank:
        x_mat = jnp.pad(x_mat, ((0, rank - rows), (0, 0)))
        rows = rank
    if jax.default_backend() != 'cpu':
        left, right = _svd_right_jw(x_mat, rank)
        return right, jnp.linalg.norm(left, axis=0)
    alg = lax.linalg.SvdAlgorithm.QR
    if rows > 2 * cols:
        _, r_mat = qr(x_mat)
        _, sv, vh = lax.linalg.svd(r_mat, full_matrices=False, algorithm=alg)
        return vh[:rank], sv[:rank]
    if cols > 2 * rows:
        q_t, r_t = qr(x_mat.conj().T)
        _, sv, vh_r = lax.linalg.svd(r_t.conj().T, full_matrices=False, algorithm=alg)
        return vh_r[:rank] @ q_t.conj().T, sv[:rank]
    _, sv, vh = lax.linalg.svd(x_mat, full_matrices=False, algorithm=alg)
    return vh[:rank], sv[:rank]


def sketch_basis(tails, left_gram, cap, *, key=None, test=None, exact=None, return_head=True):
    """Square-root SVD compression of `tails (terms, bond, cols)` under PSD `left_gram (terms, bond, bond)`.

    Directly decomposes `X = stack_t(C_t A_t)` (`C_t^H C_t = G_t`) without forming `X^H X`.
    Uses deterministic exact thin SVD when `exact=True` or `min(rows, cols) <= 256` (`exact=None`),
    and square-root randomized range-finder SVD on `X` for larger matrices.
    """
    terms, bond, cols = tails.shape
    rows = terms * bond
    rank = min(cap, cols)
    x_mat = _gram_sqrt_stack(tails, left_gram)
    if cols <= cap:
        basis = jnp.eye(cols, dtype=tails.dtype)
        overlap = tails
        if not return_head:
            return basis, overlap
        vh, sv = _thin_right_svd(x_mat, cols)
        head = sv[:, None].astype(tails.dtype) * vh
        return basis, head, overlap

    use_exact = (exact is True) or (exact is None and min(rows, cols) <= _EXACT_SVD_THRESHOLD)
    if use_exact or cols <= rank + _OVERSAMPLE:
        basis, sv_kept = _thin_right_svd(x_mat, rank)
    else:
        if test is None:
            sketch_dim = min(cols, rank + _OVERSAMPLE)
            if jnp.iscomplexobj(tails):
                rw = jax.random.normal(key, (2, cols, sketch_dim), dtype=jnp.float64)
                test = lax.complex(rw[0], rw[1])
            else:
                test = jax.random.normal(key, (cols, sketch_dim), dtype=jnp.float64)
        q_l, _ = qr(x_mat @ test)
        b_mat = q_l.conj().T @ x_mat
        basis, sv_kept = _thin_right_svd(b_mat, rank)

    overlap = jnp.einsum('tac,kc->tak', tails, basis.conj())
    if not return_head:
        return basis, overlap
    head = jnp.diag(sv_kept.astype(tails.dtype))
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


@partial(jax.jit, static_argnames=('cap', 'exact'))
def _compress_chain_jit(chains, grams, tests, cap, exact):
    _, terms, bond, dim, _ = chains.shape
    is_complex = jnp.iscomplexobj(chains)

    def left_scan(gram, tensors):
        moved = jnp.einsum('tij,tjps->tips', gram, tensors)
        nxt = jnp.einsum('tipr,tips->trs', tensors.conj(), moved)
        sc = jnp.linalg.norm(nxt)
        nxt = jnp.where(sc > 0.0, nxt / jnp.where(sc > 0.0, sc, 1.0), nxt)
        return nxt, gram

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
def chain_heads(tensors, weight, *, head_mode='vacuum', init_vec=None):
    """Square-root observability factors `R_m (L, cap, cap)` propagated without per-bond squaring."""
    is_complex = jnp.iscomplexobj(tensors)
    iv = (None if init_vec is None
          else jnp.broadcast_to(jnp.asarray(init_vec, dtype=tensors.dtype), (tensors.shape[0], tensors.shape[2])))
    g0 = 0.5 * (weight + weight.conj().T) if is_complex else 0.5 * (weight + weight.T)
    values, vectors = jnp.linalg.eigh(g0)
    r0 = jnp.sqrt(jnp.clip(values, 0.0))[:, None] * vectors.conj().T

    def step(r_cur, data):
        tensor, iv_j = data
        if head_mode == 'hs':
            moved = jnp.einsum('ab,bpk->apk', r_cur, tensor).reshape(-1, tensor.shape[2])
            _, r_next = qr(moved)
        else:
            scalar = tensor[:, 0, :] if iv_j is None else jnp.einsum('lpk,p->lk', tensor, iv_j.conj())
            r_next = r_cur @ scalar
            nrm = jnp.linalg.norm(r_next)
            r_next = jnp.where(nrm > 0.0, r_next / jnp.where(nrm > 0.0, nrm, 1.0), r_next)
        return r_next, r_cur

    _, factors = lax.scan(step, r0, (tensors, iv))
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
    seed=0, metric=None, adjoint_guide=False,
    head_mode='vacuum', exact=None,
):
    """Compress 1D chain terms in physical orthonormal coordinates (`g = S c`).

    - `adjoint_guide=False` (dual `g` -> primal `c`): compress in `g`, then pull covectors via `S^H`.
    - `adjoint_guide=True`  (primal `c` -> dual `g`): push `c -> g` via `S`, then compress in `g`.
    Accepts a stacked 5D array `(L, terms, b, d, b)` or a list of per-site 4D arrays `(terms, b_l, d_j, b_r)`.
    """
    init_vec = ((metric.dual_init_vec if adjoint_guide else metric.init_vec)
                if isinstance(metric, LocalMetric) else None)
    if isinstance(chains, jnp.ndarray):
        if metric is not None and adjoint_guide:
            chains = pullback_leg(chains, metric, axis=3, adjoint_guide=True)
        length, terms, bond, dim, _ = chains.shape
        use_exact = (exact is True) or (exact is None and min(terms * bond, dim * cap) <= _EXACT_SVD_THRESHOLD)
        if use_exact:
            tests = jnp.zeros((length,), dtype=jnp.float64)
        else:
            key = jax.random.key(int(seed))
            if jnp.iscomplexobj(chains):
                rw = jax.random.normal(key, (2, length, dim * cap, cap + _OVERSAMPLE), dtype=jnp.float64)
                tests = lax.complex(rw[0], rw[1])
            else:
                tests = jax.random.normal(key, (length, dim * cap, cap + _OVERSAMPLE), dtype=jnp.float64)
        tensors_ortho, weight, overlap = _compress_chain_jit(chains, grams, tests, cap, use_exact)
        tensors = (pullback_leg(tensors_ortho, metric, axis=2, adjoint_guide=False)
                   if (metric is not None and not adjoint_guide) else tensors_ortho)
        head_tensors = tensors_ortho if head_mode == 'hs' else tensors
        factors = chain_heads(head_tensors, weight, head_mode=head_mode, init_vec=init_vec)
        return tensors, factors, overlap

    # Variable-dim chain list: each element has shape (terms, b_l, d_j, b_r)
    site_chains = list(chains)
    if metric is not None and adjoint_guide:
        site_chains = _pullback_list(site_chains, metric, axis=2, adjoint_guide=True)
    length = len(site_chains)
    is_complex = jnp.iscomplexobj(site_chains[0])
    n_terms = site_chains[0].shape[0]
    g_cur = grams
    lefts = [g_cur]
    for j in range(length - 1):
        moved = jnp.einsum('tij,tjps->tips', g_cur, site_chains[j])
        g_cur = jnp.einsum('tipr,tips->trs', site_chains[j].conj(), moved)
        sc = jnp.linalg.norm(g_cur)
        g_cur = jnp.where(sc > 0.0, g_cur / jnp.where(sc > 0.0, sc, 1.0), g_cur)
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

    weight = jnp.einsum('tik,til->kl', overlap.conj(), jnp.einsum('tij,tjl->til', grams, overlap))
    weight = 0.5 * (weight + weight.conj().T) if is_complex else 0.5 * (weight + weight.T)
    vals, vecs = jnp.linalg.eigh(weight)
    r_cur = jnp.sqrt(jnp.clip(vals, 0.0))[:, None] * vecs.conj().T

    heads = []
    if isinstance(metric, (list, tuple)):
        iv_list = [(m.dual_init_vec if adjoint_guide else m.init_vec) if m is not None else None for m in metric]
    elif init_vec is None:
        iv_list = None
    else:
        iv_arr = jnp.asarray(init_vec)
        iv_list = [iv_arr[j] if iv_arr.ndim == 2 else iv_arr for j in range(length)]
    for j in range(length):
        heads.append(r_cur)
        if head_mode == 'hs':
            moved = jnp.einsum('ab,bpk->apk', r_cur, head_tensors[j]).reshape(-1, head_tensors[j].shape[2])
            _, r_cur = qr(moved)
        else:
            iv_j = None if (iv_list is None or iv_list[j] is None) else jnp.asarray(iv_list[j], dtype=head_tensors[j].dtype)
            scalar = (head_tensors[j][:, 0, :] if iv_j is None
                      else jnp.einsum('lpk,p->lk', head_tensors[j], iv_j.conj()))
            r_cur = r_cur @ scalar
            nrm = jnp.linalg.norm(r_cur)
            r_cur = jnp.where(nrm > 0.0, r_cur / jnp.where(nrm > 0.0, nrm, 1.0), r_cur)
    return tuple(tensors), tuple(heads), overlap
