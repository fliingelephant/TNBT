"""Square-root balanced truncation of a single cut and sampled observability factors.

Centers, constraints and sample weights enter in physical orthonormal coordinates.
No truncation or rank decision requires squaring a singular spectrum.
"""
from typing import NamedTuple
from functools import partial
import math

import jax
import jax.numpy as jnp
from jax import lax

from tnbt.training import build_observability, should_stop_lags

from tnbt.basis import LocalMetric, dual_map, pullback_leg

_OVERSAMPLE = 8


# ---------------------------------------------------------------------------
# 1. Mixed-dtype contraction, GPU-safe QR/SVD, and unified BT `cut`
# ---------------------------------------------------------------------------

def contract(equation, left, right):
    """Mixed real/complex einsum without promoting real operands to complex."""
    if jnp.iscomplexobj(left) == jnp.iscomplexobj(right):
        return jnp.einsum(equation, left, right)
    if jnp.iscomplexobj(left):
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
    complex_input = jnp.iscomplexobj(matrix)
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


def leading_left(matrix, cap=math.inf):
    """Dominant orthonormal left singular vectors and their singular values."""
    rows, values = _thin_right_svd(matrix.conj().T, min(cap, *matrix.shape))
    return rows.conj().T, values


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
        return leading_left(active, kept)[0]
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
    tol = max(active.shape[1], *seen.shape) * jnp.finfo(active.dtype).eps * jnp.maximum(s_obs[0], bound)
    obs_mask = s_obs > tol

    def _with_null(_):
        if active.shape[1] > active.shape[0]:
            _, r_t = qr(active.T.conj())
            r_mat = r_t.T.conj()
        else:
            r_mat = active
        u_act = jnp.where(obs_mask[None, :], u_obs, 0.0)
        p_null = jnp.eye(active.shape[0], dtype=active.dtype) - u_act @ u_act.conj().T
        u_null, _ = leading_left(p_null @ r_mat, kept)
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


def unit_norm(vector):
    """Unit vector and norm, scaled before squaring. Zero maps to zero."""
    scale = jnp.max(jnp.abs(vector), axis=-1, keepdims=True, initial=0.)
    scaled = vector / jnp.where(scale > 0, scale, 1)
    length = jnp.linalg.norm(scaled, axis=-1, keepdims=True)
    return scaled / jnp.where(length > 0, length, 1), (scale * length)[..., 0]


class TraceFrame(NamedTuple):
    """Unitary Householder map H with H e₀ = t / ‖t‖ for a nonzero trace."""

    vector: jax.Array
    beta: jax.Array
    phase: jax.Array

    @classmethod
    def from_unit(cls, t):
        alpha = t[0]
        modulus = jnp.abs(alpha)
        phase = jnp.where(modulus > 0, alpha / jnp.where(modulus > 0, modulus, 1), 1)
        u = t.at[0].add(phase)
        return cls(u, 2 / jnp.vdot(u, u).real, -phase)

    def apply(self, rows, *, inverse=False):
        phase = self.phase.conj() if inverse else self.phase
        return phase * (rows - jnp.outer(rows @ self.vector, self.beta * self.vector.conj()))


def _supported_split(matrix, cap, weight, threshold):
    """Return state factors on numerical row support and its physical rank."""
    k = min(*matrix.shape, cap)
    if k == 0:
        return matrix[:, :0], matrix[:0], 0
    truncated = k < min(matrix.shape)
    if truncated and weight is None:
        left, right = svd_right(matrix, k)
        strength = jnp.linalg.norm(left, axis=0)
    else:
        frame = _weighted_frame(matrix, weight, k) if truncated else None
        state = frame.conj().T @ matrix if truncated else matrix
        if jax.default_backend() == 'cpu':
            q, r, pivot = lax.linalg.qr(state.conj().T, pivoting=True, full_matrices=False)
            left = (frame[:, pivot] @ r.conj().T if truncated else
                    jnp.zeros_like(r.conj().T).at[pivot].set(r.conj().T))
            right, strength = q.conj().T, jnp.abs(jnp.diag(r))
        else:
            right, strength = _thin_right_svd(state, k)
            left = state @ right.conj().T
            if truncated:
                left = frame @ left
    keep = strength > threshold
    return left * keep, right * keep[:, None], keep.sum()


@partial(jax.jit, static_argnames=('cap', 'pinned', 'active'))
def _aligned_cut(matrix, cap, weight, tolerance, *, pinned, active):
    """Solve a cut whose protected subspace is empty or spanned by e₀."""
    rows, columns = matrix.shape
    if pinned and not active and columns <= min(cap, rows + 1):
        return matrix, jnp.eye(columns, dtype=matrix.dtype), columns
    start = int(pinned)
    residual = matrix[:, start:]
    w = None if weight is None else weight[:, start:]
    if active:
        left, q, rank = _supported_split(residual, cap - start, w, tolerance * jnp.linalg.norm(matrix))
    else:
        left, q = _cut_unconstrained(residual, cap - start, w)
        rank = q.shape[0]
    if pinned:
        q = jnp.pad(q, ((1, 0), (1, 0))).at[0, 0].set(1)
        left = jnp.concatenate((matrix[:, :1], left), axis=1)
    return left, q, rank + start


def _cut_multiple(matrix, exact, cap, weight):
    """Pin the independent row space. Solve the weighted problem in its complement."""
    rows, cols = matrix.shape
    normalized, _ = unit_norm(exact)
    _, sv, vh = lax.linalg.svd(normalized, full_matrices=False)
    supported = sv > max(exact.shape) * jnp.finfo(matrix.dtype).eps * sv[0]
    rank = jnp.sum(supported)
    if len(sv) > cap:
        def require_feasible(value):
            if int(value) > cap:
                raise ValueError(f'cap={cap} cannot satisfy {int(value)} independent exact constraints.')
        if isinstance(rank, jax.core.Tracer):
            jax.debug.callback(require_feasible, rank)
        else:
            require_feasible(rank)

    k = min(cols, cap, rows + len(sv))
    if k == cols:
        return matrix, jnp.eye(cols, dtype=matrix.dtype)
    fixed = vh * supported[:, None]
    prescribed = (matrix @ fixed.conj().T) @ fixed
    residual = matrix - prescribed
    nfree = min(k, rows, cols)
    if weight is None:
        frame, _ = leading_left(residual, nfree)
    else:
        w_free = weight - (weight @ fixed.conj().T) @ fixed
        frame = _weighted_frame(residual, w_free, nfree)
    free = frame.conj().T @ residual
    select = jnp.arange(nfree) < k - rank
    candidates = jnp.concatenate((fixed, free))
    priority = jnp.concatenate((jnp.where(supported, 0, 2), jnp.where(select, 1, 2)))
    chosen = candidates[jnp.argsort(priority, stable=True)[:k]]
    q, _ = qr(chosen.conj().T)
    approximation = prescribed + (frame * select) @ free
    return approximation @ q, q.conj().T


def cut(matrix, cap=16, *, exact=None, weight=None, pad=False, trim_tol=0.0, active=False):
    """Select a right frame for a physical center M, with M ≈ L Q.

    `weight` gives the squared objective ‖(M − LQ) Wᴴ‖². Within its
    nullspace the state norm breaks ties. `exact` pins an entire row space:
    e₀, a column vector t (row tᴴ), or the rows of a matrix. Pinned rows
    survive even when their state coefficients vanish.

    `active=True` retains numerical support plus protected directions, with
    unused static slots zero on both factors. `trim_tol` compacts it eagerly.
    """
    dtype = jnp.result_type(matrix, *(() if weight is None else (weight,)),
                            *(() if exact is None or isinstance(exact, str) else (exact,)))
    matrix = jnp.asarray(matrix, dtype=dtype)
    weight = None if weight is None else jnp.asarray(weight, dtype=dtype)
    tolerance = trim_tol or max(matrix.shape) * jnp.finfo(dtype).eps

    def aligned(m, w, pinned):
        left, q, rank = _aligned_cut(m, cap, w, tolerance, pinned=pinned, active=bool(active or trim_tol))
        if trim_tol and not pad:
            width = max(1, int(rank))
            return left[:, :width], q[:width]
        return left, q

    if exact is None or isinstance(exact, str):
        if isinstance(exact, str) and exact != 'e0':
            raise ValueError(f"Unknown protected basis vector {exact!r}.")
        left, basis = aligned(matrix, weight, exact is not None)
    else:
        exact = jnp.asarray(exact, dtype=dtype)
        if exact.ndim == 1:
            t, norm = unit_norm(exact)
            rotation = TraceFrame.from_unit(t)

            def protected(_):
                w = None if weight is None else rotation.apply(weight)
                left, q = aligned(rotation.apply(matrix), w, True)
                return left, rotation.apply(q, inverse=True)

            def free(_):
                left, q = aligned(matrix, weight, False)
                # Both branches share a static width. Only proven support is active.
                width = min(cap, matrix.shape[0] + 1, matrix.shape[1])
                return _pad_cut_factors(left, q, width)

            if isinstance(norm, jax.core.Tracer):
                left, basis = lax.cond(norm > 0, protected, free, None)
            elif bool(norm > 0):
                left, basis = protected(None)
            else:
                left, basis = aligned(matrix, weight, False)
        elif exact.ndim == 2:
            if len(exact):
                left, basis = _cut_multiple(matrix, exact, cap, weight)
                if active or trim_tol:
                    # In kept coordinates the trial space is the union of the
                    # represented state and the independent protected rows.
                    pinned, _ = unit_norm(exact @ basis.conj().T)
                    norm = jnp.linalg.norm(left)
                    ensemble = jnp.concatenate((pinned, left / jnp.where(norm > 0, norm, 1)))
                    _, frame, rank = _supported_split(
                        ensemble, basis.shape[0], None, tolerance * jnp.linalg.norm(ensemble))
                    if trim_tol and not pad:
                        frame = frame[:max(1, int(rank))]
                    left, basis = left @ frame.conj().T, frame @ basis
            else:
                left, basis = aligned(matrix, weight, False)
        else:
            raise ValueError('Exact constraints must be a vector or a matrix of rows.')
    return _pad_cut_factors(left, basis, cap) if pad else (left, basis)


def cut_left(matrix, cap, *, include=None, action=None, weight=None):
    """Left-isometric split of a two-site center with a protected left trace.

    The trial frame contains the left trace direction. It also preserves the
    right action M t whenever that direction fits. With one available slot,
    the prescribed left trace already preserves the global bilinear trace.
    Without a left constraint the incoming right protected space stays pinned.
    """
    m, n = matrix.shape
    if (include is None and min(m, n) <= cap) or m <= min(cap, n):
        return qr(matrix)
    if include is None:
        if action is None and weight is None:
            left, q = svd_right(matrix.conj().T, cap)
            return q.conj().T, left.conj().T
        left, q = cut(matrix, cap, exact=action, weight=weight)
        u, r = qr(left)
        return u, r @ q

    t, t_norm = unit_norm(include)
    fixed = t[:, None]
    supported = (t_norm > 0)[None]
    residual = matrix - jnp.outer(t, t.conj() @ matrix)
    if action is not None:
        v, _ = unit_norm(action)
        image = residual @ v
        image -= t * jnp.vdot(t, image)
        h, magnitude = unit_norm(image)
        bound = jnp.linalg.norm(jnp.abs(matrix) @ jnp.abs(v))
        valid = (magnitude > max(m, n) * jnp.finfo(matrix.dtype).eps * bound) & (supported.sum() < cap)
        h *= valid
        fixed = jnp.column_stack((t, h))
        supported = jnp.append(supported, valid)
        residual -= jnp.outer(h, h.conj() @ residual)

    width = min(cap, m, n + 1)
    count = min(width, m, n)
    if width >= n + 1:
        q, _ = qr(jnp.column_stack((t, matrix)))
        return q, q.conj().T @ matrix
    elif weight is None:
        free, _ = leading_left(residual, count)
    else:
        free = _weighted_frame(residual, weight, count)
    candidates = jnp.column_stack((fixed, free))
    priority = jnp.concatenate((jnp.where(supported, 0, 2), jnp.ones(free.shape[1], dtype=int)))
    q, _ = qr(candidates[:, jnp.argsort(priority, stable=True)[:width]])
    return q, q.conj().T @ matrix


def cut_anchored(matrix, covector, cap=16, *, weight=None, pad=False, active=False):
    """Golub-Hoffman-Stewart optimal rank-<=cap cut `M ~= L Q` preserving `(L Q) t == M t`.

    Active rows are orthonormal and `Q t == tau e_0` with real nonnegative tau.
    `active=True` sets unused rows to zero so an empty state direction cannot carry trace.
    Minimizes `||(M - L Q) W^H||_F` (or `||M - L Q||_F` when `weight is None`).
    In the full-column fast path (`columns <= min(cap, rows)`), `Q` is a square isometry so
    `L Q == M` exactly and `tau == ||t||`. Otherwise, when `M t == 0` within dot-product
    backward error (or `t == 0`), uses all `cap` directions with `tau == 0`.
    """
    rows, columns = matrix.shape
    dtype = jnp.result_type(matrix, covector)
    if weight is not None:
        dtype = jnp.result_type(dtype, weight)
    matrix = jnp.asarray(matrix, dtype=dtype)
    covector = jnp.asarray(covector, dtype=dtype)
    if weight is not None:
        weight = jnp.asarray(weight, dtype=dtype)

    that, t_norm = unit_norm(covector)
    has_t = t_norm > 0
    rotation = TraceFrame.from_unit(that)
    real_dtype = matrix.real.dtype

    k_out = min(cap, rows, columns)
    if k_out == 0:
        left = jnp.zeros((rows, 0), dtype=dtype)
        basis = jnp.zeros((0, columns), dtype=dtype)
        tau0 = jnp.asarray(0.0, dtype=real_dtype)
        return (*_pad_cut_factors(left, basis, cap), tau0) if pad else (left, basis, tau0)

    if not active and columns <= min(cap, rows):
        eye_c = jnp.eye(columns, dtype=dtype)
        left, basis, tau = lax.cond(
            has_t,
            lambda _: (rotation.apply(matrix).at[:, 0].set(matrix @ that),
                       rotation.apply(eye_c, inverse=True), t_norm.astype(real_dtype)),
            lambda _: (matrix, eye_c, jnp.asarray(0.0, dtype=real_dtype)),
            None,
        )
        return (*_pad_cut_factors(left, basis, cap), tau) if pad else (left, basis, tau)

    m_rot = rotation.apply(matrix).at[:, 0].set(matrix @ that)
    w_rot = None if weight is None else rotation.apply(weight)
    w_sub = None if w_rot is None else w_rot[:, 1:]
    m0 = m_rot[:, 0]
    u0, m0_n = unit_norm(m0)
    _, bound_n = unit_norm(jnp.abs(matrix) @ jnp.abs(that))
    gamma_n = columns * jnp.finfo(dtype).eps
    has_m0 = has_t & (m0_n > gamma_n * bound_n)

    threshold = max(rows, columns) * jnp.finfo(dtype).eps * jnp.linalg.norm(matrix) if active else 0

    def residual_split(m, k, w):
        if active:
            return _supported_split(m, k, w, threshold)[:2]
        return _cut_unconstrained(m, k, w)

    def _with_m0(_):
        v0 = m_rot.conj().T @ u0
        m_perp = m_rot - jnp.outer(u0, v0.conj())
        k_sub = k_out - 1
        if k_sub == 0:
            l_sub = jnp.zeros((rows, 0), dtype=dtype)
            v_sub = jnp.zeros((0, columns - 1), dtype=dtype)
        else:
            l_sub, v_sub = residual_split(m_perp[:, 1:], k_sub, w_sub)
        v0_tail = v0[1:]
        r0_tail = v0_tail - v_sub.conj().T @ (v_sub @ v0_tail)
        r0_tail = r0_tail - v_sub.conj().T @ (v_sub @ r0_tail)
        r0 = jnp.concatenate((m0_n[None].astype(dtype), r0_tail))
        q0, r0_n = unit_norm(r0)
        tau_val = (q0[0].real * t_norm).astype(real_dtype)
        q_rot = jnp.vstack((q0.conj()[None, :], jnp.pad(v_sub, ((0, 0), (1, 0)))))
        l_mat = jnp.concatenate(((r0_n * u0)[:, None], jnp.outer(u0, (v_sub @ v0_tail).conj()) + l_sub), axis=1)
        return l_mat, rotation.apply(q_rot, inverse=True), tau_val

    def _without_m0(_):
        l_sub, v_sub = residual_split(m_rot[:, 1:], k_out, w_sub)
        q_rot = jnp.pad(v_sub, ((0, 0), (1, 0)))
        l_sub, q_rot = _pad_cut_factors(l_sub, q_rot, k_out)
        return l_sub, rotation.apply(q_rot, inverse=True), jnp.asarray(0.0, dtype=real_dtype)

    def _unconstrained(_):
        l_u, q_u = residual_split(matrix, k_out, weight)
        return l_u, q_u, jnp.asarray(0.0, dtype=real_dtype)

    left, basis, tau = lax.cond(
        has_t,
        lambda _: lax.cond(has_m0, _with_m0, _without_m0, None),
        _unconstrained,
        None,
    )
    return (*_pad_cut_factors(left, basis, cap), tau) if pad else (left, basis, tau)


# ---------------------------------------------------------------------------
# Sample ensembles and retained-space square roots

_EXACT_SVD_THRESHOLD = 256


def _gram_sqrt_factor(left_gram):
    """Square-root factor `C_t` with `C_t^H C_t == left_gram[t]`."""
    g_sym = 0.5 * (left_gram + left_gram.conj().swapaxes(-1, -2))
    vals, vecs = jnp.linalg.eigh(g_sym)
    return jnp.sqrt(jnp.clip(vals, 0.0))[..., None] * vecs.conj().swapaxes(-1, -2)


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


def _normal_probe(key, shape, dtype):
    if jnp.issubdtype(dtype, jnp.complexfloating):
        parts = jax.random.normal(key, (2, *shape), dtype=jnp.empty((), dtype=dtype).real.dtype)
        return lax.complex(*parts)
    return jax.random.normal(key, shape, dtype=dtype)


def sketch_basis(tails, left_gram, cap, *, key=None, test=None, exact=None,
                 return_head=True, left_factor=None, pad_head=False):
    """Square-root SVD compression of `tails (terms, bond, cols)` under PSD `left_gram` (or `left_factor`).

    Directly decomposes `X = stack_t(C_t A_t)` (`C_t^H C_t = G_t`) without forming `X^H X`.
    Always computes the exact L1 observability head `R` on the retained subspace `V` via thin QR
    of `X V = stack_t(C_t overlap_t)`, eliminating both randomized-sketch singular-value bias
    and Gram-squaring precision loss across all arms and backbones.
    """
    terms, _, cols = tails.shape
    c_fac = _gram_sqrt_factor(left_gram) if left_factor is None else left_factor
    rows = terms * c_fac.shape[1]
    rank = min(cap, cols)
    x_mat = jnp.einsum('tab,tbc->tac', c_fac, tails).reshape(rows, cols)

    if cols <= cap:
        basis = jnp.eye(cols, dtype=tails.dtype)
        overlap = tails
    else:
        use_exact = (exact is True) or (exact is None and min(rows, cols) <= _EXACT_SVD_THRESHOLD)
        if use_exact or cols <= rank + _OVERSAMPLE:
            basis, _ = _thin_right_svd(x_mat, rank)
        else:
            if test is None:
                sketch_dim = min(cols, rank + _OVERSAMPLE)
                test = _normal_probe(key, (cols, sketch_dim), x_mat.dtype)
            q_l, _ = qr(x_mat @ test)
            b_mat = q_l.conj().T @ x_mat
            basis, _ = _thin_right_svd(b_mat, rank)
        overlap = jnp.einsum('tac,kc->tak', tails, basis.conj())

    if not return_head:
        return basis, overlap
    y_mat = jnp.einsum('tab,tbk->tak', c_fac, overlap).reshape(rows, rank)
    _, head = qr(y_mat)
    if pad_head and head.shape[0] < rank:
        head = jnp.pad(head, ((0, rank - head.shape[0]), (0, 0)))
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


def _fit_chain(chains, boundary, probes, cap, exact, from_gram):
    """QR marginals toward the tip, followed by square-root cuts toward the root."""
    packed = isinstance(chains, jax.Array)
    terms, bond = chains[0].shape[:2]
    factors = _gram_sqrt_factor(boundary) if from_gram else boundary
    factors = factors.astype(jnp.result_type(chains[0], factors))
    if packed and factors.shape[1] != bond:
        # Represent a rectangular boundary as a square factor for the static scan.
        if factors.shape[1] > bond:
            _, factors = jax.vmap(qr)(factors)
        else:
            factors = jnp.pad(factors, ((0, 0), (0, bond - factors.shape[1]), (0, 0)))

    def left_step(factor, core):
        moved = jnp.einsum('tab,tbps->taps', factor, core).reshape(terms, -1, core.shape[-1])
        _, following = jax.vmap(qr)(moved)
        norm = jnp.linalg.norm(following)
        return following / jnp.where(norm > 0, norm, 1), factor

    def right_step(overlap, data):
        core, factor, probe = data
        _, bond, dim, _ = core.shape
        right = overlap.shape[-1]
        tails = jnp.einsum('tipr,trk->tipk', core, overlap).reshape(terms, bond, dim * right)
        basis, head, overlap = sketch_basis(
            tails, None, cap, left_factor=factor, exact=exact, pad_head=packed,
            test=probe if packed else None, key=None if packed else probe)
        return overlap, (basis.reshape(-1, dim, right), head)

    tip = jnp.zeros((terms, chains[-1].shape[-1], cap if packed else 1), dtype=factors.dtype).at[:, 0, 0].set(1)
    if packed:
        _, left = lax.scan(left_step, factors, chains)
        overlap, (cores, heads) = lax.scan(right_step, tip, (chains, left, probes), reverse=True)
    else:
        left = [factors]
        for core in chains[:-1]:
            left.append(left_step(left[-1], core)[0])
        overlap = tip
        pairs = []
        for i in reversed(range(len(chains))):
            overlap, pair = right_step(overlap, (chains[i], left[i], probes[i]))
            pairs.append(pair)
        cores, heads = zip(*reversed(pairs))
    return cores, heads, overlap


_fit_packed = jax.jit(_fit_chain, static_argnames=('cap', 'exact', 'from_gram'))


def _map_chain(cores, metric, axis, primal, packed):
    if metric is None:
        return cores
    if packed:
        return pullback_leg(cores, metric, axis + 1, adjoint_guide=primal)
    if isinstance(metric, (list, tuple)):
        metrics = metric
    elif metric.to_ortho is not None and metric.to_ortho.ndim == 3:
        maps = jnp.broadcast_to(metric.to_ortho, (len(cores), *metric.to_ortho.shape[-2:]))
        metrics = (LocalMetric(to_ortho=s) for s in maps)
    else:
        metrics = (metric,) * len(cores)
    return tuple(pullback_leg(core, lm, axis, adjoint_guide=primal) for core, lm in zip(cores, metrics))


def compress_chain(chains, grams, cap, *, seed=0, metric=None, adjoint_guide=False,
                   exact=None, left_factor=None):
    """Compress sample chains in physical coordinates and return per-cut square-root heads.

    Each site has axes (samples, left, physical, right). A stacked uniform
    chain uses a single compiled scan. A sequence keeps each site's dimensions.
    Supply either a positive semidefinite boundary Gram or its square-root
    factor C with G = Cᴴ C. A provided factor retains the original precision.
    """
    packed = isinstance(chains, jax.Array)
    if adjoint_guide:
        chains = _map_chain(chains, metric, 2, True, packed)
    from_gram = left_factor is None
    boundary = grams if from_gram else left_factor
    if packed:
        length, terms, bond, dim, _ = chains.shape
        dtype = jnp.result_type(chains, boundary)
        if exact is None:
            exact = min(terms * bond, dim * cap) <= _EXACT_SVD_THRESHOLD
        probes = None if exact else _normal_probe(jax.random.key(seed), (length, dim * cap, cap + _OVERSAMPLE), dtype)
        cores, heads, overlap = _fit_packed(chains, boundary, probes, cap, exact, from_gram)
    else:
        keys = (None,) * len(chains) if exact else tuple(jax.random.key(seed + 37 * i) for i in range(len(chains)))
        cores, heads, overlap = _fit_chain(chains, boundary, keys, cap, exact, from_gram)
    if not adjoint_guide:
        cores = _map_chain(cores, metric, 1, False, packed)
    return cores, heads, overlap
