"""Square-root balanced truncation of a single cut and sampled observability factors.

Centers, constraints and sample weights enter in physical orthonormal coordinates.
No truncation or rank decision requires squaring a singular spectrum.
"""
from typing import NamedTuple
from functools import partial, wraps
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental.buffer_callback import buffer_callback

from tnbt import _gpu_ffi, basis

_OVERSAMPLE = 8
_SKETCH_POWER_ITERS = 3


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


@jax.custom_batching.custom_vmap
def _all_lanes(condition):
    return condition


@_all_lanes.def_vmap
def _all_lanes_batch(size, batched, condition):
    return _all_lanes(jnp.all(condition)), False


def _component_size(x):
    """A finite exponent scale for every finite real or complex entry."""
    return jnp.maximum(jnp.abs(x.real), jnp.abs(x.imag)) if jnp.iscomplexobj(x) else jnp.abs(x)


def _householder_qr(matrix, q_columns=None, *, need_q=True):
    """Pure-JAX scale-safe reduced Householder QR (WY accumulation, zero lax.cond on GPU)."""
    m, n = matrix.shape
    k = min(m, n)
    width = k if q_columns is None else q_columns
    if k == 0:
        if not need_q:
            return jnp.zeros((0, n), dtype=matrix.dtype)
        return jnp.eye(m, width, dtype=matrix.dtype), jnp.zeros((0, n), dtype=matrix.dtype)
    rows = jnp.arange(m)
    headroom = 2. ** math.ceil(math.log2(4 * m))
    finfo = jnp.finfo(matrix.dtype)
    limit = finfo.max / headroom

    def eliminate(r, j):
        col = jnp.where(rows >= j, r[:, j], 0.)
        peak = jnp.max(_component_size(col))
        scaled_col = col / jnp.where(peak > 0, peak, 1)
        norm2 = jnp.vdot(scaled_col, scaled_col).real
        direction = scaled_col * lax.rsqrt(jnp.where(norm2 > 0, norm2, 1))
        alpha = direction[j]
        modulus = jnp.abs(alpha)
        phase = jnp.where(modulus > 0, alpha / jnp.where(modulus > 0, modulus, 1), 1)
        v = direction.at[j].add(phase)
        # Leave a triangular column in its original phase.
        active_col = jnp.any((rows > j) & (col != 0))
        v = jnp.where(active_col, v, 0)
        # Unit leading entry and LAPACK's tau avoid a rounded sqrt(2) in an
        # exact coordinate interchange. Half updates keep 2 P A representable.
        tau = 1 + modulus
        v /= tau
        half = .5 * tau

        active = jnp.where(v[:, None] != 0, r, 0)
        amplitude = _component_size(active)
        largest_term = jnp.max(jnp.abs(v)[:, None] * amplitude, axis=0)
        small = jnp.max(amplitude, axis=0) < finfo.tiny * headroom
        scale = jnp.where(small, finfo.tiny, jnp.where(largest_term > limit, headroom, 1.)).astype(r.real.dtype)
        scaled = active / scale
        projection = jnp.outer(v, half * (v.conj() @ scaled))
        # Round a tiny update in raised units. For large inputs, restore
        # only the projection, preserving the original small entries of R.
        change = projection * scale
        updated = jnp.where(small, ((scaled - projection) - projection) * scale, (r - change) - change)
        return jnp.where(v[:, None] == 0, r, updated), (v, jnp.where(active_col, tau, 0.))

    unroll = k if (jax.default_backend() == 'gpu' and k <= 8) else 1
    r, (vs, taus) = lax.scan(eliminate, matrix, jnp.arange(k), unroll=unroll)
    r_out = jnp.triu(r[:k, :])
    if not need_q:
        return r_out
    # Schreiber-Van Loan WY accumulation: Q = I - V T V^H with (I + diag(tau) U) T = diag(tau).
    v_mat = vs.T
    hi = lax.Precision.HIGHEST
    gram = jnp.matmul(v_mat.conj().T, v_mat, precision=hi)
    a_tri = jnp.eye(k, dtype=matrix.dtype) + taus[:, None] * jnp.triu(gram, k=1)
    t_mat = lax.linalg.triangular_solve(a_tri, jnp.diag(taus).astype(matrix.dtype), left_side=True, lower=False)
    tv = jnp.matmul(t_mat, v_mat[:width, :].conj().T, precision=hi)
    q = jnp.eye(m, width, dtype=matrix.dtype) - jnp.matmul(v_mat, tv, precision=hi)
    return q, r_out


def _tsqr_ffi(matrix, *, need_q):
    """Exact recursive scale-safe TSQR tiling tall matrices into SMEM CUDA FFI QR."""
    m, n = matrix.shape
    # Use the Q-bearing SMEM threshold for both qr and qr_r so both follow the exact same tile tree.
    max_rows = _gpu_ffi.hh_qr_max_smem_rows(n, need_q=True)
    if max_rows >= m:
        return _gpu_ffi.hh_qr(matrix) if need_q else _gpu_ffi.hh_qr_r(matrix)
    # Require >= 2 balanced tiles with every tile (including the padded tail) having >= n real rows
    # so zero-padded tail rows stay strictly outside the Householder reflector support.
    if max_rows >= 2 * n and m >= 2 * n:
        n_tiles = (m + max_rows - 1) // max_rows
        tile = (m + n_tiles - 1) // n_tiles
        pad = n_tiles * tile - m
        if tile - pad >= n:
            padded = jnp.pad(matrix, ((0, pad), (0, 0))) if pad else matrix
            blocks = padded.reshape(n_tiles, tile, n)
            if need_q:
                q_tiles, r_tiles = jax.vmap(_gpu_ffi.hh_qr)(blocks)
                q_top, r_out = _tsqr_ffi(r_tiles.reshape(n_tiles * n, n), need_q=True)
                q_out = jnp.matmul(q_tiles, q_top.reshape(n_tiles, n, n), precision=lax.Precision.HIGHEST)
                q_flat = q_out.reshape(n_tiles * tile, n)
                return (q_flat[:m] if pad else q_flat), r_out
            r_tiles = jax.vmap(_gpu_ffi.hh_qr_r)(blocks)
            return _tsqr_ffi(r_tiles.reshape(n_tiles * n, n), need_q=False)
    return _gpu_ffi.hh_qr(matrix) if need_q else _gpu_ffi.hh_qr_r(matrix)


def qr(matrix):
    """Reduced QR: LAPACK on CPU, scale-safe CUDA FFI (with SMEM TSQR) or WY Householder on GPU."""
    if jax.default_backend() == 'cpu':
        return jnp.linalg.qr(matrix, mode='reduced')
    m, n = matrix.shape
    if matrix.dtype == jnp.complex128 and _gpu_ffi.hh_qr_supports(m, n, need_q=True):
        return _tsqr_ffi(matrix, need_q=True)
    return _householder_qr(matrix)


def qr_r(matrix):
    """Upper-triangular R factor only, skipping Q accumulation."""
    if jax.default_backend() == 'cpu':
        raw, _ = jnp.linalg.qr(matrix, mode='raw')
        return jnp.triu(raw.T[:min(matrix.shape)])
    m, n = matrix.shape
    if matrix.dtype == jnp.complex128 and _gpu_ffi.hh_qr_supports(m, n, need_q=False):
        return _tsqr_ffi(matrix, need_q=False)
    return _householder_qr(matrix, need_q=False)


def svd_right(matrix, cap=math.inf):
    """Right-orthonormal rank-capped factorization using rectangular SVD."""
    rows, columns = matrix.shape
    rank = min(cap, rows, columns)
    if rank == 0:
        return jnp.zeros((rows, 0), dtype=matrix.dtype), jnp.zeros((0, columns), dtype=matrix.dtype)
    if rank == columns:
        return matrix, jnp.eye(columns, dtype=matrix.dtype)
    if rank == rows:
        q, r = qr(matrix.T.conj())
        return r.T.conj(), q.T.conj()
    if jax.default_backend() == 'cpu' and columns > 2 * rows:
        # Mᴴ = Q R. Apply the stored reflectors only to the retained small
        # vectors. Multiplying by Rᴴ preserves empty source rows exactly.
        raw, taus = jnp.linalg.qr(matrix.conj().T, mode='raw')
        packed = raw.T
        small = jnp.triu(packed[:rows]).conj().T
        _, _, vh = lax.linalg.svd(small, full_matrices=False, algorithm=lax.linalg.SvdAlgorithm.QR)
        v = vh[:rank].conj().T
        lifted = lax.linalg.ormqr(packed, taus, jnp.pad(v, ((0, columns - rows), (0, 0))))
        return small @ v, lifted.conj().T
    right, _ = _thin_right_svd(matrix, rank)
    # Project the source so an empty sector row stays exactly zero.
    return matrix @ right.conj().T, right


def leading_left(matrix, cap=math.inf):
    """Dominant orthonormal left singular vectors and their singular values."""
    m, n = matrix.shape
    rank = min(cap, m, n)
    if (jax.default_backend() == 'gpu' and matrix.dtype == jnp.complex128
            and not (m > 32 >= n) and _gpu_ffi.svd_left_supports(m, n)):
        u, s = _gpu_ffi.svd_left(matrix)
        return u[:, :rank], s[:rank]
    rows, values = _thin_right_svd(matrix.conj().T, rank)
    return rows.conj().T, values


def _pad_cut_factors(left, basis, cap):
    k = basis.shape[0]
    if cap == math.inf or k >= cap:
        return left, basis
    pad_k = cap - k
    return jnp.pad(left, ((0, 0), (0, pad_k))), jnp.pad(basis, ((0, pad_k), (0, 0)))


def _action_tolerance(matrix, weight, extent=None, *, weight_rows=None):
    # Bound each dot product in its own measured channel. Leading scales
    # in columns that the channel cannot see do not enter this bound.
    bound = jnp.abs(weight) @ jnp.abs(matrix).T
    rows = weight.shape[0] if weight_rows is None else weight_rows
    dimension = jnp.maximum(max(matrix.shape) if extent is None else extent, rows)
    return dimension * jnp.finfo(matrix.dtype).eps * unit_norm(bound)[1]


def _weighted_frame(active, weight, kept, action_tol=None):
    """Observed left singular directions, followed by state-norm ties."""
    seen = active @ weight.conj().T
    if seen.shape[1] == 0:
        return leading_left(active, kept)[0]
    if action_tol is None:
        action_tol = _action_tolerance(active, weight)
    u_obs, s_obs = leading_left(seen, kept)
    projected = jnp.abs(u_obs.conj().T @ seen)
    obs_mask = jnp.any(projected > action_tol, axis=1)
    valid = (jnp.all(jnp.isfinite(action_tol)) & jnp.all(jnp.isfinite(s_obs))
             & jnp.all(jnp.isfinite(projected)))

    def _with_null(_):
        if active.shape[1] > active.shape[0]:
            r_mat = qr_r(active.T.conj()).T.conj()
        else:
            r_mat = active
        u_act = jnp.where(obs_mask[None, :], u_obs, 0.0)
        unobserved = r_mat - u_act @ (u_act.conj().T @ r_mat)
        u_null, _ = leading_left(unobserved, kept)
        cands = jnp.concatenate((u_act, u_null), axis=1)
        prio = jnp.concatenate((
            jnp.where(obs_mask, 0, 2),
            jnp.ones((u_null.shape[1],), dtype=jnp.int32),
        ))
        q_frame, _ = qr(cands[:, jnp.argsort(prio, stable=True)[:kept]])
        return q_frame

    if u_obs.shape[1] >= kept:
        resolved = jnp.sum(obs_mask) >= kept
        observed = u_obs[:, :kept]
        if jax.default_backend() == 'gpu':
            # A lane-wise cond is predicated under vmap. Dispatch a completion
            # only when at least one lane needs state-norm tie directions.
            frame = lax.cond(_all_lanes(resolved), lambda _: observed,
                             lambda _: jnp.where(resolved, observed, _with_null(None)), None)
        else:
            frame = lax.cond(resolved, lambda _: observed, _with_null, None)
    else:
        frame = _with_null(None)
    # A nonfinite computed action is an invalid factor, never a null measurement.
    return jnp.where(valid, frame, jnp.nan)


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


unit_norm = basis.unit_norm


def scale_factors(factors):
    """Remove one common magnitude from all blocks without squaring their entries."""
    parts = jax.tree.leaves(factors)
    scale = jnp.max(jnp.stack([jnp.max(_component_size(x), initial=0.) for x in parts]))
    return jax.tree.map(lambda x: x / jnp.where(scale == 0, 1, scale), factors), scale


def unit_factors(factors, *, return_norm=False):
    """Normalize blocks jointly, retaining all relative phases and magnitudes."""
    if not jax.tree.leaves(factors):
        return (factors, 0.) if return_norm else factors
    scaled, scale = scale_factors(factors)
    length = jnp.sqrt(sum(jnp.vdot(a, a).real for a in jax.tree.leaves(scaled)))
    units = jax.tree.map(lambda a: a / jnp.where(length == 0, 1, length), scaled)
    return (units, scale * length) if return_norm else units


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

    def apply(self, rows, *, inverse=False, stride=1):
        phase = self.phase.conj() if inverse else self.phase
        change = jnp.outer(rows[:, ::stride] @ self.vector, self.beta * self.vector.conj())
        if stride == 1:
            return phase * (rows - change)
        return phase * rows.at[:, ::stride].add(-change)

    def apply_left(self, cols, *, inverse=False):
        phase = self.phase if inverse else self.phase.conj()
        change = jnp.outer(self.beta * self.vector, self.vector.conj() @ cols)
        return phase * (cols - change)


def wedin_keep(singular, limit, gap_tol, *, allow_empty=False):
    """Retain the largest prefix <= limit separated from the tail by a gap > gap_tol."""
    n = len(singular)
    gaps = singular - jnp.pad(singular[1:], (0, 1))
    idx = jnp.arange(n)
    rank = jnp.max(jnp.where((idx < limit) & (gaps > gap_tol), idx + 1, 0))
    if not allow_empty:
        rank = jnp.where((rank == 0) & (singular[0] > gap_tol), limit, rank)
    return idx < rank


def _supported_split(matrix, cap, weight, threshold, *, measured_state=None, column_scale=None, extent=None,
                     weight_rows=None, wedin=False):
    """Return state factors on numerical row support and its physical rank."""
    k = min(*matrix.shape, cap)
    if k == 0:
        return matrix[:, :0], matrix[:0], 0
    truncated = k < min(matrix.shape)
    gap_tol = jnp.maximum(threshold, jnp.sqrt(jnp.finfo(matrix.dtype).eps) * unit_norm(matrix.ravel())[1]) if wedin else threshold
    if weight is None:
        if wedin:
            k_need = min(k + 1, *matrix.shape)
            right_all, sv_all = _thin_right_svd(matrix, k_need)
            keep = wedin_keep(sv_all, k, gap_tol)[:k]
            right = right_all[:k]
            left = matrix @ right.conj().T
        else:
            if truncated:
                left, right = svd_right(matrix, k)
                strength = unit_norm(left.T)[1]
            elif jax.default_backend() == 'cpu':
                q, r, pivot = lax.linalg.qr(matrix.conj().T, pivoting=True, full_matrices=False)
                left = jnp.zeros_like(r.conj().T).at[pivot].set(r.conj().T)
                right, strength = q.conj().T, jnp.abs(jnp.diag(r))
            else:
                right, strength = _thin_right_svd(matrix, k)
                left = matrix @ right.conj().T
            keep = strength > threshold
    else:
        source = matrix if measured_state is None else measured_state
        action_tol = _action_tolerance(source, weight, extent, weight_rows=weight_rows)
        if truncated:
            frame = _weighted_frame(matrix, weight, k, action_tol)
        else:
            # Column equilibration does not change the column space. At full
            # capacity it tests each state column at its own backward-error
            # scale, including the original scale of a projected residual.
            scales = unit_norm(matrix.T)[1] if column_scale is None else column_scale
            if wedin:
                live_col = (scales > gap_tol) | jnp.any(jnp.abs(weight) * scales > action_tol[:, None], axis=0)
                balanced = jnp.where(live_col, matrix / jnp.where(live_col, scales, 1), 0)
            else:
                balanced = matrix / jnp.where(scales > 0, scales, 1)
            frame, singular = leading_left(balanced, k)
            frame = jnp.where(jnp.all(jnp.isfinite(singular)), frame, jnp.nan)
        # Factor the selected state directly. There is no second support SVD.
        q, r = qr((frame.conj().T @ matrix).conj().T)
        right, left = q.conj().T, frame @ r.conj().T
        if wedin:
            keep = jnp.abs(jnp.diag(r)) > gap_tol
            if not truncated:
                keep &= singular > (max(matrix.shape) if extent is None else extent) * jnp.finfo(matrix.dtype).eps * jnp.maximum(singular[0], 1.)
        else:
            keep = (jnp.abs(jnp.diag(r)) > threshold if truncated else
                    singular > (max(matrix.shape) if extent is None else extent) * jnp.finfo(matrix.dtype).eps * jnp.maximum(singular[0], 1.))
        # Each retained component contributes L[:,i] (Q[i,:] Wᴴ).
        coefficients = left if measured_state is None else measured_state @ right.conj().T
        response = unit_norm(coefficients.T)[1][:, None] * jnp.abs(right @ weight.conj().T)
        keep |= jnp.any(response > action_tol, axis=1)
        valid = jnp.all(jnp.isfinite(action_tol)) & jnp.all(jnp.isfinite(response))
        # CBE and eager compaction require supported slots to lead.
        order = jnp.argsort(~keep, stable=True)
        left, right, keep = left[:, order], right[order], keep[order]
        if k == matrix.shape[1]:
            # Complete coordinates preserve each column without a round trip
            # through factors whose unmeasured coefficients can be enormous.
            full = jnp.all(keep)
            left = jnp.where(full, matrix, left)
            right = jnp.where(full, jnp.eye(k, dtype=matrix.dtype), right)
        left = jnp.where(valid, left, jnp.nan)
    return left * keep, right * keep[:, None], keep.sum()


@partial(jax.jit, static_argnames=('cap', 'pinned', 'active'))
def _aligned_cut(matrix, cap, weight, tolerance, *, pinned, active, logical_columns=None):
    """Solve a cut whose protected subspace is empty or spanned by e₀."""
    rows, columns = matrix.shape
    if pinned and not active and columns <= min(cap, rows + 1):
        return matrix, jnp.eye(columns, dtype=matrix.dtype), columns
    start = int(pinned)
    residual = matrix[:, start:]
    w = None if weight is None else weight[:, start:]
    if active:
        extent = None if logical_columns is None else jnp.maximum(rows, logical_columns - start)
        left, q, rank = _supported_split(residual, cap - start, w, tolerance * unit_norm(matrix.ravel())[1], extent=extent)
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
    vh, sv = _thin_right_svd(normalized, min(normalized.shape))
    supported = sv > max(exact.shape) * jnp.finfo(matrix.dtype).eps * sv[0]
    rank = jnp.sum(supported)
    if len(sv) > cap:
        _require_feasible(rank <= cap)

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


def _cut(matrix, cap=16, *, exact=None, weight=None, pad=False, trim_tol=0.0, active=False, logical_columns=None):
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
    extent = max(matrix.shape) if logical_columns is None else jnp.maximum(matrix.shape[0], logical_columns)
    tolerance = trim_tol or extent * jnp.finfo(dtype).eps

    def aligned(m, w, pinned):
        left, q, rank = _aligned_cut(m, cap, w, tolerance, pinned=pinned, active=bool(active or trim_tol),
                                     logical_columns=logical_columns)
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
                rotated = rotation.apply(matrix).at[:, 0].set(matrix @ t)
                left, q = aligned(rotated, w, True)
                return left, rotation.apply(q, inverse=True).at[0].set(t.conj())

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
                    norm = unit_norm(left.ravel())[1]
                    ensemble = jnp.concatenate((pinned, left / jnp.where(norm > 0, norm, 1)))
                    sensors = None if weight is None else weight @ basis.conj().T
                    _, frame, rank = _supported_split(
                        ensemble, basis.shape[0], sensors, tolerance * unit_norm(ensemble.ravel())[1],
                        measured_state=left)
                    if trim_tol and not pad:
                        frame = frame[:max(1, int(rank))]
                    left, basis = left @ frame.conj().T, frame @ basis
            else:
                left, basis = aligned(matrix, weight, False)
        else:
            raise ValueError('Exact constraints must be a vector or a matrix of rows.')
    return _pad_cut_factors(left, basis, cap) if pad else (left, basis)


def _cut_left(matrix, cap, *, include=None, action=None, weight=None):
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
        left, q = _cut(matrix, cap, exact=action, weight=weight)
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
        _, bound = unit_norm(jnp.abs(matrix) @ jnp.abs(v))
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


@partial(jax.jit, static_argnames=('cap', 'pad', 'active', 'trace_stride', 'trim_tol'))
def _cut_anchored_core(matrix, covector, cap=16, *, weight=None, pad=False, active=False, trace_stride=1, trim_tol=0.0):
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
    active_mode = bool(active or trim_tol)
    rank_dtype = jnp.zeros((), dtype=int).dtype

    k_out = min(cap, rows, columns)
    if k_out == 0:
        left = jnp.zeros((rows, 0), dtype=dtype)
        basis = jnp.zeros((0, columns), dtype=dtype)
        tau0 = jnp.asarray(0.0, dtype=real_dtype)
        r0 = jnp.asarray(0, dtype=rank_dtype)
        return (*_pad_cut_factors(left, basis, cap), tau0, r0) if pad else (left, basis, tau0, r0)

    m_trace = matrix[:, ::trace_stride]
    image = m_trace @ that
    if not active_mode and columns <= min(cap, rows):
        eye_c = jnp.eye(columns, dtype=dtype)
        left, basis, tau = lax.cond(
            has_t,
            lambda _: (rotation.apply(matrix, stride=trace_stride).at[:, 0].set(image),
                       rotation.apply(eye_c, inverse=True, stride=trace_stride), t_norm.astype(real_dtype)),
            lambda _: (matrix, eye_c, jnp.asarray(0.0, dtype=real_dtype)),
            None,
        )
        rc = jnp.asarray(columns, dtype=rank_dtype)
        return (*_pad_cut_factors(left, basis, cap), tau, rc) if pad else (left, basis, tau, rc)

    m_rot = rotation.apply(matrix, stride=trace_stride).at[:, 0].set(image)
    w_rot = None if weight is None else rotation.apply(weight, stride=trace_stride)
    w_sub = None if w_rot is None else w_rot[:, 1:]
    m0 = m_rot[:, 0]
    u0, m0_n = unit_norm(m0)
    _, bound_n = unit_norm(jnp.abs(m_trace) @ jnp.abs(that))
    gamma_n = columns * jnp.finfo(dtype).eps
    has_m0 = has_t & (m0_n > gamma_n * bound_n)

    threshold = (trim_tol or max(rows, columns) * jnp.finfo(dtype).eps) * unit_norm(matrix.ravel())[1] if active_mode else 0
    rank_dtype = jnp.zeros((), dtype=int).dtype

    def residual_split(m, k, w, column_scale=None):
        if active_mode:
            left, right, rank = _supported_split(m, k, w, threshold, column_scale=column_scale)
            return left, right, jnp.asarray(rank, dtype=rank_dtype)
        left, right = _cut_unconstrained(m, k, w)
        return left, right, jnp.asarray(right.shape[0], dtype=rank_dtype)

    def _with_m0(_):
        tail = m_rot[:, 1:]
        v0_tail = tail.conj().T @ u0
        k_sub = k_out - 1
        if k_sub == 0:
            l_sub = jnp.zeros((rows, 0), dtype=dtype)
            v_sub = jnp.zeros((0, columns - 1), dtype=dtype)
            r_sub = jnp.asarray(0, dtype=rank_dtype)
        else:
            # In this frame the constrained column is ||Mt|| e₀. Its row
            # has already been kept. Only the (rows-1) x (columns-1) block
            # enters the free cut, including its rank and weight tests.
            row_frame = TraceFrame.from_unit(u0)
            residual = row_frame.apply_left(tail)[1:]
            column_scale = (unit_norm(tail.T)[1]
                            if active_mode and w_sub is not None and k_sub >= min(residual.shape) else None)
            small_left, v_sub, r_sub = residual_split(residual, k_sub, w_sub, column_scale)
            l_sub = row_frame.apply_left(jnp.pad(small_left, ((1, 0), (0, 0))), inverse=True)
        r0_tail = v0_tail - v_sub.conj().T @ (v_sub @ v0_tail)
        r0_tail = r0_tail - v_sub.conj().T @ (v_sub @ r0_tail)
        r0 = jnp.concatenate((m0_n[None].astype(dtype), r0_tail))
        q0, r0_n = unit_norm(r0)
        tau_val = (q0[0].real * t_norm).astype(real_dtype)
        q_rot = jnp.vstack((q0.conj()[None, :], jnp.pad(v_sub, ((0, 0), (1, 0)))))
        l_mat = jnp.concatenate(((r0_n * u0)[:, None], jnp.outer(u0, (v_sub @ v0_tail).conj()) + l_sub), axis=1)
        return l_mat, rotation.apply(q_rot, inverse=True, stride=trace_stride), tau_val, r_sub + jnp.asarray(1, dtype=rank_dtype)

    def _without_m0(_):
        l_sub, v_sub, r_sub = residual_split(m_rot[:, 1:], k_out, w_sub)
        q_rot = jnp.pad(v_sub, ((0, 0), (1, 0)))
        l_sub, q_rot = _pad_cut_factors(l_sub, q_rot, k_out)
        return l_sub, rotation.apply(q_rot, inverse=True, stride=trace_stride), jnp.asarray(0.0, dtype=real_dtype), r_sub

    def _unconstrained(_):
        l_u, q_u, r_u = residual_split(matrix, k_out, weight)
        return l_u, q_u, jnp.asarray(0.0, dtype=real_dtype), r_u

    if jax.default_backend() == 'gpu':
        # Fast path when every lane has a supported trace image (98%+ of modes):
        # 1 predicate sync instead of 3, with exact mixed-lane fallback.
        def _mixed(_):
            zeros = (jnp.zeros((rows, k_out), dtype), jnp.zeros((k_out, columns), dtype),
                     jnp.zeros((), real_dtype), jnp.zeros((), rank_dtype))
            def active_cut(mask, factor):
                return lax.cond(_all_lanes(~mask), lambda _: zeros, factor, None)
            measured = active_cut(has_m0, _with_m0)
            dark = active_cut(has_t & ~has_m0, _without_m0)
            free = active_cut(~has_t, _unconstrained)
            return jax.tree.map(
                lambda m, d, f: jnp.where(has_m0, m, jnp.where(has_t, d, f)), measured, dark, free)

        left, basis, tau, rank = lax.cond(_all_lanes(has_m0), _with_m0, _mixed, None)
    else:
        left, basis, tau, rank = lax.cond(
            has_t, lambda _: lax.cond(has_m0, _with_m0, _without_m0, None), _unconstrained, None)
    if trim_tol and not pad:
        return left, basis, tau, rank
    return (*_pad_cut_factors(left, basis, cap), tau, rank) if pad else (left, basis, tau, rank)


def _cut_anchored(matrix, covector, cap=16, *, weight=None, pad=False, active=False, trace_stride=1, trim_tol=0.0):
    """Golub-Hoffman-Stewart optimal rank-<=cap cut `M ~= L Q` preserving `(L Q) t == M t`.

    A compact covector sets `t[::trace_stride]`; its other entries are zero.
    Active rows are orthonormal and `Q t == tau e_0` with real nonnegative tau.
    `active=True` sets unused rows to zero so an empty state direction cannot carry trace.
    Minimizes `||(M - L Q) W^H||_F` (or `||M - L Q||_F` when `weight is None`).
    In the full-column fast path (`columns <= min(cap, rows)`), `Q` is a square isometry so
    `L Q == M` exactly and `tau == ||t||`. Otherwise, when `M t == 0` within dot-product
    backward error (or `t == 0`), uses all `cap` directions with `tau == 0`.
    """
    left, basis, tau, rank = _cut_anchored_core(
        matrix, covector, cap, weight=weight, pad=pad, active=active,
        trace_stride=trace_stride, trim_tol=trim_tol)
    if trim_tol and not pad:
        width = max(1, int(rank))
        return left[:, :width], basis[:width], tau
    return left, basis, tau


@jax.jit
def _finite_array(x):
    return jnp.all(jnp.isfinite(x))


def _boundary_assertion(error, message):
    """Make a public-boundary check with one failure branch for all mapped draws."""
    def reject(*unused):
        raise error(message)

    def fail(flag):
        # Zero buffers to transfer, including on a CUDA-only installation.
        buffer_callback(reject, (), has_side_effect=True)()
        return flag

    def validate(valid):
        if isinstance(valid, jax.core.Tracer):
            valid = _all_lanes(valid)
            lax.cond(valid, lambda flag: flag, fail, valid)
        elif not bool(valid):
            reject()
    return validate


_require_feasible = _boundary_assertion(ValueError, 'Cut capacity cannot satisfy the independent exact constraints.')
_weight_finite = _boundary_assertion(FloatingPointError, 'Nonfinite observability weight or guide.')
_cut_finite = _boundary_assertion(FloatingPointError, 'Nonfinite weighted cut factor.')


def _all_finite(tree):
    # Backbone-arm bases can also be present in the arm bundles.
    leaves = {id(a): a for a in jax.tree.leaves(tree)}
    if len(leaves) == 1:
        return _finite_array(next(iter(leaves.values())))
    return jnp.all(jnp.stack([_finite_array(a) for a in leaves.values()])) if leaves else True


def require_finite_weights(tree):
    """Validate supplied observability factors or a complete fitted guide."""
    _weight_finite(_all_finite(tree))


def _check_weight(fn):
    @wraps(fn)
    def checked(*args, **kwargs):
        if kwargs.get('weight') is None:
            return fn(*args, **kwargs)
        require_finite_weights(kwargs['weight'])
        factors = fn(*args, **kwargs)
        _cut_finite(_all_finite(factors))
        return factors
    return checked


# Solver kernels consume the same numerical cuts after their guide was checked.
cut = _check_weight(_cut)
cut_left = _check_weight(_cut_left)
cut_anchored = _check_weight(_cut_anchored)


# ---------------------------------------------------------------------------
# Sample ensembles and retained-space square roots

def _sketch_width(rows, cols, rank, exact):
    """Size of a cheaper oversampled range, or zero for a direct factorization."""
    short, long = sorted((rows, cols))
    width = rank + _OVERSAMPLE
    if exact is True or width >= short:
        return 0
    # Bidiagonalizing the full matrix versus (2q+1) rectangular products and
    # the thin QR/SVDs of the trial space, counted in real multiply-add work.
    dense = 4 * long * short**2
    sampled = (2 * (2 * _SKETCH_POWER_ITERS + 1) * rows * cols * width
               + 4 * (_SKETCH_POWER_ITERS * (rows + cols) + rows) * width**2
               + 22 * width**3)
    return width if exact is False or sampled < dense else 0


def _gram_sqrt_factor(left_gram):
    """Square-root factor `C_t` with `C_t^H C_t == left_gram[t]`."""
    g_sym = 0.5 * (left_gram + left_gram.conj().swapaxes(-1, -2))
    vals, vecs = jnp.linalg.eigh(g_sym)
    return jnp.sqrt(jnp.clip(vals, 0.0))[..., None] * vecs.conj().swapaxes(-1, -2)


def _thin_right_svd(x_mat, rank):
    """Exact leading `rank` right singular vectors and singular values of `x_mat` (no `X^H X`)."""
    rows, cols = x_mat.shape
    backend = jax.default_backend()
    if rows == 0:
        return jnp.eye(rank, cols, dtype=x_mat.dtype), jnp.zeros(rank, dtype=x_mat.real.dtype)
    if (backend == 'gpu' and x_mat.dtype == jnp.complex128
            and not (cols > 32 >= rows) and _gpu_ffi.svd_left_supports(cols, rows)):
        v, sv = _gpu_ffi.svd_left(x_mat.conj().T)
        return v[:, :rank].conj().T, sv[:rank]
    # CUDA FFI batches complex128 Jacobi SVDs up to 64 x 64 (cuSOLVER up to 32 x 32).
    # Keep any surplus null vectors in the QR completion outside this small square problem.
    short, long = (rows, cols) if rows <= cols else (cols, rows)
    small_cuda = backend == 'gpu' and short < long and (
        short <= 32 or (x_mat.dtype == jnp.complex128 and _gpu_ffi.svd_left_supports(short, short))
    )
    if rows < rank and not small_cuda:
        x_mat = jnp.pad(x_mat, ((0, rank - rows), (0, 0)))
        rows = rank
    reduce = small_cuda or (backend == 'cpu' and max(rows, cols) > 2 * min(rows, cols))
    alg = lax.linalg.SvdAlgorithm.QR
    lift = packed = None
    if reduce and rows > cols:
        x_mat = qr_r(x_mat)
    elif reduce:
        adjoint = x_mat.conj().T
        if backend == 'cpu' and rank < rows:
            raw, taus = jnp.linalg.qr(adjoint, mode='raw')
            packed = raw.T
            r = jnp.triu(packed[:rows])
        else:
            lift, r = _householder_qr(adjoint, rank) if rows < rank else qr(adjoint)
        x_mat = r.conj().T
    if (backend == 'gpu' and x_mat.dtype == jnp.complex128
            and _gpu_ffi.svd_left_supports(x_mat.shape[1], x_mat.shape[0])):
        v, sv = _gpu_ffi.svd_left(x_mat.conj().T)
        right, sv = v[:, :rank].conj().T, sv[:rank]
    else:
        if backend == 'gpu':
            # cuSOLVER QR-based gesvd can hang on nonfinite entries; sanitize and mask per lane.
            finite = jnp.all(jnp.isfinite(x_mat))
            _, sv, vh = lax.linalg.svd(jnp.where(finite, x_mat, 0), full_matrices=False, algorithm=alg)
            right = jnp.where(finite, vh[:rank], jnp.nan)
            sv = jnp.where(finite, sv[:rank], jnp.nan)
        else:
            _, sv, vh = lax.linalg.svd(x_mat, full_matrices=False, algorithm=alg)
            right, sv = vh[:rank], sv[:rank]
    if packed is not None:
        subspace = jnp.pad(right.conj().T, ((0, cols - rows), (0, 0)))
        right = lax.linalg.ormqr(packed, taus, subspace).conj().T
    elif lift is not None:
        right = right @ lift[:, :rows].conj().T
        if rows < rank:
            right = jnp.concatenate((right, lift[:, rows:].conj().T))
            sv = jnp.pad(sv, (0, rank - rows))
    return right, sv


def _normal_probe(key, shape, dtype):
    if jnp.issubdtype(dtype, jnp.complexfloating):
        parts = jax.random.normal(key, (2, *shape), dtype=jnp.empty((), dtype=dtype).real.dtype)
        return lax.complex(*parts)
    return jax.random.normal(key, shape, dtype=dtype)


def exact_right_basis(x_mat, cap, *, return_head=True):
    """Exact leading right frame (and optional square-root head) of `x_mat`."""
    rows, cols = x_mat.shape
    rank = min(cap, cols)
    if cols <= cap:
        basis = jnp.eye(cols, dtype=x_mat.dtype)
        head = qr_r(x_mat) if return_head else None
    else:
        basis, singular = _thin_right_svd(x_mat, rank)
        head = jnp.diag(singular).astype(basis.dtype)[:min(rows, rank)] if return_head else None
    return (basis, head) if return_head else basis


def sketch_basis(tails, left_gram, cap, *, key=None, test=None, exact=None,
                 return_head=True, left_factor=None, pad_head=False):
    """Compress X = stack(C_t A_t) directly in square-root coordinates.

    A right trial space Z is obtained from orthogonalized forward and adjoint
    products. The SVD of X Z gives both the retained right frame and its exact
    measurement weights in that space. A left rotation of the samples changes
    neither the covariance nor the seeded trial space.
    """
    terms, _, cols = tails.shape
    c_fac = _gram_sqrt_factor(left_gram) if left_factor is None else left_factor
    rows = terms * c_fac.shape[1]
    rank = min(cap, cols)
    x_mat = jnp.einsum('tab,tbc->tac', c_fac, tails).reshape(rows, cols)
    if cols <= cap:
        basis, head = exact_right_basis(x_mat, cap, return_head=True) if return_head else (
            exact_right_basis(x_mat, cap, return_head=False), None)
        overlap = tails
    else:
        width = _sketch_width(rows, cols, rank, exact)
        if width:
            if test is None:
                test = _normal_probe(jax.random.key(0) if key is None else key, (cols, width), x_mat.dtype)
            # Thin QR completes a user-supplied trial with fewer than rank
            # columns. The retained frame keeps its prescribed interface width.
            trial = jnp.pad(test, ((0, 0), (0, rank - test.shape[1]))) if test.shape[1] < rank else test
            # Sample the range with orthonormalized subspace iterations so the
            # retained right frame is invariant to upstream right-gauge rotations.
            for _ in range(_SKETCH_POWER_ITERS):
                left, _ = qr(x_mat @ trial)
                trial, _ = qr(x_mat.conj().T @ left)
            right, singular = _thin_right_svd(x_mat @ trial, rank)
            basis = right @ trial.conj().T
            head = jnp.diag(singular).astype(basis.dtype)[:min(rows, rank)] if return_head else None
        else:
            basis, head = exact_right_basis(x_mat, cap, return_head=True) if return_head else (
                exact_right_basis(x_mat, cap, return_head=False), None)
        overlap = jnp.einsum('tac,kc->tak', tails, basis.conj())

    if not return_head:
        return basis, overlap
    if pad_head and head.shape[0] < rank:
        head = jnp.pad(head, ((0, rank - head.shape[0]), (0, 0)))
    return basis, head, overlap


def pad_chain(chain, bond):
    """Stack or zero-pad a chain to (..., L, bond, d, bond)."""
    if isinstance(chain, (jax.Array, np.ndarray)):
        left, _, right = chain.shape[-3:]
        if left == right == bond:
            return chain
        pad = ((0, 0),) * (chain.ndim - 3) + ((0, bond - left), (0, 0), (0, bond - right))
        return np.pad(chain, pad) if isinstance(chain, np.ndarray) else jnp.pad(chain, pad)
    return jnp.stack([
        jnp.pad(core, ((0, bond - core.shape[0]), (0, 0), (0, bond - core.shape[2])))
        for core in chain
    ])


def _fit_chain(chains, boundary, probes, cap, exact, from_gram):
    """QR marginals toward the tip, followed by square-root cuts toward the root."""
    packed = isinstance(chains, (jax.Array, np.ndarray))
    terms, bond = chains[0].shape[:2]
    factors = _gram_sqrt_factor(boundary) if from_gram else boundary
    factors = factors.astype(jnp.result_type(chains[0], factors))
    if packed and factors.shape[1] != bond:
        # Represent a rectangular boundary as a square factor for the static scan.
        if factors.shape[1] > bond:
            factors = jax.vmap(qr_r)(factors)
        else:
            factors = jnp.pad(factors, ((0, 0), (0, bond - factors.shape[1]), (0, 0)))

    def left_step(factor, core):
        moved = jnp.einsum('tab,tbps->taps', factor, core).reshape(terms, -1, core.shape[-1])
        following = jax.vmap(qr_r)(moved)
        return unit_factors(following), factor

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
        return basis.pullback_leg(cores, metric, axis + 1, adjoint_guide=primal)
    if isinstance(metric, (list, tuple)):
        metrics = metric
    elif metric.to_ortho is not None and metric.to_ortho.ndim == 3:
        maps = jnp.broadcast_to(metric.to_ortho, (len(cores), *metric.to_ortho.shape[-2:]))
        metrics = (basis.LocalMetric(to_ortho=s) for s in maps)
    else:
        metrics = (metric,) * len(cores)
    return tuple(basis.pullback_leg(core, lm, axis, adjoint_guide=primal) for core, lm in zip(cores, metrics))


def compress_chain(chains, grams, cap, *, seed=0, metric=None, adjoint_guide=False,
                   exact=None, left_factor=None):
    """Compress sample chains in physical coordinates and return per-cut square-root heads.

    Each site has axes (samples, left, physical, right). A stacked uniform
    chain uses a single compiled scan. A sequence keeps each site's dimensions.
    Supply either a positive semidefinite boundary Gram or its square-root
    factor C with G = Cᴴ C. A provided factor retains the original precision.
    """
    packed = isinstance(chains, (jax.Array, np.ndarray))
    if adjoint_guide:
        chains = _map_chain(chains, metric, 2, True, packed)
    from_gram = left_factor is None
    boundary = grams if from_gram else left_factor
    if packed:
        length, terms, bond, dim, _ = chains.shape
        dtype = jnp.result_type(chains, boundary)
        width = _sketch_width(terms * bond, dim * cap, cap, exact)
        exact = not width
        probes = _normal_probe(jax.random.key(seed), (length, dim * cap, width), dtype) if width else None
        cores, heads, overlap = _fit_packed(chains, boundary, probes, cap, exact, from_gram)
    else:
        keys = (None,) * len(chains) if exact else tuple(jax.random.key(seed + 37 * i) for i in range(len(chains)))
        cores, heads, overlap = _fit_chain(chains, boundary, keys, cap, exact, from_gram)
    if not adjoint_guide:
        cores = _map_chain(cores, metric, 1, False, packed)
    return cores, heads, overlap
