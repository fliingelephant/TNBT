"""1D bath-arm TN operations (uncoupled Gaussian gates & coupled bosonic MPO TDVP2).

Shared across 1-exciton, multi-exciton, and 2^N many-body combs. Every truncation
delegates directly to `bt.cut(..., exact=..., weight=...)` and every coupled-arm
exponential delegates to `evolve.tdvp.arnoldi_expm`.
"""
from functools import partial
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.linalg import expm as jax_expm

from tnbt import bt
from tnbt.evolve import tdvp

jax.config.update('jax_enable_x64', True)


def _align_root_covector(centers, arm0, t_root, transfer=None):
    """Pure unitary Householder rotation mapping `t_root` onto `||t_root|| * e_0`, preserving `G = I`."""
    is_cplx = jnp.iscomplexobj(t_root)
    t_vec = t_root.conj() if is_cplx else t_root
    tmax = jnp.max(jnp.abs(t_vec))
    has_t = tmax > 0.0
    t_sc = jnp.where(has_t, t_vec / jnp.where(has_t, tmax, 1.0), 0.0)
    t_sc_n = jnp.linalg.norm(t_sc)
    alpha = jnp.where(has_t, tmax * t_sc_n, 0.0)
    that = jnp.where(has_t, t_sc / jnp.where(has_t, t_sc_n, 1.0), 0.0)
    e0 = jnp.zeros_like(t_vec).at[0].set(1.0)
    if is_cplx:
        abs_t0 = jnp.abs(that[0])
        ph = jnp.where(abs_t0 > 0.0, that[0] / jnp.where(abs_t0 > 0.0, abs_t0, 1.0), 1.0)
    else:
        ph = jnp.where(that[0] >= 0.0, 1.0, -1.0)
    u = that + ph * e0
    u_n2 = jnp.vdot(u, u).real
    eye = jnp.eye(t_vec.shape[0], dtype=t_vec.dtype)
    hh = -ph.conj() * (eye - jnp.where(u_n2 > 0.0, 2.0 / jnp.where(u_n2 > 0.0, u_n2, 1.0), 0.0)
                       * jnp.outer(u, u.conj()))
    hh = jnp.where(has_t, hh, eye)
    h_arm = hh.conj() if is_cplx else hh
    arm0_out = bt.contract('ab,bdr->adr', h_arm, arm0)
    centers_out = tuple(bt.contract('ra,ba->rb', c, h_arm.conj()) for c in centers)
    if transfer is not None:
        transfer = bt.contract('la,ba->lb', transfer, h_arm.conj())
    log_tau = jnp.where(has_t, jnp.log(jnp.where(has_t, alpha, 1.0)), -jnp.inf).astype(jnp.float64)
    return centers_out, arm0_out, transfer, log_tau


# ---------------------------------------------------------------------------
# 1. Arm initialization & exact contraction
# ---------------------------------------------------------------------------

def initial_arms(dimensions, n_sites, *, init_vec=None, bond=1, stacked=False):
    """Build initial 1D bath arms for `n_sites` (`init_vec`: `None`, `(d,)`, or `(M, d)`).

    - `stacked=False` (default): list of tuples of real float64 cores `(r_m, d_m, r_{m+1})`
      with static right-to-left padded bond dims `r_m = min(bond, d_m * r_{m+1})`.
    - `stacked=True`: list of complex128 stacked arrays `(M_s, 1, d, 1)` for uniform-dim
      multi-exciton `lax.scan` / `vmap` arms.
    """
    if stacked:
        if init_vec is None:
            return [
                (jnp.zeros((len(dims), 1, dims[0], 1), dtype=jnp.complex128).at[:, 0, 0, 0].set(1.0)
                 if dims else jnp.zeros((0, 1, 1, 1), dtype=jnp.complex128))
                for dims in dimensions
            ]
        v = jnp.asarray(init_vec, dtype=jnp.complex128)
        return [
            (jnp.broadcast_to(v[:, None, :, None] if v.ndim == 2 else v[None, None, :, None],
                              (len(dims), 1, dims[0], 1)).copy()
             if dims else jnp.zeros((0, 1, 1, 1), dtype=jnp.complex128))
            for dims in dimensions
        ]

    iv = None if init_vec is None else jnp.asarray(init_vec, dtype=jnp.float64)

    def _build_arm(site_dims):
        m = len(site_dims)
        r = [1] * (m + 1)
        if bond > 1:
            for i in range(m - 1, -1, -1):
                r[i] = min(bond, site_dims[i] * r[i + 1])
        cores = []
        for i, d in enumerate(site_dims):
            core = jnp.zeros((r[i], d, r[i + 1]), dtype=jnp.float64)
            if iv is None:
                core = core.at[0, 0, 0].set(1.0)
            else:
                core = core.at[0, :, 0].set(iv[i] if iv.ndim == 2 else iv)
            cores.append(core)
        return tuple(cores)

    if dimensions and isinstance(dimensions[0], int):
        arm = _build_arm(dimensions)
        return [arm for _ in range(n_sites)]
    return [_build_arm(site_dims) for site_dims in dimensions]


def contract_arm(arm, rows=()):
    """Contract a 1D arm with `e_0` (`rows=()` / `None`), 1D `(d,)`, 2D `(M, d)`, or per-mode sequence."""
    if len(arm) == 0:
        return jnp.ones((1,), dtype=jnp.float64)
    if rows is None or (not hasattr(rows, 'ndim') and len(rows) == 0):
        vacuum, row_arr, row_seq = True, None, ()
        value = jnp.ones((1,), dtype=arm[0].dtype)
    elif hasattr(rows, 'ndim'):
        vacuum = False
        r_j = jnp.asarray(rows)
        row_arr = jnp.broadcast_to(r_j, (len(arm), r_j.shape[-1]))
        row_seq = None
        value = jnp.ones((1,), dtype=jnp.result_type(arm[0], row_arr))
    else:
        vacuum, row_arr, row_seq = False, None, rows
        value = jnp.ones((1,), dtype=jnp.result_type(arm[0], *rows))

    def step(value, data):
        if vacuum:
            return bt.contract('r,lr->l', value, data[:, 0, :]), None
        tensor, row = data
        return bt.contract('ad,d->a', bt.contract('adr,r->ad', tensor, value), row), None

    index = len(arm) - 1
    while index >= 0:
        start = index
        if arm[index].shape[0] == arm[index].shape[-1]:
            while start > 0 and arm[start - 1].shape == arm[index].shape:
                start -= 1
        if start == index:
            if vacuum:
                data = arm[index]
            else:
                data = (arm[index], row_arr[index] if row_arr is not None else row_seq[index])
            value, _ = step(value, data)
        else:
            tensors = jnp.stack(arm[start:index + 1])
            if vacuum:
                data = tensors
            else:
                rows_sl = row_arr[start:index + 1] if row_arr is not None else jnp.stack(row_seq[start:index + 1])
                data = (tensors, rows_sl)
            value, _ = lax.scan(step, value, data, reverse=True)
        index = start - 1
    return value


def _unit_id_rows(iv):
    if iv is None:
        return None
    if isinstance(iv, (tuple, list)):
        out = []
        for r in iv:
            rc = r.conj()
            nrm = jnp.linalg.norm(rc)
            out.append(jnp.where(nrm > 0.0, rc / jnp.where(nrm > 0.0, nrm, 1.0), rc))
        return tuple(out)
    rc = iv.conj()
    if rc.ndim == 2:
        nrm = jnp.linalg.norm(rc, axis=-1, keepdims=True)
        return jnp.where(nrm > 0.0, rc / jnp.where(nrm > 0.0, nrm, 1.0), rc)
    nrm = jnp.linalg.norm(rc)
    return jnp.where(nrm > 0.0, rc / jnp.where(nrm > 0.0, nrm, 1.0), rc)


def _project_arm_with_residual(arm, rows=None):
    """Contract isometric 1D arm against unit product `rows` and return `(v, err2)` without `1 - ||v||^2` cancellation."""
    if rows is None or (not hasattr(rows, 'ndim') and len(rows) == 0):
        vacuum, row_arr, row_seq = True, None, ()
        dt = arm[0].dtype
    elif hasattr(rows, 'ndim'):
        vacuum = False
        r_j = jnp.asarray(rows)
        row_arr = jnp.broadcast_to(r_j, (len(arm), r_j.shape[-1]))
        row_seq = None
        dt = jnp.result_type(arm[0], row_arr)
    else:
        vacuum, row_arr, row_seq = False, None, rows
        dt = jnp.result_type(arm[0], *rows)

    value = jnp.ones((1,), dtype=dt)
    err2 = jnp.asarray(0.0, dtype=jnp.float64)
    for m in range(len(arm) - 1, -1, -1):
        tensor = arm[m]
        if vacuum:
            w = jnp.zeros((tensor.shape[1], value.shape[0]), dtype=dt).at[0, :].set(value)
        else:
            row = row_arr[m] if row_arr is not None else row_seq[m]
            w = jnp.outer(row, value)
        value = bt.contract('adr,dr->a', tensor, w)
        resid = w - bt.contract('adr,a->dr', tensor.conj(), value)
        err2 = err2 + jnp.vdot(resid, resid).real
    return value, err2


def arm_identity_coords(arms, b_arms, id_vecs=None, *, dtype=jnp.float64, tol=None):
    """Return `(v_ids, alphas)` for physical bath identity `I_B^{\\otimes N}` iff representable within `tol`."""
    if arms is None:
        v_ids = [jnp.zeros((b,), dtype=dtype).at[0].set(1.0) for b in b_arms]
        return v_ids, v_ids
    tol_eff = 1e4 * float(jnp.finfo(dtype).eps) if tol is None else float(tol)
    v_ids, alphas = [], []
    total_err2 = 0.0
    for s, (b_arm, a) in enumerate(zip(b_arms, arms)):
        if a is None or len(a) == 0:
            e0 = jnp.zeros((b_arm,), dtype=dtype).at[0].set(1.0)
            v_ids.append(e0)
            alphas.append(e0)
            continue
        rows = None if id_vecs is None else _unit_id_rows(id_vecs[s])
        v, s_err2 = _project_arm_with_residual(a, rows)
        s2 = min(max(float(s_err2), 0.0), 1.0)
        total_err2 = total_err2 + s2 - total_err2 * s2
        if math.sqrt(max(total_err2, 0.0)) > tol_eff:
            return None
        alpha = v.conj()
        if v.shape[0] < b_arm:
            pad_k = b_arm - v.shape[0]
            v = jnp.pad(v, (0, pad_k))
            alpha = jnp.pad(alpha, (0, pad_k))
        v_ids.append(v)
        alphas.append(alpha)
    return v_ids, alphas


def bundle_overlap(bundle, arm, *, a_dim=None, dtype=jnp.float64):
    """Unit-normalized root overlap `<B, arm>` between an arm bundle and a 1D bath arm."""
    if isinstance(arm, jnp.ndarray):
        m_cnt, b_arm = arm.shape[0], arm.shape[1]
        if bundle is None or m_cnt == 0:
            return jnp.zeros((1, b_arm), dtype=arm.dtype).at[0, 0].set(1.0)
        tr0 = jnp.zeros((bundle.shape[3], b_arm), dtype=arm.dtype).at[0, 0].set(1.0)

        def _step(tr, data):
            bt_m, a_m = data
            reading = jnp.einsum('lpk,kr->lpr', bt_m, tr)
            nxt = jnp.einsum('lpr,spr->ls', reading, a_m.conj())
            sc = jnp.linalg.norm(nxt)
            return jnp.where(sc > 0.0, nxt / jnp.where(sc > 0.0, sc, 1.0), nxt), None

        tr, _ = lax.scan(_step, tr0, (bundle, arm), reverse=True)
        return tr

    m_cnt = 0 if arm is None else len(arm)
    b_arm = arm[0].shape[0] if m_cnt > 0 else (1 if a_dim is None else int(a_dim))
    dt = arm[0].dtype if m_cnt > 0 else dtype
    if bundle is None or m_cnt == 0:
        return jnp.zeros((1, b_arm), dtype=dt).at[0, 0].set(1.0)
    tr = jnp.zeros((bundle[-1].shape[-1], arm[-1].shape[-1]), dtype=dt).at[0, 0].set(1.0)
    for j in range(m_cnt - 1, -1, -1):
        reading = jnp.einsum('lpk,kr->lpr', bundle[j], tr)
        tr = jnp.einsum('lpr,spr->ls', reading, arm[j].conj())
        sc = jnp.linalg.norm(tr)
        tr = jnp.where(sc > 0.0, tr / jnp.where(sc > 0.0, sc, 1.0), tr)
    return tr


# ---------------------------------------------------------------------------
# 2. Uncoupled Gaussian 1D arms (real/Hermitian & stacked complex `vmap`)
# ---------------------------------------------------------------------------

def _split_exact_arg(exact):
    """Split unified `exact` (`None | 'e0' | covector`) into `(static_mode, traced_vec)`."""
    if exact is None:
        return 'none', None
    if isinstance(exact, str):
        if exact != 'e0':
            raise ValueError(f"exact string must be 'e0', got {exact!r}.")
        return 'e0', None
    return 'vec', exact


def _prep_arm_metric(metric, m_cnt):
    """Broadcast & initial-state-normalize `(S, S^-1)` to `(M, d, d)` so `||S_m v_{0,m}|| == 1`."""
    if metric is None or metric.to_ortho is None:
        return None, None
    s_mat, s_inv = metric.to_ortho, metric.from_ortho
    if s_mat.ndim == 2:
        s_mat = jnp.broadcast_to(s_mat, (m_cnt,) + s_mat.shape)
        s_inv = jnp.broadcast_to(s_inv, (m_cnt,) + s_inv.shape)
    if metric.init_vec is None:
        ref = s_mat[:, :, 0]
    else:
        iv = jnp.broadcast_to(jnp.asarray(metric.init_vec, dtype=s_mat.dtype), (m_cnt, s_mat.shape[-1]))
        ref = jnp.einsum('mqp,mp->mq', s_mat, iv)
    ref_n = jnp.linalg.norm(ref, axis=-1, keepdims=True)[..., None]
    safe_n = jnp.where(ref_n > 0.0, ref_n, 1.0)
    return s_mat / safe_n, s_inv * safe_n


@partial(jax.jit, static_argnames=('charges', 'cap', 'exact_mode'))
def _advance_gaussian_arm_jit(centers, arm, gates, charges, cap, bundle, heads,
                              exact_mode, trace_vec, s_arr, si_arr):
    """Apply conditional Gaussian mode gates along one real-core arm in physical-HS gauge (`G = I + log_tau`)."""
    has_metric = s_arr is not None
    branches = []

    def forward(current, data):
        tensor, gate, s_j = data
        following, blocks = [], []
        for center, charge in zip(current, charges):
            selected = gate[charge]
            complex_branch = center.dtype == jnp.complex128
            if not complex_branch:
                selected = selected.real
            if has_metric:
                selected = bt.contract('qp,pd->qd', s_j, selected)
            rows, left = center.shape
            physical, output = tensor.shape[1], selected.shape[0]
            mixed, same = (4, 8) if complex_branch else (2, 2)
            center_first = mixed * rows * left * physical + same * rows * physical * output
            gate_first = mixed * left * physical * output + same * rows * left * output
            if center_first <= gate_first:
                theta = bt.contract('al,ldr->adr', center, tensor)
                theta = bt.contract('adr,pd->apr', theta, selected)
            else:
                theta = bt.contract('ldr,pd->lpr', tensor, selected)
                theta = bt.contract('al,lpr->apr', center, theta)
            q, r = bt.qr(theta.reshape(-1, tensor.shape[-1]))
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
            centers, block = forward(centers, (tensor, gates[index], s_arr[index] if has_metric else None))
            branches.append(block)
        else:
            centers, packed = lax.scan(
                forward, centers,
                (jnp.stack(arm[index:stop]), jnp.stack(gates[index:stop]),
                 s_arr[index:stop] if has_metric else None),
            )
            branches.extend(tuple(packed[c][j] for c in range(len(charges)))
                            for j in range(stop - index))
        index = stop

    order = (tuple(i for i, c in enumerate(charges) if c != 1)
             + tuple(i for i, c in enumerate(charges) if c == 1))
    weighted = bundle is not None
    has_exact = exact_mode != 'none'
    orth_trace = exact_mode == 'vec'
    t_vecs = (
        jnp.broadcast_to(trace_vec, (len(arm), trace_vec.shape[-1]))
        if orth_trace else None
    )
    scale = jnp.sqrt(jnp.asarray(2.0, dtype=jnp.float64)) if 1 in charges else jnp.asarray(1.0)
    inverse = jnp.reciprocal(scale) if 1 in charges else scale

    def _pack_branches(th):
        pieces = []
        for idx in order:
            matrix = th[idx].reshape(th[idx].shape[0], -1)
            if charges[idx] == 1:
                pieces.extend((scale * matrix.real, scale * matrix.imag))
            else:
                pieces.append(matrix)
        return jnp.concatenate(pieces)

    def _unpack_branches(left, th):
        following = [None] * len(charges)
        offset = 0
        for idx in order:
            n_rows = th[idx].shape[0]
            value = left[offset:offset + n_rows]
            offset += n_rows
            if charges[idx] == 1:
                imag = left[offset:offset + n_rows]
                offset += n_rows
                value = lax.complex(value * inverse, imag * inverse)
            following[idx] = value
        return tuple(following)

    def backward(state, data):
        current, transfer, has_tr, log_tau = state
        block, b_tensor, head, t_vec, si_j = data
        theta_g = tuple(bt.contract('adr,rb->adb', branch, center)
                        for branch, center in zip(block, current))
        physical, new_right = theta_g[0].shape[1:]
        columns = physical * new_right
        rows = sum((2 if c == 1 else 1) * v.shape[0] for c, v in zip(charges, theta_g))
        reading = jnp.einsum('lpk,kr->lpr', b_tensor, transfer) if weighted else None
        if weighted:
            w_c = head @ reading.reshape(reading.shape[0], columns)
            weight_g = (
                jnp.einsum('kpb,pq->kqb', w_c.reshape(-1, physical, new_right), si_j.conj()).reshape(-1, columns)
                if has_metric else w_c
            )
        else:
            weight_g = None

        if not has_exact:
            if columns <= min(cap, rows):
                ten_g = jnp.eye(columns, dtype=jnp.float64).reshape(columns, physical, new_right)
                next_centers = tuple(v.reshape(v.shape[0], columns) for v in theta_g)
            else:
                left, right_g = bt.cut(_pack_branches(theta_g), cap, exact=None, weight=weight_g)
                next_centers = _unpack_branches(left, theta_g)
                ten_g = right_g.reshape(right_g.shape[0], physical, new_right)
            next_has_tr = has_tr
        else:
            if orth_trace:
                t_loc_g = bt.contract('pq,p->q', si_j, t_vec) if has_metric else t_vec
            else:
                t_loc_g = si_j[0, :] if has_metric else jnp.zeros((physical,), dtype=jnp.float64).at[0].set(1.0)
            t_g = jnp.zeros((physical, new_right), dtype=jnp.float64).at[:, 0].set(
                jnp.where(has_tr, t_loc_g, 0.0),
            ).reshape(-1)
            left, right_g, tau = bt.cut_anchored(_pack_branches(theta_g), t_g, cap, weight=weight_g)
            next_centers = _unpack_branches(left, theta_g)
            ten_g = right_g.reshape(right_g.shape[0], physical, new_right)
            next_has_tr = has_tr & (tau > 0.0)
            log_tau = jnp.where(next_has_tr, log_tau + jnp.log(jnp.where(tau > 0.0, tau, 1.0)), -jnp.inf)

        tensor = bt.contract('pq,lqb->lpb', si_j, ten_g) if has_metric else ten_g
        if weighted:
            next_tr = jnp.einsum('lpr,spr->ls', reading, tensor)
            tr_n = jnp.linalg.norm(next_tr)
            next_tr = jnp.where(tr_n > 0.0, next_tr / jnp.where(tr_n > 0.0, tr_n, 1.0), next_tr)
        else:
            next_tr = None
        return (next_centers, next_tr, next_has_tr, log_tau), tensor

    updated = [None] * len(arm)
    state = (
        centers,
        jnp.ones((bundle[-1].shape[-1], centers[0].shape[-1]), dtype=jnp.float64) if weighted else None,
        jnp.asarray(True) if has_exact else None,
        jnp.asarray(0.0, dtype=jnp.float64),
    )
    index = len(arm) - 1
    while index >= 0:
        cur_centers = state[0]
        block = branches[index]
        physical, new_right = block[0].shape[1], cur_centers[0].shape[-1]
        rows = sum((2 if c == 1 else 1) * b.shape[0] for c, b in zip(charges, block))
        rank = min(cap, rows, physical * new_right)
        stationary = all(center.shape == (branch.shape[0], rank)
                         for center, branch in zip(cur_centers, block))
        start = index
        if stationary:
            while (start > 0
                   and (not weighted or (bundle[start - 1].shape == bundle[index].shape
                                         and heads[start - 1].shape == heads[index].shape))
                   and all(p.shape == c.shape for p, c in zip(branches[start - 1], block))):
                start -= 1
        if start == index:
            step_data = (
                block,
                bundle[index] if weighted else None,
                heads[index] if weighted else None,
                t_vecs[index] if orth_trace else None,
                si_arr[index] if has_metric else None,
            )
            state, updated[index] = backward(state, step_data)
        else:
            packed_branches = tuple(jnp.stack([branches[j][c] for j in range(start, index + 1)])
                                    for c in range(len(charges)))
            step_data = (
                packed_branches,
                jnp.stack(bundle[start:index + 1]) if weighted else None,
                jnp.stack(heads[start:index + 1]) if weighted else None,
                t_vecs[start:index + 1] if orth_trace else None,
                si_arr[start:index + 1] if has_metric else None,
            )
            state, tensors = lax.scan(backward, state, step_data, reverse=True)
            for j in range(start, index + 1):
                updated[j] = tensors[j - start]
        index = start - 1
    out_centers, transfer, _, log_tau = state
    return out_centers, tuple(updated), transfer, log_tau


def advance_gaussian_arm(centers, arm, gates, charges, cap=16, *,
                         bundle=None, heads=None, exact='e0', metric=None):
    """Apply conditional Gaussian mode gates along one real-core arm via `bt.cut` / `bt.cut_anchored`."""
    mode, vec = _split_exact_arg(exact)
    s_arr, si_arr = _prep_arm_metric(metric, len(arm))
    return _advance_gaussian_arm_jit(
        centers, arm, gates, charges, cap, bundle, heads, mode, vec, s_arr, si_arr,
    )


@partial(jax.jit, static_argnames=('charges', 'cap', 'exact_mode'))
def _advance_gaussian_arm_complex_jit(centers, arm, gates, charges, cap,
                                      bundle, heads, exact_mode, trace_vec,
                                      s_arr, si_arr):
    """Apply conditional mode gates along one static `(M, b, d, b)` complex arm in physical-HS gauge."""
    m_cnt, b_in, phys, _ = arm.shape
    b_out = cap
    has_metric = s_arr is not None

    def forward(current, data):
        tensor, gate, s_j = data
        following, blocks = [], []
        for center, ch in zip(current, charges):
            sel = bt.contract('qp,pd->qd', s_j, gate[ch]) if has_metric else gate[ch]
            rows = center.shape[0]
            out_d = sel.shape[0]
            if rows * b_in * phys + rows * phys * out_d <= b_in * phys * out_d + rows * b_in * out_d:
                theta = jnp.einsum('al,ldr->adr', center, tensor)
                theta = jnp.einsum('adr,pd->apr', theta, sel)
            else:
                theta = jnp.einsum('ldr,pd->lpr', tensor, sel)
                theta = jnp.einsum('al,lpr->apr', center, theta)
            q, r = bt.qr(theta.reshape(-1, b_in))
            k = q.shape[-1]
            if k < b_in:
                q = jnp.pad(q, ((0, 0), (0, b_in - k)))
                r = jnp.pad(r, ((0, b_in - k), (0, 0)))
            following.append(r)
            blocks.append(q.reshape(rows, out_d, b_in))
        return tuple(following), tuple(blocks)

    c_mid, branch0 = forward(centers, (arm[0], gates[0], s_arr[0] if has_metric else None))
    if m_cnt > 1:
        c_end, branches_rest = lax.scan(
            forward, c_mid, (arm[1:], gates[1:], s_arr[1:] if has_metric else None),
        )
    else:
        c_end, branches_rest = c_mid, None

    bwd_init = tuple(jnp.pad(c[:, :1], ((0, 0), (0, b_out - 1))) for c in c_end)
    weighted = bundle is not None
    has_exact = exact_mode != 'none'
    use_trace = exact_mode == 'vec'
    t_vecs_c = (
        jnp.broadcast_to(trace_vec.astype(jnp.complex128), (m_cnt, phys))
        if use_trace else None
    )

    def backward(state, data):
        current, transfer, has_tr, log_tau = state
        block, b_tensor, head, t_vec, si_j = data
        theta_g = tuple(jnp.einsum('adr,rb->adb', br, c) for br, c in zip(block, current))
        out_d = theta_g[0].shape[1]
        cols = out_d * b_out
        reading = jnp.einsum('lpk,kr->lpr', b_tensor, transfer) if weighted else None
        if weighted:
            w_c = head @ reading.reshape(reading.shape[0], cols)
            weight_g = (
                jnp.einsum('kpb,pq->kqb', w_c.reshape(-1, out_d, b_out), si_j.conj()).reshape(-1, cols)
                if has_metric else w_c
            )
        else:
            weight_g = None
        mat_g = jnp.concatenate([v.reshape(v.shape[0], cols) for v in theta_g], axis=0)

        if not has_exact:
            left, right_g = bt.cut(mat_g, b_out, exact=None, weight=weight_g, pad=True)
            next_has_tr = has_tr
        else:
            if use_trace:
                t_loc_g = bt.contract('pq,p->q', si_j.astype(jnp.complex128), t_vec) if has_metric else t_vec
            else:
                t_loc_g = (si_j[0, :].astype(jnp.complex128) if has_metric
                           else jnp.zeros((out_d,), dtype=jnp.complex128).at[0].set(1.0))
            t_g = jnp.zeros((out_d, b_out), dtype=jnp.complex128).at[:, 0].set(
                jnp.where(has_tr, t_loc_g, 0.0),
            ).reshape(-1)
            left, right_g, tau = bt.cut_anchored(mat_g, t_g, b_out, weight=weight_g, pad=True)
            next_has_tr = has_tr & (tau > 0.0)
            log_tau = jnp.where(next_has_tr, log_tau + jnp.log(jnp.where(tau > 0.0, tau, 1.0)), -jnp.inf)

        ten_g = right_g.reshape(b_out, out_d, b_out)
        tensor = bt.contract('pq,lqb->lpb', si_j, ten_g) if has_metric else ten_g
        if weighted:
            next_tr = jnp.einsum('lpr,spr->ls', reading, tensor.conj())
            tr_n = jnp.linalg.norm(next_tr)
            next_tr = jnp.where(tr_n > 0.0, next_tr / jnp.where(tr_n > 0.0, tr_n, 1.0), next_tr)
        else:
            next_tr = None
        following, off = [], 0
        for v in theta_g:
            nr = v.shape[0]
            following.append(left[off:off + nr])
            off += nr
        return (tuple(following), next_tr, next_has_tr, log_tau), tensor

    state = (
        bwd_init,
        jnp.zeros((bundle.shape[1], b_out), dtype=jnp.complex128).at[0, 0].set(1.0) if weighted else None,
        jnp.asarray(True) if has_exact else None,
        jnp.asarray(0.0, dtype=jnp.float64),
    )
    if m_cnt > 1:
        scan_data = (
            branches_rest,
            bundle[1:] if weighted else None,
            heads[1:] if weighted else None,
            t_vecs_c[1:] if use_trace else None,
            si_arr[1:] if has_metric else None,
        )
        state, rest_tensors = lax.scan(backward, state, scan_data, reverse=True)
    else:
        rest_tensors = None
    d0 = (
        branch0,
        bundle[0] if weighted else None,
        heads[0] if weighted else None,
        t_vecs_c[0] if use_trace else None,
        si_arr[0] if has_metric else None,
    )
    state_end, tensor0 = backward(state, d0)
    out_centers, transfer, _, log_tau = state_end
    updated = jnp.concatenate((tensor0[None], rest_tensors), axis=0) if m_cnt > 1 else tensor0[None]
    return out_centers, updated, transfer, log_tau


def advance_gaussian_arm_complex(centers, arm, gates, charges, cap=16, *,
                                 bundle=None, heads=None, exact='e0', metric=None):
    """Apply conditional mode gates along one static `(M, b, d, b)` complex arm via `lax.scan`."""
    mode, vec = _split_exact_arg(exact)
    s_arr, si_arr = _prep_arm_metric(metric, arm.shape[0])
    return _advance_gaussian_arm_complex_jit(
        centers, arm, gates, charges, cap, bundle, heads, mode, vec, s_arr, si_arr,
    )


# ---------------------------------------------------------------------------
# 3. Coupled bosonic bath 1D arms (2-site Arnoldi TDVP + exact BT cuts)
# ---------------------------------------------------------------------------

@jax.jit
def _env_left_step(el, core_l, w_site):
    t1 = bt.contract('awb,bpc->awpc', el, core_l)
    t2 = bt.contract('awpc,wqpv->aqcv', t1, w_site)
    return bt.contract('aqd,aqcv->dvc', core_l.conj(), t2)


@jax.jit
def _env_right_step(er, core_r, w_site):
    t1 = bt.contract('apb,cwb->apcw', core_r, er)
    t2 = bt.contract('apcw,vqpw->avqc', t1, w_site)
    return bt.contract('dqc,avqc->dva', core_r.conj(), t2)


@partial(jax.jit, static_argnames=('krylov_dim',))
def _evolve_two_site(theta, el, w_l, w_r, er, dt, krylov_dim=10):
    def matvec(x):
        t1 = bt.contract('awb,bpqr->awpqr', el, x)
        t2 = bt.contract('awpqr,wupv->auvqr', t1, w_l)
        t3 = bt.contract('auvqr,vyqz->auyrz', t2, w_r)
        return bt.contract('auyrz,dzr->auyd', t3, er)

    return tdvp.arnoldi_expm(matvec, theta, dt, krylov_dim=krylov_dim)


@partial(jax.jit, static_argnames=('krylov_dim',))
def _evolve_one_site(core, el, w_site, er, dt, krylov_dim=10):
    def matvec(x):
        t1 = bt.contract('awb,bpr->awpr', el, x)
        t2 = bt.contract('awpr,wupv->auvr', t1, w_site)
        return bt.contract('auvr,dvr->aud', t2, er)

    return tdvp.arnoldi_expm(matvec, core, dt, krylov_dim=krylov_dim)


@partial(jax.jit, static_argnames=('cap',))
def _split_lr(theta, trace_vec_l, t_left, trace_vec_r, t_right, cap,
              b_tensor=None, head=None, transfer=None):
    al, p1, p2, ar = theta.shape
    mat = theta.reshape(al * p1, p2 * ar)
    t_row = None if t_left is None else jnp.outer(t_left, trace_vec_l.astype(theta.dtype)).reshape(-1)
    if (t_left is None and min(mat.shape[0], mat.shape[1]) <= cap) or (
        mat.shape[0] <= cap and mat.shape[0] <= mat.shape[1]
    ):
        u_l, sv_r = bt.qr(mat)
        next_t_l = None if t_row is None else (u_l.T @ t_row)
        return u_l.reshape(al, p1, u_l.shape[1]), sv_r.reshape(sv_r.shape[0], p2, ar), next_t_l

    t_col = (None if (trace_vec_r is None or t_right is None)
             else jnp.outer(trace_vec_r.astype(theta.dtype), t_right).reshape(-1))
    if b_tensor is not None:
        reading = jnp.einsum('lpk,kr->lpr', b_tensor.astype(theta.dtype), transfer)
        weight = head.astype(theta.dtype) @ reading.reshape(reading.shape[0], p2 * ar)
    else:
        weight = None
    if t_left is None:
        if t_col is None and weight is None:
            us_t, vh_t = bt.cut(mat.T.conj(), cap, exact=None)
            u_l, sv_r = vh_t.T.conj(), us_t.T.conj()
        else:
            left, right = bt.cut(mat, cap, exact=t_col, weight=weight)
            q_l, r_l = bt.qr(left)
            u_l, sv_r = q_l, r_l @ right
        return u_l.reshape(al, p1, u_l.shape[1]), sv_r.reshape(sv_r.shape[0], p2, ar), None

    t_vec = t_row.conj()
    tmax = jnp.max(jnp.abs(t_vec))
    has_tr = tmax > 0.0
    t_sc = jnp.where(has_tr, t_vec / jnp.where(has_tr, tmax, 1.0), 0.0)
    t_n = jnp.linalg.norm(t_sc)
    t_hat = jnp.where(has_tr, t_sc / jnp.where(has_tr, t_n, 1.0), jnp.zeros_like(t_vec).at[0].set(1.0))

    def _with_left(_):
        row0 = t_hat.conj() @ mat
        if cap == 1 or mat.shape[0] == 1:
            return t_hat[:, None], row0[None, :]
        mat_perp = mat - jnp.outer(t_hat, row0)
        if t_col is None or min(mat.shape[0], mat.shape[1]) <= cap - 1:
            l_p, r_p = bt.cut(mat_perp, cap - 1, exact=None, weight=weight)
        else:
            # Joint two-sided trace preservation: spend a 2nd slot only if mat_perp @ t_col != 0.
            tc_max = jnp.max(jnp.abs(t_col))
            has_tc = tc_max > 0.0
            tc_sc = jnp.where(has_tc, t_col / jnp.where(has_tc, tc_max, 1.0), 0.0)
            tc_n = jnp.linalg.norm(tc_sc)
            tc_hat = jnp.where(has_tc, tc_sc / jnp.where(has_tc, tc_n, 1.0), jnp.zeros_like(t_col))
            a_vec = mat_perp @ tc_hat
            a_vec = a_vec - t_hat * jnp.vdot(t_hat, a_vec)
            a_max = jnp.max(jnp.abs(a_vec))
            a_nz = a_max > 0.0
            a_sc = jnp.where(a_nz, a_vec / jnp.where(a_nz, a_max, 1.0), 0.0)
            a_sc_n = jnp.linalg.norm(a_sc)
            a_n = jnp.where(a_nz, a_max * a_sc_n, 0.0)
            b_vec = jnp.abs(mat_perp) @ jnp.abs(tc_hat)
            b_max = jnp.max(b_vec)
            b_nz = b_max > 0.0
            b_n = jnp.where(b_nz, b_max * jnp.linalg.norm(jnp.where(b_nz, b_vec / jnp.where(b_nz, b_max, 1.0), 0.0)), 0.0)
            tol_a = max(mat.shape[1], 1) * 16.0 * float(jnp.finfo(mat.dtype).eps)
            has_a = has_tc & a_nz & (a_n > tol_a * b_n)

            def _with_a(_):
                a_hat = jnp.where(has_a, a_sc / jnp.where(has_a, a_sc_n, 1.0), 0.0)
                row1 = a_hat.conj() @ mat_perp
                if cap == 2:
                    return a_hat[:, None], row1[None, :]
                mat_pp = mat_perp - jnp.outer(a_hat, row1)
                l_sub, r_sub = bt.cut(mat_pp, cap - 2, exact=None, weight=weight)
                return jnp.concatenate((a_hat[:, None], l_sub), axis=1), jnp.concatenate((row1[None, :], r_sub), axis=0)

            def _no_a(_):
                return bt.cut(mat_perp, cap - 1, exact=None, weight=weight)

            l_p, r_p = lax.cond(has_a, _with_a, _no_a, None)
        q_all, r_all = bt.qr(jnp.concatenate((t_hat[:, None], l_p), axis=1))
        return q_all, jnp.outer(r_all[:, 0], row0) + r_all[:, 1:] @ r_p

    def _without_left(_):
        left, right = bt.cut(mat, cap, exact=t_col, weight=weight)
        q_l, r_l = bt.qr(left)
        return q_l, r_l @ right

    if cap == 1 or (mat.shape[1] >= cap and mat.shape[0] > cap):
        u_l, sv_r = lax.cond(has_tr, _with_left, _without_left, None)
    else:
        u_l, sv_r = _with_left(None)
    next_t_l = u_l.T @ t_row
    return u_l.reshape(al, p1, u_l.shape[1]), sv_r.reshape(sv_r.shape[0], p2, ar), next_t_l


@partial(jax.jit, static_argnames=('cap',))
def _split_rl(theta, trace_vec, t_right, cap, b_tensor=None, head=None, transfer=None):
    al, p1, p2, ar = theta.shape
    t_col = None if trace_vec is None else jnp.outer(trace_vec.astype(theta.dtype), t_right).reshape(-1)
    if b_tensor is not None:
        reading = jnp.einsum('lpk,kr->lpr', b_tensor.astype(theta.dtype), transfer)
        weight = head.astype(theta.dtype) @ reading.reshape(reading.shape[0], p2 * ar)
    else:
        reading, weight = None, None
    us, vh = bt.cut(theta.reshape(al * p1, p2 * ar), cap, exact=t_col, weight=weight)
    core_r = vh.reshape(vh.shape[0], p2, ar)
    next_tr = jnp.einsum('lpr,spr->ls', reading, core_r.conj()) if b_tensor is not None else None
    next_t = None if t_col is None else vh @ t_col
    return us.reshape(al, p1, us.shape[1]), core_r, next_t, next_tr


@jax.jit
def _left_qr_step(core_j, core_next):
    a_l, p, a_r = core_j.shape
    q_mat, r_mat = bt.qr(core_j.reshape(a_l * p, a_r))
    return q_mat.reshape(a_l, p, q_mat.shape[1]), bt.contract('ab,bpc->apc', r_mat, core_next)


@partial(jax.jit, static_argnames=('charges', 'cap'))
def _compress_coupled_site(br_j_tuple, cur_centers, trace_vec, t_right, charges, cap,
                           b_tensor=None, head=None, transfer=None):
    weighted = b_tensor is not None
    hermitian_half = (1 in charges) and (2 not in charges)
    sqrt2 = jnp.sqrt(jnp.asarray(2.0, dtype=jnp.float64))
    inv_sqrt2 = jnp.reciprocal(sqrt2)

    theta = tuple(bt.contract('apb,br->apr', br, ce) for br, ce in zip(br_j_tuple, cur_centers))
    is_cplx = tuple(jnp.iscomplexobj(v) for v in theta)
    phys, new_r = theta[0].shape[1:]
    cols = phys * new_r
    rows = sum((2 if cpx else 1) * v.shape[0] for cpx, v in zip(is_cplx, theta))
    t_col = None if trace_vec is None else jnp.outer(trace_vec, t_right).reshape(-1)
    reading = jnp.einsum('lpk,kr->lpr', b_tensor, transfer) if weighted else None

    if cols <= min(cap, rows):
        tensor = jnp.eye(cols, dtype=jnp.float64).reshape(cols, phys, new_r)
        next_centers = tuple(v.reshape(v.shape[0], cols) for v in theta)
        next_t = t_col
    else:
        pieces = []
        for idx, v in enumerate(theta):
            mat = v.reshape(v.shape[0], -1)
            if is_cplx[idx]:
                sc = sqrt2 if (hermitian_half and charges[idx] == 1) else 1.0
                pieces.extend((sc * mat.real, sc * mat.imag))
            else:
                pieces.append(mat)
        weight = head @ reading.reshape(reading.shape[0], cols) if weighted else None
        left, right = bt.cut(jnp.concatenate(pieces, axis=0), cap, exact=t_col, weight=weight)
        following = [None] * len(charges)
        offset = 0
        for idx, v in enumerate(theta):
            nr = v.shape[0]
            val = left[offset:offset + nr]
            offset += nr
            if is_cplx[idx]:
                im = left[offset:offset + nr]
                offset += nr
                inv_sc = inv_sqrt2 if (hermitian_half and charges[idx] == 1) else 1.0
                val = lax.complex(val * inv_sc, im * inv_sc)
            following[idx] = val
        next_centers = tuple(following)
        tensor = right.reshape(right.shape[0], phys, new_r)
        next_t = None if t_col is None else right @ t_col
    next_transfer = jnp.einsum('lpr,spr->ls', reading, tensor) if weighted else None
    return next_centers, tensor, next_t, next_transfer


def _tdvp2_branch(psi, mpo, trace_vecs, dt, cap=16, krylov_dim=10,
                  bundle=None, heads=None, t_left_init=None,
                  t_rights=None, tr_rights=None):
    m = len(psi)
    dtype = psi[0].dtype
    has_trace = trace_vecs is not None
    weighted = bundle is not None

    if t_rights is None:
        t_rights = [None] * m
        if has_trace:
            t_rights[m - 1] = jnp.ones((1,), dtype=dtype)
            for j in range(m - 1, 0, -1):
                t_rights[j - 1] = jnp.einsum('apb,p,b->a', psi[j], trace_vecs[j].astype(dtype), t_rights[j])
    else:
        t_rights = [None if v is None else v.astype(dtype) for v in t_rights]
    if tr_rights is None:
        tr_rights = [None] * m
        if weighted:
            tr_rights[m - 1] = jnp.ones((bundle[-1].shape[-1], 1), dtype=dtype)
            for j in range(m - 1, 0, -1):
                reading = jnp.einsum('lpk,kr->lpr', bundle[j].astype(dtype), tr_rights[j])
                tr_rights[j - 1] = jnp.einsum('lpr,spr->ls', reading, psi[j].conj())
    else:
        tr_rights = [None if v is None else v.astype(dtype) for v in tr_rights]

    r_q = psi[0].shape[0]
    if not has_trace:
        t_left0 = None
    elif t_left_init is not None:
        t_left0 = t_left_init.astype(dtype)
    else:
        t_left0 = jnp.ones((1,), dtype=dtype) if r_q == 1 else None

    def _split_lr_hook(j, theta, t_left):
        return _split_lr(
            theta,
            trace_vecs[j] if has_trace else None,
            t_left,
            trace_vecs[j + 1] if has_trace else None,
            t_rights[j + 1] if has_trace else None,
            cap,
            b_tensor=(bundle[j + 1] if weighted else None),
            head=(heads[j + 1] if weighted else None),
            transfer=(tr_rights[j + 1] if weighted else None),
        )

    def _split_rl_hook(j, theta, state):
        t_right, transfer = state
        cl, cr, nxt_t, nxt_tr = _split_rl(
            theta,
            trace_vecs[j + 1] if has_trace else None,
            t_right,
            cap,
            b_tensor=(bundle[j + 1] if weighted else None),
            head=(heads[j + 1] if weighted else None),
            transfer=transfer,
        )
        return cl, cr, (nxt_t, nxt_tr)

    return tdvp.sweep_2site(
        psi, dt,
        init_left_env=jnp.eye(r_q, dtype=dtype)[:, None, :],
        init_right_env=jnp.ones((1, 1, 1), dtype=dtype),
        update_left_env_fn=lambda j, el, c: _env_left_step(el, c, mpo[j]),
        update_right_env_fn=lambda j, er, c: _env_right_step(er, c, mpo[j]),
        merge_two_site_fn=lambda a, b: bt.contract('apb,bqc->apqc', a, b),
        evolve_two_site_fn=lambda j, th, el, er, hdt: _evolve_two_site(th, el, mpo[j], mpo[j + 1], er, hdt, krylov_dim),
        evolve_one_site_fn=lambda j, c, el, er, hdt: _evolve_one_site(c, el, mpo[j], er, hdt, krylov_dim),
        split_lr_fn=_split_lr_hook,
        split_rl_fn=_split_rl_hook,
        init_lr_state=t_left0,
        init_rl_state=(
            jnp.ones((1,), dtype=dtype) if has_trace else None,
            jnp.ones((bundle[-1].shape[-1], 1), dtype=dtype) if weighted else None,
        ),
        single_site_fn=lambda c0, d: bt.contract('apb,qp->aqb', c0, jax_expm(d * mpo[0][0, :, :, 0])),
    )


def advance_coupled_arm(centers, arm, mpos, trace_vecs, charges, dt, cap=16,
                        tdvp_cap=16, krylov_dim=10, bundle=None, heads=None,
                        root_t_lefts=None):
    """Coupled-arm 2-site Arnoldi TDVP + BT compression (`trace_vecs=None` runs unconstrained SVD)."""
    m = len(arm)
    has_trace = trace_vecs is not None
    weighted = bundle is not None
    # All charge branches share the exact same suffix `arm[1:]`; compute right contractions once.
    shared_t_rights = [None] * m
    if has_trace:
        shared_t_rights[m - 1] = jnp.ones((1,), dtype=arm[-1].dtype)
        for j in range(m - 1, 0, -1):
            shared_t_rights[j - 1] = jnp.einsum('apb,p,b->a', arm[j], trace_vecs[j].astype(arm[j].dtype), shared_t_rights[j])
    shared_tr_rights = [None] * m
    if weighted:
        shared_tr_rights[m - 1] = jnp.ones((bundle[-1].shape[-1], 1), dtype=arm[-1].dtype)
        for j in range(m - 1, 0, -1):
            reading = jnp.einsum('lpk,kr->lpr', bundle[j].astype(arm[j].dtype), shared_tr_rights[j])
            shared_tr_rights[j - 1] = jnp.einsum('lpr,spr->ls', reading, arm[j].conj())

    branch_mps = []
    for idx, (center, q) in enumerate(zip(centers, charges)):
        c0 = bt.contract('ra,apb->rpb', center, arm[0])
        psi_q = [c0] + [a.astype(c0.dtype) for a in arm[1:]]
        tl_init = None if (not has_trace or root_t_lefts is None) else root_t_lefts[idx]
        psi_q = _tdvp2_branch(
            psi_q, mpos[q], trace_vecs, dt, cap=tdvp_cap, krylov_dim=krylov_dim,
            bundle=bundle, heads=heads, t_left_init=tl_init,
            t_rights=shared_t_rights, tr_rights=shared_tr_rights,
        )
        for j in range(m - 1):
            psi_q[j], psi_q[j + 1] = _left_qr_step(psi_q[j], psi_q[j + 1])
        branch_mps.append(psi_q)

    cur_centers = tuple(jnp.ones((psi[-1].shape[-1], 1), dtype=psi[-1].dtype) for psi in branch_mps)
    updated = [None] * m
    t_right = jnp.ones((1,), dtype=jnp.float64) if has_trace else None
    transfer = jnp.ones((bundle[-1].shape[-1], 1), dtype=jnp.float64) if weighted else None

    for j in range(m - 1, -1, -1):
        br_j = tuple(psi[j] for psi in branch_mps)
        cur_centers, updated[j], t_right, transfer = _compress_coupled_site(
            br_j, cur_centers, trace_vecs[j] if has_trace else None, t_right, charges, cap,
            b_tensor=(bundle[j] if weighted else None),
            head=(heads[j] if weighted else None),
            transfer=transfer,
        )

    if has_trace:
        cur_centers, updated[0], transfer, log_tau = _align_root_covector(cur_centers, updated[0], t_right, transfer)
    else:
        log_tau = jnp.asarray(0.0, dtype=jnp.float64)
    return cur_centers, tuple(updated), transfer, log_tau
