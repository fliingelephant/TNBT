"""1D bath-arm TN operations (uncoupled Gaussian gates & coupled bosonic MPO TDVP2).

Shared across 1-exciton, multi-exciton, and 2^N many-body combs. Every truncation
delegates directly to `bt.cut(..., exact=..., weight=...)` and every coupled-arm
exponential delegates to `evolve.tdvp.arnoldi_expm`.
"""
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.linalg import expm as jax_expm

from tnbt import bt
from tnbt.evolve import tdvp

jax.config.update('jax_enable_x64', True)


def _align_root_covector(centers, arm0, t_root, transfer=None):
    """Unitary Householder rotation mapping `t_root` onto `||t_root|| * e_0` at arm root."""
    is_cplx = jnp.iscomplexobj(t_root)
    t_vec = t_root.conj() if is_cplx else t_root
    alpha = jnp.linalg.norm(t_vec)
    safe_a = jnp.where(alpha > 1e-30, alpha, 1.0)
    e0 = jnp.zeros_like(t_vec).at[0].set(1.0)
    if is_cplx:
        abs_t0 = jnp.abs(t_vec[0])
        ph = jnp.where(abs_t0 > 1e-30, t_vec[0] / jnp.where(abs_t0 > 1e-30, abs_t0, 1.0), 1.0)
    else:
        ph = jnp.where(t_vec[0] >= 0.0, 1.0, -1.0)
    u = t_vec + ph * alpha * e0
    u_n2 = jnp.vdot(u, u).real
    eye = jnp.eye(t_vec.shape[0], dtype=t_vec.dtype)
    hh = -ph.conj() * (eye - jnp.where(u_n2 > 1e-30, 2.0 / jnp.where(u_n2 > 1e-30, u_n2, 1.0), 0.0)
                       * jnp.outer(u, u.conj()))
    h_arm = hh.conj() if is_cplx else hh
    root_arm = bt.contract('ab,bdr->adr', h_arm, arm0)
    arm0_out = root_arm.at[0].set(root_arm[0] / safe_a)
    centers_out = tuple(bt.contract('ra,ba->rb', c, h_arm.conj()) for c in centers)
    centers_out = tuple(c.at[:, 0].set(c[:, 0] * safe_a) for c in centers_out)
    if transfer is not None:
        transfer = bt.contract('la,ba->lb', transfer, h_arm.conj())
        transfer = transfer.at[:, 0].set(transfer[:, 0] / safe_a)
    return centers_out, arm0_out, transfer


# ---------------------------------------------------------------------------
# 1. Arm initialization & exact contraction
# ---------------------------------------------------------------------------

def initial_arms(dimensions, n_sites, *, init_vec=None, bond=1, stacked=False):
    """Build thermal-vacuum (or custom `init_vec`) 1D bath arms for `n_sites`.

    - `stacked=False` (default): list of tuples of real float64 cores `(r_m, d_m, r_{m+1})`
      with static right-to-left padded bond dims `r_m = min(bond, d_m * r_{m+1})`.
    - `stacked=True`: list of complex128 stacked arrays `(M_s, 1, d, 1)` for uniform-dim
      multi-exciton `lax.scan` / `vmap` arms.
    """
    if stacked:
        if init_vec is None:
            return [
                jnp.zeros((len(dims), 1, dims[0], 1), dtype=jnp.complex128).at[:, 0, 0, 0].set(1.0)
                for dims in dimensions
            ]
        v = jnp.asarray(init_vec, dtype=jnp.complex128)
        return [
            jnp.broadcast_to(v[None, None, :, None], (len(dims), 1, dims[0], 1)).copy()
            for dims in dimensions
        ]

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


def contract_arm(arm, rows=()):
    """Contract a 1D arm with vacuum `e_0` (`rows=()`) or per-mode covectors `rows`."""
    vacuum = not rows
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
            data = arm[index] if vacuum else (arm[index], rows[index])
            value, _ = step(value, data)
        else:
            tensors = jnp.stack(arm[start:index + 1])
            data = tensors if vacuum else (tensors, jnp.stack(rows[start:index + 1]))
            value, _ = lax.scan(step, value, data, reverse=True)
        index = start - 1
    return value


# ---------------------------------------------------------------------------
# 2. Uncoupled Gaussian 1D arms (real/Hermitian & stacked complex `vmap`)
# ---------------------------------------------------------------------------

def _split_exact_arg(exact):
    """Split unified `exact` (`None | 'e0' | 1D covector`) into `(static_mode, traced_vec)`."""
    if exact is None:
        return 'none', None
    if isinstance(exact, str):
        if exact != 'e0':
            raise ValueError(f"exact string must be 'e0', got {exact!r}.")
        return 'e0', None
    return 'vec', exact


@partial(jax.jit, static_argnames=('charges', 'cap', 'exact_mode'))
def _advance_gaussian_arm_jit(centers, arm, gates, charges, cap, bundle, heads,
                              exact_mode, trace_vec, bundle_scale):
    """Apply conditional Gaussian mode gates along one real-core arm via `bt.cut`."""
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
    has_exact = exact_mode != 'none'
    orth_trace = exact_mode == 'vec'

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
        theta = tuple(bt.contract('adr,rb->adb', branch, center)
                      for branch, center in zip(block, current))
        physical, new_right = theta[0].shape[1:]
        columns = physical * new_right
        rows = sum((2 if c == 1 else 1) * v.shape[0] for c, v in zip(charges, theta))
        reading = (jnp.einsum('lpk,kr->lpr', bundle_scale * b_tensor, transfer)
                   if weighted else None)
        t_col = jnp.outer(trace_vec, t_right).reshape(-1) if orth_trace else None
        keep_all = columns <= (min(cap, rows + 1) if has_exact else min(cap, rows))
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
        cut_exact = t_col if orth_trace else ('e0' if has_exact else None)
        left, right = bt.cut(jnp.concatenate(pieces), cap, exact=cut_exact, weight=weight)
        next_t = right @ t_col if orth_trace else None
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
        rank = (1 + min(cap - 1, rows, physical * new_right - 1) if has_exact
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
        out_centers, updated[0], transfer = _align_root_covector(out_centers, updated[0], t_root, transfer)
        return out_centers, tuple(updated), transfer
    if weighted:
        return state[0], tuple(updated), state[1]
    return state, tuple(updated), None


def advance_gaussian_arm(centers, arm, gates, charges, cap=16, *,
                         bundle=None, heads=None, exact='e0', bundle_scale=1.0):
    """Apply conditional Gaussian mode gates along one real-core arm via `bt.cut`."""
    mode, vec = _split_exact_arg(exact)
    return _advance_gaussian_arm_jit(
        centers, arm, gates, charges, cap, bundle, heads, mode, vec, bundle_scale,
    )


@partial(jax.jit, static_argnames=('charges', 'cap', 'exact_mode'))
def _advance_gaussian_arm_complex_jit(centers, arm, gates, charges, cap,
                                      bundle, heads, exact_mode, trace_vec):
    """Apply conditional mode gates along one static `(M, b, d, b)` complex arm via `lax.scan`."""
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
            q, r = bt.qr(theta.reshape(-1, b_in))
            k = q.shape[-1]
            if k < b_in:
                q = jnp.pad(q, ((0, 0), (0, b_in - k)))
                r = jnp.pad(r, ((0, b_in - k), (0, 0)))
            following.append(r)
            blocks.append(q.reshape(rows, out_d, b_in))
        return tuple(following), tuple(blocks)

    c_mid, branch0 = forward(centers, (arm[0], gates[0]))
    if m_cnt > 1:
        c_end, branches_rest = lax.scan(forward, c_mid, (arm[1:], gates[1:]))
    else:
        c_end, branches_rest = c_mid, None

    bwd_init = tuple(jnp.pad(c[:, :1], ((0, 0), (0, b_out - 1))) for c in c_end)
    weighted = bundle is not None
    has_exact = exact_mode != 'none'
    use_trace = exact_mode == 'vec'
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
        t_col = jnp.outer(t_vec_c, t_right).reshape(-1) if use_trace else None
        cut_exact = t_col if use_trace else ('e0' if has_exact else None)
        left, right = bt.cut(mat, b_out, exact=cut_exact, weight=weight, pad=True)
        next_t = right @ t_col if use_trace else None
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
            out_centers, tensor0, transfer = _align_root_covector(out_centers, tensor0, t_root, transfer)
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
        out_centers, tensor0, _ = _align_root_covector(out_centers, tensor0, t_root, None)
    else:
        out_centers = state_end
    updated = jnp.concatenate((tensor0[None], rest_tensors), axis=0) if m_cnt > 1 else tensor0[None]
    return out_centers, updated, None


def advance_gaussian_arm_complex(centers, arm, gates, charges, cap=16, *,
                                 bundle=None, heads=None, exact='e0'):
    """Apply conditional mode gates along one static `(M, b, d, b)` complex arm via `lax.scan`."""
    mode, vec = _split_exact_arg(exact)
    return _advance_gaussian_arm_complex_jit(
        centers, arm, gates, charges, cap, bundle, heads, mode, vec,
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
def _split_lr_trace(theta, trace_vec_l, t_left, trace_vec_r, t_right, cap):
    al, p1, p2, ar = theta.shape
    if t_left is not None:
        t_row = jnp.outer(t_left, trace_vec_l.astype(theta.dtype)).reshape(-1)
        us_t, vh_t = bt.cut(theta.reshape(al * p1, p2 * ar).T.conj(), cap, exact=t_row.conj())
        u_l, sv_r = vh_t.T.conj(), us_t.T.conj()
        next_t_l = u_l.T @ t_row
        return u_l.reshape(al, p1, u_l.shape[1]), sv_r.reshape(sv_r.shape[0], p2, ar), next_t_l
    t_col = jnp.outer(trace_vec_r.astype(theta.dtype), t_right).reshape(-1)
    left, right = bt.cut(theta.reshape(al * p1, p2 * ar), cap, exact=t_col)
    q_l, r_l = bt.qr(left)
    sv_r = r_l @ right
    return q_l.reshape(al, p1, q_l.shape[1]), sv_r.reshape(sv_r.shape[0], p2, ar), None


@partial(jax.jit, static_argnames=('cap',))
def _split_rl_trace(theta, trace_vec, t_right, cap, b_tensor=None, head=None, transfer=None, b_scale=1.0):
    al, p1, p2, ar = theta.shape
    t_col = jnp.outer(trace_vec.astype(theta.dtype), t_right).reshape(-1)
    if b_tensor is not None:
        reading = jnp.einsum('lpk,kr->lpr', (b_scale * b_tensor).astype(theta.dtype), transfer)
        weight = head.astype(theta.dtype) @ reading.reshape(reading.shape[0], p2 * ar)
    else:
        reading, weight = None, None
    us, vh = bt.cut(theta.reshape(al * p1, p2 * ar), cap, exact=t_col, weight=weight)
    core_r = vh.reshape(vh.shape[0], p2, ar)
    next_tr = jnp.einsum('lpr,spr->ls', reading, core_r.conj()) if b_tensor is not None else None
    return us.reshape(al, p1, us.shape[1]), core_r, vh @ t_col, next_tr


@jax.jit
def _left_qr_step(core_j, core_next):
    a_l, p, a_r = core_j.shape
    q_mat, r_mat = bt.qr(core_j.reshape(a_l * p, a_r))
    return q_mat.reshape(a_l, p, q_mat.shape[1]), bt.contract('ab,bpc->apc', r_mat, core_next)


@partial(jax.jit, static_argnames=('charges', 'cap'))
def _compress_coupled_site(br_j_tuple, cur_centers, trace_vec, t_right, charges, cap,
                           b_tensor=None, head=None, transfer=None, b_scale=1.0):
    weighted = b_tensor is not None
    hermitian_half = (1 in charges) and (2 not in charges)
    sqrt2 = jnp.sqrt(jnp.asarray(2.0, dtype=jnp.float64))
    inv_sqrt2 = jnp.reciprocal(sqrt2)

    theta = tuple(bt.contract('apb,br->apr', br, ce) for br, ce in zip(br_j_tuple, cur_centers))
    is_cplx = tuple(jnp.iscomplexobj(v) for v in theta)
    phys, new_r = theta[0].shape[1:]
    cols = phys * new_r
    rows = sum((2 if cpx else 1) * v.shape[0] for cpx, v in zip(is_cplx, theta))
    t_col = jnp.outer(trace_vec, t_right).reshape(-1)
    reading = jnp.einsum('lpk,kr->lpr', b_scale * b_tensor, transfer) if weighted else None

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
        next_t = right @ t_col
    next_transfer = jnp.einsum('lpr,spr->ls', reading, tensor) if weighted else None
    return next_centers, tensor, next_t, next_transfer


def _tdvp2_branch(psi, mpo, trace_vecs, dt, cap=16, krylov_dim=10,
                  bundle=None, heads=None, bundle_scales=None, lr_expand=0,
                  t_left_init=None):
    m = len(psi)
    psi = list(psi)
    if m == 1:
        g = jax_expm(dt * mpo[0][0, :, :, 0])
        psi[0] = bt.contract('apb,qp->aqb', psi[0], g)
        return psi

    half_dt = jnp.asarray(0.5 * dt, dtype=jnp.float64)
    er = [None] * m
    er[m - 1] = jnp.ones((1, 1, 1), dtype=psi[0].dtype)
    t_rights = [None] * m
    t_rights[m - 1] = jnp.ones((1,), dtype=psi[0].dtype)
    for j in range(m - 1, 0, -1):
        er[j - 1] = _env_right_step(er[j], psi[j], mpo[j])
        t_rights[j - 1] = jnp.einsum('apb,p,b->a', psi[j], trace_vecs[j].astype(psi[0].dtype), t_rights[j])

    r_q = psi[0].shape[0]
    el = [None] * m
    el[0] = jnp.eye(r_q, dtype=psi[0].dtype)[:, None, :]
    if t_left_init is not None:
        t_left = t_left_init.astype(psi[0].dtype)
    else:
        t_left = jnp.ones((1,), dtype=psi[0].dtype) if r_q == 1 else None
    weighted = bundle is not None
    lr_cap = (cap + lr_expand) if weighted else cap

    for j in range(m - 1):
        theta = bt.contract('apb,bqc->apqc', psi[j], psi[j + 1])
        theta = _evolve_two_site(theta, el[j], mpo[j], mpo[j + 1], er[j + 1], half_dt, krylov_dim)
        psi[j], psi[j + 1], t_left = _split_lr_trace(
            theta, trace_vecs[j], t_left, trace_vecs[j + 1], t_rights[j + 1], lr_cap,
        )
        el[j + 1] = _env_left_step(el[j], psi[j], mpo[j])
        if j < m - 2:
            psi[j + 1] = _evolve_one_site(psi[j + 1], el[j + 1], mpo[j + 1], er[j + 1], -half_dt, krylov_dim)

    t_right = jnp.ones((1,), dtype=psi[0].dtype)
    transfer = jnp.ones((bundle[-1].shape[-1], 1), dtype=psi[0].dtype) if weighted else None
    for j in range(m - 2, -1, -1):
        theta = bt.contract('apb,bqc->apqc', psi[j], psi[j + 1])
        theta = _evolve_two_site(theta, el[j], mpo[j], mpo[j + 1], er[j + 1], half_dt, krylov_dim)
        b_sc = 1.0 if (not weighted or bundle_scales is None) else bundle_scales[j + 1]
        psi[j], psi[j + 1], t_right, transfer = _split_rl_trace(
            theta, trace_vecs[j + 1], t_right, cap,
            b_tensor=(bundle[j + 1] if weighted else None),
            head=(heads[j + 1] if weighted else None),
            transfer=transfer,
            b_scale=b_sc,
        )
        er[j] = _env_right_step(er[j + 1], psi[j + 1], mpo[j + 1])
        if j > 0:
            psi[j] = _evolve_one_site(psi[j], el[j], mpo[j], er[j], -half_dt, krylov_dim)

    return psi


def advance_coupled_arm(centers, arm, mpos, trace_vecs, charges, dt, cap=16,
                        tdvp_cap=16, krylov_dim=10, bundle=None, heads=None,
                        bundle_scales=None, root_t_lefts=None):
    """Coupled-arm 2-site Arnoldi TDVP + trace-exact BT compression."""
    m = len(arm)
    branch_mps = []
    for idx, (center, q) in enumerate(zip(centers, charges)):
        c0 = bt.contract('ra,apb->rpb', center, arm[0])
        psi_q = [c0] + [a.astype(c0.dtype) for a in arm[1:]]
        tl_init = None if root_t_lefts is None else root_t_lefts[idx]
        psi_q = _tdvp2_branch(
            psi_q, mpos[q], trace_vecs, dt, cap=tdvp_cap, krylov_dim=krylov_dim,
            bundle=bundle, heads=heads, bundle_scales=bundle_scales,
            t_left_init=tl_init,
        )
        for j in range(m - 1):
            psi_q[j], psi_q[j + 1] = _left_qr_step(psi_q[j], psi_q[j + 1])
        branch_mps.append(psi_q)

    weighted = bundle is not None
    cur_centers = tuple(jnp.ones((psi[-1].shape[-1], 1), dtype=psi[-1].dtype) for psi in branch_mps)
    updated = [None] * m
    t_right = jnp.ones((1,), dtype=jnp.float64)
    transfer = jnp.ones((bundle[-1].shape[-1], 1), dtype=jnp.float64) if weighted else None

    for j in range(m - 1, -1, -1):
        br_j = tuple(psi[j] for psi in branch_mps)
        b_sc = 1.0 if (not weighted or bundle_scales is None) else bundle_scales[j]
        cur_centers, updated[j], t_right, transfer = _compress_coupled_site(
            br_j, cur_centers, trace_vecs[j], t_right, charges, cap,
            b_tensor=(bundle[j] if weighted else None),
            head=(heads[j] if weighted else None),
            transfer=transfer,
            b_scale=b_sc,
        )

    cur_centers, updated[0], transfer = _align_root_covector(cur_centers, updated[0], t_right, transfer)
    return cur_centers, tuple(updated), transfer


def compress_coupled_bundle(arm_terms, gram_terms, cap):
    """Exact variable-dim BT arm bundle compression + Hilbert-Schmidt head factors."""
    n_terms = len(arm_terms)
    m = len(arm_terms[0])
    max_b = [1] * (m + 1)
    for arm in arm_terms:
        for j in range(m):
            max_b[j] = max(max_b[j], arm[j].shape[0])
            max_b[j + 1] = max(max_b[j + 1], arm[j].shape[2])

    padded = []
    for j in range(m):
        bl, br = max_b[j], max_b[j + 1]
        padded.append(jnp.stack([
            jnp.pad(arm[j], ((0, bl - arm[j].shape[0]), (0, 0), (0, br - arm[j].shape[2])))
            for arm in arm_terms
        ], axis=0))

    b0 = max_b[0]
    grams = jnp.stack([
        jnp.pad(g, ((0, b0 - g.shape[0]), (0, b0 - g.shape[1])))
        for g in gram_terms
    ], axis=0)
    grams = grams.at[:, 0, :].set(0.0).at[:, :, 0].set(0.0)

    lefts = [grams]
    g_cur = grams
    for j in range(m - 1):
        moved = jnp.einsum('tij,tjps->tips', g_cur, padded[j])
        g_cur = jnp.einsum('tipr,tips->trs', padded[j], moved)
        lefts.append(g_cur)

    overlap = jnp.ones((n_terms, 1, 1), dtype=jnp.float64)
    tensors = [None] * m
    for j in range(m - 1, -1, -1):
        t_j = padded[j]
        d_j = t_j.shape[2]
        cap_r = overlap.shape[2]
        tails = jnp.einsum('tipr,trk->tipk', t_j, overlap).reshape(n_terms, max_b[j], d_j * cap_r)
        basis, overlap = bt.sketch_basis(tails, lefts[j], cap, exact=True, return_head=False)
        tensors[j] = basis.reshape(basis.shape[0], d_j, cap_r)

    weight = jnp.einsum('tik,til->kl', overlap, jnp.einsum('tij,tjl->til', grams, overlap))
    weight = 0.5 * (weight + weight.T)

    heads = []
    g_h = weight
    for j in range(m):
        vals, vecs = jnp.linalg.eigh(g_h)
        heads.append(jnp.sqrt(jnp.clip(vals, 0.0))[:, None] * vecs.T)
        moved = jnp.einsum('ab,bpk->apk', g_h, tensors[j])
        g_h = jnp.einsum('apl,apk->lk', tensors[j], moved)
        g_h = 0.5 * (g_h + g_h.T)

    return tuple(tensors), tuple(heads), overlap
