"""1D bath-arm TN operations (uncoupled Gaussian gates & coupled bosonic MPO TDVP2).

Shared across 1-exciton, multi-exciton, and many-body combs. Coupled modes
use two-site TDVP. A single mode has a fixed local generator.
"""
from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.linalg import expm as jax_expm

from tnbt import bt
from tnbt.basis import evaluation_rows, normalized_maps
from tnbt.evolve import tdvp


def _align_root_covector(centers, arm0, t_root, transfer=None):
    """Pure unitary Householder rotation mapping `t_root` onto `||t_root|| * e_0`, preserving `G = I`."""
    direction, norm = bt.unit_norm(t_root)
    rotation = bt.TraceFrame.from_unit(direction)
    flat = arm0.reshape(arm0.shape[0], -1)
    arm0 = rotation.apply(flat.conj().T).conj().T.reshape(arm0.shape)
    centers = tuple(rotation.apply(c) for c in centers)
    if transfer is not None:
        transfer = rotation.apply(transfer)
    return centers, arm0, transfer, jnp.log(norm)


@partial(jax.jit, static_argnames=('dimensions', 'bond', 'stacked', 'dtype'))
def product_arm(dimensions, init_vec=None, bond=1, *, stacked=False, dtype=None):
    """Embed a product bath on its physical legs, with only the first virtual coordinate occupied."""
    dtype = jnp.result_type(0j if stacked else 0., *jax.tree.leaves((init_vec if dimensions else None, dtype)))
    cores = []
    right = 1
    for i in reversed(range(len(dimensions))):
        d = dimensions[i]
        v = (jnp.eye(1, d, dtype=dtype)[0] if init_vec is None else
             init_vec if init_vec.ndim == 1 else init_vec[i])
        left = 1 if stacked else min(bond, d * right)
        cores.append(jnp.pad(v.astype(dtype).reshape(1, d, 1),
                             ((0, left - 1), (0, 0), (0, right - 1))))
        right = left
    if stacked:
        return jnp.stack(cores[::-1]) if cores else jnp.empty((0, 1, 1, 1), dtype=dtype)
    return tuple(reversed(cores))


def initial_arms(dimensions, n_sites, *, init_vec=None, bond=1, stacked=False, dtype=None):
    seed = None if init_vec is None else jnp.asarray(init_vec)
    if dimensions and isinstance(dimensions[0], int):
        return [product_arm(tuple(dimensions), seed, bond, stacked=stacked, dtype=dtype)] * n_sites
    return [product_arm(tuple(site), seed, bond, stacked=stacked, dtype=dtype) for site in dimensions]


def _local_rows(rows, length):
    if rows is None or len(rows) == 0:
        return (None,) * length
    if hasattr(rows, 'ndim'):
        return jnp.broadcast_to(rows, (length, rows.shape[-1]))
    return rows


@jax.jit
def contract_arm(arm, rows=()):
    """Contract a product of physical rows onto the arm root. The free tip is e₀."""
    if not len(arm):
        return jnp.asarray(1., dtype=getattr(arm, 'dtype', None)).reshape(1)
    rows = _local_rows(rows, len(arm))
    tip = jnp.zeros(arm[-1].shape[-1], dtype=jnp.result_type(arm[-1], *(r for r in rows if r is not None))).at[0].set(1)

    def step(v, data):
        a, row = data
        if row is None:
            return a[:, 0, :] @ v, None
        return (a @ v) @ row, None

    result, _ = tdvp.sweep_sites(step, tip, reversed(list(zip(arm, rows))), scan=True)
    return result


@jax.jit
def transported_functional(arm, gates, covector):
    """Evaluate the pulled-back product covector for each conditional gate branch."""
    local = _local_rows(evaluation_rows(covector), len(arm))
    rows = tuple(g[:, 0, :] if t is None else t @ g for t, g in zip(local, gates))
    return jax.vmap(lambda branch_rows: contract_arm(arm, branch_rows))(rows)


@jax.jit
def project_product(arm, vectors, transforms=None):
    """Project a unit product state into an isometric arm and measure its omitted norm squared."""
    if not len(arm):
        unit = jnp.asarray(1., dtype=getattr(arm, 'dtype', None))
        return unit.reshape(1), jnp.zeros_like(unit.real)
    vectors = _local_rows(vectors, len(arm))
    transforms = (None,) * len(arm) if transforms is None else transforms
    dtype = jnp.result_type(arm[-1], *(v for v in vectors if v is not None))
    tip = jnp.zeros(arm[-1].shape[-1], dtype=dtype).at[0].set(1)

    def step(carry, data):
        v, error = carry
        core, local, transform = data
        if transform is not None:
            core = bt.contract('qp,apr->aqr', transform, core)
        product = (jnp.zeros(core.shape[1:], dtype=v.dtype).at[0].set(v) if local is None
                   else jnp.outer(local.conj(), v))
        keep = bt.contract('apr,pr->a', core, product)
        residual = product - bt.contract('apr,a->pr', core.conj(), keep)
        return (keep, error + jnp.vdot(residual, residual).real), None

    data = reversed(list(zip(arm, vectors, transforms)))
    result, _ = tdvp.sweep_sites(step, (tip, jnp.zeros((), tip.real.dtype)), data, scan=True)
    return result


@jax.jit
def _project_identity(chain, rows):
    vectors = tuple(None if row is None else bt.unit_norm(row)[0] for row in _local_rows(rows, len(chain)))
    return project_product(chain, vectors)


def arm_identity_coords(arms, b_arms, id_vecs=None, *, dtype=None, tol=None):
    """Coordinates of the normalized physical identity in isometric arms.

    Sum orthogonal residuals along each arm. The product identity belongs to
    the comb frame only when the residual is within contraction roundoff.
    """
    dtype = jnp.result_type(0., *jax.tree.leaves(arms)) if dtype is None else dtype
    directions = []
    errors = []
    dimension = 1
    for i, width in enumerate(b_arms):
        arm = None if arms is None else arms[i]
        if arm is None or not len(arm):
            directions.append(jnp.zeros(width, dtype=dtype).at[0].set(1))
            continue
        tip, arm_error = _project_identity(arm, None if id_vecs is None else id_vecs[i])
        dimension += sum(a.shape[1] * a.shape[2] for a in arm)
        errors.append(arm_error)
        directions.append(jnp.pad(tip, (0, width - tip.size)))
    threshold = dimension * jnp.finfo(dtype).eps if tol is None else tol
    residual2 = 0.
    for error in jax.device_get(errors):
        residual2 += (1 - residual2) * float(error)
    if residual2 > threshold ** 2:
        return None
    return directions, [v.conj() for v in directions]


@partial(jax.jit, static_argnames=('a_dim', 'dtype'))
def bundle_overlap(bundle, arm, *, a_dim=None, dtype=None):
    """Coordinates of a physical arm in a shared bundle, up to a common scalar."""
    if arm is not None and len(arm):
        a_dim, dtype = arm[0].shape[0], arm[0].dtype
    if bundle is None:
        unit = jnp.asarray(1., dtype=getattr(arm, 'dtype', dtype)).reshape(1, 1)
        return jnp.pad(unit, ((0, 0), (0, (a_dim or 1) - 1)))
    tip = jnp.zeros((bundle[-1].shape[-1], arm[-1].shape[-1]),
                    dtype=jnp.result_type(bundle[-1], arm[-1])).at[0, 0].set(1)

    def step(v, data):
        b, a = data
        reading = bt.contract('lpk,kr->lpr', b, v)
        overlap = bt.contract('lpr,spr->ls', reading, a.conj())
        return bt.unit_norm(overlap.ravel())[0].reshape(overlap.shape), None

    if isinstance(arm, (jax.Array, np.ndarray)):
        overlap, _ = lax.scan(step, tip, (bundle, arm), reverse=True)
    else:
        overlap, _ = tdvp.sweep_sites(step, tip, reversed(list(zip(bundle, arm))), scan=True)
    return overlap


def _split_exact_arg(exact):
    """Separate the static constraint kind from its traced coordinates."""
    if isinstance(exact, str):
        if exact != 'e0':
            raise ValueError(f'Unknown protected basis vector {exact!r}.')
        return 'e0', None
    return ('none', None) if exact is None else ('vec', exact)


def _branch_matrix(branches, charges, hermitian):
    """Stack a direct sum of conditional centers with its physical norm.

    A stored Hermitian coherence represents two conjugate branches. Its real
    and imaginary rows each carry weight two in the squared norm.
    """
    order = sorted(range(len(branches)), key=lambda i: hermitian and charges[i] == 1)
    pieces = []
    for i in order:
        matrix = branches[i].reshape(branches[i].shape[0], -1)
        if hermitian and charges[i] == 1:
            pieces.extend((math.sqrt(2) * matrix.real, math.sqrt(2) * matrix.imag))
        else:
            pieces.append(matrix)

    def unpack(left):
        result = [None] * len(branches)
        start = 0
        for i in order:
            size = branches[i].shape[0]
            row = left[start:start + size]
            start += size
            if hermitian and charges[i] == 1:
                row = lax.complex(row, left[start:start + size]) / math.sqrt(2)
                start += size
            result[i] = row
        return tuple(result)

    return jnp.concatenate(pieces), unpack


@partial(jax.jit, static_argnames=('charges', 'cap', 'exact_mode', 'hermitian'))
def _advance_gaussian_arm_jit(centers, arm, gates, charges, cap, bundle, heads,
                              exact_mode, trace_vec, s_arr, si_arr, *, hermitian=True):
    """Apply conditional gates and return a right-isometric arm with its center at the root.

    Work in physical orthonormal coordinates. Return the isometries in storage
    coordinates and align their trace with e₀. A bundle supplies the overlap
    for downstream cuts. Its optional square-root heads weight the local splits.
    """
    packed = isinstance(arm, (jax.Array, np.ndarray))
    length = len(arm)
    tensors = jax.tree.leaves((centers, arm, gates, bundle, heads, trace_vec, s_arr, si_arr))
    norm_dtype = jnp.finfo(jnp.result_type(*tensors)).dtype
    dtype = jnp.result_type(arm[0], norm_dtype)
    centers = tuple(c.astype(jnp.result_type(c, norm_dtype)) for c in centers)

    on_gpu = jax.default_backend() == 'gpu'
    batch_ops = None
    if on_gpu and packed and not hermitian:
        batch_ops = gates[:, jnp.asarray(charges)]
        if s_arr is not None:
            batch_ops = bt.contract('mqp,mcpd->mcqd', s_arr, batch_ops)

    def forward(current, data):
        tensor, gate, transform = data
        if batch_ops is not None and len(charges) > 1 and len({c.shape for c in current}) == 1:
            c_stk = jnp.stack(current)
            rows, left = current[0].shape
            physical, out = tensor.shape[1], gate.shape[1]
            factor = 2 if jnp.iscomplexobj(c_stk) and not jnp.iscomplexobj(tensor) else 1
            if rows * physical * (left + factor * out) <= left * out * (physical + factor * rows):
                theta = bt.contract('cal,ldr->cadr', c_stk, tensor)
                theta = bt.contract('cadr,cpd->capr', theta, gate)
            else:
                theta = bt.contract('ldr,cpd->clpr', tensor, gate)
                theta = bt.contract('cal,clpr->capr', c_stk, theta)
            width = tensor.shape[-1]
            q, r = jax.vmap(bt.qr)(theta.reshape(len(charges), -1, width))
            if q.shape[2] < width:
                missing = width - q.shape[2]
                q = jnp.pad(q, ((0, 0), (0, 0), (0, missing)))
                r = jnp.pad(r, ((0, 0), (0, missing), (0, 0)))
            return (tuple(r[i] for i in range(len(charges))),
                    tuple(q[i].reshape(rows, out, q.shape[2]) for i in range(len(charges))))
        factors, blocks = [], []
        for idx, (center, charge) in enumerate(zip(current, charges)):
            operator = gate[idx] if batch_ops is not None else gate[charge]
            if hermitian and charge != 1:
                operator = operator.real
            if transform is not None:
                operator = bt.contract('qp,pd->qd', transform, operator)
            rows, left = center.shape
            physical, out = tensor.shape[1], operator.shape[0]
            # Mixed real/complex contractions have half the complex cost.
            factor = 2 if jnp.iscomplexobj(center) and not jnp.iscomplexobj(tensor) else 1
            if rows * physical * (left + factor * out) <= left * out * (physical + factor * rows):
                theta = bt.contract('al,ldr->adr', center, tensor)
                theta = bt.contract('adr,pd->apr', theta, operator)
            else:
                theta = bt.contract('ldr,pd->lpr', tensor, operator)
                theta = bt.contract('al,lpr->apr', center, theta)
            width = tensor.shape[-1]
            q, r = bt.qr(theta.reshape(-1, width))
            if packed and q.shape[1] < width:
                missing = width - q.shape[1]
                q = jnp.pad(q, ((0, 0), (0, missing)))
                r = jnp.pad(r, ((0, missing), (0, 0)))
            factors.append(r)
            blocks.append(q.reshape(rows, out, q.shape[1]))
        return tuple(factors), tuple(blocks)

    def backward(carry, data):
        current, overlap, log_trace = carry
        blocks, bundle_core, head, trace, inverse = data
        if on_gpu and not hermitian and len(charges) > 1 and len({(q.shape, c.shape) for q, c in zip(blocks, current)}) == 1:
            stacked = bt.contract('cadr,crb->cadb', jnp.stack(blocks), jnp.stack(current))
            branches = tuple(stacked[i] for i in range(len(charges)))
        else:
            branches = tuple(bt.contract('adr,rb->adb', q, c) for q, c in zip(blocks, current))
        physical, right = branches[0].shape[1:]
        columns = physical * right
        reading = (None if bundle_core is None
                   else bt.contract('lpk,kr->lpr', bundle_core, overlap))
        weight = None
        if head is not None:
            weight = head @ reading.reshape(reading.shape[0], columns)
            if inverse is not None:
                weight = bt.contract('kpb,pq->kqb', weight.reshape(-1, physical, right),
                                     inverse.conj()).reshape(-1, columns)
        matrix, unpack = _branch_matrix(branches, charges, hermitian)
        if exact_mode == 'none':
            left, q = bt._cut(matrix, cap, weight=weight, active=True)
        else:
            # The truncated suffix trace occupies bond slot zero. Carry just
            # its physical-mode entries at strides of the suffix width.
            if trace is None and inverse is None:
                trace, stride = jnp.ones(1, dtype=dtype), columns
            else:
                if inverse is not None:
                    trace = inverse[0] if trace is None else trace @ inverse
                stride = right
            t = jnp.where(log_trace == -jnp.inf, 0, trace)
            left, q, tau = bt._cut_anchored(matrix, t, cap, weight=weight, active=True, trace_stride=stride)
            log_trace = log_trace + jnp.log(tau)
        tensor = q.reshape(q.shape[0], physical, right)
        if inverse is not None:
            tensor = bt.contract('pq,lqb->lpb', inverse, tensor)
        if reading is not None:
            overlap = bt.contract('lpr,spr->ls', reading, tensor.conj())
            overlap = bt.unit_norm(overlap.ravel())[0].reshape(overlap.shape)
        if packed:
            tensor = jnp.pad(tensor, ((0, cap - tensor.shape[0]), (0, 0), (0, cap - right)))
        return (unpack(left), overlap, log_trace), tensor

    trace = (None if trace_vec is None else
             jnp.broadcast_to(evaluation_rows(trace_vec), (length, trace_vec.shape[-1])))
    if packed:
        # Only the root has unrestricted incoming branch dimensions.
        op_in = batch_ops if batch_ops is not None else gates
        s_in = None if batch_ops is not None else s_arr
        first = (arm[0, :centers[0].shape[1]], op_in[0], None if s_in is None else s_in[0])
        centers, root_blocks = forward(centers, first)
        rest = jax.tree.map(lambda x: x[1:], (arm, op_in, s_in))
        centers, blocks = lax.scan(forward, centers, rest)
        centers = tuple(c[:, :1] for c in centers)
    else:
        modes = [(a, g, None if s_arr is None else s_arr[i]) for i, (a, g) in enumerate(zip(arm, gates))]
        centers, blocks = tdvp.sweep_sites(forward, centers, modes, scan=True)
    overlap = (None if bundle is None else
               jnp.zeros((bundle[-1].shape[-1], centers[0].shape[-1]),
                         dtype=jnp.result_type(dtype, bundle[-1])).at[0, 0].set(1))
    state = centers, overlap, jnp.asarray(0., dtype=norm_dtype)
    hoist_inv = on_gpu and packed and not hermitian and si_arr is not None
    if hoist_inv:
        bundle_in = None if bundle is None else bt.contract('mlpk,mpq->mlqk', bundle, si_arr.conj())
        trace_in = (None if exact_mode == 'none' else
                    (si_arr[:, 0] if trace is None else bt.contract('mp,mpq->mq', trace, si_arr)))
        weights = (bundle_in, heads, trace_in, None)
    else:
        weights = (bundle, heads, trace, si_arr)
    if packed:
        # The free tip has one physical direction. Peel growing bond widths
        # before scanning the stationary interior. Padding is storage only.
        end = length - 1
        peeled = []
        rows = sum(b.shape[1] for b in blocks)
        while end and state[0][0].shape[1] < min(cap, rows, arm.shape[2] * state[0][0].shape[1]):
            local = (tuple(b[end - 1] for b in blocks), *jax.tree.map(lambda x: x[end], weights))
            state, tensor = backward(state, local)
            peeled.append(tensor)
            end -= 1
        interior = ()
        if end:
            local = (tuple(b[:end] for b in blocks), *jax.tree.map(lambda x: x[1:end + 1], weights))
            sweep = partial(lax.scan, backward, reverse=True)
            if jax.default_backend() == 'cpu':
                # LAPACK factors only the selected numerical support in each
                # lane. Vectorizing the conditions would evaluate unused SVDs.
                sweep = jax.custom_batching.sequential_vmap(sweep)
            state, batch = sweep(state, local)
            interior = (batch,)
        state, root = backward(state, (root_blocks, *jax.tree.map(lambda x: x[0], weights)))
        suffix = (jnp.stack(peeled[::-1]),) if peeled else ()
        result = jnp.concatenate((root[None], *interior, *suffix))
        if hoist_inv:
            result = bt.contract('mpq,mlqb->mlpb', si_arr, result)
    else:
        reverse = [(blocks[i], *(None if x is None else x[i] for x in weights))
                   for i in range(length - 1, -1, -1)]
        state, result = tdvp.sweep_sites(backward, state, reverse, scan=True)
        result = tuple(reversed(result))
    centers, overlap, log_trace = state
    return centers, result, overlap, log_trace


def advance_gaussian_arm(centers, arm, gates, charges, cap=16, *, bundle=None,
                         heads=None, exact='e0', metric=None, hermitian=True):
    """Advance all conditional branches and perform one joint cut at each mode."""
    mode, vec = _split_exact_arg(exact)
    transform, inverse = normalized_maps(metric, len(arm))
    return _advance_gaussian_arm_jit(
        centers, arm, gates, charges, cap, bundle, heads, mode, vec, transform, inverse,
        hermitian=hermitian,
    )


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
    a_l, p_l, p_r, a_r = theta.shape
    matrix = theta.reshape(a_l * p_l, p_r * a_r)
    left = None if t_left is None else jnp.outer(t_left, trace_vec_l).reshape(-1).conj()
    right = None if t_right is None or trace_vec_r is None else jnp.outer(trace_vec_r, t_right).reshape(-1)
    weight = None
    if b_tensor is not None:
        reading = bt.contract('lpk,kr->lpr', b_tensor, transfer)
        weight = head @ reading.reshape(reading.shape[0], p_r * a_r)
    q, r = bt._cut_left(matrix, cap, include=left, action=right, weight=weight)
    next_trace = None if left is None else q.T @ left.conj()
    return q.reshape(a_l, p_l, -1), r.reshape(-1, p_r, a_r), next_trace


@partial(jax.jit, static_argnames=('cap',))
def _split_rl(theta, trace_vec, t_right, cap, b_tensor=None, head=None, transfer=None):
    al, p1, p2, ar = theta.shape
    t_col = None if trace_vec is None else jnp.outer(trace_vec.astype(theta.dtype), t_right).reshape(-1)
    if b_tensor is not None:
        reading = jnp.einsum('lpk,kr->lpr', b_tensor.astype(theta.dtype), transfer)
        weight = head.astype(theta.dtype) @ reading.reshape(reading.shape[0], p2 * ar)
    else:
        reading, weight = None, None
    us, vh = bt._cut(theta.reshape(al * p1, p2 * ar), cap, exact=t_col, weight=weight)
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
    theta = tuple(bt.contract('apb,br->apr', br, ce) for br, ce in zip(br_j_tuple, cur_centers))
    phys, new_r = theta[0].shape[1:]
    matrix, unpack = _branch_matrix(theta, charges, hermitian=True)
    t_col = None if trace_vec is None else jnp.outer(trace_vec, t_right).reshape(-1)
    reading = None if b_tensor is None else bt.contract('lpk,kr->lpr', b_tensor, transfer)
    weight = None if head is None else head @ reading.reshape(reading.shape[0], -1)
    # When the local physical basis fits, keeping its original coordinates is lossless.
    if matrix.shape[1] <= min(cap, matrix.shape[0]):
        q = jnp.eye(matrix.shape[1], dtype=matrix.dtype)
        centers = tuple(v.reshape(v.shape[0], -1) for v in theta)
    else:
        left, q = bt._cut(matrix, cap, exact=t_col, weight=weight)
        centers = unpack(left)
    tensor = q.reshape(q.shape[0], phys, new_r)
    next_t = None if t_col is None else q @ t_col
    next_overlap = None if reading is None else bt.contract('lpr,spr->ls', reading, tensor.conj())
    return centers, tensor, next_t, next_overlap


def _tdvp2_branch(psi, mpo, trace_rows, dt, cap=16, krylov_dim=10, *,
                  t_rights, tr_rights, bundle=None, heads=None, t_left_init=None):
    """Evolve one branch with the shared isometric suffix of the incoming arm."""
    m = len(psi)
    dtype = psi[0].dtype
    has_trace = trace_rows is not None
    weighted = bundle is not None
    t_rights = jax.tree.map(lambda v: v.astype(dtype), t_rights)
    tr_rights = jax.tree.map(lambda v: v.astype(dtype), tr_rights)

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
            trace_rows[j] if has_trace else None,
            t_left,
            trace_rows[j + 1] if has_trace else None,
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
            trace_rows[j + 1] if has_trace else None,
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
    )


def coupled_steps(bath, duration):
    """Bind forward and adjoint branch evolution for a fixed bath and time step."""
    operators = bath['mpos']
    duration = jnp.asarray(duration, dtype=operators[0][0].real.dtype)
    if len(bath['dims']) == 1:
        operators = {q: jax_expm(duration * cores[0][0, :, :, 0]) for q, cores in operators.items()}
        adjoints = {q: gate.conj().T for q, gate in operators.items()}

        def step(gates, charge, psi, trace_rows, **cut):
            return [bt.contract('apb,qp->aqb', psi[0], gates[charge])]
    else:
        adjoints = bath['adj_mpos']

        def step(mpos, charge, psi, trace_rows, **cut):
            return _tdvp2_branch(psi, mpos[charge], trace_rows, duration, **cut)

    return partial(step, operators), partial(step, adjoints)


def advance_coupled_arm(centers, arm, branch_step, trace_vecs, charges, cap=16,
                        tdvp_cap=16, krylov_dim=10, bundle=None, heads=None,
                        root_t_lefts=None):
    """Coupled-arm 2-site Arnoldi TDVP + BT compression (`trace_vecs=None` runs unconstrained SVD)."""
    m = len(arm)
    trace_rows = evaluation_rows(trace_vecs)
    has_trace = trace_rows is not None
    weighted = bundle is not None
    # All charge branches share the exact same suffix `arm[1:]`; compute right contractions once.
    shared_t_rights = [None] * m
    if has_trace:
        shared_t_rights[m - 1] = jnp.ones((1,), dtype=arm[-1].dtype)
        for j in range(m - 1, 1, -1):
            shared_t_rights[j - 1] = jnp.einsum('apb,p,b->a', arm[j], trace_rows[j].astype(arm[j].dtype), shared_t_rights[j])
    shared_tr_rights = [None] * m
    if weighted:
        shared_tr_rights[m - 1] = jnp.ones((bundle[-1].shape[-1], 1), dtype=arm[-1].dtype)
        for j in range(m - 1, 1, -1):
            reading = jnp.einsum('lpk,kr->lpr', bundle[j].astype(arm[j].dtype), shared_tr_rights[j])
            shared_tr_rights[j - 1] = jnp.einsum('lpr,spr->ls', reading, arm[j].conj())

    branch_mps = []
    for idx, (center, q) in enumerate(zip(centers, charges)):
        c0 = bt.contract('ra,apb->rpb', center, arm[0])
        psi_q = [c0] + [a.astype(c0.dtype) for a in arm[1:]]
        tl_init = None if (not has_trace or root_t_lefts is None) else root_t_lefts[idx]
        psi_q = branch_step(
            q, psi_q, trace_rows, cap=tdvp_cap, krylov_dim=krylov_dim,
            bundle=bundle, heads=heads, t_left_init=tl_init,
            t_rights=shared_t_rights, tr_rights=shared_tr_rights,
        )
        for j in range(m - 1):
            psi_q[j], psi_q[j + 1] = _left_qr_step(psi_q[j], psi_q[j + 1])
        branch_mps.append(psi_q)

    cur_centers = tuple(jnp.ones((psi[-1].shape[-1], 1), dtype=psi[-1].dtype) for psi in branch_mps)
    updated = [None] * m
    t_right = jnp.ones((1,), dtype=arm[-1].dtype) if has_trace else None
    transfer = jnp.ones((bundle[-1].shape[-1], 1), dtype=jnp.result_type(arm[-1], bundle[-1])) if weighted else None

    for j in range(m - 1, -1, -1):
        br_j = tuple(psi[j] for psi in branch_mps)
        cur_centers, updated[j], t_right, transfer = _compress_coupled_site(
            br_j, cur_centers, trace_rows[j] if has_trace else None, t_right, charges, cap,
            b_tensor=(bundle[j] if weighted else None),
            head=(heads[j] if weighted else None),
            transfer=transfer,
        )

    if has_trace:
        cur_centers, updated[0], transfer, log_tau = _align_root_covector(cur_centers, updated[0], t_right, transfer)
    else:
        log_tau = jnp.zeros((), dtype=updated[0].real.dtype)
    return cur_centers, tuple(updated), transfer, log_tau
