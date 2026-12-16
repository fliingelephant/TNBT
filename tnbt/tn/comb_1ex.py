"""Single-exciton Hermitian sparse comb TN, MPO, 1-site TDVP+CBE, BT compression, and readout."""
from functools import lru_cache, partial
import math
from inspect import Parameter, signature

import jax
import jax.numpy as jnp
import numpy as np

from tnbt import bath, bt
from tnbt.basis import evaluation_rows
from tnbt.evolve import tdvp, tebd
from tnbt.observability import provenance, quadrature, sampling_info, trajectories
from tnbt.tn import arm as arm_ops, comb

SWAP = (0, 2, 1, 3)
PAIRS = tuple((a, b) for a in range(4) for b in range(4) if a & b == a)


# ---------------------------------------------------------------------------
# 1. Hermitian block packing, state/observable builders, and canonicalization
# ---------------------------------------------------------------------------

def _pack(blocks, axis, real=False):
    keys = [key for key in sorted(blocks)
            if not real or key <= (SWAP[key[0]], SWAP[key[1]])]
    paired = real and any(key != (SWAP[key[0]], SWAP[key[1]]) for key in keys)
    scale = math.sqrt(2.0) if paired else 1.0
    inverse = 1.0 / scale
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


@jax.jit
def _seed_spectrum(matrix, tol):
    matrix = matrix.astype(jnp.result_type(matrix, 0j))
    h = 0.5 * (matrix + matrix.conj().T)
    values, vectors = jnp.linalg.eigh(h)
    nonzero = jnp.abs(values) > tol * jnp.max(jnp.abs(values))
    return h.diagonal().real, values, vectors, nonzero


@jax.jit
def _seed_site(diagonal, values, vectors, indices, site):
    if indices.size:
        v = vectors[site, indices]
        lv = values[indices] * v
    else:
        v = lv = jnp.zeros(1, dtype=vectors.dtype)
    return (diagonal[site].reshape(1, 1, 1), v.conj().reshape(1, 1, -1),
            v.reshape(1, 1, -1), lv.reshape(-1, 1, 1), lv.conj().reshape(-1, 1, 1))


def matrix_network(matrix, tol=None):
    """Encode a Hermitian matrix in the supported single-exciton sectors."""
    matrix = jnp.asarray(matrix)
    n = matrix.shape[0]
    rtol = n * jnp.finfo(jnp.result_type(matrix, 0j)).eps if tol is None else tol
    diagonal, values, vectors, nonzero = _seed_spectrum(matrix, rtol)
    indices = jnp.asarray(np.flatnonzero(jax.device_get(nonzero)))
    one = jnp.ones((1, 1, 1), dtype=values.dtype)
    eye = jnp.eye(max(1, indices.size), dtype=vectors.dtype)[:, None, :]
    roots = []
    for i in range(n):
        pop, bra, ket, end_bra, end_ket = _seed_site(diagonal, values, vectors, indices, i)
        root = {(0, 3): pop}
        if i + 1 < n:
            root.update({(0, 0): one, (0, 1): bra, (0, 2): ket})
        if i:
            root.update({(3, 3): one, (1, 3): end_bra, (2, 3): end_ket})
        if 0 < i < n - 1:
            root.update({(1, 1): eye, (2, 2): eye})
        roots.append(root)
    return roots


@partial(jax.jit, static_argnames=('sites', 'dtype'))
def shadow_observable_network(key, sites, dtype=float):
    """Traceless unit-modulus 2-design observable directly as a bond-dim-1 comb MPS."""
    k_phase, k_perm, k_sign = jax.random.split(key, 3)
    phases = jnp.exp(1j * jax.random.uniform(k_phase, (sites,), maxval=2.0 * math.pi, dtype=dtype))
    if sites <= 1:
        diags = jnp.zeros((sites,), dtype=dtype)
    elif sites % 2 == 0:
        val = math.sqrt((sites - 1.0) / sites)
        base = jnp.concatenate((jnp.full(sites // 2, val, dtype=dtype), jnp.full(sites // 2, -val, dtype=dtype)))
        diags = jax.random.permutation(k_perm, base)
    else:
        half = sites // 2
        a = math.sqrt((sites + 1.0) / sites)
        b = (sites - 1.0) / math.sqrt(sites * (sites + 1.0))
        base = jnp.concatenate((jnp.full(half, a, dtype=dtype), jnp.full(half + 1, -b, dtype=dtype)))
        sign = jnp.where(jax.random.bernoulli(k_sign), 1.0, -1.0)
        diags = sign * jax.random.permutation(k_perm, base)
    one_r = jnp.ones((1, 1, 1), dtype=dtype)
    one_c = jnp.ones((1, 1, 1), dtype=phases.dtype)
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


def shadow_observables(sites, count=2, seed=0, dtype=float):
    """Build `count` independent traceless unit-modulus 2-design observable comb MPSs."""
    return [shadow_observable_network(jax.random.key(seed + idx), sites, dtype) for idx in range(count)]


def _physical_mask(root, layout, space, axis):
    """Pack the supported parent and bath coordinates in Hermitian block order."""
    if space is None:
        return None
    pieces = []
    for (l, r), _, paired in layout:
        leg = l if axis == 0 else r
        a = root[l, r]
        parent = jnp.arange(a.shape[0 if axis == 0 else -1]) < space.parents[leg >> 1, leg & 1]
        arm = jnp.ones(a.shape[1], dtype=bool) if space.arm is None else space.arm
        mask = (parent[:, None] & arm) if axis == 0 else (arm[:, None] & parent)
        pieces.extend([mask.ravel()] * (2 if paired else 1))
    return jnp.concatenate(pieces)


@partial(jax.jit, static_argnames=('cap', 'exact', 'budget'))
def split_right(a, cap=math.inf, *, exact='e0', prefix_sites=1, full=None, budget=0, proposed=None):
    """Left-orthogonalize each symmetry sector on its supported physical space."""
    aa, c = ({}, {}) if proposed is None else (dict(proposed[0]), dict(proposed[1]))
    for charge in sorted({key[1] for key in a} - {2}):
        space = full.get(charge) if full is not None else None
        if proposed is not None and space is None:
            continue
        blocks = {key: value.reshape(-1, value.shape[-1])
                  for key, value in a.items() if key[1] == charge}
        real = charge in (0, 3)
        matrix, layout, inverse = _pack(blocks, 0, real=real)
        mask = _physical_mask(a, layout, space, 0)
        rotate_trace = exact is not None and charge == 3 and (3, 3) in blocks
        if rotate_trace:
            offset = 0
            for key, size, paired in layout:
                if key == (3, 3):
                    prefix_row = offset
                offset += size * (2 if paired else 1)
            sites = jnp.asarray(prefix_sites, dtype=matrix.real.dtype)
            sine, cosine = jnp.sqrt(1 / sites), jnp.sqrt((sites - 1) / sites)
            matrix = _givens(matrix, prefix_row, sine, cosine, 0)

        def factor():
            if proposed is None:
                return bt.cut(matrix.conj().T, cap, exact=exact if real else None,
                              active=True)
            basis, bond = proposed
            cols = {k: basis[k].reshape(-1, basis[k].shape[-1]) for k in blocks}
            q, _, _ = _pack(cols, 0, real=real)
            if rotate_trace:
                q = _givens(q, prefix_row, sine, cosine, 0)
            return bond[charge].conj().T, q.conj().T

        left, right = comb.physical_frame(matrix.conj().T, mask, space, budget, factor)
        q, r = right.conj().T, left.conj().T
        if rotate_trace:
            q = _givens(q, prefix_row, sine, -cosine, 0)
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


@partial(jax.jit, static_argnames=('cap', 'exact', 'budget'))
def split_left(b, cap=math.inf, *, exact='e0', suffix_sites=1, weights=None, full=None, budget=0):
    """Right-orthogonalize each symmetry sector in the outgoing weighted metric."""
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
            sites = jnp.asarray(suffix_sites, dtype=matrix.real.dtype)
            sine = jnp.sqrt(1.0 / sites)
            cosine = jnp.sqrt((sites - 1.0) / sites)
            matrix = _givens(matrix, pop_col, cosine, sine, 1)
            if weight is not None:
                weight = _givens(weight, pop_col, cosine, sine, 1)
        blk_exact = exact if (exact is not None and charge in (0, 3)) else None
        space = full.get(charge) if full is not None else None
        mask = _physical_mask(b, layout, space, 1)
        left, right = comb.physical_frame(matrix, mask, space, budget, lambda:
            bt._cut(matrix, cap, exact=blk_exact, weight=weight, active=True))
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


@partial(jax.jit, static_argnames=('right',))
def _cut_widths(iso, *, right):
    """Dimensions of the occupied sector frames, including protected trace rows."""
    active = {}
    for (l, r), tensor in iso.items():
        q = r if right else l
        if q != 2:
            supported = jnp.any(tensor != 0, axis=(0, 1) if right else (1, 2))
            active[q] = supported if q not in active else active[q] | supported
    return jnp.stack([jnp.maximum(1, active[q].sum()) for q in sorted(active)])


def _compact_cut(pair, *, right):
    """Admit an eager seed with its actual sector dimensions before generator sampling."""
    iso, bond = pair if right else pair[::-1]
    counts = np.asarray(_cut_widths(iso, right=right))
    widths = dict(zip(sorted(set(bond) - {2}), counts))
    if 1 in widths:
        widths[2] = widths[1]
    if all(b.shape[0 if right else 1] == widths[q] for q, b in bond.items()):
        return pair
    iso = {(l, r): v[..., :widths[r]] if right else v[:widths[l]] for (l, r), v in iso.items()}
    bond = {q: v[:widths[q]] if right else v[:, :widths[q]] for q, v in bond.items()}
    return (iso, bond) if right else (bond, iso)


def canonicalize(roots, cap=math.inf, *, exact='e0', arm_dims=None):
    """Admit a Hermitian seed at site zero on its supported virtual space."""
    n = len(roots)
    return comb.canonicalize(
        roots,
        lambda i, a: _compact_cut(split_right(a, exact=exact, prefix_sites=i+1), right=True),
        lambda i, a: _compact_cut(split_left(a, cap, exact=exact, suffix_sites=n-i), right=False),
        absorb_left, absorb_right, arm_dims=arm_dims,
    )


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
def leave_arm(root, factors, centers, actions=None, log_tau=0.):
    charges = tuple(sorted({right - left for left, right in root} - {2}))
    current = dict(zip(charges, centers))
    result = {}
    for key, factor in factors.items():
        charge = key[1] - key[0]
        center = current[charge]
        if actions is None:
            matrix = bt.contract('ab,bc->ac', factor, center)
        else:
            # The constrained column is the original center acting on the transported
            # covector. Passing this small action through QR loses relative accuracy.
            active = jnp.isfinite(log_tau)
            action = actions[charge] if jnp.iscomplexobj(center) else actions[charge].real
            traced = bt.contract('aib,i->ab', root[key], action).ravel()
            traced = traced * jnp.exp(-jnp.where(active, log_tau, 0))
            first = jnp.where(active, traced, bt.contract('ab,b->a', factor, center[:, 0]))
            matrix = jnp.concatenate((first[:, None], bt.contract('ab,bc->ac', factor, center[:, 1:])), axis=1)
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
    _, covector = arm_ops._split_exact_arg(exact)
    actions = arm_ops.transported_functional(arm, gates, covector) if exact is not None else None
    return leave_arm(root, factors, centers, actions, log_tau), updated, transfer, log_tau


def update_coupled_arm(root, arm, branch_step, trace_vecs, cap=16, *, tdvp_cap=None,
                       krylov_dim=10, bundle=None, heads=None):
    charges = tuple(sorted({right - left for left, right in root} - {2}))
    factors, centers = enter_arm(root)
    t_cap = cap if tdvp_cap is None else tdvp_cap
    centers, updated, transfer, log_tau = arm_ops.advance_coupled_arm(
        centers, arm, branch_step, trace_vecs, charges, cap=cap,
        tdvp_cap=t_cap, krylov_dim=krylov_dim, bundle=bundle, heads=heads,
    )
    return leave_arm(root, factors, centers), updated, transfer, log_tau


@jax.jit
def _trace_root(root, coordinate=None, log_scale=0.):
    """Evaluate one site's bath leg in the given or trace-anchored frame."""
    if coordinate is None:
        scale = jnp.exp(log_scale)
        return {key: tensor[:, 0, :] * scale for key, tensor in root.items()}
    return {key: bt.contract('aib,i->ab', tensor, coordinate) for key, tensor in root.items()}


def output_frame(roots, arms=None, trace_vec=None, log_taus=None):
    """Contract bath legs at each site, using the transported trace when anchored."""
    if arms is None:
        scales = (0.,) * len(roots) if log_taus is None else log_taus
        return [_trace_root(root, log_scale=scale) for root, scale in zip(roots, scales)]
    rows = trace_vec if isinstance(trace_vec, (list, tuple)) else (trace_vec,) * len(roots)
    return [_trace_root(root, arm_ops.contract_arm(chain, evaluation_rows(row)))
            for root, chain, row in zip(roots, arms, rows)]


@partial(jax.jit, static_argnames=('diagonal_only',))
def contract_matrix(frame, *, diagonal_only=False):
    """Recover the density matrix from its two ordered coherence insertions."""
    widths = [1] * 4
    for root in frame:
        for (l, r), a in root.items():
            widths[l] = max(widths[l], a.shape[0])
            widths[r] = max(widths[r], a.shape[1])
    dtype = next(iter(frame[0].values())).real.dtype

    def channel(l, r):
        shape = (widths[l], widths[r])
        empty = jnp.zeros(shape, dtype=dtype)
        blocks = []
        for root in frame:
            if (l, r) in root:
                matrix = root[l, r]
                if matrix.shape != shape:
                    matrix = jnp.pad(matrix, ((0, shape[0] - matrix.shape[0]), (0, shape[1] - matrix.shape[1])))
                blocks.append(matrix)
            else:
                blocks.append(empty)
        return jnp.stack(blocks)

    left = comb.prefixes(channel(0, 0))
    right = comb.prefixes(channel(3, 3).swapaxes(1, 2), reverse=True)
    diagonal = jnp.einsum('sa,sab,sb->s', left, channel(0, 3), right)
    if diagonal_only:
        return diagonal

    def coherence(q):
        starts = jnp.einsum('sa,sab->sb', left, channel(0, q))
        ends = jnp.einsum('sab,sb->sa', channel(q, 3), right)
        return comb.coherences(starts, channel(q, q), ends)

    return jnp.diag(diagonal).astype(jnp.result_type(diagonal, 0j)) + coherence(1).T + coherence(2)


@jax.jit
def observe(frame, rotation):
    """Boundary electronic density matrix `U rho U^H`."""
    rho = contract_matrix(frame)
    return rotation @ rho @ rotation.T.conj()


@jax.jit
def observe_interior(roots, arms, frame, coherence_rows, pre, post):
    """Apply the entrance rotation and evaluate the bath at an interior output time."""
    n = len(roots)
    sites = zip(jnp.arange(n), roots, arms, frame, coherence_rows, pre.T)

    def step(carry, data):
        site, root, arm, ordinary, rows, phase = data
        coherence = arm_ops.contract_arm(arm, rows)
        traces = jnp.stack((coherence, coherence.conj()))
        following = {}
        for (left, right), tensor in root.items():
            if left not in carry:
                continue
            state = carry[left]
            pop = ordinary[left, right]
            bra, ket = bt.contract('aib,ci->cab', tensor, traces)
            # The bath sees a coherence only on the row or column of this site.
            # At their intersection ket and bra are excited together.
            value = bt.contract('ija,ab->ijb', state, pop)
            diagonal = value[site, site]
            value = value.at[site, :].set(state[site, :] @ ket)
            value = value.at[:, site].set(state[:, site] @ bra)
            value = value.at[site, site].set(diagonal)
            if (right - left) & 2:
                value = value * phase[:, None, None]
            if (right - left) & 1:
                value = value * phase.conj()[None, :, None]
            following[right] = following[right] + value if right in following else value
        return following, None

    boundary = {0: jnp.ones((n, n, 1), dtype=pre.dtype)}
    end, _ = tdvp.sweep_sites(step, boundary, sites, scan=True)
    return post @ end[3][:, :, 0] @ post.T.conj()


# ---------------------------------------------------------------------------
# 3. Single-exciton MPO & 1-site TDVP + square-root CBE + backbone BT
# ---------------------------------------------------------------------------

def build_mpo(hamiltonian, tol=None):
    """Exact SVD-compressed single-particle MPO for Hermitian `H_e` (cm^-1)."""
    h = np.asarray(hamiltonian)
    h = h * bath.CM_TO_RAD_FS
    n = h.shape[0]
    h = h - (np.trace(h).real / n) * np.eye(n, dtype=h.dtype)
    one = jnp.ones((1, 1), dtype=h.real.dtype)
    factors = comb.hopping_mpo_factors(h, tol=tol)

    sites = []
    for s, (r_prev, r_next, start, passed, finish) in enumerate(factors):
        w = {}
        if s < n - 1:
            w[0, 0] = one
        if s > 0:
            w[3, 3] = one
        w[0, 3] = jnp.asarray([[h[s, s].real]], dtype=h.real.dtype)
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
    inv_sqrt_n = jnp.reciprocal(jnp.sqrt(jnp.asarray(n_sites, dtype=root[0, 3].dtype)))
    w00 = jnp.sqrt(jnp.asarray(n_sites - 1 - site, dtype=root[0, 3].dtype)) * inv_sqrt_n
    w03 = inv_sqrt_n
    w33 = jnp.sqrt(jnp.asarray(site, dtype=root[0, 3].dtype)) * inv_sqrt_n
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
    inv_sqrt_n = jnp.reciprocal(jnp.sqrt(jnp.asarray(n_sites, dtype=bond[0].dtype)))
    w0 = jnp.sqrt(jnp.asarray(n_sites - left_sites, dtype=bond[0].dtype)) * inv_sqrt_n
    w3 = jnp.sqrt(jnp.asarray(left_sites, dtype=bond[0].dtype)) * inv_sqrt_n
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
            per_l[l_out] = jnp.zeros((row_shapes[l_out], n_cols), dtype=jnp.result_type(r_blocks[0], 0j)) if acc is None else acc
        if not any_hit:
            continue
        if m_mid in (1, 2):
            f_r = _right_hop_factor(root_r, w_r, env_r_next, q_out, r_in)
            if f_r is None:
                continue
            per_l = {l_out: mat @ f_r for l_out, mat in per_l.items()}
        cand_groups.append((m_mid, per_l))
    return cand_groups


def _generator_probes(sectors, bond, mpo_width, real_dtype, complex_dtype):
    """Test streams for eligible sectors only, indexed by the oriented physical cut.

    Each of at most four commutator terms contributes at most one hopping
    channel width times one bond. Complete physical frames need no sketch.
    """
    columns = 4 * mpo_width * bond
    streams = [{} for _ in sectors]
    with jax.ensure_compile_time_eval():
        for complex_sector, dtype in ((False, real_dtype), (True, complex_dtype)):
            positions = [(p, q) for p, charges in enumerate(sectors) for q in charges
                         if (q == 1) == complex_sector]
            if positions:
                seeds = jnp.asarray([17 * p + q for p, q in positions], dtype=jnp.uint32)
                samples = tdvp.gaussian_probes(seeds, columns, bond, dtype)
                for (p, q), sample in zip(positions, samples):
                    streams[p][q] = sample
    return tuple(streams)


def _trial_charges(charges, full):
    return tuple(q for q in sorted(set(charges) - {2}) if not (full and q in full and full[q].certain))


def expand_bond_cbe(root_l, root_r, w_l, w_r, env_l, env_r_next, cap, k_exp, prefix_sites=1, exact='e0', full=None, selected=None, probes=None):
    """Select the cut frame before enriching it from the represented generator action."""
    sectors = _trial_charges((r for _, r in root_l), full)
    if selected is None:
        selected = split_right(root_l, exact=exact, prefix_sites=prefix_sites, full=full, budget=cap)
        center = root_l
    else:
        center = absorb_right(*selected) if sectors else None
    if not sectors:
        return selected
    return _enrich_frame(center, root_r, w_l, w_r, env_l, env_r_next, *selected, cap + k_exp, prefix_sites, sectors, probes)


@partial(jax.jit, static_argnames=('capacity', 'sectors'))
def _enrich_frame(root_l, root_r, w_l, w_r, env_l, env_r_next, q_root, c_base, capacity, prefix_sites, sectors, probes):
    aa, c = dict(q_root), dict(c_base)
    for charge in sectors:
        blocks = {key: value.reshape(-1, value.shape[-1])
                  for key, value in q_root.items() if key[1] == charge}
        real_bond = charge in (0, 3)
        q_l, layout, inverse = _pack(blocks, 0, real=real_bond)
        r = c_base[charge]

        rows_q = q_l.shape[0]
        def generator():
            row_keys = tuple(sorted({key[0] for key in blocks}))
            cand_cols = []
            if real_bond:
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
            return cand, None
        sample = (partial(jax.random.normal, jax.random.key(charge + 17 * prefix_sites))
                  if probes is None else partial(tdvp.sketch_from, probes[charge]))
        q_l, r = tdvp.expand_frame(q_l, r, generator, capacity, sample)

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


def _bind_expander(hook):
    """Bind the optional cut geometry and selected return factors at the API boundary."""
    if hook is None:
        return None, False
    params = signature(hook).parameters
    keywords = {p.name for p in params.values()
                if p.kind in (Parameter.KEYWORD_ONLY, Parameter.POSITIONAL_OR_KEYWORD)}
    arbitrary = any(p.kind == Parameter.VAR_KEYWORD for p in params.values())
    accepts_full = arbitrary or 'full' in keywords
    accepts_selected = arbitrary or 'selected' in keywords
    if accepts_full and accepts_selected:
        return hook, True

    def expand(left, right, w_l, w_r, el, er, cap, extra, prefix, *, exact, full, selected=None):
        options = {'full': full} if accepts_full else {}
        if selected is not None:
            options['selected'] = selected
        proposal = hook(left, right, w_l, w_r, el, er, cap, extra, prefix, exact=exact, **options)
        if full and not accepts_full:
            # The hook supplies a trial on truncated sectors. The adapter binds
            # every complete sector in its physical frame, including trace rotation.
            return split_right(left, exact=exact, prefix_sites=prefix, full=full,
                               budget=cap, proposed=proposal)
        return proposal

    return expand, accepts_selected


@jax.jit
def _reflect_site(site):
    """Prefix charges of the reversed chain are complementary suffix charges."""
    return {(3 - r, 3 - l): v.swapaxes(0, -1) for (l, r), v in site.items()}


@jax.jit
def _reflect_bond(bond):
    return {3 - q: c.T for q, c in bond.items()}


def _advance_tdvp(
    roots, duration_fs, center, cap=16, *, mpo, expansion, k_exp, krylov_dim, n_substeps,
    back_bundle=None, arm_transfers=None, exact='e0', arm_support=None, prepare_probes=_generator_probes,
):
    """Symmetric TDVP with a prepared expansion operation and cut geometry."""
    expander, accepts_selected = expansion
    n = len(roots)
    if n == 1:
        return list(roots)
    n_arr = jnp.asarray(n, dtype=jnp.int64)
    idx_arr = [jnp.asarray(i, dtype=jnp.int64) for i in range(n + 1)]
    use_bt = back_bundle is not None and arm_transfers is not None
    back_tensors, back_heads = back_bundle if use_bt else (None, None)

    cbe = expander is not None and k_exp > 0
    widths = tuple(next(iter(r.values())).shape[1] for r in roots)
    sides = comb.physical_sides(widths, arm_support, (1,1), cap) if cbe else (({}, {}),) * n
    left_sides = [{2*k+b: space for (k,b), space in left.items()} for left, _ in sides]
    right_sides = [{2*k+b: space for (k,b), space in right.items()} for _, right in sides]

    if cbe and expander is expand_bond_cbe:
        local = next(iter(roots[0].values()))
        incoming = max(max(v.shape[0], v.shape[-1]) for site in roots for v in site.values())
        # Lossless transport, reverse admission and forward admission can each append
        # one protected row to a sector before the first budgeted return.
        rank = max(cap + k_exp, max(cap + 1, incoming) + 3)
        mpo_width = max(max(v.shape) for site in mpo for v in site.values())
        sectors = [()]
        for prefix in range(1, n):
            left, right = prefix - 1, n - prefix
            forward = _trial_charges((r for _, r in roots[left]), left_sides[left])
            backward = _trial_charges((3 - l for l, _ in roots[right]),
                                      {3 - q: side for q, side in right_sides[right].items()})
            sectors.append(tuple(sorted(set(forward).union(backward))))
        probes = prepare_probes(tuple(sectors), rank, mpo_width, local.real.dtype, jnp.result_type(local, 0j))
        expand_at = tuple(partial(expander, probes=site) for site in probes)
    else:
        expand_at = (expander,) * (n + 1)

    def move_left(s, left, right):
        b, q = split_left(right, exact=exact, suffix_sites=idx_arr[n-s], full=right_sides[s], budget=cap)
        return absorb_right(left,b), q

    def move_right(s, left, right):
        q, b = split_right(left, exact=exact, prefix_sites=idx_arr[s+1], full=left_sides[s], budget=cap)
        return q, absorb_left(b,right)

    def _split_or_expand(s, r_l, r_r, el, er_next):
        if expander is not None and k_exp > 0:
            return expand_at[s + 1](r_l, r_r, mpo[s], mpo[s + 1], el, er_next, cap, k_exp, idx_arr[s + 1], exact=exact, full=left_sides[s])
        return split_right(r_l, exact=exact, prefix_sites=idx_arr[s + 1])

    def expand_left(s, left, right, el, er, selected=None):
        left_env = {(3 - a, 3 - b): v for (a, b), v in er.items()}
        right_env = {(3 - a, 3 - b): v for (a, b), v in el.items()}
        reflected = {3-q: comb.PhysicalSide(v.count, {(1-k,1-b): p for (k,b),p in v.parents.items()},
                                             v.arm, v.certain, v.static_size) for q,v in right_sides[s].items()}
        iso, bond = expand_at[n - s](
            _reflect_site(right), _reflect_site(left), _reflect_site(mpo[s]), _reflect_site(mpo[s - 1]),
            left_env, right_env, cap, 0, idx_arr[n - s], exact=exact, full=reflected, selected=selected,
        )
        return _reflect_bond(bond), _reflect_site(iso)

    def return_cut(s, left, right, weight, el, er):
        bond, iso = split_left(right, cap=cap, exact=exact, suffix_sites=idx_arr[n - s],
                               weights=weight, full=right_sides[s], budget=cap)
        if cbe and accepts_selected:
            selected = _reflect_site(iso), _reflect_bond(bond)
            return expand_left(s, left, right, el, er, selected)
        return bond, iso

    return tdvp.make_1site_sweep(
        shift_left_fn=move_left,
        update_left_env_fn=lambda s, el, r: update_left_env(el, r, mpo[s]),
        update_right_env_fn=lambda s, er, r: update_right_env(er, r, mpo[s]),
        evolve_site_fn=lambda s, r, el, er, dt: evolve_site(r, el, mpo[s], er, dt, idx_arr[s], n_arr, krylov_dim, exact=exact),
        split_or_expand_right_fn=_split_or_expand,
        evolve_bond_fn=lambda b, c, el, er, dt: evolve_bond(c, el, er, dt, idx_arr[b], n_arr, krylov_dim, exact=exact),
        absorb_left_fn=absorb_left,
        return_cut_fn=return_cut,
        absorb_right_fn=absorb_right,
        prep_weight_fn=(lambda s, tb, _: backbone_step_prep(back_tensors[s], back_heads[s], arm_transfers[s], tb)) if use_bt else None,
        carry_back_fn=backbone_carry if use_bt else None,
        shift_right_fn=move_right,
        pre_expand_left_fn=expand_left if cbe else None,
    )(roots, duration_fs, center, n_substeps=n_substeps, edge={},
      transfer={3: jnp.ones((1, 1), dtype=roots[-1][0, 3].dtype)} if use_bt else None)


def apply_tdvp(roots, mpo, duration_fs, center, cap=16, *, k_exp=2, krylov_dim=6, n_substeps=1,
               expander=expand_bond_cbe, back_bundle=None, arm_transfers=None, exact='e0', arm_support=None):
    """Advance a single-exciton comb under a supplied electronic MPO."""
    return _advance_tdvp(
        roots, duration_fs, center, cap, mpo=mpo, expansion=_bind_expander(expander),
        k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=n_substeps, back_bundle=back_bundle,
        arm_transfers=arm_transfers, exact=exact, arm_support=arm_support,
    )


def make_tdvp_propagator(hamiltonian, *, k_exp=2, krylov_dim=6, n_substeps=1,
                         expander=expand_bond_cbe, tol=None):
    """Prepare the electronic MPO and bind its expansion hook.

    The hook returns (left isometry, bond) from the two sites, their MPO tensors,
    the exterior environments, the rank budget, the expansion width, the prefix
    length, and the keyword exact. It may accept full to use complete physical
    sectors directly. A hook that accepts selected can enrich the existing
    weighted return factors within the remaining rank budget.
    """
    # Numeric probes belong to this electronic model and its chosen rank budgets.
    return partial(_advance_tdvp, mpo=build_mpo(hamiltonian, tol=tol), expansion=_bind_expander(expander),
                   k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=n_substeps,
                   prepare_probes=lru_cache(maxsize=4)(_generator_probes))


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
def _pair_gate_swap(root_l, root_r, phi, cap, exact, center_right, prefix_sites, suffix_sites, swap=True,
                    *, right_weights=None):
    """Apply the two-site hopping unitary, optionally swap, and split in the chosen direction.

    A right-isometric split can use square-root weights in the outgoing Hermitian sector coordinates.
    """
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
        weight = None if right_weights is None else right_weights[m]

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
                    sites_f = jnp.asarray(suffix_sites, dtype=mat.dtype)
                    sine, cosine = jnp.sqrt(1.0 / sites_f), jnp.sqrt((sites_f - 1.0) / sites_f)
                    mat = _givens(mat, pop_col, cosine, sine, 1)
                    if weight is not None:
                        weight = _givens(weight, pop_col, cosine, sine, 1)
                q_l, r_fac = bt._cut(mat, cap=cap, exact=exact, weight=weight)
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
                    sites_f = jnp.asarray(prefix_sites, dtype=mat.dtype)
                    sine, cosine = jnp.sqrt(1.0 / sites_f), jnp.sqrt((sites_f - 1.0) / sites_f)
                    mat = _givens(mat, prefix_row, sine, cosine, 0)
                r_t, q_lt = bt.cut(mat.T, cap=cap, exact=exact)
                q_l, r_fac = q_lt.T, r_t.T
                if rotate_trace:
                    q_l = _givens(q_l, prefix_row, sine, -cosine, 0)
            else:
                q_l, r_fac = bt._cut(mat, cap=cap, exact=exact, weight=weight)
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
                q_l, r_fac = bt._cut(mat, cap=cap, weight=weight)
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
    h = np.asarray(hamiltonian)
    n = h.shape[0]
    h_shift = h - (np.trace(h).real / n) * np.eye(n, dtype=h.dtype)
    diag_rad = h_shift.diagonal().real * bath.CM_TO_RAD_FS
    off_rad = h_shift * bath.CM_TO_RAD_FS
    fwd_layers, bwd_layers, uses_swap = tebd.coupling_layers(n, off_rad)
    idx_arr = [jnp.asarray(i, dtype=jnp.int64) for i in range(n + 1)]

    def propagate(roots, duration_fs, center, cap, *, exact='e0', back_bundle=None, arm_transfers=None, arm_support=None):
        use_bt = back_bundle is not None and arm_transfers is not None
        back_tensors, back_heads = back_bundle if use_bt else (None, None)
        return tebd.sweep_swap(
            roots, duration_fs, center, cap,
            diag_rad=diag_rad,
            off_rad=off_rad,
            fwd_layers=fwd_layers,
            bwd_layers=bwd_layers,
            uses_swap=uses_swap,
            apply_onsite_fn=_apply_onsite_phase,
            apply_pair_fn=lambda s, rl, rr, phi, swap_cap, lr, sw: _pair_gate_swap(
                rl, rr, phi, swap_cap, exact, lr, idx_arr[s + 1], idx_arr[n - (s + 1)], sw,
            ),
            shift_right_fn=lambda s, rl, rr: shift_right(rl, rr, exact=exact, prefix_sites=idx_arr[s + 1]),
            shift_left_fn=lambda c, rl, rr: shift_left(rl, rr, exact=exact, suffix_sites=idx_arr[n - c]),
            split_left_fn=lambda s, r, c_cap, w: split_left(r, cap=c_cap, exact=exact, suffix_sites=idx_arr[n - s], weights=w),
            absorb_right_fn=absorb_right,
            init_back_carry_fn=(lambda: {3: jnp.ones((1, 1), dtype=roots[-1][0, 3].dtype)}) if use_bt else None,
            prep_weight_fn=(lambda s, tb: backbone_step_prep(back_tensors[s], back_heads[s], arm_transfers[s], tb)) if use_bt else None,
            carry_back_fn=backbone_carry if use_bt else None,
            n_substeps=n_substeps,
            slack=slack,
        )

    return propagate


# ---------------------------------------------------------------------------
# 4. Observability Gramians and future-comb pass for `comb_1ex`
# ---------------------------------------------------------------------------

def root_grams(roots, pad_bond):
    return comb.sector_marginals(roots, pad_bond, real=True)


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
    for r, plist in pieces.items():
        stacked = plist[0] if len(plist) == 1 else jnp.concatenate(plist, axis=1)
        nxt[r] = jax.vmap(bt.qr_r)(stacked)
    if 1 in nxt:
        nxt[2] = nxt[1].conj()
    return bt.unit_factors(nxt)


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
            tails, None, cap, key=jax.random.key(seed + 31 * site + q), left_factor=left_factors[q], exact=True,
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
    core = next(iter(proj_roots[0].values()))
    boundary = jnp.ones((core.shape[0], 1, 1), dtype=core.real.dtype)
    return comb.compress_backbone(
        proj_roots, {0: boundary}, {3: boundary}, _backbone_left_factor_step,
        lambda core, factor, overlap, site: _compress_backbone_site(core, factor, overlap, site, cap, seed),
    )


def strip_global_identity(roots, arms=None, id_vecs=None):
    """Quotient out physical global identity `I_S \\otimes I_B^{\\otimes N}` when representable in the arm span."""
    n = len(roots)
    b_arms = [next(iter(r.values())).shape[1] for r in roots]
    dtype = next(iter(roots[0].values())).real.dtype
    coords = arm_ops.arm_identity_coords(arms, b_arms, id_vecs, dtype=dtype)
    if coords is None:
        return list(roots)
    v_ids, alphas = coords

    frame = [_trace_root(root, v) for root, v in zip(roots, v_ids)]
    diagonal = contract_matrix(frame, diagonal_only=True).real
    c_val = jnp.mean(diagonal)
    # Backward error of summing the N diagonal populations.
    trace_error = jnp.finfo(diagonal.dtype).eps * jnp.sum(jnp.abs(diagonal))
    if float(jnp.abs(c_val)) <= float(trace_error):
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
        a_r = alpha.real
        if s < n - 1:
            blk = nr.get((0, 0), jnp.zeros((b0[s] + dl0, b_arm, b0[s + 1] + 1), dtype=dtype))
            nr[0, 0] = blk.at[b0[s] if dl0 else 0, :, b0[s + 1]].set(a_r)
        if s > 0:
            blk = nr.get((3, 3), jnp.zeros((b3[s] + 1, b_arm, b3[s + 1] + dr3), dtype=dtype))
            nr[3, 3] = blk.at[b3[s], :, b3[s + 1] if dr3 else 0].set(a_r)
        blk03 = nr.get((0, 3), jnp.zeros((b0[s] + dl0, b_arm, b3[s + 1] + dr3), dtype=dtype))
        nr[0, 3] = blk03.at[b0[s] if dl0 else 0, :, b3[s + 1] if dr3 else 0].add(-c_val * a_r)
        out.append(nr)
    return out


def bind_backbone(propagator):
    """Bind the optional physical arm frame at the public propagator boundary.

    Integrators can request arm_support to construct a backbone trial space.
    A gate-only operation can use its local tensors and cut weights directly.
    """
    params = signature(propagator).parameters
    needs_frame = 'arm_support' in params or any(p.kind == Parameter.VAR_KEYWORD for p in params.values())

    def step(roots, arms, duration, center, rank, **cut):
        if needs_frame:
            cut['arm_support'] = comb.arm_support(arms)
        return propagator(roots, duration, center, rank, **cut)

    return step


def sweep_arms(roots, arms, gates, transfers, bundles, rank, exact, arm_exacts, metrics):
    """Enter at the first root, evolve each arm at its center, exit at the last root."""
    scales = []
    for site, chain in enumerate(arms):
        if site:
            roots[site - 1], roots[site] = shift_right(
                roots[site - 1], roots[site], exact=exact, prefix_sites=jnp.asarray(site))
        scale = 0.
        if len(chain):
            bundle, head = bundles[site] if bundles is not None else (None, None)
            roots[site], arms[site], transfer, scale = update_arm(
                roots[site], chain, gates[site], rank, bundle=bundle, heads=head,
                exact=arm_exacts[site], pad_arm=True, metric=metrics[site] if metrics else None)
            if transfers is not None:
                transfers[site] = transfer
        scales.append(scale)
    return scales


def build_future(
    raw_gates, leg_metrics, step, step_fs, *, observables, max_lags=75, stop_tol=0., lag_weights=None,
    dual_arm_rank=6, dual_back_rank=6, bundle_rank=16, backbone_bt=True,
    backbone_bundle_rank=16, seed=0, adjoint=True, guide=None, basis='bargmann',
):
    """Sample a prepared backbone step and physical arm maps at the staggered cuts."""
    n_sites = len(raw_gates)
    init_vecs = [lm.dual_init_vec if adjoint else lm.init_vec for lm in leg_metrics]
    trace_vecs = [lm.dual_trace_vec if adjoint else lm.trace_vec for lm in leg_metrics]
    arm_exacts = ['e0' if tv is None else tv for tv in trace_vecs]

    step_gates = [tuple(g[k] for k in range(g.shape[0])) for g in raw_gates]
    mode_counts = [int(g.shape[0]) for g in raw_gates]
    vac_frames = comb.vacuum_frames(leg_metrics, mode_counts, adjoint)
    site_dims = tuple((g.shape[-1],) * g.shape[0] for g in raw_gates)
    comb.validate_guide(guide)
    g_bundles = guide['bundles'] if guide is not None else None
    g_back = guide['back_bundle'] if guide is not None else None
    dt_signed = -step_fs if adjoint else step_fs

    with_backbone = backbone_bt and n_sites > 1
    def _prep_obs_net(obs):
        if isinstance(obs, (jnp.ndarray, np.ndarray)):
            mat = jnp.asarray(obs)
            if adjoint:
                mat = mat - (jnp.trace(mat) / float(n_sites)) * jnp.eye(n_sites, dtype=mat.dtype)
            return matrix_network(mat)
        if adjoint:
            return strip_global_identity(obs)
        return obs

    init_nets = [_prep_obs_net(obs) for obs in observables]

    has_bath = any(m > 0 for m in mode_counts)
    states = []
    for net0 in init_nets:
        arms = [
            arm_ops.product_arm(site_dims[s], init_vecs[s], dual_arm_rank, dtype=raw_gates[s].real.dtype)
            for s in range(n_sites)
        ]
        arm_dims = [a[0].shape[0] if len(a) > 0 else 1 for a in arms]
        roots = canonicalize(net0, cap=dual_back_rank, exact='e0', arm_dims=arm_dims)
        arm_transfers = comb.initial_overlaps(guide, arms)
        if has_bath:
            # Opening Strang half-step aligns backward/pilot lags with the forward staggered cut boundary.
            roots = step(roots, arms, 0.5 * dt_signed, 0, dual_back_rank,
                         exact='e0', back_bundle=g_back, arm_transfers=arm_transfers)
        states.append([roots, arms, arm_transfers])


    def advance(roots, arms, arm_transfers):
        sweep_arms(roots, arms, step_gates, arm_transfers, g_bundles, dual_arm_rank,
                   'e0', arm_exacts, None if adjoint else leg_metrics)
        roots = step(
            roots, arms, dt_signed, n_sites - 1, dual_back_rank,
            exact='e0', back_bundle=g_back, arm_transfers=arm_transfers,
        )
        return roots, arms, arm_transfers

    def snapshot(roots, arms):
        centers = strip_global_identity(roots, arms, init_vecs) if adjoint else roots
        grams = root_grams(centers, dual_arm_rank)
        signal = comb.memory_weight(arms, grams, vac_frames) if stop_tol > 0 else 0.
        return centers, grams, signal

    measure = quadrature(range(1, max_lags + 1) if max_lags else [0]) if lag_weights is None else lag_weights
    sampled = []
    samples = trajectories(states, advance, snapshot, measure, stop_tol=stop_tol, sampled=sampled)
    guide = comb.fit_samples(
        samples, n_sites, bundle_rank, lambda roots, overlaps: compress_backbone(
            comb.project_sectors(roots, overlaps), backbone_bundle_rank, seed),
        arm_bt=has_bath, backbone_bt=with_backbone, metrics=leg_metrics, primal=not adjoint, seed=seed,
    )
    guide['frame'] = ('single-exciton', basis, site_dims, tuple(leg_metrics))
    lags_used = [sum(k > 0 for k in sampled)] * len(init_nets)
    guide['info'] = dict(basis=basis, observables=len(init_nets), lags_used=lags_used,
                         targets=provenance(observables), step_fs=step_fs,
                         arm_bt=has_bath, bundle_rank=guide['bundle_rank'], backbone_bt=with_backbone,
                         backbone_bundle_rank=backbone_bundle_rank if with_backbone else None,
                         bundle_terms_per_site=guide['sample_count'], pilot_ranks=[dual_arm_rank, dual_back_rank],
                         **sampling_info(sampled, measure, step_fs, stop_tol))
    return guide


def evolve_adjoint(
    raw_gates_adj, leg_metrics, step, step_fs, n_steps, observable, rot_half_adj, *,
    rho0=None, dual_arm_rank=6, dual_back_rank=6, bundle_rank=16, backbone_bt=True,
    backbone_bundle_rank=16, seed=0, basis='bargmann', build_step_guides=False,
):
    """Evolve one single-exciton observable backward for `0..n_steps` on the exact Strang grid.

    Returns direct backward expectation values `<Z(t_k) | rho0>`, electronic identity-collapse
    fraction at each coarse step, and (when `build_step_guides=True`) one single-lag guide per
    staggered cut lag `0..n_steps-1` for dynamic single-endpoint TNBT.
    """
    n_sites = len(raw_gates_adj)
    init_vecs = [lm.dual_init_vec for lm in leg_metrics]
    trace_vecs = [lm.dual_trace_vec for lm in leg_metrics]
    arm_exacts = ['e0' if tv is None else tv for tv in trace_vecs]
    step_gates = [tuple(g[k] for k in range(g.shape[0])) for g in raw_gates_adj]
    mode_counts = [int(g.shape[0]) for g in raw_gates_adj]
    site_dims = tuple((g.shape[-1],) * g.shape[0] for g in raw_gates_adj)
    has_bath = any(m > 0 for m in mode_counts)
    with_backbone = backbone_bt and n_sites > 1
    frame_meta = ('single-exciton', basis, site_dims, tuple(leg_metrics))

    obs_mat = jnp.asarray(observable)
    rho0_mat = jnp.asarray(rho0) if rho0 is not None else None
    arms = [
        arm_ops.product_arm(site_dims[s], init_vecs[s], dual_arm_rank, dtype=raw_gates_adj[s].real.dtype)
        for s in range(n_sites)
    ]
    arm_dims = [a[0].shape[0] if len(a) > 0 else 1 for a in arms]
    roots = canonicalize(matrix_network(obs_mat), cap=dual_back_rank, exact='e0', arm_dims=arm_dims)

    def _diag_from_mat(z_mat):
        c_s = jnp.trace(z_mat) / float(n_sites)
        n2 = float(jnp.vdot(z_mat, z_mat).real)
        id2 = float(n_sites * (jnp.abs(c_s) ** 2))
        frac = (id2 / n2) if n2 > 0.0 else 0.0
        dyn = math.sqrt(max(0.0, n2 - id2) / float(n_sites))
        val = float(jnp.vdot(z_mat, rho0_mat).real) if rho0_mat is not None else None
        return val, frac, dyn

    def _fit_one(cur_roots, cur_arms):
        centers = strip_global_identity(cur_roots, cur_arms, init_vecs)
        grams = root_grams(centers, dual_arm_rank)
        g = comb.fit_samples(
            [((centers, cur_arms), grams, 1.0)], n_sites, bundle_rank,
            lambda r_list, ov: compress_backbone(comb.project_sectors(r_list, ov), backbone_bundle_rank, seed),
            arm_bt=has_bath, backbone_bt=with_backbone, metrics=leg_metrics, primal=False, seed=seed,
        )
        g['frame'] = frame_meta
        g['info'] = dict(
            basis=basis, observables=1, lags_used=[1], step_fs=step_fs,
            arm_bt=has_bath, bundle_rank=g['bundle_rank'], backbone_bt=with_backbone,
            backbone_bundle_rank=backbone_bundle_rank if with_backbone else None,
            pilot_ranks=[dual_arm_rank, dual_back_rank],
        )
        return g

    times, values, id_fracs, dyn_norms, step_guides = [0.0], [], [], [], ([] if build_step_guides else None)
    v0, f0, d0 = _diag_from_mat(obs_mat)
    if rho0_mat is not None:
        values.append(v0)
    id_fracs.append(f0)
    dyn_norms.append(d0)

    if has_bath:
        roots = step(roots, arms, -0.5 * step_fs, 0, dual_back_rank, exact='e0')
    if build_step_guides and n_steps > 0:
        step_guides.append(_fit_one(roots, arms))

    for k in range(1, n_steps + 1):
        log_taus = sweep_arms(roots, arms, step_gates, None, None, dual_arm_rank, 'e0', arm_exacts, None)
        z_mat = observe(output_frame(roots, log_taus=log_taus), rot_half_adj)
        vk, fk, dk = _diag_from_mat(z_mat)
        times.append(k * step_fs)
        if rho0_mat is not None:
            values.append(vk)
        id_fracs.append(fk)
        dyn_norms.append(dk)
        if k < n_steps:
            roots = step(roots, arms, -step_fs, n_sites - 1, dual_back_rank, exact='e0')
            if build_step_guides:
                step_guides.append(_fit_one(roots, arms))

    return dict(
        times=np.asarray(times, dtype=float),
        values=np.asarray(values, dtype=float) if rho0_mat is not None else None,
        id_fraction=np.asarray(id_fracs, dtype=float),
        norm_dyn=np.asarray(dyn_norms, dtype=float),
        step_guides=step_guides,
    )
