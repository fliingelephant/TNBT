"""Multi-exciton `(nk, nb)` complex comb TN, 1-site TDVP+CBE, BT, and 2DES spectroscopy."""
from functools import lru_cache, partial
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from tnbt import bath as bath_mod, bt
from tnbt.basis import dual_map, normalized_maps
from tnbt.evolve import tdvp
from tnbt.tn import arm as arm_ops, comb

_LOCAL_MPO_TRANS = {
    (0, 0): ((0, 0), (1, 1), (2, 2), (3, 3)),
    (1, 1): ((0, 0), (1, 1), (2, 2), (3, 3), (0, 3)),
    (1, 0): ((0, 2), (1, 3)),
    (0, 1): ((0, 1), (2, 3)),
}


def _extent(size):
    return 1 << (size - 1).bit_length() if size else 0


def _embed(array, shape):
    """Reserve trailing dimensions without dropping pulse support or changing leading batch axes."""
    tail = tuple((0, max(0, n - m)) for n, m in zip(shape, array.shape[-len(shape):]))
    return jnp.pad(array, ((0, 0),) * (array.ndim - len(shape)) + tail) if any(p[1] for p in tail) else array


def _local_charge(l, r):
    return 2 * (r[0] - l[0]) + (r[1] - l[1])


# ---------------------------------------------------------------------------
# 1. Sector state builders, dipole kicks, and canonicalization
# ---------------------------------------------------------------------------

def vacuum_network(n_sites, value=1.0, *, dtype=None):
    dtype = jnp.result_type(value, 0j) if dtype is None else dtype
    one = jnp.ones((1, 1, 1), dtype=dtype)
    val = jnp.asarray(value, dtype=dtype).reshape(1, 1, 1)
    return [{((0, 0), (0, 0)): (val if s == 0 else one)} for s in range(n_sites)]


def identity_network(n_sites, n_ex=1, *, dtype=complex):
    one = jnp.ones((1, 1, 1), dtype=dtype)
    roots = []
    for s in range(n_sites):
        root = {}
        rem = n_sites - 1 - s
        for k in range(max(0, n_ex - rem - 1), min(n_ex, s) + 1):
            if k <= n_ex and n_ex - k <= rem:
                root[(k, k), (k, k)] = one
            if k + 1 <= n_ex and n_ex - (k + 1) <= rem:
                root[(k, k), (k + 1, k + 1)] = one
        roots.append(root)
    return roots


def initial_arms(site_dims, init_vec=None):
    return arm_ops.initial_arms(site_dims, len(site_dims), init_vec=init_vec, stacked=True)


def adjoint_state(roots, arms):
    dag_roots = [
        {((l[1], l[0]), (r[1], r[0])): val.conj() for (l, r), val in root.items()}
        for root in roots
    ]
    return dag_roots, [arm.conj() for arm in arms]


@partial(jax.jit, static_argnames=('layout',))
def _kick_site(root, amplitude, *, layout):
    result = {}
    for key, shape, entries in layout:
        source = root[entries[0][0]]
        block = jnp.zeros(source.shape[:-3] + shape, dtype=jnp.result_type(source, amplitude))
        for old, left, right, acted in entries:
            value = root[old]
            if acted:
                value = amplitude * value
            size_l, _, size_r = value.shape[-3:]
            block = block.at[..., left:left + size_l, :, right:right + size_r].set(value)
        result[key] = block
    return result


def _kick(roots, mu, create=True, *, leg):
    """Apply a hard-core dipole MPO; its two virtual states count pulse insertion."""
    n = len(roots)
    delta = 1 if create else -1
    target = next(iter(roots[-1]))[1][leg] + delta
    if target < 0:
        raise ValueError('Cannot lower an empty excitation sector.')
    mu = jnp.asarray(mu)
    amplitude = mu if create == (leg == 0) else mu.conj()

    support = [{(0, 0): 1}]
    support += [{r: core.shape[-1] for (_, r), core in site.items()} for site in roots]
    offsets, widths = [], []
    for site, bond in enumerate(support):
        locations, sizes = {}, {}
        insertions = (0,) if site == 0 else ((1,) if site == n else (0, 1))
        for inserted in insertions:
            for q, dim in sorted(bond.items()):
                count = q[leg] + inserted * delta
                if max(0, target - (n - site)) <= count <= min(target, site):
                    out = (q[0], count) if leg else (count, q[1])
                    offset = sizes.get(out, 0)
                    locations[inserted, q] = (out, offset)
                    sizes[out] = offset + dim
        offsets.append(locations)
        widths.append(sizes)

    result = []
    for s, site in enumerate(roots):
        blocks = {}
        dim = next(iter(site.values())).shape[-2]
        for key in site:
            l, r = key
            for before, after in ((0, 0), (1, 1), (0, 1)):
                left, right = offsets[s].get((before, l)), offsets[s + 1].get((after, r))
                if left is None or right is None:
                    continue
                ql, ol = left
                qr, org = right
                if qr[leg] - ql[leg] in (0, 1):
                    blocks.setdefault((ql, qr), []).append((key, ol, org, before != after))
        layout = tuple((k, (widths[s][k[0]], dim, widths[s + 1][k[1]]), tuple(entries))
                       for k, entries in sorted(blocks.items()))
        result.append(_kick_site(site, amplitude[s], layout=layout))
    return result


kick_ket = partial(_kick, leg=0)
kick_bra = partial(_kick, leg=1)


@lru_cache(maxsize=64)
def _identity_weights(n, n_ex):
    """One Schmidt direction per diagonal charge of the restricted sector identity.

    On a side of length L containing k excitations, the empty and occupied
    parent blocks have amplitudes sqrt((L-k)/L) and sqrt(k/L). Every parent
    stores its own normalized partial identity in its first live coordinate.
    """
    k = np.arange(n_ex + 1)
    occupied = np.minimum(k / np.arange(1, n + 1)[:, None], 1.)
    return np.sqrt(np.stack((1 - occupied, occupied), axis=-1))


@jax.jit
def _identity_leg(row, weights, live):
    live = live & jnp.any(row != 0, axis=-1)
    return live, weights[..., None] * (row * live[..., None])[..., None, None, :]


@jax.jit
def _identity_cuts(rows, weights):
    left, right = [], []
    prefix = suffix = True
    for s in range(len(rows)):
        # split_right factors Mᴴ and split_left factors M.
        prefix, l = _identity_leg(rows[s].conj(), weights[s], prefix)
        suffix, r = _identity_leg(rows[-1-s], weights[s, ::-1], suffix)
        left.append(l)
        right.append(r)
    return tuple(zip(left, reversed(right)))


@partial(jax.jit, static_argnames=('right',))
def _pack_split(root, spaces, identity, *, right):
    axis = int(right)
    packed = {}
    for charge in sorted({key[axis] for key in root}):
        space = None if spaces is None else spaces.get(charge)
        pinned = identity is not None and charge[0] == charge[1]
        pieces, masks, directions = [], [], []
        for key in sorted(k for k in root if k[axis] == charge):
            a = root[key]
            l, d, r = a.shape
            parent = key[1-axis]
            pieces.append(a.reshape(l*d, r).conj().T if right else a.reshape(l, d*r))
            if space is not None:
                active = jnp.arange(l if right else r) < space.parents[parent]
                arm = jnp.ones(d, dtype=bool) if space.arm is None else space.arm[:d]
                masks.append(jnp.outer(active, arm).ravel() if right else jnp.outer(arm, active).ravel())
            if pinned:
                shape = (l, d) if right else (d, r)
                part = jnp.zeros(shape, dtype=identity.dtype)
                if parent[0] == parent[1]:
                    occ = key[1][0] - key[0][0]
                    row = identity[charge[0], occ, :d]
                    part = part.at[0, :].set(row) if right else part.at[:, 0].set(row)
                directions.append(part.ravel())
        packed[charge] = (jnp.concatenate(pieces, axis=1), jnp.concatenate(masks) if masks else None,
                          jnp.concatenate(directions) if pinned else None)
    return packed


@partial(jax.jit, static_argnames=('cap', 'budget'))
def _sector_frame(matrix, mask, trace, weight, space, *, cap, budget):
    """Share the numerical cut across all charges and both sweep orientations."""
    return comb.physical_frame(matrix, mask, space, budget,
        lambda: bt._cut(matrix, cap, exact=trace, weight=weight, active=True), exact=trace)


@partial(jax.jit, static_argnames=('right', 'storage'))
def _unpack_split(root, factors, *, right, storage):
    frames, bond = {}, {}
    axis = int(right)
    for charge, pair in factors.items():
        c, q = bt._pad_cut_factors(*pair, storage)
        offset = 0
        for key in sorted(k for k in root if k[axis] == charge):
            l, d, r = root[key].shape
            width = (l if right else r) * d
            block = q[:, offset:offset + width]
            frames[key] = block.conj().T.reshape(l, d, len(q)) if right else block.reshape(len(q), d, r)
            offset += width
        bond[charge] = c.conj().T if right else c
    return (frames, bond) if right else (bond, frames)


def _sector_split(root, weights=None, spaces=None, identity=None, *, right, cap=math.inf, budget=0, storage=0):
    factors = {}
    for q, packed in _pack_split(root, spaces, identity, right=right).items():
        side = None if spaces is None else spaces.get(q)
        if side is not None:
            side = comb.PhysicalSide(side.count, None, None, side.certain, side.static_size)
        matrix, mask, trace = packed
        width = min(cap, matrix.shape[0] + int(trace is not None), matrix.shape[1])
        factors[q] = _sector_frame(matrix, mask, trace, None if weights is None else weights.get(q), side,
                                   cap=width, budget=budget if side is not None else 0)
    return _unpack_split(root, factors, right=right, storage=storage)


split_right = partial(_sector_split, right=True)
split_left = partial(_sector_split, right=False)


@jax.jit
def absorb_left(c, b):
    return {k: jnp.einsum('ab,bcr->acr', c[k[0]], v) for k, v in b.items() if k[0] in c}


def shift_right(a, b, spaces=None, identity=None, *, budget=0, storage=0):
    aa, c = split_right(a, spaces=spaces, identity=identity, budget=budget, storage=storage)
    return aa, absorb_left(c, b)


@jax.jit
def absorb_right(a, c):
    return {k: jnp.einsum('abc,cd->abd', v, c[k[1]]) for k, v in a.items() if k[1] in c}


def shift_left(a, b, spaces=None, identity=None, *, budget=0, storage=0):
    c, bb = split_left(b, spaces=spaces, identity=identity, budget=budget, storage=storage)
    return absorb_right(a, c), bb


def ensure_sectors(roots):
    n = len(roots)
    n_k = max(r[0] for _, r in roots[-1])
    n_b = max(r[1] for _, r in roots[-1])
    bonds = []
    for s in range(n + 1):
        rem = n - s
        bd = {}
        for nk in range(max(0, n_k - rem), min(n_k, s) + 1):
            for nb in range(max(0, n_b - rem), min(n_b, s) + 1):
                bd[nk, nb] = 1
        bonds.append(bd)
    for s in range(n):
        for (l, r), v in roots[s].items():
            if l in bonds[s] and r in bonds[s + 1]:
                bonds[s][l] = max(bonds[s][l], v.shape[0])
                bonds[s + 1][r] = max(bonds[s + 1][r], v.shape[2])
    out = []
    for s in range(n):
        b_arm = next(iter(roots[s].values())).shape[1]
        root = {}
        for l, dl in bonds[s].items():
            for r, dr in bonds[s + 1].items():
                if r[0] - l[0] in (0, 1) and r[1] - l[1] in (0, 1):
                    if (l, r) in roots[s]:
                        v = roots[s][l, r]
                        root[l, r] = _embed(v, (dl, b_arm, dr))
                    else:
                        root[l, r] = jnp.zeros((dl, b_arm, dr), dtype=next(iter(roots[s].values())).dtype)
        out.append(root)
    return out


def arm_widths(roots):
    """Physical row dimensions of the fixed arm maps at an electronic step."""
    return tuple(next(iter(site.values())).shape[-2] for site in roots)


@lru_cache(maxsize=128)
def _bond_storage(widths, sector, cap):
    """Static bond capacities, bounded by both physical sides in each reachable charge."""
    left = comb._side_layout(widths, sector, cap, 1, False, False)[1]
    right = comb._side_layout(widths[::-1], sector, cap, 1, False, True)[1]
    return tuple(int(min(cap, max(min(a[q], b[q]) for q in a))) for a, b in zip(left, reversed(right)))


@lru_cache(maxsize=None)
def _physical_plan(widths, sector, budget, batched):
    """Compute shared cut geometry from the active rows of the current bath isometries."""
    def plan(arms):
        masks = tuple(mask[:w] for w, mask in zip(widths, comb.arm_support(arms)))
        ambient = tuple(min(w, a.shape[-2] ** len(a)) for w, a in zip(widths, arms))
        return comb.physical_sides(ambient, masks, sector, budget)
    return jax.jit(jax.vmap(plan) if batched else plan)


def canonicalize(roots, cap=math.inf, *, storage=(), arm_dims=None, identities=None):
    """Admit a pulse losslessly at site zero. Unoccupied static slots are zero."""
    cuts = identities if identities is not None else ((None, None),) * len(roots)
    return comb.canonicalize(
        roots, lambda i, x: split_right(x, identity=cuts[i][0]),
        lambda i, x: split_left(x, identity=cuts[i][1], cap=cap, storage=storage[i] if storage else 0),
        absorb_left, absorb_right, arm_dims=arm_dims,
    )


@partial(jax.jit, static_argnames=('charges',))
def enter_arm(root, charges):
    factors, centers = {}, []
    for ch in charges:
        keys = sorted(k for k in root if _local_charge(*k) == ch)
        pieces = [root[k].transpose(0, 2, 1).reshape(-1, root[k].shape[1]) for k in keys]
        q_mat, r_mat = bt.qr(jnp.concatenate(pieces, axis=0))
        off = 0
        for k, piece in zip(keys, pieces):
            nr = piece.shape[0]
            factors[k] = q_mat[off:off + nr]
            off += nr
        centers.append(r_mat)
    return factors, tuple(centers)


@partial(jax.jit, static_argnames=('charges',))
def leave_arm(root, factors, centers, charges, population=None):
    cur = dict(zip(charges, centers))
    out = {}
    for k, factor in factors.items():
        cen = cur[_local_charge(*k)]
        mat = factor @ cen
        if population is not None and _local_charge(*k) in (0, 3):
            # On a diagonal branch the physical trace is unchanged by the gate.
            # Assemble its dependent coefficient directly in the outgoing arm
            # frame; passing this small action through the entrance QR loses it.
            (before, old_scale), (after, new_scale) = population
            row = after[:cen.shape[1]]
            pivot = jnp.argmax(bt._component_size(row))
            active = row[pivot] != 0
            value = jnp.einsum('aib,i->ab', root[k], before[:root[k].shape[1]]).ravel()
            value = _restore_scale(value, jnp.where(active, old_scale - new_scale, 0.))
            rest = mat @ row.at[pivot].set(0)
            dependent = (value - rest) / jnp.where(active, row[pivot], 1.)
            mat = mat.at[:, pivot].set(jnp.where(active, dependent, mat[:, pivot]))
        out[k] = mat.reshape(root[k].shape[0], root[k].shape[2], cen.shape[-1]).transpose(0, 2, 1)
    return out


def _gate_arm(root, arm, gates, bundle, heads, trace, s, si, identity, *, cap, mode, charges):
    factors, centers = enter_arm(root, charges)
    centers, cores, transfer, _ = arm_ops._advance_gaussian_arm_jit(
        centers, arm, gates, charges, cap, bundle, heads, mode, trace, s, si, hermitian=False,
    )
    target = _arm_trace_row(cores, identity[1]) if identity is not None else None
    population = (identity[0], target) if identity is not None and identity[0] is not None else None
    return leave_arm(root, factors, centers, charges, population), cores, transfer, target


def update_arm(root, arm, gates, cap=16, *, bundle=None, heads=None,
               exact='e0', metric=None, batched=False, identity=None):
    charges = tuple(sorted({_local_charge(l, r) for l, r in root}))
    mode, vec = arm_ops._split_exact_arg(exact)
    s, si = normalized_maps(metric, arm.shape[-4])
    operation = _kernel(_gate_arm, batched, (0, 0, None, None, None, None, None, None,
                                              None if identity is None else (0, None)),
                        cap=cap, mode=mode, charges=charges)
    return operation(root, arm, gates, bundle, heads, vec, s, si, identity)


# ---------------------------------------------------------------------------
# 2. Complex MPO & 1-site TDVP + square-root CBE (delegated to `evolve.tdvp`)
# ---------------------------------------------------------------------------

def build_mpo(hamiltonian, tol=None, *, site_energy_shifts=None):
    """Share the hopping automaton across draws with distinct onsite coefficients."""
    h = np.asarray(hamiltonian)
    shifts = None if site_energy_shifts is None else jnp.asarray(site_energy_shifts)
    energy_dtype = np.result_type(h, 1.) if shifts is None else np.result_type(h, shifts.dtype, 1.)
    h = h.astype(energy_dtype, copy=False)
    n = h.shape[0]
    onsite = jnp.asarray(h.diagonal())
    if shifts is not None:
        onsite = onsite + shifts
    onsite = onsite * bath_mod.CM_TO_RAD_FS
    dtype = jnp.result_type(onsite, 0j)
    onsite = onsite.astype(dtype)
    one = jnp.ones((1, 1), dtype=dtype)
    factors = comb.hopping_mpo_factors(h * bath_mod.CM_TO_RAD_FS, tol=tol)
    width = max(right for _, right, *_ in factors)
    sites = []
    for s, (r_prev, r_next, start, passed, finish) in enumerate(factors):
        w = {}
        if s < n - 1:
            w[0, 0] = one
        if s > 0:
            w[3, 3] = one
        w[0, 3] = onsite[..., s, None, None]
        if r_prev > 0:
            end = jnp.asarray(np.pad(finish, ((0, width - r_prev), (0, 0))), dtype=dtype)
            w[2, 3], w[1, 3] = end, end.conj()
        if r_next > 0:
            begin = jnp.asarray(np.pad(start, ((0, 0), (0, width - r_next))), dtype=dtype)
            w[0, 2], w[0, 1] = begin, begin.conj()
            if r_prev > 0:
                middle = jnp.asarray(np.pad(passed, ((0, width - r_prev), (0, width - r_next))), dtype=dtype)
                w[2, 2], w[1, 1] = middle, middle.conj()
        sites.append(w)
    return tuple(sites)


@partial(jax.jit, static_argnames=('leg',))
def _update_left_env(left_env, root, w_site, leg):
    other = 1 - leg
    nxt = {}
    for (lo, ro), ao in root.items():
        dno = ro[leg] - lo[leg]
        for (li, ri), ai in root.items():
            if ro[other] != ri[other] or lo[other] != li[other]:
                continue
            dni = ri[leg] - li[leg]
            for ml, mr in _LOCAL_MPO_TRANS[dno, dni]:
                if mr == 0 or (ml, mr) not in w_site:
                    continue
                if ml == 0:
                    if lo != li:
                        continue
                    t2 = jnp.einsum('xia,xib->ab', ao.conj(), ai)[:, None, :]
                else:
                    if (ml, lo, li) not in left_env:
                        continue
                    t1 = jnp.einsum('xwy,yib->xwib', left_env[ml, lo, li], ai)
                    t2 = jnp.einsum('xia,xwib->awb', ao.conj(), t1)
                wb = w_site[ml, mr].conj() if leg == 1 else w_site[ml, mr]
                if (ml, mr) == (3, 3):
                    val = t2
                elif (ml, mr) == (0, 3):
                    val = t2 * wb[0, 0]
                else:
                    val = jnp.einsum('awb,wv->avb', t2, wb)
                key = (mr, ro, ri)
                nxt[key] = nxt[key] + val if key in nxt else val
    return nxt


@partial(jax.jit, static_argnames=('leg',))
def _update_right_env(right_env, root, w_site, leg):
    other = 1 - leg
    nxt = {}
    for (lo, ro), bo in root.items():
        dno = ro[leg] - lo[leg]
        for (li, ri), bi in root.items():
            if ro[other] != ri[other] or lo[other] != li[other]:
                continue
            dni = ri[leg] - li[leg]
            for ml, mr in _LOCAL_MPO_TRANS[dno, dni]:
                if ml == 3 or (ml, mr) not in w_site:
                    continue
                if mr == 3:
                    if ro != ri:
                        continue
                    t2 = jnp.einsum('ciy,aiy->ca', bo.conj(), bi)[:, None, :]
                else:
                    if (mr, ro, ri) not in right_env:
                        continue
                    t1 = jnp.einsum('aiz,ywz->aiyw', bi, right_env[mr, ro, ri])
                    t2 = jnp.einsum('ciy,aiyw->cwa', bo.conj(), t1)
                wb = w_site[ml, mr].conj() if leg == 1 else w_site[ml, mr]
                if (ml, mr) == (0, 0):
                    val = t2
                elif (ml, mr) == (0, 3):
                    val = t2 * wb[0, 0]
                else:
                    val = jnp.einsum('cwa,vw->cva', t2, wb)
                key = (ml, lo, li)
                nxt[key] = nxt[key] + val if key in nxt else val
    return nxt


def _prepare_leg_ops(left_env, w_site, right_env, keys, leg):
    other = 1 - leg
    ops = []
    for lo, ro in keys:
        dno = ro[leg] - lo[leg]
        for li, ri in keys:
            if lo[other] != li[other] or ro[other] != ri[other]:
                continue
            dni = ri[leg] - li[leg]
            for ml, mr in _LOCAL_MPO_TRANS[dno, dni]:
                if (ml, mr) not in w_site or (ml, mr) == (0, 3):
                    continue
                if ml == 0 and lo != li:
                    continue
                if mr == 3 and ro != ri:
                    continue
                if ml != 0 and (ml, lo, li) not in left_env:
                    continue
                if mr != 3 and (mr, ro, ri) not in right_env:
                    continue
                wb = w_site[ml, mr].conj() if leg == 1 else w_site[ml, mr]
                if ml == 0:
                    er = right_env[mr, ro, ri]
                    rmat = er[:, 0, :] if (ml, mr) == (0, 0) else jnp.einsum('v,zvb->zb', wb[0], er)
                    ops.append(('right', (lo, ro), (li, ri), rmat, None))
                elif mr == 3:
                    el = left_env[ml, lo, li]
                    lmat = el[:, 0, :] if (ml, mr) == (3, 3) else jnp.einsum('xwy,w->xy', el, wb[:, 0])
                    ops.append(('left', (lo, ro), (li, ri), lmat, None))
                else:
                    el, er = left_env[ml, lo, li], right_env[mr, ro, ri]
                    if wb.shape[0] <= wb.shape[1]:
                        ops.append(('both', (lo, ro), (li, ri), el, jnp.einsum('wv,zvb->zwb', wb, er)))
                    else:
                        ops.append(('both', (lo, ro), (li, ri), jnp.einsum('xwy,wv->xvy', el, wb), er))
    return tuple(ops)


@jax.jit
def _arm_trace_row(chain, covector):
    """Physical evaluation row in the incoming arm coordinates, with its log norm."""
    dtype = jnp.result_type(chain, *jax.tree.leaves(covector))
    tip = jnp.eye(1, chain.shape[-1], dtype=dtype)[0]
    initial = (tip, jnp.zeros((), tip.real.dtype))
    if not len(chain):
        return initial
    rows = None if covector is None else jnp.broadcast_to(covector.conj(), chain.shape[:1] + chain.shape[2:3])

    def contract(carry, pair):
        v, exponent = carry
        core, row = pair
        v = core[:, 0] @ v if row is None else (core @ v) @ row
        unit, norm = bt.unit_norm(v)
        return (unit, exponent + jnp.log(norm)), None

    return lax.scan(contract, initial, (chain, rows), reverse=True)[0]


def _bond_terms(state, left, right, leg):
    terms = []
    for target in state:
        for source in state:
            if target[1-leg] != source[1-leg]:
                continue
            for channel in range(4):
                l = left.get((channel, target, source))
                r = right.get((channel, target, source))
                if channel == 0 and target == source and r is not None:
                    terms.append(('right', target, source, r[:, 0, :], None))
                elif channel == 3 and target == source and l is not None:
                    terms.append(('left', target, source, l[:, 0, :], None))
                elif channel in (1, 2) and l is not None and r is not None:
                    terms.append(('both', target, source, l, r))
    return terms


@partial(jax.jit, static_argnames=('use_ket', 'use_bra'))
def _local_action(state, lk, lb, mpo, rk, rb, *, use_ket, use_bra):
    """Embed sector tensors isometrically in equal-sized blocks for a shared Krylov kernel."""
    keys = tuple(sorted(state))
    index = {k: i for i, k in enumerate(keys)}
    shapes = [state[k].shape for k in keys]
    sizes = shapes if mpo is not None else [(l, 1, r) for l, r in shapes]
    left_size, arm_size, right_size = map(max, zip(*sizes))

    terms = {}
    for leg, (active, left, right) in enumerate(((use_ket, lk, rk), (use_bra, lb, rb))):
        if not active:
            continue
        ops = (_bond_terms(state, left, right, leg) if mpo is None else
               _prepare_leg_ops(left, mpo, right, keys, leg))
        for kind, out, inp, a, b in ops:
            channels = a.shape[1] if b is not None else 0
            if kind == 'both':
                a = _embed(a, (left_size, channels, left_size))
                b = _embed(b, (right_size, channels, right_size))
            else:
                size = left_size if kind == 'left' else right_size
                a = _embed(a, (size, size))
            terms.setdefault((kind, channels), []).append((index[inp], index[out], -a if leg else a, b))
    groups = {}
    for entry, items in terms.items():
        src, dst, a, b = zip(*items)
        groups[entry] = (jnp.asarray(src, dtype=jnp.int32), jnp.asarray(dst, dtype=jnp.int32),
                         jnp.stack(a), None if b[0] is None else jnp.stack(b))

    shape = (left_size, arm_size, right_size)
    packed = jnp.stack([_embed(state[k].reshape(s), shape) for k, s in zip(keys, sizes)])
    onsite = None
    if mpo is not None and (0, 3) in mpo:
        energy = mpo[0, 3][0, 0]
        ket = jnp.asarray([r[0] - l[0] for l, r in keys]) if use_ket else 0
        bra = jnp.asarray([r[1] - l[1] for l, r in keys]) if use_bra else 0
        onsite = jnp.broadcast_to(energy * ket - energy.conj() * bra, (len(keys),))
    return packed, (onsite, groups)


@partial(jax.jit, static_argnames=('krylov_dim', 'conserve'))
def _electronic_expm(action, state, dt, krylov_dim, conserve):
    """Apply the allowed MPO transitions. Zero extensions of the blocks remain zero."""
    onsite, groups = action
    def matvec(x):
        result = jnp.zeros_like(x) if onsite is None else onsite[:, None, None, None] * x
        for (kind, _), (src, dst, a, b) in groups.items():
            v = x[src]
            if kind == 'both':
                tmp = jnp.einsum('txwy,tyib->txwib', a, v)
                out = jnp.einsum('txwib,tzwb->txiz', tmp, b)
            elif kind == 'right':
                out = jnp.einsum('txib,tzb->txiz', v, a)
            else:
                out = jnp.einsum('txy,tyib->txib', a, v)
            result = result.at[dst].add(out)
        return result

    if conserve:
        # Every Krylov increment lies in the range of the unmodified commutator.
        return state + tdvp.lanczos_hermitian_expm(matvec, matvec(state), dt, krylov_dim, integrate=True)
    return tdvp.lanczos_hermitian_expm(matvec, state, dt, krylov_dim)


@partial(jax.jit, static_argnames=('shapes',))
def _electronic_blocks(packed, shapes):
    return tuple(packed[i, :s[0], :s[1] if len(s) == 3 else 1, :s[-1]].reshape(s)
                 for i, s in enumerate(shapes))


def _propagate_blocks(state, lk, lb, mpo, rk, rb, dt, *, krylov_dim, use_ket, use_bra, conserve=False):
    packed, actions = _local_action(state, lk, lb, mpo, rk, rb,
                                  use_ket=use_ket, use_bra=use_bra)
    packed = _electronic_expm(actions, packed, dt, krylov_dim, conserve)
    keys = sorted(state)
    return dict(zip(keys, _electronic_blocks(packed, tuple(state[k].shape for k in keys))))


def _evolve_site(root, lk, lb, w_site, rk, rb, dt, *, krylov_dim, use_ket, use_bra, conserve=False):
    return _propagate_blocks(root, lk, lb, w_site, rk, rb, dt, conserve=conserve, krylov_dim=krylov_dim,
                             use_ket=use_ket, use_bra=use_bra)


def _evolve_bond(bond, lk, lb, rk, rb, dt, *, krylov_dim, use_ket, use_bra, conserve=False):
    return _propagate_blocks(bond, lk, lb, None, rk, rb, dt, conserve=conserve, krylov_dim=krylov_dim,
                             use_ket=use_ket, use_bra=use_bra)


def _right_hop_leg(root_r, w_r, env_r_next, q_out, r_in, m_mid, leg):
    other = 1 - leg
    by_out = {}
    for (r_k, rr_in), b_block in root_r.items():
        if r_k != r_in:
            continue
        dni = rr_in[leg] - r_in[leg]
        for dno in (0, 1):
            rr_out = ((q_out[0] + dno, q_out[1] + (rr_in[1] - r_in[1])) if leg == 0 else
                      (q_out[0] + (rr_in[0] - r_in[0]), q_out[1] + dno))
            if rr_out[other] != rr_in[other]:
                continue
            for ml, mr in _LOCAL_MPO_TRANS[dno, dni]:
                if ml != m_mid or (ml, mr) not in w_r:
                    continue
                wb = w_r[ml, mr].conj() if leg == 1 else w_r[ml, mr]
                if mr == 3:
                    if rr_out != rr_in:
                        continue
                    r2 = jnp.einsum('w,biz->wbiz', wb[:, 0], b_block)
                else:
                    if (mr, rr_out, rr_in) not in env_r_next:
                        continue
                    r1 = jnp.einsum('biu,zvu->bivz', b_block, env_r_next[mr, rr_out, rr_in])
                    r2 = jnp.einsum('wv,bivz->wbiz', wb, r1)
                by_out[rr_out] = r2 if rr_out not in by_out else by_out[rr_out] + r2
    if not by_out:
        return None
    pieces = [val.reshape(val.shape[0] * val.shape[1], -1) for _, val in sorted(by_out.items())]
    return jnp.concatenate(pieces, axis=1)


def _leg_left_candidates(root_l, w_l, env_l, root_r, w_r, env_r_next, q_out, row_keys, leg):
    other = 1 - leg
    row_shapes = {l: root_l[l, q_out].shape[0] * root_l[l, q_out].shape[1] for l in row_keys}
    r_ins = sorted({r for _, r in root_l if r[other] == q_out[other]})
    cands = []
    for r_in in r_ins:
        b_in = next(v.shape[2] for (_, r), v in root_l.items() if r == r_in)
        for m_mid in (1, 2, 3):
            w_mid = next((w_l[ml, m_mid].shape[1] for ml in range(4) if (ml, m_mid) in w_l), None)
            if w_mid is None:
                continue
            n_cols = w_mid * b_in
            per_l = {}
            any_hit = False
            for l_out in row_keys:
                dno = q_out[leg] - l_out[leg]
                acc = None
                for (l_in, r_key), a_block in root_l.items():
                    if r_key != r_in or l_in[other] != l_out[other]:
                        continue
                    dni = r_in[leg] - l_in[leg]
                    for ml, mr in _LOCAL_MPO_TRANS[dno, dni]:
                        if mr != m_mid or (ml, mr) not in w_l:
                            continue
                        wb = w_l[ml, mr].conj() if leg == 1 else w_l[ml, mr]
                        if ml == 0:
                            if l_out != l_in:
                                continue
                            t2 = jnp.einsum('xib,v->xivb', a_block, wb[0])
                        else:
                            if (ml, l_out, l_in) not in env_l:
                                continue
                            if (ml, mr) == (3, 3):
                                t2 = jnp.einsum('xy,yib->xib', env_l[ml, l_out, l_in][:, 0, :], a_block)[:, :, None, :]
                            else:
                                el_w = jnp.einsum('xwy,wv->xvy', env_l[ml, l_out, l_in], wb)
                                t2 = jnp.einsum('xvy,yib->xivb', el_w, a_block)
                        term = t2.reshape(row_shapes[l_out], n_cols)
                        acc = term if acc is None else acc + term
                if acc is not None:
                    any_hit = True
                per_l[l_out] = jnp.zeros((row_shapes[l_out], n_cols), dtype=next(iter(root_l.values())).dtype) if acc is None else acc
            if not any_hit:
                continue
            if m_mid in (1, 2):
                right = _right_hop_leg(root_r, w_r, env_r_next, q_out, r_in, m_mid, leg)
                if right is None:
                    continue
            else:
                right = None
            cands.append((jnp.concatenate([per_l[l] for l in row_keys], axis=0), right))
    return cands


@partial(jax.jit, static_argnames=('charges', 'reverse', 'use_ket', 'use_bra', 'cap', 'extra', 'batch_axis'))
def _pack_cbe(iso, left, right, wl, wr, lk, lb, rk, rb, counts, *, charges, reverse,
              use_ket, use_bra, cap, extra, batch_axis):
    """Collect independent MPO channel factors on one oriented bond. No cut occurs here."""
    if reverse is not None:
        def charge(q):
            return reverse[0] - q[0], reverse[1] - q[1]
        def mirror(root):
            return {(charge(r), charge(l)): a.transpose(2, 1, 0) for (l, r), a in root.items()}
        def operator(w):
            return {(3-r, 3-l): a.T for (l, r), a in w.items()}
        def env(e):
            return {(3-m, charge(q), charge(p)): a for (m, q, p), a in e.items()}
        iso, left, right = mirror(iso), mirror(right), mirror(left)
        wl, wr, lk, lb, rk, rb = operator(wr), operator(wl), env(rk), env(rb), env(lk), env(lb)
    parents = [[p for p, r in sorted(iso) if r == q] for q in charges]
    frames = [jnp.concatenate([iso[p, q].reshape(-1, iso[p, q].shape[-1]) for p in keys])
              for q, keys in zip(charges, parents)]
    capacity = cap + extra
    free = jnp.stack([(jnp.count_nonzero(jnp.any(a != 0, axis=0)) < min(capacity, a.shape[0])) & (count > cap)
                      for a, count in zip(frames, counts)])
    rows = max(a.shape[0] for a in frames)
    width = max(max(a.shape[1] for a in frames), min(capacity, rows))
    frame = jnp.stack([_embed(a, (rows, width)) for a in frames])

    def collect():
        channels = []
        for q, keys in zip(charges, parents):
            parts = []
            for leg, (use, el, er) in enumerate(((use_ket, lk, rk), (use_bra, lb, rb))):
                if use:
                    parts.extend(_leg_left_candidates(left, wl, el, right, wr, er, q, keys, leg))
            channels.append(parts)
        direct = [jnp.concatenate([l for l, r in entries if r is None], axis=1)
                  if any(r is None for _, r in entries) else jnp.zeros((a.shape[0], 0), a.dtype)
                  for entries, a in zip(channels, frames)]
        direct_cols = max(a.shape[1] for a in direct)
        hops = [[(l, r) for l, r in entries if r is not None] for entries in channels]
        groups = max(map(len, hops))
        inner = max((l.shape[1] for parts in hops for l, _ in parts), default=1)
        cols = max((r.shape[1] for parts in hops for _, r in parts), default=1)
        lefts, rights = [], []
        for entries in hops:
            ls = [_embed(l, (rows, inner)) for l, _ in entries]
            rs = [_embed(r, (inner, cols)) for _, r in entries]
            ls.extend([jnp.zeros((rows, inner), frame.dtype)] * (groups - len(ls)))
            rs.extend([jnp.zeros((inner, cols), frame.dtype)] * (groups - len(rs)))
            lefts.append(jnp.stack(ls) if groups else jnp.zeros((0, rows, inner), frame.dtype))
            rights.append(jnp.stack(rs) if groups else jnp.zeros((0, inner, cols), frame.dtype))
        return jnp.stack([_embed(a, (rows, direct_cols)) for a in direct]), jnp.stack(lefts), jnp.stack(rights)

    any_free = jnp.any(free)
    if batch_axis is not None:
        any_free = lax.pmax(any_free, batch_axis)
    shapes = jax.eval_shape(collect)
    d, l, r = lax.cond(any_free, collect, lambda: tuple(jnp.zeros(a.shape, a.dtype) for a in shapes))
    return frame, d, l, r, free, any_free


@partial(jax.jit, static_argnames=('capacity',))
def _grow_cbe(frame, direct, left, right, free, any_free, streams, capacity):
    """Sketch C = [D, L₁R₁, ...] and score each retained vector against that exact C."""
    if direct.shape[-1] == left.shape[1] == 0:
        return frame

    def admit(q, d, ls, rs, stream):
        groups, rows, _ = ls.shape
        cols = rs.shape[-1]
        full = d.shape[1] + groups * cols
        count = min(capacity, rows, full)
        samples = min(full, count + tdvp._CBE_OVERSAMPLE)
        live = jnp.concatenate((jnp.any(d != 0, axis=0),
                                (jnp.any(rs != 0, axis=1) & jnp.any(ls != 0, axis=(1, 2))[:, None]).ravel()))
        # Disjoint columns of the Gaussian stream give each channel its own test
        # block. Storage-only zeros consume no physical random coordinate.
        indices = jnp.maximum(jnp.cumsum(live) - 1, 0)
        omega = tdvp.sketch_from(stream, (full, samples), q.dtype, indices)
        omega_hop = omega[d.shape[1]:].reshape(groups, cols, samples)
        y = d @ omega[:d.shape[1]] + jnp.einsum('gmi,gik->mk', ls, rs @ omega_hop)
        for _ in range(2):
            y -= q @ (q.conj().T @ y)
        u, _ = bt.qr(y)
        h = u.conj().T
        for _ in range(2):
            h -= (h @ q) @ q.conj().T
        reduced = jnp.einsum('kgi,gin->kgn', jnp.einsum('km,gmi->kgi', h, ls), rs)
        small = jnp.concatenate((h @ d, reduced.reshape(h.shape[0], groups * cols)), axis=1)
        vectors, singular = bt.leading_left(small, count)
        extra = u @ vectors
        extra -= q @ (q.conj().T @ extra)
        extra, _ = bt.qr(extra)
        active_rows = jnp.any(d != 0, axis=1) | jnp.any(ls != 0, axis=(0, 2)) | jnp.any(q != 0, axis=1)
        dimension = jnp.maximum(active_rows.sum(), live.sum())
        if groups:
            # A rounding perturbation in L R also accumulates over its shared
            # index. Rows/columns inserted solely for storage contribute no terms.
            inner = jnp.any(ls != 0, axis=1) & jnp.any(rs != 0, axis=2)
            dimension = jnp.maximum(dimension, jnp.max(inner.sum(axis=1)))
        eps = jnp.finfo(q.dtype).eps * dimension
        lnorm = jax.vmap(lambda a: bt.unit_norm(a.ravel())[1])(ls)
        rnorm = jax.vmap(lambda a: bt.unit_norm(a.ravel())[1])(rs)
        bounds = (eps * lnorm) * rnorm
        if d.shape[1]:
            bounds = jnp.append(bounds, eps * bt.unit_norm(d.ravel())[1])
        extra *= singular > bt.unit_norm(bounds)[1]
        rank = jnp.count_nonzero(jnp.any(q != 0, axis=0))
        return tdvp.fill_trial(q, extra, rank, capacity)

    def enrich():
        filled = jax.vmap(admit)(frame, direct, left, right, streams)
        return jnp.where(free[:, None, None], filled, frame)
    return lax.cond(any_free, enrich, lambda: frame)


@partial(jax.jit, static_argnames=('charges', 'reverse', 'capacity'))
def _unpack_cbe(iso, bond, frame, *, charges, reverse, capacity):
    """Place the admitted columns in their original physical charge blocks."""
    out, factors = iso.copy(), bond.copy()
    for i, q in enumerate(charges):
        phys = q if reverse is None else (reverse[0]-q[0], reverse[1]-q[1])
        keys = sorted(k for k in iso if k[0 if reverse else 1] == phys)
        if reverse is not None:
            keys.reverse()  # increasing mirrored parent charge
        rows = sum(iso[k].shape[1] * iso[k].shape[2 if reverse else 0] for k in keys)
        old = bond[phys].shape[1 if reverse else 0]
        width = max(old, min(rows, capacity))
        offset = 0
        for key in keys:
            l, d, r = iso[key].shape
            size = (r if reverse else l) * d
            a = frame[i, offset:offset+size, :width]
            out[key] = a.reshape(r, d, width).transpose(2, 1, 0) if reverse else a.reshape(l, d, width)
            offset += size
        b = bond[phys]
        factors[phys] = _embed(b, (b.shape[0], width) if reverse else (width, b.shape[-1]))
    return (factors, out) if reverse else (out, factors)


def expand_bond_cbe(root_l, root_r, w_l, w_r, lk, lb, rk_next, rb_next, probes, spaces, selected=None, *,
                    cap, k_exp, use_ket, use_bra, reverse_sector=None, batch_axis=None, storage=0, batched=False, identity=None):
    """Factor the physical cut, contract generator channels, and admit all charge sectors together."""
    lift = partial(_kernel, batched=batched)
    if selected is None:
        cut = lift(split_left if reverse_sector else split_right, axes=(0, None, 0, 0), budget=cap, storage=storage)
        selected = cut(root_r if reverse_sector else root_l, None, spaces, identity)
    elif reverse_sector:
        root_r = lift(absorb_left, axes=(0, 0))(*selected)
    else:
        root_l = lift(absorb_right, axes=(0, 0))(*selected)
    if not probes:
        return selected
    iso, bond = selected[::-1] if reverse_sector else selected
    charges = tuple(sorted(probes))
    fallback = jnp.full(next(iter(iso.values())).shape[:-3], cap+1)
    counts = []
    for q in charges:
        phys = q if reverse_sector is None else (reverse_sector[0]-q[0], reverse_sector[1]-q[1])
        counts.append(spaces[phys].count if phys in spaces else fallback)
    data = lift(_pack_cbe, axes=(0, 0, 0, None, None, 0, 0, 0, 0, 0), out_axes=(0, 0, 0, 0, 0, None),
                charges=charges, reverse=reverse_sector,
                use_ket=use_ket, use_bra=use_bra, cap=cap, extra=k_exp, batch_axis=batch_axis)(
        iso, root_l, root_r, w_l, w_r, lk, lb, rk_next, rb_next, counts)
    streams = jnp.stack([probes[q] for q in charges])
    # The collective predicate is shared by every trajectory. Keep its axis
    # unmapped across this dispatch so saturated batches skip QR and SVD.
    frame = lift(_grow_cbe, axes=(0, 0, 0, 0, 0, None, None), capacity=cap+k_exp)(*data, streams)
    return lift(_unpack_cbe, axes=(0, 0, 0), charges=charges, reverse=reverse_sector, capacity=cap+k_exp)(iso, bond, frame)


@jax.jit
def _backbone_step_prep(bundle_site, heads_site, arm_transfer, transfer_back):
    reading = {}
    for (q, r), b_core in bundle_site.items():
        if r not in transfer_back:
            continue
        tmp = jnp.einsum('kpu,pi->kiu', b_core, arm_transfer)
        reading[q, r] = jnp.einsum('kiu,ub->kib', tmp, transfer_back[r])
    weights = {}
    for q in sorted({k[0] for k in reading}):
        keys = sorted(k for k in reading if k[0] == q)
        packed = jnp.concatenate([reading[k].reshape(reading[k].shape[0], -1) for k in keys], axis=1)
        weights[q] = heads_site[q] @ packed
    return reading, weights


@jax.jit
def _backbone_carry(reading, root_site):
    nxt = {}
    for (q, r), read_block in reading.items():
        if (q, r) not in root_site:
            continue
        val = jnp.einsum('kib,aib->ka', read_block, root_site[q, r].conj())
        nxt[q] = nxt[q] + val if q in nxt else val
    return nxt


@lru_cache(maxsize=None)
def _kernel(fn, batched, axes, out_axes=0, **options):
    """Lift over independent states. Each numerical kernel owns its JIT so a
    charge layout never recompiles the linear algebra inside an entire sweep."""
    operation = partial(fn, **options)
    return jax.vmap(operation, in_axes=axes, out_axes=out_axes, axis_name='trajectory') if batched else operation


def _bond_probes(roots, arms, mpo, cap, extra):
    """Prepare Gaussian streams only on potentially truncated oriented sectors."""
    sector = next(iter(roots[-1]))[1]
    widths = tuple(max(a.shape[-3], w) for a, w in zip(arms, arm_widths(roots)))
    ambient = tuple(min(w, a.shape[-2] ** a.shape[-4]) for w, a in zip(widths, arms))
    full = comb.physical_sides(ambient, None, sector, cap)
    requests = []
    for i, root in enumerate(roots[:-1]):
        charges = sorted({r for _, r in root})
        forward = [q for q in charges if q not in full[i][0]]
        reverse = [tuple(m - k for m, k in zip(sector, q)) for q in charges if q not in full[i + 1][1]]
        requests.append((forward, reverse))

    addresses = [(i, q) for i, (left, right) in enumerate(requests) for q in sorted(set(left) | set(right))]
    bank = {}
    if addresses:
        rank = max(cap + extra, *(max(v.shape[-3], v.shape[-1]) for site in roots for v in site.values()))
        # One bond for each local channel; a hopping channel can address every
        # opposite-root occupation, bath coordinate, and incoming bond slot.
        orbitals = 2 ** sum(bool(k) for k in sector)
        width = orbitals * max(widths)
        channels = sum(1 + min(2, k) * width for k in sector if k)
        seeds = jnp.asarray([101 * i + 17 * q[0] + 3 * q[1] for i, q in addresses], dtype=jnp.uint32)
        values = tdvp.gaussian_probes(seeds, rank * channels, cap + extra, next(iter(roots[-1].values())).dtype)
        bank = dict(zip(addresses, values))
    return tuple(tuple({q: bank[i, q] for q in side} for side in sides) for i, sides in enumerate(requests))


def apply_tdvp(roots, mpo, duration_fs, center, cap=16, *, probes, k_exp=2, krylov_dim=6,
               back_bundle=None, arm_transfers=None, batched=False, spaces=None, outer_axes=(), identities=None):
    """Advance in the occupied excitation sectors; return the center to site zero."""
    n = len(roots)
    sector = next(iter(roots[-1]))[1]
    use_ket, use_bra = map(bool, sector)
    spaces = spaces if spaces is not None else (({}, {}),) * n
    cuts = identities if identities is not None else ((None, None),) * n
    options = dict(use_ket=use_ket, use_bra=use_bra, conserve=identities is not None)
    batch_axes = outer_axes + (('trajectory',) if batched else ())
    kernel = partial(_kernel, batched=batched)
    evol_site = kernel(_evolve_site, axes=(0, 0, 0, None, 0, 0, None), krylov_dim=krylov_dim, **options)
    evol_bond = kernel(_evolve_bond, axes=(0, 0, 0, 0, 0, None), krylov_dim=krylov_dim, **options)

    def update(fn, s, env, root):
        return tuple(
            kernel(fn, axes=(0, 0, None), leg=leg)(e, root, mpo[s]) if active else e
            for leg, (e, active) in enumerate(zip(env, sector))
        )

    retained = _bond_storage(arm_widths(roots), sector, cap)
    trial = _bond_storage(arm_widths(roots), sector, cap + k_exp)

    def expand(s, left, right, env_l, env_r, *, extra, reverse=False, selected=None):
        lower = s - int(reverse)
        return expand_bond_cbe(left, right, mpo[lower], mpo[lower+1], *env_l, *env_r,
                               probes[lower][int(reverse)], spaces[s][int(reverse)], selected,
                               cap=cap, k_exp=extra, use_ket=use_ket, use_bra=use_bra,
                               reverse_sector=sector if reverse else None, batch_axis=batch_axes or None,
                               batched=batched, storage=(retained if selected is not None else trial)[lower+1],
                               identity=cuts[s][int(reverse)])

    def return_cut(s, left, right, weight, el, er):
        selected = kernel(split_left, axes=(0, 0, 0, 0), cap=cap, budget=cap, storage=retained[s])(
            right, weight, spaces[s][1], cuts[s][1])
        if k_exp:
            return expand(s, left, right, el, er, extra=0, reverse=True, selected=selected)
        return selected

    def prepare_weight(s, carry):
        tensors, heads = back_bundle
        return kernel(_backbone_step_prep, axes=(None, None, 0, 0))(
            tensors[s], heads[s], arm_transfers[s], carry,
        )

    local = next(iter(roots[-1].values()))
    terminal_shape = local.shape[:-3] + (1, 1)
    return tdvp.sweep_1site(
        roots, duration_fs, center,
        empty_env=lambda: ({}, {}),
        shift_left_fn=lambda s, left, right: kernel(shift_left, axes=(0, 0, 0, 0), budget=cap, storage=retained[s])(left, right, spaces[s][1], cuts[s][1]),
        update_left_env_fn=partial(update, _update_left_env),
        update_right_env_fn=partial(update, _update_right_env),
        evolve_site_fn=lambda s, x, el, er, dt: evol_site(x, *el, mpo[s], *er, dt),
        split_or_expand_right_fn=(partial(expand, extra=k_exp) if k_exp else
                                  lambda s, l, r, el, er: kernel(split_right, axes=(0, None, 0, 0), budget=cap, storage=retained[s+1])(l, None, spaces[s][0], cuts[s][0])),
        evolve_bond_fn=lambda s, c, el, er, dt: evol_bond(c, *el, *er, dt),
        absorb_left_fn=kernel(absorb_left, axes=(0, 0)),
        return_cut_fn=return_cut,
        absorb_right_fn=kernel(absorb_right, axes=(0, 0)),
        init_back_carry_fn=(lambda: {sector: jnp.ones(terminal_shape, dtype=local.dtype)}) if back_bundle else None,
        prep_weight_fn=prepare_weight if back_bundle else None,
        carry_back_fn=kernel(_backbone_carry, axes=(0, 0)) if back_bundle else None,
        shift_right_fn=lambda s, left, right: kernel(shift_right, axes=(0, 0, 0, 0), budget=cap, storage=retained[s+1])(left, right, spaces[s][0], cuts[s][0]),
        pre_expand_left_fn=partial(expand, extra=0, reverse=True) if k_exp else None,
    )


def _restore_scale(value, log_scale):
    """Combine the physical exponent with the magnitude before exponentiating."""
    size = bt._component_size(value)
    unit = value / jnp.where(size == 0, 1, size)
    return unit * jnp.exp(jnp.log(size) + log_scale)


@jax.jit
def _scaled_arm_overlap(bra_arm, ket_arm, metric_mats, log_scale):
    ov = jnp.zeros((bra_arm.shape[1], ket_arm.shape[1]), dtype=jnp.result_type(bra_arm, ket_arm)).at[0, 0].set(1)
    log_scale = jnp.asarray(log_scale, ov.real.dtype)
    if not len(bra_arm):
        return ov, log_scale
    if metric_mats is not None:
        sub = 'pq,mlqr->mlpr' if metric_mats.ndim == 2 else 'mpq,mlqr->mlpr'
        ket_arm = jnp.einsum(sub, metric_mats, ket_arm)

    def step(carry, data):
        env, exponent = carry
        bra, ket = data
        bra, bscale = bt.scale_factors(bra)
        ket, kscale = bt.scale_factors(ket)
        val = jnp.einsum('bdk,adk->ba', bra.conj(), jnp.einsum('adr,kr->adk', ket, env))
        val, scale = bt.scale_factors(val)
        return (val, exponent + jnp.log(bscale) + jnp.log(kscale) + jnp.log(scale)), None

    return lax.scan(step, (ov, log_scale), (bra_arm, ket_arm), reverse=True)[0]


def _arm_overlap(bra_arm, ket_arm, metric_mats=None, log_scale=0.):
    return _restore_scale(*_scaled_arm_overlap(bra_arm, ket_arm, metric_mats, log_scale))


@jax.jit
def _root_overlap(env, bra_root, ket_root, arm_ov):
    bra_root, bscale = bt.scale_factors(bra_root)
    ket_root, kscale = bt.scale_factors(ket_root)
    nxt = {}
    for (l, r), ket in ket_root.items():
        if l in env and (l, r) in bra_root:
            bra = bra_root[l, r]
            value = jnp.einsum('ba,aic->bic', env[l], ket)
            value = jnp.einsum('ji,bic->bjc', arm_ov, value)
            value = jnp.einsum('bjd,bjc->dc', bra.conj(), value)
            nxt[r] = nxt.get(r, 0) + value
    if not nxt:
        return nxt, jnp.zeros_like(bscale)
    nxt, scale = bt.scale_factors(nxt)
    return nxt, jnp.log(bscale) + jnp.log(kscale) + jnp.log(scale)


def _inner(bra_roots, bra_arms, ket_roots, ket_arms, mats, scales, *, detector_batch=False, ket_batch=False):
    arm_kernel = _kernel(_kernel(_scaled_arm_overlap, detector_batch, (0, None, None, None)),
                         ket_batch, (None, 0, None, None))
    root_kernel = _kernel(_kernel(_root_overlap, detector_batch, (0, 0, None, 0)),
                          ket_batch, (0, None, 0, 0))
    local = next(iter(ket_roots[0].values()))
    shape = local.shape[:-3] + ((bra_arms[0].shape[0],) if detector_batch else ())
    env = {(0, 0): jnp.ones(shape + (1, 1), dtype=local.dtype)}
    log_scale = jnp.zeros(shape, dtype=local.real.dtype)
    for i, (bra, ket) in enumerate(zip(bra_roots, ket_roots, strict=True)):
        ov, arm_log = arm_kernel(bra_arms[i], ket_arms[i], None if mats is None else mats[i],
                                 0. if scales is None else scales[i])
        env, root_log = root_kernel(env, bra, ket, ov[..., :next(iter(bra.values())).shape[-2],
                                                     :next(iter(ket.values())).shape[-2]])
        log_scale = log_scale + arm_log + root_log
    total = sum((v[..., 0, 0] for v in env.values()), jnp.zeros(shape, dtype=local.dtype))
    return _restore_scale(total, log_scale)


def comb_inner(bra_roots, bra_arms, ket_roots, ket_arms, pair_mats=None, log_scales=None):
    return _inner(bra_roots, bra_arms, ket_roots, ket_arms, pair_mats, log_scales)


def stack_states(states, arm_rank=1, *, back_rank=0):
    """Pack states without changing their gauge. Evolution admits the pulse once."""
    n = len(states[0][0])
    bonds = [{(0, 0): 1}] + [{} for _ in range(n)]
    physical = tuple(map(max, zip(*(arm_widths(r) for r, _ in states))))
    widths = tuple(max(arm_rank if len(site[0]) else 1, *(max(a.shape[-3], a.shape[-1]) for a in site))
                   for site in zip(*(arms for _, arms in states)))
    storage = ()
    if back_rank:
        physical = tuple(max(d, min(w, a.shape[2] ** len(a))) for d, w, a in zip(physical, widths, states[0][1]))
        storage = _bond_storage(physical, next(iter(states[0][0][-1]))[1], back_rank)
    for roots, arms in states:
        for s, root in enumerate(roots):
            for (l, r), core in root.items():
                bonds[s][l] = max(bonds[s].get(l, storage[s] if storage else 0), core.shape[0])
                bonds[s + 1][r] = max(bonds[s + 1].get(r, storage[s + 1] if storage else 0), core.shape[2])

    packed_roots, packed_arms = [], []
    for s, width in enumerate(widths):
        packed = {}
        for l, r in sorted(set.union(*(set(roots[s]) for roots, _ in states))):
            shape = (bonds[s][l], physical[s], bonds[s + 1][r])
            blocks = []
            for roots, _ in states:
                core = roots[s].get((l, r))
                if core is None:
                    blocks.append(jnp.zeros(shape, dtype=next(iter(roots[s].values())).dtype))
                else:
                    blocks.append(_embed(core, shape))
            packed[l, r] = jnp.stack(blocks)
        packed_roots.append(packed)
        packed_arms.append(jnp.stack([bt.pad_chain(a[s], width) for _, a in states]))
    return packed_roots, tuple(packed_arms)


def prepare_bra_batch(states, pair_mats=None, log_scales=None):
    """Save detectors in the evaluation frame once for all pump delays."""
    roots, arms = stack_states(states)
    if pair_mats is not None:
        arms = tuple(
            a if metric is None else jnp.einsum('...pq,b...lpr->b...lqr', metric.conj(), a)
            for a, metric in zip(arms, pair_mats)
        )
    scales = (0.0,) * len(arms) if log_scales is None else log_scales
    return roots, arms, scales


def detector_inner(detectors, ket_roots, ket_arms, *, batched=False):
    """Contract all detectors against one ket or a batch of pump-delay kets."""
    roots, arms, scales = detectors
    return _inner(roots, arms, ket_roots, ket_arms, None, scales, detector_batch=True, ket_batch=batched)


@jax.jit
def _backbone_left_factor_step_complex(left_factors, site_blocks):
    pieces = {}
    for (l, r), core in site_blocks.items():
        if l not in left_factors:
            continue
        terms = core.shape[0]
        moved = jnp.einsum('tab,tbpc->tapc', left_factors[l], core).reshape(terms, -1, core.shape[3])
        pieces.setdefault(r, []).append(moved)
    nxt = {}
    for r, plist in pieces.items():
        stacked = plist[0] if len(plist) == 1 else jnp.concatenate(plist, axis=1)
        _, nxt[r] = jax.vmap(bt.qr)(stacked)
    return bt.unit_factors(nxt)


@partial(jax.jit, static_argnames=('cap',))
def _compress_backbone_site_complex(site_blocks, left_factors, right_overlap, site, cap, seed):
    tensors, heads, next_overlap = {}, {}, {}
    for q in sorted({k[0] for k in site_blocks}):
        if q not in left_factors:
            continue
        sub_keys = sorted(k for k in site_blocks if k[0] == q and k[1] in right_overlap)
        if not sub_keys:
            continue
        pieces, sub_shapes = [], {}
        for k in sub_keys:
            contracted = jnp.einsum('tlpu,tuk->tlpk', site_blocks[k], right_overlap[k[1]])
            sub_shapes[k] = (contracted.shape[2], contracted.shape[3])
            pieces.append(contracted.reshape(contracted.shape[0], contracted.shape[1], -1))
        tails = jnp.concatenate(pieces, axis=2)
        rank = min(cap, tails.shape[2])
        basis, heads[q], ov = bt.sketch_basis(
            tails, None, cap, key=jax.random.key(seed + 41 * site + 7 * q[0] + q[1]),
            left_factor=left_factors[q],
        )
        off = 0
        for k, piece in zip(sub_keys, pieces):
            nc = piece.shape[2]
            tensors[k] = basis[:, off:off + nc].reshape(rank, *sub_shapes[k])
            off += nc
        next_overlap[q] = ov
    return tensors, heads, next_overlap


def _compress_backbone_complex(proj_roots, cap, seed=0):
    sample = next(iter(proj_roots[0].values()))
    boundary = jnp.ones((sample.shape[0], 1, 1), dtype=sample.dtype)
    final = next(iter(proj_roots[-1]))[1]
    return comb.compress_backbone(
        proj_roots, {(0, 0): boundary}, {final: boundary}, _backbone_left_factor_step_complex,
        lambda core, factor, overlap, site: _compress_backbone_site_complex(core, factor, overlap, site, cap, seed),
    )


@partial(jax.jit, static_argnames=('root_width',))
def _reortho_arm_ortho(arm, root_width):
    """Right QR with explicit bath boundary width and an unpadded root center."""
    modes, capacity, d, _ = arm.shape
    carry = jnp.eye(capacity, 1, dtype=arm.dtype)
    tip = []
    s = modes - 1
    while s > 0 and carry.shape[1] < capacity:
        width = carry.shape[1]
        block = (arm[s] @ carry).reshape(capacity, d * width)
        q, r = bt.qr(block.conj().T)
        rows = q.shape[1]
        tip.append(jnp.pad(q.conj().T.reshape(rows, d, width),
                           ((0, capacity - rows), (0, 0), (0, capacity - width))))
        carry = r.conj().T
        s -= 1

    def bulk(c, tensor):
        q, r = bt.qr((tensor @ c).reshape(capacity, -1).conj().T)
        return r.conj().T, q.conj().T.reshape(capacity, d, capacity)

    suffix = []
    if s:
        carry, cores = lax.scan(bulk, carry, arm[1:s+1], reverse=True)
        suffix.append(cores)
    if tip:
        suffix.append(jnp.stack(tip[::-1]))
    block = (arm[0, :root_width] @ carry).reshape(root_width, -1)
    center, q = bt.cut(block, math.inf, active=True)
    rows = q.shape[0]
    root = jnp.pad(q.reshape(rows, d, carry.shape[1]),
                   ((0, capacity - rows), (0, 0), (0, capacity - carry.shape[1])))
    return center, jnp.concatenate((root[None], *suffix))


def reorthogonalize_arms(roots, arms, *, leg_metrics=None, primal=False):
    """Restore right-orthonormality of bath arms in physical-HS coordinates, absorbing `R0` into `roots`."""
    new_roots = [dict(r_s) for r_s in roots]
    new_arms = []
    for s, arm in enumerate(arms):
        if arm.shape[0] == 0:
            new_arms.append(arm)
            continue
        arm = bt.pad_chain(arm, max(arm.shape[-3], arm.shape[-1]))
        lm = None if leg_metrics is None else leg_metrics[s]
        need_metric = primal and lm is not None and not lm.is_ortho
        width = next(iter(new_roots[s].values())).shape[1]
        if need_metric:
            s_arr, si_arr = normalized_maps(lm, arm.shape[0])
            arm_work = jnp.einsum('mqp,mlpr->mlqr', s_arr, arm)
            r0, q_work = _reortho_arm_ortho(arm_work, width)
            q_arm = jnp.einsum('mqp,mlpr->mlqr', si_arr, q_work)
        else:
            r0, q_arm = _reortho_arm_ortho(arm, width)
        new_arms.append(q_arm)
        new_roots[s] = {k: jnp.einsum('aib,ij->ajb', v, r0) for k, v in new_roots[s].items()}
    return new_roots, tuple(new_arms)


def build_observability_from_states(
    state_list, mode_counts, *, observability='full', bundle_rank=16, backbone_bt=True,
    backbone_bundle_rank=16, leg_metrics=None, adjoint_guide=False, seed=0, weights=None,
):
    if observability != 'full' or not state_list:
        return dict(bundles=None, back_bundle=None, bundle_rank=None)
    width = max(a.shape[1] for _, chains in state_list for a in chains)
    if weights is None:
        weights = [1.] * len(state_list)
    samples = ((state, comb.sector_marginals(state[0], width, real=False), weight)
               for state, weight in zip(state_list, weights, strict=True))
    return comb.fit_samples(samples, len(mode_counts), bundle_rank, lambda roots, overlaps:
        _compress_backbone_complex(comb.project_sectors(roots, overlaps), backbone_bundle_rank, seed),
        arm_bt=True, backbone_bt=backbone_bt, metrics=leg_metrics,
        primal=adjoint_guide, seed=seed)


def prepare_propagator(hamiltonian, bath, step_fs, degree=6, basis='bargmann', *,
                       custom_metric=None, site_energy_shifts=None, dtype=None):
    n_sites = hamiltonian.shape[0]
    raw_baths, shared = bath_mod.normalize_bath(bath, n_sites)
    if isinstance(bath, (list, tuple)):
        first = {}
        classes = [first.setdefault(id(site), i) for i, site in enumerate(bath)]
    else:
        classes = [0] * n_sites if shared else list(range(n_sites))
    distinct = {i: bath_mod.bath_parameters(raw_baths[i]) for i in set(classes)}
    site_params = [distinct[0]] if shared else [distinct[i] for i in classes]
    mode_counts = [len(distinct[i]) for i in classes]
    dim = bath_mod.local_dim(basis, degree)
    site_dims = tuple(tuple(dim for _ in range(m)) for m in mode_counts)
    mpo = build_mpo(hamiltonian, site_energy_shifts=site_energy_shifts)
    leg_metrics = bath_mod.metric(
        basis, site_params, shared, degree, n_sites=n_sites, custom_metric=custom_metric,
    )
    active_metrics = [m for m, count in zip(leg_metrics, mode_counts) if count]
    dtype = jnp.result_type(mpo[0][0, 3], *(p for p in site_params if p.size),
                            *jax.tree.leaves(active_metrics), 0j if dtype is None else dtype)
    gate, _ = bath_mod.gate_fn_for(basis)
    native = {i: gate(p, step_fs, degree) for i, p in distinct.items()}
    gf = [native[i] for i in classes]
    adjoints = {}
    for i, lm in zip(classes, leg_metrics):
        key = (i, id(lm.to_ortho), id(lm.from_ortho))
        if key not in adjoints:
            adjoints[key] = dual_map(native[i], lm)
    gb = [adjoints[i, id(lm.to_ortho), id(lm.from_ortho)] for i, lm in zip(classes, leg_metrics)]
    pair_mats = None if all(lm.is_ortho for lm in leg_metrics) else [lm.to_ortho for lm in leg_metrics]
    log_scales = tuple(lm.log_scale(m) for lm, m in zip(leg_metrics, mode_counts))
    boundaries = tuple(
        tuple(arm_ops.product_arm(dims, v, stacked=True, dtype=dtype)
              for dims, v in zip(site_dims, vectors))
        for vectors in ([m.init_vec for m in leg_metrics], [m.dual_init_vec for m in leg_metrics])
    )
    constraints = tuple(
        tuple('e0' if t is None else t for t in traces)
        for traces in ([m.trace_vec for m in leg_metrics], [m.dual_trace_vec for m in leg_metrics])
    )
    def free_gates(duration_fs, adjoint=False):
        free = {i: bath_mod.free_mode_gates(p, duration_fs, degree, basis) for i, p in distinct.items() if len(p)}
        return {s: dual_map(free[i], leg_metrics[s]) if adjoint else free[i]
                for s, i in enumerate(classes) if i in free}

    return dict(
        free_gates=free_gates, boundaries=boundaries, constraints=constraints, mpo=mpo,
        mpo_axes=jax.tree.map(lambda block: 0 if block.ndim == 3 else None, mpo), gates_fwd=gf, gates_bwd=gb, mode_counts=mode_counts,
        site_dims=site_dims, site_params=site_params, shared=shared, bath_classes=classes,
        basis=basis, degree=degree, leg_metrics=leg_metrics,
        pair_mats=pair_mats, log_scales=log_scales,
    )


def stream_state(roots, arms, prep, n_steps, step_fs, *, save_steps, arm_rank=16, back_rank=16,
                 k_exp=2, krylov_dim=6, adjoint=False, fut=None, exact='auto', batched=False,
                 outer_axes=(), canonical_arms=False, ensemble=False, resume=None):
    """Yield (step, physical state, open Strang cursor) at the requested observations.

    A cursor contains the state immediately after the bath sweep, including the
    physical trace and guide coordinates. Closing an observation never changes it.
    Resumption skips the already committed observation and uses the same pulse seed.
    """
    def mapped(fn, axes):
        return jax.vmap(fn, in_axes=axes, axis_name='draw') if ensemble else fn

    if n_steps and not canonical_arms:
        normalize = partial(reorthogonalize_arms, leg_metrics=prep['leg_metrics'], primal=not adjoint)
        roots, arms = mapped(jax.vmap(normalize) if batched else normalize, (0, 0))(roots, arms)
    sector = next(iter(roots[-1]))[1]
    widths = tuple(max(arm_rank if a.shape[-4] else 1, a.shape[-3], a.shape[-1]) for a in arms)
    physical = tuple(max(d, min(w, a.shape[-2] ** a.shape[-4])) for d, w, a in zip(arm_widths(roots), widths, arms))
    storage = _bond_storage(physical, sector, back_rank) if n_steps else ()
    arms = tuple(bt.pad_chain(a, w) for a, w in zip(arms, widths))
    automatic = isinstance(exact, str) and exact == 'auto'
    specs = prep['constraints'][adjoint] if automatic else [exact] * len(arms)
    gates = prep['gates_bwd' if adjoint else 'gates_fwd']
    dt = -step_fs if adjoint else step_fs
    comb.validate_guide(fut)
    bundles = (fut or {}).get('bundles') or [None] * len(arms)
    backbone = (fut or {}).get('back_bundle')
    if backbone:
        bases = fut['back_arm_bases']
        bundles = [pair or (basis, None) for pair, basis in zip(bundles, bases)]

    pullbacks = None
    weights = None
    if n_steps and exact is not None and sector[0] == sector[1]:
        # The adjoint transports the physical identity S⁻ᴴt. Its independent
        # arm-cut action can still involve the reference preparation Sv₀.
        covectors = ([a[:, 0, :, 0] for a in prep['boundaries'][1]] if adjoint else
                     [None if isinstance(t, str) else t for t in specs])
        evaluate = mapped(_kernel(_arm_trace_row, batched, (0, None)), (0, None))
        pullbacks = tuple(evaluate(a, t) for a, t in zip(arms, covectors))
        weights = jnp.asarray(_identity_weights(len(roots), sector[0]), dtype=pullbacks[0][0].real.dtype)
    cuts = _identity_cuts([v for v, _ in pullbacks], weights) if pullbacks is not None else None

    def admit(r, identity):
        return canonicalize(ensure_sectors(r), storage=storage, arm_dims=physical if storage else None,
                            identities=identity)
    admit = jax.vmap(admit, in_axes=(0, 0)) if batched else admit
    roots = mapped(admit, (0, 0))(roots, cuts)
    probes = (_bond_probes(roots, arms, prep['mpo'], back_rank, k_exp)
              if n_steps and k_exp and len(roots) > 1 else None)
    transfers = None
    if backbone and resume is None:
        overlap = mapped(_kernel(arm_ops.bundle_overlap, batched, (None, 0)), (0, 0))
        transfers = tuple(overlap(b, a)[..., :width] for b, a, width in zip(bases, arms, arm_widths(roots)))

    start = 0
    if resume is not None:
        start, carry = resume
        roots, arms, pullbacks, transfers = jax.tree.map(jnp.asarray, carry)
        cuts = _identity_cuts([v for v, _ in pullbacks], weights) if pullbacks is not None else None

    def electronic(r, mpo, spaces, identities, guide, overlaps, duration, center):
        return apply_tdvp(r, mpo=mpo, duration_fs=duration, center=center, cap=back_rank, probes=probes, k_exp=k_exp,
                          krylov_dim=krylov_dim, back_bundle=guide, arm_transfers=overlaps, batched=batched,
                          spaces=spaces, outer_axes=outer_axes, identities=identities)

    advance_electronic = mapped(electronic, (0, prep['mpo_axes'], 0, 0, 0, 0, None, None))
    geometry = mapped(_physical_plan(physical, sector, back_rank, batched), (0,)) if k_exp and n_steps else None

    def advance_arms(r, a, rows, overlaps, guides):
        r, a = list(r), list(a)
        rows = list(rows) if rows is not None else None
        overlaps = list(overlaps) if overlaps is not None else None
        live, prefix = True, None
        for s, count in enumerate(prep['mode_counts']):
            if s:
                shift = _kernel(shift_right, batched, (0, 0, None, 0), storage=storage[s])
                r[s-1], r[s] = shift(r[s-1], r[s], None, prefix)
            if count:
                bundle, heads = guides[s] or (None, None)
                identity = None if rows is None else (rows[s] if automatic and not adjoint else None, covectors[s])
                r[s], a[s], transfer, target = update_arm(
                    r[s], a[s], gates[s], arm_rank, bundle=bundle, heads=heads, exact=specs[s],
                    metric=None if adjoint else prep['leg_metrics'][s], batched=batched, identity=identity,
                )
                if rows is not None:
                    rows[s] = target
                if overlaps is not None:
                    overlaps[s] = transfer
            if rows is not None:
                live, prefix = _identity_leg(rows[s][0].conj(), weights[s], live)
        return r, tuple(a), tuple(rows) if rows is not None else None, tuple(overlaps) if overlaps is not None else None

    advance_bath = mapped(advance_arms, (0, 0, 0, 0, 0))
    saves = set(save_steps)
    center = len(roots)-1 if start else 0
    spaces = geometry(arms) if geometry is not None else None
    if not start and resume is None and 0 in saves:
        yield 0, (roots, arms), (0, (roots, arms, pullbacks, transfers))
    for step in range(start + 1, n_steps + 1):
        roots = advance_electronic(roots, prep['mpo'], spaces, cuts, backbone, transfers,
                                   dt / 2 if step == 1 else dt, center)
        roots, arms, pullbacks, transfers = advance_bath(roots, arms, pullbacks, transfers, bundles)
        cuts = _identity_cuts([v for v, _ in pullbacks], weights) if pullbacks is not None else None
        spaces = geometry(arms) if geometry is not None else None
        center = len(roots)-1
        if step in saves:
            closed = advance_electronic(roots, prep['mpo'], spaces, cuts, backbone, transfers, dt / 2, center)
            yield step, (closed, arms), (step, (roots, arms, pullbacks, transfers))


def evolve_state(roots0, arms0, hamiltonian, bath, n_steps, step_fs, *,
                 degree=6, arm_rank=16, back_rank=16, k_exp=2, krylov_dim=6,
                 adjoint=False, fut=None, save_steps=None, on_save=None, prebuilt=None,
                 basis='bargmann', exact='auto', custom_metric=None, batched=False, outer_axes=(),
                 canonical_arms=False):
    """Propagate a sector state, collecting selected snapshots or emitting them immediately."""
    prep = prebuilt if prebuilt is not None else prepare_propagator(
        hamiltonian, bath, step_fs, degree=degree, basis=basis, custom_metric=custom_metric,
    )
    history = stream_state(roots0, arms0, prep, n_steps, step_fs,
                           save_steps={n_steps} if save_steps is None else save_steps, arm_rank=arm_rank,
                           back_rank=back_rank, k_exp=k_exp, krylov_dim=krylov_dim, adjoint=adjoint,
                           fut=fut, exact=exact, batched=batched, outer_axes=outer_axes,
                           canonical_arms=canonical_arms)
    if on_save is None:
        states = {step: state for step, state, _ in history}
        return states[n_steps] if save_steps is None else states
    for step, state, _ in history:
        on_save(step, *state)
